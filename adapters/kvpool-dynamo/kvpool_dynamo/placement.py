"""The Dynamo frontend's placement plugin over ``kvpool.RouterClient``.

``Placer.place`` turns one prompt into a ``kvpool.RouteRequest``, asks the
routers (primary first, failing over to backups inside the SDK) and maps the
chosen replica back to a Dynamo instance. It always returns a reachable
instance:

- ``source="router"``: the router chose; ``cached`` is its per-tier estimate.
- ``source="fallback"``: no router answered in time (or one refused); the
  SDK's ``Fallback`` (default ``kvpool.LeastInflight``) chose among the
  candidate names.
- ``source="local"``: nothing usable came back (no candidate names known
  while the routers were unreachable, or the chosen replica is not one this
  frontend can reach); the instance with the fewest of this frontend's
  placements in flight serves, ties at random.

Candidate names go out in random order, so the SDK's ``LeastInflight``
breaks ties at random as well.

Keys are computed once, here, when the placer has the deployment's
``kvpool.Schema`` (``RouterClient(schemas=...)``), and come back in
``Placement.keys``. Without the schema only its name is known and the
router keys token input itself; multimodal prompts then cannot be keyed and
are placed by load (``cacheable=False``).

``Placer.lookup`` asks the same routers how long a prefix of a prompt the
replicas can reuse and how busy each one is, without placing anything.

Lifecycle: ``started(id)`` at the first output token, ``finished(id,
outcome)`` exactly once per placement (also after a failure before output).
``observe_reused(id, tokens)`` records what the worker actually reused, to
compare with the router's estimate; usage and billing use the worker's
count.

Thread model: call everything from one event loop. Routes run on
``executor`` (``kvpool.aio.route`` on the loop's default executor when none
is given); a held route occupies its thread until it is answered.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Literal

import kvpool
import kvpool.aio

from .directory import LearnedDirectory, ReplicaDirectory, Target
from .identity import MediaSpan, adapter_id, block_extras, tenant_bytes

logger = logging.getLogger(__name__)

Source = Literal["router", "fallback", "local"]
Outcome = Literal["completed", "failed", "cancelled"]
TIERS = ("gpu", "host", "disk", "remote")


@dataclass
class Placement:
    """Where one request goes and what the router expected of it."""

    id: str
    instance_id: int
    dp_rank: int | None
    source: Source
    replica: str | None = None
    # Why the router's choice was not used (fallback/local placements).
    reason: str | None = None
    cacheable: bool = True
    cached: dict[str, int] = field(default_factory=lambda: dict.fromkeys(TIERS, 0))
    held_ms: int = 0
    est_ttft_ms: float | None = None
    keys: bytes | None = None
    # The router client tracks this id (lifecycle calls go to it).
    routed: bool = False
    observed: bool = False

    @property
    def cached_tokens(self) -> int:
        return sum(self.cached.values())


def _series(name: str, **labels: str) -> str:
    if not labels:
        return name
    body = ",".join(f'{k}="{labels[k]}"' for k in sorted(labels))
    return f"{name}{{{body}}}"


class Placer:
    """Placement of Dynamo frontend requests through kvpool routers."""

    def __init__(
        self,
        endpoints: Sequence[str],
        *,
        schema: kvpool.Schema | str,
        timeout_ms: float = 50.0,
        failover_after: int = 2,
        client_name: str = "",
        fallback: object | None = None,
        directory: ReplicaDirectory | None = None,
        endpoint: str | None = None,
        block_tokens: int | None = None,
        executor: Executor | None = None,
        route_threads: int | None = None,
        build_in_thread_tokens: int = 16384,
        rng: random.Random | None = None,
    ) -> None:
        """``schema``: the deployment's ``kvpool.Schema`` (keys computed here)
        or only its name. ``block_tokens``: the route group's block size when
        only the name is known, to key multimodal prompts. ``endpoint``: the
        Dynamo endpoint this frontend serves, to ignore replicas of others.
        ``executor`` runs the blocking routes; ``route_threads`` instead gives
        the placer a pool of its own (closed with it); with neither,
        ``kvpool.aio.route`` uses the loop's default executor.
        """
        if isinstance(schema, kvpool.Schema):
            group = schema.route_group()
            if group is None:
                raise ValueError(f"schema {schema.name!r} has no route group")
            self.schema_name = schema.name
            self.block_tokens: int | None = schema.group_block_tokens(group.id)
            schemas = [schema]
        else:
            self.schema_name = schema
            self.block_tokens = block_tokens
            schemas = []
        if not self.schema_name:
            raise ValueError("a schema name is required")
        self.client = kvpool.RouterClient(
            list(endpoints),
            timeout_ms=timeout_ms,
            failover_after=failover_after,
            client_name=client_name,
            schemas=schemas,
            fallback=kvpool.LeastInflight() if fallback is None else fallback,
        )
        self.directory: ReplicaDirectory = (
            directory if directory is not None else LearnedDirectory(endpoint)
        )
        self._owned_executor: ThreadPoolExecutor | None = None
        if executor is None and route_threads:
            executor = self._owned_executor = ThreadPoolExecutor(
                route_threads, thread_name_prefix="kvpool-route"
            )
        self._executor = executor
        self._build_in_thread_tokens = build_in_thread_tokens
        self._rng = rng or random.Random()
        self._live: dict[str, Placement] = {}
        self._inflight: Counter[int] = Counter()
        self._counters: defaultdict[str, float] = defaultdict(float)

    # -- placement -----------------------------------------------------------

    async def place(
        self,
        id: str,
        instances: Sequence[int],
        *,
        tokens: Sequence[int] | None,
        tenant: str | bytes | None = None,
        lora: tuple[str, str | None] | None = None,
        media: Sequence[MediaSpan] = (),
        session: str | None = None,
        cacheable: bool = True,
    ) -> Placement:
        """Place request ``id`` on one of ``instances`` (non-empty)."""
        if not instances:
            raise ValueError("no instances to place on")
        if id in self._live:
            raise ValueError(f"request {id!r} is already placed")
        tokens = list(tokens or ())
        extras: list[tuple[int, bytes]] = []
        uncacheable = None if cacheable else "caller"
        if uncacheable is None and not tokens:
            uncacheable = "no_tokens"
        if uncacheable is None and media:
            if self.block_tokens is None:
                uncacheable = "media_without_schema"
            else:
                computed = block_extras(self.block_tokens, media, len(tokens))
                if computed is None:
                    uncacheable = "media_without_hash"
                else:
                    extras = computed
        if uncacheable is not None:
            self._count("kvpool_dynamo_uncacheable_total", reason=uncacheable)
        names = self.directory.candidates(instances)
        candidates = [] if names is None else names
        self._rng.shuffle(candidates)

        def build() -> kvpool.RouteRequest:
            return kvpool.RouteRequest(
                id,
                self.schema_name,
                tokens=tokens,
                tenant=tenant_bytes(tenant),
                adapter=adapter_id(*lora) if lora is not None else None,
                extra_block_hashes=extras,
                cacheable=uncacheable is None,
                candidates=candidates,
                session=session,
            )

        try:
            if len(tokens) >= self._build_in_thread_tokens:
                loop = asyncio.get_running_loop()
                request = await loop.run_in_executor(self._executor, build)
            else:
                request = build()
            decision = await self._route(id, request)
        except kvpool.KvpoolError as exc:
            reason = "no_candidates" if not candidates else "error"
            logger.debug("kvpool: routing %s failed (%s): %s", id, reason, exc)
            return self._local(id, instances, reason, uncacheable is None)
        placement = self._resolve(id, instances, decision, uncacheable is None)
        return placement

    async def lookup(
        self,
        tokens: bytes | Sequence[int],
        *,
        instances: Sequence[int] | None = None,
        tenant: str | bytes | None = None,
        lora: tuple[str, str | None] | None = None,
        media: Sequence[MediaSpan] = (),
    ) -> dict[str, Any]:
        """Reusable prefix and per-replica load of a prompt, from the routers.

        ``tokens``: token ids, or their u32 little-endian bytes. ``instances``
        limits the report to the replicas of those Dynamo instances, as
        ``place`` would consider. Returns the router's answer (see
        ``kvpool.RouterClient.lookup``). Raises ``kvpool.KvpoolError`` when no
        router answers in time or one refuses (``kvpool.BadRequest`` from a
        router without lookups), and ``ValueError`` for media that cannot be
        keyed.
        """
        if isinstance(tokens, (bytes, bytearray, memoryview)):
            count = len(tokens) // 4
            source: dict[str, Any] = {"token_bytes": bytes(tokens)}
        else:
            count = len(tokens)
            source = {"tokens": list(tokens)}
        extras: list[tuple[int, bytes]] = []
        if media:
            computed = (
                None if self.block_tokens is None else block_extras(self.block_tokens, media, count)
            )
            if computed is None:
                raise ValueError("the prompt's media cannot be keyed")
            extras = computed
        names = self.directory.candidates(instances) if instances else None
        call = functools.partial(
            self.client.lookup,
            self.schema_name,
            **source,
            tenant=tenant_bytes(tenant),
            adapter=adapter_id(*lora) if lora is not None else None,
            extra_block_hashes=extras,
            prompt_tokens=count,
            candidates=names or [],
        )
        loop = asyncio.get_running_loop()
        try:
            result: dict[str, Any] = await loop.run_in_executor(self._executor, call)
        except kvpool.KvpoolError:
            self._count("kvpool_dynamo_lookups_total", result="error")
            raise
        self._count("kvpool_dynamo_lookups_total", result="ok")
        return result

    async def _route(self, id: str, request: kvpool.RouteRequest) -> kvpool.RouteDecision:
        pending: asyncio.Future[kvpool.RouteDecision]
        if self._executor is None:
            pending = asyncio.ensure_future(kvpool.aio.route(self.client, request))
        else:
            loop = asyncio.get_running_loop()
            pending = loop.run_in_executor(self._executor, self.client.route, request)
        try:
            return await asyncio.shield(pending)
        except asyncio.CancelledError:
            # The route completes in its thread; the request never runs.
            def release(done: asyncio.Future[kvpool.RouteDecision]) -> None:
                if not done.cancelled() and done.exception() is None:
                    self.client.finished(id, "cancelled")

            pending.add_done_callback(release)
            raise

    def _resolve(
        self,
        id: str,
        instances: Sequence[int],
        decision: kvpool.RouteDecision,
        cacheable: bool,
    ) -> Placement:
        if decision.source == "router":
            target = self.directory.learn(decision.replica, decision.attrs)
        else:
            target = self.directory.lookup(decision.replica)
        reason = decision.fallback_reason
        if target is None or target.instance_id not in instances:
            # Not reachable from here: the router must not count it.
            self.client.finished(id, "cancelled")
            miss = "unknown_replica" if target is None else "unreachable_replica"
            self._count("kvpool_dynamo_route_misses_total", reason=miss)
            logger.debug(
                "kvpool: %s chose %s for %s, which this frontend cannot reach",
                decision.source,
                decision.replica,
                id,
            )
            return self._local(id, instances, miss, cacheable)
        placement = Placement(
            id=id,
            instance_id=target.instance_id,
            dp_rank=target.dp_rank,
            source=decision.source,
            replica=decision.replica,
            reason=reason,
            cacheable=cacheable,
            keys=decision.keys,
            routed=True,
        )
        if decision.source == "router":
            placement.cached = {tier: int(decision.cached.get(tier, 0)) for tier in TIERS}
            placement.held_ms = decision.held_ms
            placement.est_ttft_ms = decision.est_ttft_ms
        return self._admit(placement)

    def _local(
        self, id: str, instances: Sequence[int], reason: str, cacheable: bool
    ) -> Placement:
        fewest = min(self._inflight[i] for i in instances)
        least = [i for i in instances if self._inflight[i] == fewest]
        return self._admit(
            Placement(
                id=id,
                instance_id=self._rng.choice(least),
                dp_rank=None,
                source="local",
                reason=reason,
                cacheable=cacheable,
            )
        )

    def _admit(self, placement: Placement) -> Placement:
        self._live[placement.id] = placement
        self._inflight[placement.instance_id] += 1
        self._count("kvpool_dynamo_placements_total", source=placement.source)
        return placement

    # -- lifecycle -----------------------------------------------------------

    def started(self, id: str) -> None:
        placement = self._live.get(id)
        if placement is not None and placement.routed:
            self.client.started(id)

    def finished(self, id: str, outcome: Outcome = "completed") -> None:
        placement = self._live.pop(id, None)
        if placement is None:
            return
        instance = placement.instance_id
        self._inflight[instance] -= 1
        if self._inflight[instance] <= 0:
            del self._inflight[instance]
        if placement.routed:
            self.client.finished(id, outcome)

    def observe_reused(self, id: str, reused_tokens: int) -> None:
        """The worker's count of prompt tokens it reused for ``id``."""
        placement = self._live.get(id)
        if (
            placement is None
            or placement.observed
            or placement.source != "router"
            or not placement.cacheable
            or reused_tokens < 0
        ):
            return
        placement.observed = True
        estimate = placement.cached_tokens
        self._count("kvpool_dynamo_reuse_compared_total")
        self._count("kvpool_dynamo_cached_tokens_total", estimate, source="router")
        self._count("kvpool_dynamo_cached_tokens_total", reused_tokens, source="worker")
        if estimate > reused_tokens:
            self._count("kvpool_dynamo_cached_tokens_error_total", estimate - reused_tokens, direction="over")
        elif reused_tokens > estimate:
            self._count("kvpool_dynamo_cached_tokens_error_total", reused_tokens - estimate, direction="under")

    def retain(self, instances: Sequence[int]) -> None:
        """Forget replicas of instances that are no longer registered."""
        self.directory.retain(instances)

    # -- observability -------------------------------------------------------

    def _count(self, name: str, value: float = 1, **labels: str) -> None:
        self._counters[_series(name, **labels)] += value

    def stats(self) -> dict[str, float]:
        """SDK router-client metrics plus this plugin's (``kvpool_dynamo_*``),
        as one flat ``series -> value`` map."""
        out: dict[str, float] = dict(self.client.stats())
        out.update(self._counters)
        out["kvpool_dynamo_inflight"] = float(len(self._live))
        if isinstance(self.directory, LearnedDirectory):
            out["kvpool_dynamo_directory_replicas"] = float(len(self.directory))
        return out

    @property
    def active_endpoint(self) -> int | None:
        return self.client.active_endpoint

    def live(self) -> Mapping[str, Placement]:
        return self._live

    def close(self) -> None:
        self.client.close()
        if self._owned_executor is not None:
            self._owned_executor.shutdown(wait=False)


__all__ = ["Placement", "Placer", "Target", "TIERS"]
