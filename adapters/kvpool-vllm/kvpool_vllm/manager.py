"""Scheduler-side ``OffloadingManager`` on a ``kvpool.CacheSession``.

vLLM addresses an offloaded chunk by ``OffloadKey`` (block hash, group) and
records each key's end-token position; chunk ``i`` of group ``g`` is pool
block ``i`` of the request's key chain in that group.

Hook mapping:

- ``lookup``: the first lookup of a request and group sends one batch,
  ``query(prefetch)`` (starts promotions and remote pulls) then ``acquire``
  over every remaining block. The lease is kept across steps (B22) and its
  state is read locally, once per step: pending blocks answer
  ``HIT_PENDING`` until a lease update arrives on the session, without
  another round trip (B20). A batch that times out answers ``RETRY`` (the
  scheduler asks again next step) up to ``lookup_retries`` times in a row
  before it counts as a miss. A miss is remembered for ``miss_recheck_ms``.
  Every held lease, ready or pending, is extended once a third of its TTL
  has passed since it was last sent, so a request queued for long keeps its
  pins.
- ``prepare_load`` hands the leased slots to the workers and releases the
  lease's tail; ``complete_load`` releases the rest.

vLLM calls the per-key hooks once per block (a 256k-token prompt is 4096
calls of each); they cost a few dictionary lookups: a request's key
positions are resolved once, a lease's state is read at most once per step
(lookups) or per call (loads), and its slots only for the range a load
uses.
- ``prepare_store`` reserves (one round trip per group), ``complete_store``
  commits once every key of the reservation is done.
- ``on_gpu_prefix_hit`` becomes a deferred, batched ``touch`` (B8) of the
  blocks a request has not touched yet: a queued request reports the same
  GPU hit every step.
- ``on_schedule_end`` reports load and GPU events and flushes once, so the
  deferred ops of a step travel in one batch.
- ``has_pending_work`` is true only while ops wait for a flush or the
  session's wakeup fd is readable.

Nothing raises for pool trouble: a detached, busy or slow daemon makes
lookups miss and stores skip, and the SDK reconnects on its own.
"""

from __future__ import annotations

import select
import time
from array import array
from itertools import groupby, repeat
from operator import itemgetter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import kvpool
from vllm.v1.kv_offload.base import (
    LoadStoreSpec,
    LookupResult,
    OffloadingEvent,
    OffloadingManager,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    RequestOffloadingContext,
    ScheduleEndContext,
    get_offload_group_idx,
)
from vllm.logger import init_logger
from vllm.v1.metrics.cache_hit_source import CacheHitSource

from kvpool_vllm.config import PoolGroup, Settings
from kvpool_vllm.events import GpuEventTranslator
from kvpool_vllm.keys import RequestKeys, media_spans, poolable, request_identity
from kvpool_vllm.spec_types import KvPoolSlots

def _group_tag(key: OffloadKey) -> bytes:
    """The group part of an offload key (its last four bytes)."""
    return key[-4:]


# Under vLLM's logger, so the lines go where the engine's own go.
logger = init_logger(f"vllm.{__name__}")


class _LeaseRef:
    """A lease over keys ``[start, start + count)`` of one group."""

    __slots__ = (
        "lease",
        "group",
        "start",
        "count",
        "host_end",
        "disk_end",
        "remote",
        "loading",
        "extended_at",
        "seen_step",
        "ready",
        "pending",
        "lost",
    )

    def __init__(self, lease: kvpool.Lease, group: int, start: int, count: int, tiers: Mapping[str, int]):
        self.lease = lease
        self.group = group
        self.start = start
        self.count = count
        # Where the leased blocks came from, by block offset in the lease.
        self.host_end = tiers.get("host", 0)
        self.disk_end = self.host_end + tiers.get("disk", 0)
        self.remote = bool(tiers.get("remote", 0))
        # Offload keys a prepared load still reads.
        self.loading: set[OffloadKey] = set()
        # When the last acquire or extend of the lease was sent; the daemon
        # counts the TTL from its later arrival.
        self.extended_at = 0.0
        # The lease state as of step ``seen_step``.
        self.seen_step = -1
        self.ready = 0
        self.pending = 0
        self.lost: str | None = None

    def source(self, j: int) -> CacheHitSource:
        if j < self.host_end:
            return CacheHitSource.HOST
        if j < self.disk_end:
            return CacheHitSource.DISK
        return CacheHitSource.P2P if self.remote else CacheHitSource.HOST


class _ResRef:
    __slots__ = ("reservation", "pending", "failed")

    def __init__(self, reservation: kvpool.Reservation):
        self.reservation = reservation
        self.pending: set[int] = set()
        self.failed: list[int] = []


@dataclass(eq=False)
class _Req:
    req_id: str
    keys: RequestKeys | None
    request: Any
    # Offload key -> (group, block index), resolved once per key.
    index: dict[OffloadKey, tuple[int, int]] = field(default_factory=dict)
    leases: dict[int, _LeaseRef] = field(default_factory=dict)
    # Group -> monotonic time until which a miss stands.
    misses: dict[int, tuple[int, float]] = field(default_factory=dict)
    # Group -> lookup batches that timed out in a row, and the step of the
    # last one (the rest of that step's lookups answer a miss).
    timeouts: dict[int, tuple[int, int]] = field(default_factory=dict)
    loads: dict[OffloadKey, _LeaseRef] = field(default_factory=dict)
    stores: dict[OffloadKey, tuple[_ResRef, int]] = field(default_factory=dict)
    # Group -> blocks [0, n) already touched for GPU prefix hits.
    touched: dict[int, int] = field(default_factory=dict)
    finished: bool = False




class KvPoolManager(OffloadingManager):
    def __init__(
        self,
        session: kvpool.CacheSession,
        groups: Sequence[PoolGroup],
        settings: Settings,
        *,
        replica: str | None = None,
        gpu_event_blocks: int = 1 << 20,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._session = session
        self._schema = session.schema
        self._groups = {g.group_id: g for g in groups}
        self._block_tokens = {g.group_id: g.block_tokens for g in groups}
        self._settings = settings
        self._clock = clock
        self._replica = replica
        self._requests: dict[str, _Req] = {}
        # Last 8 bytes of a block hash (what GPU events carry, as bytes or as
        # the 64-bit int vLLM publishes by default) -> the live request that
        # resolved the block last and its offload key; GPU events take a
        # known run's pool keys from it instead of hashing again.
        self._owners: dict[bytes, tuple[_Req, OffloadKey]] = {}
        self._fenced_leases: list[_LeaseRef] = []
        self._fenced_reservations: list[_ResRef] = []
        self._events = GpuEventTranslator(self._schema, self._block_tokens, gpu_event_blocks, self._known_run) if replica else None
        self._resync = False
        self._load_seq = 0
        # Worker rank -> latest cumulative transfer counters.
        self._worker_stats: dict[int, dict[str, float]] = {}
        # Deferred ops queued outside a step wait for the next flush.
        self._dirty = False
        self._drained_step = -1
        self._step = 0
        # Per-block counts, kept out of the dict on the hot path.
        self._lookups = 0
        self._hit_blocks = 0
        self._pending_blocks = 0
        self._counters = {
            "acquires": 0,
            "reserves": 0,
            "reserved_blocks": 0,
            "touched_blocks": 0,
            "lost_loads": 0,
            "lookup_timeouts": 0,
            "timeout_misses": 0,
        }

    @property
    def counters(self) -> dict[str, int]:
        return {"lookups": self._lookups, "hit_blocks": self._hit_blocks, "pending_blocks": self._pending_blocks, **self._counters}

    # ---- keys --------------------------------------------------------------

    def _state(self, req_context: ReqContext) -> _Req | None:
        return req_context.get_state(_Req)

    def _resolve(self, r: _Req, key: OffloadKey, req_context: ReqContext) -> tuple[int, int] | None:
        """(group, block index) of a poolable offload key of ``r``, kept in
        ``r.index``."""
        g = get_offload_group_idx(key)
        bt = self._block_tokens.get(g)
        end = req_context.get_offload_key_position(key)
        if bt is None or end is None or end <= 0 or end % bt:
            return None
        loc = r.index[key] = (g, end // bt - 1)
        self._owners[key[-12:-4]] = (r, key)
        return loc

    def _locate(self, key: OffloadKey, req_context: ReqContext) -> tuple[_Req, int, int] | None:
        """(request, group, block index) of a poolable offload key."""
        r = req_context.get_state(_Req)
        if r is None or r.keys is None:
            return None
        loc = r.index.get(key) or self._resolve(r, key, req_context)
        if loc is None:
            return None
        return r, loc[0], loc[1]

    def _ensure_keys(self, r: _Req, g: int, blocks: int) -> int:
        assert r.keys is not None
        request = r.request
        # vLLM's int32 token buffer when it exposes one, else the id list.
        tokens = getattr(request, "prefill_token_ids", None) if request is not None else None
        if not isinstance(tokens, array):
            tokens = getattr(request, "all_token_ids", None) if request is not None else None
        if tokens is None:
            return r.keys.count(g)
        return r.keys.extend(g, tokens, blocks)

    def _all_blocks(self, r: _Req, g: int) -> int:
        request = r.request
        num_tokens = getattr(request, "num_tokens", None) if request is not None else None
        if num_tokens is None:
            return r.keys.count(g) if r.keys else 0
        return self._ensure_keys(r, g, num_tokens // self._block_tokens[g])

    # ---- wakeups -----------------------------------------------------------

    def _drain(self) -> None:
        """Takes the session's wakeups; at most once per step from lookups."""
        self._drained_step = self._step
        for w in self._session.drain_wakeups():
            if w.kind == "gpu_resync_requested":
                self._resync = True
            elif w.kind == "state_changed":
                logger.info("kvpool: session state changed (%s, epoch %s)", self._session.state, self._session.epoch)

    # ---- lookup ------------------------------------------------------------

    def _refresh(self, lr: _LeaseRef) -> kvpool.LeaseState | None:
        """Reads the lease's current state into ``lr``."""
        st = lr.lease.state
        if st is None:
            lr.ready = lr.pending = 0
            lr.lost = None
        else:
            lr.ready, lr.pending, lr.lost = st.ready, st.pending, st.lost
        lr.seen_step = self._step
        return st

    def _drop_lease(self, r: _Req, g: int) -> None:
        lr = r.leases.pop(g, None)
        if lr is not None and not lr.loading:
            self._release(lr)

    def _release(self, lr: _LeaseRef, start: int = 0) -> None:
        if lr.lease.state is not None:
            self._session.release(lr.lease, start)
            self._dirty = True

    def _acquire(self, r: _Req, g: int, i: int) -> _LeaseRef | LookupResult:
        n = self._all_blocks(r, g)
        if n <= i:
            return LookupResult.MISS
        assert r.keys is not None
        keys = r.keys.keys(g, i, n)
        batch = self._session.batch()
        batch.query(g, keys, prefetch=True)
        batch.acquire(g, keys, self._settings.lease_ttl_ms, notify=True)
        self._counters["acquires"] += 1
        sent = self._clock()
        prefix, lease = batch.send(self._settings.deadline_ms)
        self._dirty = False
        if not isinstance(lease, kvpool.Lease):
            return LookupResult.MISS
        if lease.status == "timeout":
            # A slow answer is not an absent prefix: ask again next step.
            self._counters["lookup_timeouts"] += 1
            count = r.timeouts.get(g, (0, -1))[0] + 1
            if count <= self._settings.lookup_retries:
                r.timeouts[g] = (count, self._step)
                return LookupResult.RETRY
            self._counters["timeout_misses"] += 1
            logger.warning("kvpool: lookup of request %s timed out %d times in a row; it computes the prefix", r.req_id, count)
        r.timeouts.pop(g, None)
        if lease.status != "ok" or lease.ready + lease.pending == 0:
            r.misses[g] = (i, self._clock() + self._settings.miss_recheck_ms / 1e3)
            return LookupResult.MISS
        tiers = prefix.tiers if isinstance(prefix, kvpool.Prefix) else {}
        lr = _LeaseRef(lease, g, i, n - i, tiers)
        lr.extended_at = sent
        r.leases[g] = lr
        return lr

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        r = req_context.get_state(_Req)
        if r is None or r.keys is None:
            return LookupResult.MISS
        loc = r.index.get(key) or self._resolve(r, key, req_context)
        if loc is None:
            return LookupResult.MISS
        g, i = loc
        self._lookups += 1
        lr = r.leases.get(g)
        # Fast path: the lease was read this step and covers the block.
        if lr is None or lr.seen_step != self._step or lr.lost is not None or i < lr.start:
            got = self._lease_for(r, g, i)
            if not isinstance(got, _LeaseRef):
                return got
            lr = got
        j = i - lr.start
        if j < lr.ready:
            self._hit_blocks += 1
            return LookupResult.HIT
        if j < lr.ready + lr.pending:
            self._pending_blocks += 1
            return LookupResult.HIT_PENDING
        return LookupResult.MISS

    def _lease_for(self, r: _Req, g: int, i: int) -> _LeaseRef | LookupResult:
        """``r``'s lease of group ``g`` covering block ``i``, read this step:
        the held one, or a new one; else what the lookup answers."""
        if self._drained_step != self._step:
            self._drain()
        lr = r.leases.get(g)
        if lr is not None:
            if lr.seen_step != self._step:
                self._refresh(lr)
                self._maybe_extend(lr)
            if lr.lost is not None or i < lr.start or (lr.ready + lr.pending == 0):
                self._drop_lease(r, g)
                lr = None
        if lr is not None:
            return lr
        t = r.timeouts.get(g)
        if t is not None and t[1] == self._step:
            # This step's batch timed out; its first key answered RETRY.
            return LookupResult.MISS
        miss = r.misses.get(g)
        if miss is not None and miss[0] <= i and self._clock() < miss[1]:
            return LookupResult.MISS
        got = self._acquire(r, g, i)
        if isinstance(got, _LeaseRef):
            self._refresh(got)
        return got

    def _maybe_extend(self, lr: _LeaseRef) -> None:
        ttl = self._settings.lease_ttl_ms
        now = self._clock()
        if (now - lr.extended_at) * 1e3 <= ttl / 3:
            return
        st = lr.lease.state
        if st is None or st.lost is not None:
            return
        # Deferred: it goes out with the next flush, after now.
        self._session.extend(lr.lease, ttl)
        lr.extended_at = now
        self._dirty = True

    def lookup_prefix(self, keys: Sequence[OffloadKey], req_context: ReqContext) -> list[LookupResult]:
        """``lookup`` of a request's consecutive blocks. The first key goes
        through ``lookup``, which reads or takes this step's lease; when the
        keys after it are the next blocks of the same group (checked from
        vLLM's key positions, as ``_resolve`` maps them), they are resolved
        and answered at once from the lease's ready and pending counts."""
        out: list[LookupResult] = []
        n = len(keys)
        r = req_context.get_state(_Req)
        # Off once the run's keys are found not to be consecutive blocks:
        # the rest is looked up key by key.
        fast = r is not None
        at = 0
        while at < n:
            res = self.lookup(keys[at], req_context)
            out.append(res)
            at += 1
            if res is LookupResult.MISS:
                break
            if at == n or not fast or r is None:
                continue
            loc = r.index.get(keys[at - 1])
            if loc is None:
                continue
            g, i = loc
            lr = r.leases.get(g)
            if lr is None or lr.seen_step != self._step or lr.lost is not None or i < lr.start:
                continue
            j = i + 1 - lr.start
            m = n - at
            hits = min(max(lr.ready - j, 0), m)
            pending = min(max(lr.ready + lr.pending - j - hits, 0), m - hits)
            if not self._resolve_run(r, g, i + 1, keys[at : at + hits + pending], req_context):
                fast = False
                continue
            out.extend([LookupResult.HIT] * hits)
            out.extend([LookupResult.HIT_PENDING] * pending)
            self._hit_blocks += hits
            self._pending_blocks += pending
            self._lookups += hits + pending
            # The block after the lease's run, if asked, goes through lookup
            # (a MISS) on the next turn.
            at += hits + pending
        return out

    def _resolve_run(self, r: _Req, g: int, first: int, run: Sequence[OffloadKey], req_context: ReqContext) -> bool:
        """Maps ``run`` to blocks ``first, first + 1, ...`` of group ``g`` in
        ``r.index`` when vLLM's positions of its keys say so (what
        ``_resolve`` would record key by key); False, recording nothing,
        otherwise."""
        if not run:
            return True
        bt = self._block_tokens.get(g)
        if bt is None:
            return False
        tag = g.to_bytes(4, "big")
        if not all(map(bytes.endswith, run, repeat(tag))):
            return False
        ends = req_context.get_offload_key_positions(run)
        if ends != list(range((first + 1) * bt, (first + 1 + len(run)) * bt, bt)):
            return False
        r.index.update(zip(run, zip(repeat(g), range(first, first + len(run)))))
        self._owners.update(zip(map(itemgetter(slice(-12, -4)), run), zip(repeat(r), run)))
        return True

    def get_load_source(self, key: OffloadKey, req_context: ReqContext) -> CacheHitSource:
        loc = self._locate(key, req_context)
        if loc is None:
            return CacheHitSource.EXTERNAL_UNSPECIFIED
        r, g, i = loc
        lr = r.loads.get(key) or r.leases.get(g)
        if lr is None:
            return CacheHitSource.EXTERNAL_UNSPECIFIED
        return lr.source(i - lr.start)

    def get_load_sources(self, keys: Sequence[OffloadKey], req_context: ReqContext) -> list[CacheHitSource]:
        r = req_context.get_state(_Req)
        if r is None or r.keys is None:
            return [CacheHitSource.EXTERNAL_UNSPECIFIED] * len(keys)
        out: list[CacheHitSource] = []
        index, loads, leases = r.index, r.loads, r.leases
        for key in keys:
            loc = index.get(key) or self._resolve(r, key, req_context)
            lr = None if loc is None else (loads.get(key) or leases.get(loc[0]))
            out.append(CacheHitSource.EXTERNAL_UNSPECIFIED if lr is None or loc is None else lr.source(loc[1] - lr.start))
        return out

    # ---- load --------------------------------------------------------------

    def prepare_load(self, keys: Collection[OffloadKey], req_context: ReqContext) -> LoadStoreSpec:
        r = self._state(req_context)
        if r is None or r.keys is None:
            return KvPoolSlots(0, {}, not keys)
        valid = True
        index, held, loads = r.index, r.leases, r.loads
        # Per lease loaded from: its state, read once now (the lease may
        # have ended since the lookup), and its keys with their block offsets.
        per: dict[int, tuple[_LeaseRef, kvpool.LeaseState | None, list[OffloadKey], list[int]]] = {}
        # Group -> the lease of its first key; a second one means the keys of
        # the group must be put in order across leases.
        owner: dict[int, _LeaseRef] = {}
        mixed = False
        last: _LeaseRef | None = None
        ks: list[OffloadKey] = []
        js: list[int] = []
        for key in keys:
            loc = index.get(key) or self._resolve(r, key, req_context)
            if loc is None:
                valid = False
                continue
            lr = held.get(loc[0]) or loads.get(key)
            if lr is None:
                valid = False
                continue
            if lr is not last:
                e = per.get(id(lr))
                if e is None:
                    e = per[id(lr)] = (lr, self._refresh(lr), [], [])
                    mixed |= owner.setdefault(lr.group, lr) is not lr
                last, ks, js = lr, e[2], e[3]
            j = loc[1] - lr.start
            if lr.lost is not None or not 0 <= j < lr.ready:
                valid = False
                continue
            ks.append(key)
            js.append(j)
        epoch: int | None = None
        slots: dict[int, list[int]] = {}
        leased: dict[int, tuple[int, list[int]]] = {}
        for lid, (lr, st, ks, js) in per.items():
            if not js or st is None:
                continue
            if epoch is None:
                epoch = lr.lease.epoch
            elif lr.lease.epoch != epoch:
                valid = False
            lo, hi = min(js), max(js) + 1
            got = st.slots_range(lo, hi)
            if mixed:
                leased[lid] = (lo, got)
            elif hi - lo == len(js) and js == list(range(lo, hi)):
                slots[lr.group] = got
            else:
                slots[lr.group] = [got[j - lo] for j in js]
            lr.loading.update(ks)
            loads.update(dict.fromkeys(ks, lr))
            if held.get(lr.group) is lr:
                del held[lr.group]
                if hi < lr.count:
                    # The tail beyond the loaded blocks is not needed.
                    self._release(lr, hi)
        if mixed:
            chosen = {k for e in per.values() for k in e[2]}
            for key in keys:
                lr = loads.get(key)
                span = leased.get(id(lr)) if lr is not None and key in chosen else None
                if lr is None or span is None:
                    continue
                slots.setdefault(lr.group, []).append(span[1][index[key][1] - lr.start - span[0]])
        if not valid:
            self._counters["lost_loads"] += 1
            logger.warning("kvpool: blocks to load for request %s are no longer leased; the load fails", req_context.req_id)
        return KvPoolSlots(epoch or 0, slots, valid)

    def complete_load(self, keys: Collection[OffloadKey], req_context: ReqContext) -> set[OffloadKey]:
        """Releases the loaded blocks' lease and returns the keys whose data
        must not be used: the lease stopped pinning them at some point while
        the workers read them (session lost, TTL expired, new pool epoch,
        lease truncated before the block), so their slots may have been
        reused. A lease lost only after the read finished is reported too;
        that costs one recomputation."""
        r = self._state(req_context)
        invalid: set[OffloadKey] = set()
        if r is None:
            return invalid
        index, loads = r.index, r.loads
        # Per lease: blocks [0, n) of it are still pinned.
        pinned: dict[int, int] = {}
        done: dict[int, _LeaseRef] = {}
        last: _LeaseRef | None = None
        upto = 0
        for key in keys:
            lr = loads.pop(key, None)
            if lr is None:
                continue
            if lr is not last:
                got = pinned.get(id(lr))
                if got is None:
                    got = pinned[id(lr)] = self._pinned_blocks(lr)
                    done[id(lr)] = lr
                upto, last = got, lr
            loc = index.get(key)
            if loc is None or loc[1] - lr.start >= upto:
                invalid.add(key)
            lr.loading.discard(key)
        for lr in done.values():
            if not lr.loading and r.leases.get(lr.group) is not lr:
                self._release(lr)
        if invalid:
            self._counters["lost_loads"] += 1
            logger.warning("kvpool: %d loaded blocks of request %s lost their pin while read", len(invalid), req_context.req_id)
        self._maybe_forget(r)
        return invalid

    def _pinned_blocks(self, lr: _LeaseRef) -> int:
        """Leading blocks of ``lr`` the lease still pins (0 once it ended)."""
        st = lr.lease.state
        if st is None or st.lost is not None or st.expires_in_ms <= 0:
            return 0
        # The daemon expires an unextended lease on its own clock.
        if (self._clock() - lr.extended_at) * 1e3 >= self._settings.lease_ttl_ms:
            return 0
        if lr.lease.epoch != self._session.epoch or self._session.state != "connected":
            return 0
        return st.ready

    def on_gpu_prefix_hit(self, keys: Collection[OffloadKey], req_context: ReqContext) -> None:
        r = self._state(req_context)
        if r is None or r.keys is None:
            return
        # vLLM reports each group's hit as the run of its chunks from the
        # first: a run whose ends are blocks a and b and that has b - a + 1
        # keys covers [a, b] without resolving every key.
        for _, run in groupby(keys, key=_group_tag):
            ks = list(run)
            first = self._locate(ks[0], req_context)
            last = self._locate(ks[-1], req_context)
            if first is None or last is None:
                continue
            g, a, b = first[1], first[2], last[2]
            if b - a + 1 == len(ks):
                spans = [(a, b + 1)]
            else:
                idxs = sorted({loc[2] for loc in (self._locate(k, req_context) for k in ks) if loc is not None})
                spans = [(i, i + 1) for i in idxs]
            self._touch(r, g, spans)

    def _touch(self, r: _Req, g: int, spans: list[tuple[int, int]]) -> None:
        """Touches the blocks of ``spans`` (``[start, end)``) not touched yet."""
        assert r.keys is not None
        done = r.touched.get(g, 0)
        spans = [(max(a, done), e) for a, e in spans if e > done]
        if not spans:
            return
        n = self._ensure_keys(r, g, max(e for _, e in spans))
        blob = b"".join(r.keys.keys(g, a, min(e, n)) for a, e in spans if a < n)
        r.touched[g] = max(done, min(max(e for _, e in spans), n))
        if blob:
            self._session.touch(g, blob)
            self._counters["touched_blocks"] += len(blob) // 16
            self._dirty = True

    # ---- store -------------------------------------------------------------

    def prepare_store(self, keys: Collection[OffloadKey], req_context: ReqContext) -> PrepareStoreOutput | None:
        r = self._state(req_context)
        per_group: dict[int, list[tuple[OffloadKey, int]]] = {}
        for key in keys:
            loc = self._locate(key, req_context)
            if loc is None or loc[0].stores.get(key) is not None:
                continue
            _, g, i = loc
            per_group.setdefault(g, []).append((key, i))
        keys_to_store: list[OffloadKey] = []
        slots: dict[int, list[int]] = {}
        epoch: int | None = None
        for g, items in per_group.items():
            assert r is not None and r.keys is not None
            n = self._ensure_keys(r, g, max(i for _, i in items) + 1)
            items = [(k, i) for k, i in items if i < n]
            if not items:
                continue
            a, b = items[0][1], items[-1][1] + 1
            if b - a == len(items) and all(i == a + k for k, (_, i) in enumerate(items)):
                blob, parents = r.keys.keys(g, a, b), r.keys.parents(g, a, b)
            else:
                blob = b"".join(r.keys.key(g, i) for _, i in items)
                parents = b"".join(r.keys.parent(g, i) for _, i in items)
            self._counters["reserves"] += 1
            res = self._session.reserve(g, blob, parents, self._settings.reservation_ttl_ms, deadline_ms=self._settings.deadline_ms)
            self._dirty = False
            if res.status != "ok":
                continue
            if epoch is not None and res.epoch != epoch:
                # One store spec carries one epoch: give back a reservation
                # of another pool at once instead of letting it time out.
                self._session.commit(res, ok=False)
                self._dirty = True
                continue
            epoch = res.epoch
            ref = _ResRef(res)
            for idx, ((key, _), slot) in enumerate(zip(items, res.slots)):
                if slot is None:
                    continue
                ref.pending.add(idx)
                r.stores[key] = (ref, idx)
                keys_to_store.append(key)
                slots.setdefault(g, []).append(slot)
            if not ref.pending:
                # Nothing was reserved; the reservation holds no slot.
                self._session.commit(res, ok=False)
                self._dirty = True
            else:
                self._counters["reserved_blocks"] += len(ref.pending)
        return PrepareStoreOutput(
            keys_to_store=keys_to_store,
            store_spec=KvPoolSlots(epoch or 0, slots, True),
            evicted_keys=[],
        )

    def complete_store(self, keys: Collection[OffloadKey], req_context: ReqContext, success: bool = True) -> None:
        r = self._state(req_context)
        if r is None:
            return
        for key in keys:
            entry = r.stores.pop(key, None)
            if entry is None:
                continue
            ref, idx = entry
            ref.pending.discard(idx)
            if not success:
                ref.failed.append(idx)
            if not ref.pending:
                self._commit(ref)
        self._maybe_forget(r)

    def _commit(self, ref: _ResRef) -> None:
        reserved = [i for i, s in enumerate(ref.reservation.slots) if s is not None]
        ok = len(ref.failed) < len(reserved)
        self._session.commit(ref.reservation, ok=ok, failed=sorted(ref.failed) if ok else ())
        self._dirty = True

    # ---- request lifecycle -------------------------------------------------

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        request = req_context.request
        keys = None
        if poolable(request):
            tenant, adapter = request_identity(request)
            keys = RequestKeys(
                self._schema,
                self._block_tokens,
                tenant,
                adapter,
                media_spans(request),
                int(getattr(request, "num_prompt_tokens", 0) or 0),
            )
        r = _Req(req_id=req_context.req_id, keys=keys, request=request)
        req_context.set_state(r)
        self._requests[r.req_id] = r
        return RequestOffloadingContext()

    def on_request_finished(self, req_context: ReqContext) -> None:
        r = self._state(req_context)
        if r is None:
            return
        r.finished = True
        for g in list(r.leases):
            self._drop_lease(r, g)
        self._maybe_forget(r)

    def _maybe_forget(self, r: _Req) -> None:
        if r.finished and not r.loads and not r.stores and not r.leases:
            if self._requests.pop(r.req_id, None) is not None:
                owners = self._owners
                for key in r.index:
                    o = owners.get(key[-12:-4])
                    if o is not None and o[0] is r:
                        del owners[key[-12:-4]]

    def _known_run(self, group: int, hashes: Sequence[Any], parent: bytes | None) -> tuple[bytes, int] | None:
        """Pool keys and namespace of a stored GPU run whose blocks a live
        request has resolved, in order from the block after ``parent`` (its
        pool key; None for a run from the first block); None otherwise."""
        if not hashes:
            return None
        first = self._owner(hashes[0], group)
        last = self._owner(hashes[-1], group)
        if first is None or last is None or first[0] is not last[0]:
            return None
        r = first[0]
        if r.keys is None or not r.keys.plain:
            return None
        i0, i1 = first[1], last[1]
        n = len(hashes)
        if i1 != i0 + n - 1 or self._ensure_keys(r, group, i0 + n) < i0 + n:
            return None
        if (parent is None) != (i0 == 0) or (parent is not None and r.keys.key(group, i0 - 1) != parent):
            return None
        return r.keys.keys(group, i0, i0 + n), r.keys.namespace(group)

    def _owner(self, block_hash: Any, group: int) -> tuple[_Req, int] | None:
        """(request, block index) of an event's block hash in ``group``."""
        if type(block_hash) is int:
            tail = (block_hash & 0xFFFF_FFFF_FFFF_FFFF).to_bytes(8, "big")
        elif type(block_hash) is bytes and len(block_hash) >= 8:
            tail = block_hash[-8:]
        else:
            return None
        o = self._owners.get(tail)
        if o is None:
            return None
        r, key = o
        loc = r.index.get(key)
        if loc is None or loc[0] != group or get_offload_group_idx(key) != group:
            return None
        if type(block_hash) is bytes and key[:-4] != block_hash:
            return None
        return r, loc[1]

    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        # Scheduled (or preempted) requests no longer need what they leased
        # for a lookup but did not load.
        for req_id in (*context.new_req_ids, *context.preempted_req_ids):
            r = self._requests.get(req_id)
            if r is not None:
                for g in list(r.leases):
                    self._drop_lease(r, g)
                r.misses.clear()
        self._extend_held()
        if self._drained_step != self._step:
            self._drain()
        self._report(context)
        self._session.flush()
        self._dirty = False
        self._step += 1

    def _extend_held(self) -> None:
        """Extends the leases of requests the scheduler did not look up this
        step (a blocked queue stops at its head) and of loads in flight."""
        for r in self._requests.values():
            for lr in r.leases.values():
                self._maybe_extend(lr)
            if r.loads:
                for lr in {id(lr): lr for lr in r.loads.values()}.values():
                    self._maybe_extend(lr)

    def _report(self, context: ScheduleEndContext) -> None:
        if self._replica is None:
            return
        gpu_events: list[kvpool.GpuEvent] = []
        if self._events is not None:
            if self._resync:
                self._resync = False
                gpu_events = self._events.snapshot()
                self._events.take()
            else:
                gpu_events = self._events.take()
        load = None
        sched = context.load
        if sched is not None and self._settings.report_load:
            self._load_seq += 1
            load = kvpool.LoadReport(
                self._replica,
                self._load_seq,
                waiting=[(str(a), int(b), int(c)) for a, b, c in sched.waiting],
                prefilling=[(str(a), int(b), int(c)) for a, b, c in sched.prefilling],
                decoding=int(sched.num_decoding),
                decoding_kv_tokens=int(sched.decoding_kv_tokens),
                kv_usage=float(sched.kv_cache_usage),
                step_tokens=int(sched.prev_step_tokens),
                step_ms=float(sched.prev_step_s) * 1e3,
                **self._transfer_totals(),
            )
        if load is not None or gpu_events:
            self._session.report(load, gpu_events)

    def on_worker_stats(self, stats: Mapping[int, Mapping[str, float]]) -> None:
        for rank, counters in stats.items():
            self._worker_stats[rank] = dict(counters)

    def _transfer_totals(self) -> dict[str, int]:
        """The replica's cumulative transfer counters: bytes and jobs summed
        over the ranks, busy time of the busiest rank (ranks transfer
        concurrently)."""
        out = {}
        for d in ("h2d", "d2h"):
            ranks = self._worker_stats.values()
            out[f"{d}_bytes"] = int(sum(s.get(f"{d}_bytes", 0.0) for s in ranks))
            out[f"{d}_busy_us"] = int(max((s.get(f"{d}_busy_us", 0.0) for s in ranks), default=0.0))
            out[f"{d}_jobs"] = int(sum(s.get(f"{d}_jobs", 0.0) for s in ranks))
            out[f"{d}_failures"] = int(sum(s.get(f"{d}_failures", 0.0) for s in ranks))
        return out

    def has_pending_work(self) -> bool:
        if self._dirty or self._resync:
            return True
        if self._events is not None and self._events.pending:
            return True
        try:
            readable, _, _ = select.select([self._session.wakeup_fd], [], [], 0)
        except (OSError, ValueError):
            return False
        return bool(readable)

    # ---- GPU events --------------------------------------------------------

    @property
    def wants_gpu_prefix_hits(self) -> bool:
        return True

    @property
    def wants_gpu_kv_events(self) -> bool:
        return self._events is not None

    def on_gpu_kv_events(self, events: Sequence[Any]) -> None:
        if self._events is not None:
            self._events.observe(events)

    # ---- reset / shutdown --------------------------------------------------

    def reset_cache(self) -> None:
        # The pool is shared with other replicas: a reset only drops this
        # engine's pins; transfers still in flight keep theirs until
        # on_reset_flushed().
        for r in list(self._requests.values()):
            for g in list(r.leases):
                self._drop_lease(r, g)
            self._fenced_leases.extend({id(lr): lr for lr in r.loads.values()}.values())
            self._fenced_reservations.extend({id(ref): ref for ref, _ in r.stores.values()}.values())
            r.loads.clear()
            r.stores.clear()
            r.misses.clear()
            self._maybe_forget(r)

    def on_reset_flushed(self) -> None:
        leases, self._fenced_leases = self._fenced_leases, []
        reservations, self._fenced_reservations = self._fenced_reservations, []
        for lr in leases:
            self._release(lr)
        for ref in reservations:
            self._session.commit(ref.reservation, ok=False)
            self._dirty = True

    def take_events(self) -> Iterable[OffloadingEvent]:
        # The pool is node-wide and evicts on its own; the router learns its
        # contents from the daemons, not from this replica.
        return ()

    def shutdown(self) -> None:
        self._session.close()
