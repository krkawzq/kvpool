"""Scheduler-side ``OffloadingManager`` on a ``kvpool.CacheSession``.

vLLM addresses an offloaded chunk by ``OffloadKey`` (block hash, group) and
records each key's end-token position; chunk ``i`` of group ``g`` is pool
block ``i`` of the request's key chain in that group.

Hook mapping:

- ``lookup``: the first lookup of a request and group sends one batch,
  ``query(prefetch)`` (starts promotions and remote pulls) then ``acquire``
  over every remaining block. The lease is kept across steps (B22) and its
  state is read locally: pending blocks answer ``HIT_PENDING`` until a lease
  update arrives on the session, without another round trip (B20). A miss is
  remembered for ``miss_recheck_ms``. Every held lease, ready or pending, is
  extended once a third of its TTL has passed since it was last sent, so a
  request queued for long keeps its pins.
- ``prepare_load`` hands the leased slots to the workers and releases the
  lease's tail; ``complete_load`` releases the rest.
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

import logging
import select
import time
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
from vllm.v1.metrics.cache_hit_source import CacheHitSource

from kvpool_vllm.config import PoolGroup, Settings
from kvpool_vllm.events import GpuEventTranslator
from kvpool_vllm.keys import RequestKeys, media_spans, poolable, request_identity
from kvpool_vllm.spec_types import KvPoolSlots

logger = logging.getLogger(__name__)


class _LeaseRef:
    """A lease over keys ``[start, start + count)`` of one group."""

    __slots__ = ("lease", "group", "start", "count", "tiers", "loading", "extended_at")

    def __init__(self, lease: kvpool.Lease, group: int, start: int, count: int, tiers: dict[str, int]):
        self.lease = lease
        self.group = group
        self.start = start
        self.count = count
        self.tiers = tiers
        # Offload keys a prepared load still reads.
        self.loading: set[OffloadKey] = set()
        # When the last acquire or extend of the lease was sent; the daemon
        # counts the TTL from its later arrival.
        self.extended_at = 0.0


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
    leases: dict[int, _LeaseRef] = field(default_factory=dict)
    # Group -> monotonic time until which a miss stands.
    misses: dict[int, tuple[int, float]] = field(default_factory=dict)
    loads: dict[OffloadKey, _LeaseRef] = field(default_factory=dict)
    stores: dict[OffloadKey, tuple[_ResRef, int]] = field(default_factory=dict)
    # Group -> blocks [0, n) already touched for GPU prefix hits.
    touched: dict[int, int] = field(default_factory=dict)
    finished: bool = False


_MISS = (0, 0, (), None)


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
        self._fenced_leases: list[_LeaseRef] = []
        self._fenced_reservations: list[_ResRef] = []
        self._events = GpuEventTranslator(self._schema, self._block_tokens, gpu_event_blocks) if replica else None
        self._resync = False
        self._load_seq = 0
        # Worker rank -> latest cumulative transfer counters.
        self._worker_stats: dict[int, dict[str, float]] = {}
        # Deferred ops queued outside a step wait for the next flush.
        self._dirty = False
        self._drained_step = -1
        self._step = 0
        self.counters = {
            "lookups": 0,
            "acquires": 0,
            "hit_blocks": 0,
            "pending_blocks": 0,
            "reserves": 0,
            "reserved_blocks": 0,
            "touched_blocks": 0,
            "lost_loads": 0,
        }

    # ---- keys --------------------------------------------------------------

    def _state(self, req_context: ReqContext) -> _Req | None:
        return req_context.get_state(_Req)

    def _locate(self, key: OffloadKey, req_context: ReqContext) -> tuple[_Req, int, int] | None:
        """(request, group, block index) of a poolable offload key."""
        r = self._state(req_context)
        if r is None or r.keys is None:
            return None
        g = get_offload_group_idx(key)
        bt = self._block_tokens.get(g)
        end = req_context.get_offload_key_position(key)
        if bt is None or end is None or end <= 0 or end % bt:
            return None
        return r, g, end // bt - 1

    def _ensure_keys(self, r: _Req, g: int, blocks: int) -> int:
        assert r.keys is not None
        request = r.request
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

    def _view(self, lr: _LeaseRef) -> tuple[int, int, Sequence[int], Any]:
        st = lr.lease.state
        if st is None:
            return _MISS
        return st.ready, st.pending, st.slots, st.lost

    def _drop_lease(self, r: _Req, g: int) -> None:
        lr = r.leases.pop(g, None)
        if lr is not None and not lr.loading:
            self._release(lr)

    def _release(self, lr: _LeaseRef, start: int = 0) -> None:
        if lr.lease.state is not None:
            self._session.release(lr.lease, start)
            self._dirty = True

    def _acquire(self, r: _Req, g: int, i: int) -> _LeaseRef | None:
        n = self._all_blocks(r, g)
        if n <= i:
            return None
        assert r.keys is not None
        keys = r.keys.keys(g, i, n)
        batch = self._session.batch()
        batch.query(g, keys, prefetch=True)
        batch.acquire(g, keys, self._settings.lease_ttl_ms, notify=True)
        self.counters["acquires"] += 1
        sent = self._clock()
        prefix, lease = batch.send(self._settings.deadline_ms)
        self._dirty = False
        if not isinstance(lease, kvpool.Lease) or lease.status != "ok" or lease.ready + lease.pending == 0:
            r.misses[g] = (i, self._clock() + self._settings.miss_recheck_ms / 1e3)
            return None
        tiers = prefix.tiers if isinstance(prefix, kvpool.Prefix) else {}
        lr = _LeaseRef(lease, g, i, n - i, tiers)
        lr.extended_at = sent
        r.leases[g] = lr
        return lr

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        loc = self._locate(key, req_context)
        if loc is None:
            return LookupResult.MISS
        r, g, i = loc
        self.counters["lookups"] += 1
        if self._drained_step != self._step:
            self._drain()
        lr = r.leases.get(g)
        if lr is not None:
            ready, pending, _, lost = self._view(lr)
            if lost is not None or i < lr.start or (ready + pending == 0):
                self._drop_lease(r, g)
                lr = None
        if lr is None:
            miss = r.misses.get(g)
            if miss is not None and miss[0] <= i and self._clock() < miss[1]:
                return LookupResult.MISS
            lr = self._acquire(r, g, i)
            if lr is None:
                return LookupResult.MISS
        self._maybe_extend(lr)
        ready, pending, _, _ = self._view(lr)
        j = i - lr.start
        if j < ready:
            self.counters["hit_blocks"] += 1
            return LookupResult.HIT
        if j < ready + pending:
            self.counters["pending_blocks"] += 1
            return LookupResult.HIT_PENDING
        return LookupResult.MISS

    def _maybe_extend(self, lr: _LeaseRef) -> None:
        st = lr.lease.state
        if st is None or st.lost is not None:
            return
        ttl = self._settings.lease_ttl_ms
        now = self._clock()
        if (now - lr.extended_at) * 1e3 > ttl / 3:
            # Deferred: it goes out with the next flush, after now.
            self._session.extend(lr.lease, ttl)
            lr.extended_at = now
            self._dirty = True

    def get_load_source(self, key: OffloadKey, req_context: ReqContext) -> CacheHitSource:
        loc = self._locate(key, req_context)
        if loc is None:
            return CacheHitSource.EXTERNAL_UNSPECIFIED
        r, g, i = loc
        lr = r.leases.get(g) or r.loads.get(key)
        if lr is None:
            return CacheHitSource.EXTERNAL_UNSPECIFIED
        j = i - lr.start
        host = lr.tiers.get("host", 0)
        disk = lr.tiers.get("disk", 0)
        if j < host:
            return CacheHitSource.HOST
        if j < host + disk:
            return CacheHitSource.DISK
        if lr.tiers.get("remote", 0):
            return CacheHitSource.P2P
        return CacheHitSource.HOST

    # ---- load --------------------------------------------------------------

    def prepare_load(self, keys: Collection[OffloadKey], req_context: ReqContext) -> LoadStoreSpec:
        slots: dict[int, list[int]] = {}
        epoch: int | None = None
        valid = True
        top: dict[int, int] = {}
        r: _Req | None = None
        for key in keys:
            loc = self._locate(key, req_context)
            if loc is None:
                valid = False
                continue
            r, g, i = loc
            lr = r.leases.get(g) or r.loads.get(key)
            ready, _, lease_slots, lost = self._view(lr) if lr is not None else _MISS
            j = i - lr.start if lr is not None else -1
            if lr is None or lost is not None or not 0 <= j < ready:
                valid = False
                continue
            if epoch is None:
                epoch = lr.lease.epoch
            elif lr.lease.epoch != epoch:
                valid = False
            slots.setdefault(g, []).append(lease_slots[j])
            lr.loading.add(key)
            r.loads[key] = lr
            top[g] = max(top.get(g, 0), j + 1)
        if r is not None:
            for g, end in top.items():
                lr = r.leases.pop(g, None)
                if lr is not None and end < lr.count:
                    # The tail beyond the loaded blocks is not needed.
                    self._release(lr, end)
        if not valid:
            self.counters["lost_loads"] += 1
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
        for key in keys:
            lr = r.loads.pop(key, None)
            if lr is None:
                continue
            loc = self._locate(key, req_context)
            if loc is None or not self._still_pinned(lr, loc[2] - lr.start):
                invalid.add(key)
            lr.loading.discard(key)
            if not lr.loading and r.leases.get(lr.group) is not lr:
                self._release(lr)
        if invalid:
            self.counters["lost_loads"] += 1
            logger.warning("kvpool: %d loaded blocks of request %s lost their pin while read", len(invalid), req_context.req_id)
        self._maybe_forget(r)
        return invalid

    def _still_pinned(self, lr: _LeaseRef, j: int) -> bool:
        st = lr.lease.state
        if st is None or st.lost is not None or j >= st.ready or st.expires_in_ms <= 0:
            return False
        # The daemon expires an unextended lease on its own clock.
        if (self._clock() - lr.extended_at) * 1e3 >= self._settings.lease_ttl_ms:
            return False
        return lr.lease.epoch == self._session.epoch and self._session.state == "connected"

    def on_gpu_prefix_hit(self, keys: Collection[OffloadKey], req_context: ReqContext) -> None:
        per_group: dict[int, list[int]] = {}
        r = None
        for key in keys:
            loc = self._locate(key, req_context)
            if loc is not None:
                r, g, i = loc
                per_group.setdefault(g, []).append(i)
        if r is None or r.keys is None:
            return
        for g, idxs in per_group.items():
            done = r.touched.get(g, 0)
            idxs = [i for i in idxs if i >= done]
            if not idxs:
                continue
            n = self._ensure_keys(r, g, max(idxs) + 1)
            blob = b"".join(r.keys.key(g, i) for i in idxs if i < n)
            r.touched[g] = max(done, min(max(idxs) + 1, n))
            if blob:
                self._session.touch(g, blob)
                self.counters["touched_blocks"] += len(blob) // 16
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
            blob = b"".join(r.keys.key(g, i) for _, i in items)
            parents = b"".join(r.keys.parent(g, i) for _, i in items)
            self.counters["reserves"] += 1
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
                self.counters["reserved_blocks"] += len(ref.pending)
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
            self._requests.pop(r.req_id, None)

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
