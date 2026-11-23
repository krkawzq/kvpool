"""Scheduler-side `OffloadingManager` backed by the node's kvpool daemon.

vLLM addresses an offloaded chunk by `OffloadKey` = (block hash, KV cache
group). The CPU tier gives every such key its own row, so this manager maps
each key to one daemon block: group `g`, chunk `i` of a request becomes
`group_keys(fingerprint, salt, g, tokens, tokens_per_chunk_g)[i]`. The chunk
index comes from the end-token position the scheduler records for every key.

Readiness and pinning:
- `lookup` pins every block it reports as present (`acquire`), so a HIT stays
  in the host pool until `prepare_load` hands it to the worker even though
  other replicas share the pool. Blocks that are only on disk are promoted by
  that same `acquire` and reported HIT_PENDING until their slot is ready.
- Pins taken by a lookup that did not become a load are dropped at the end of
  the step, unless the request is still waiting for a promotion.
- The daemon pins a block once per session; the manager counts its own holders
  so shared prefixes are pinned and released once.
- A block whose copy is lost before it reaches the host pool (a failed remote
  pull or disk read, or an eviction between lookup and acquire) is reported
  gone by the daemon and becomes a MISS at once, so the request recomputes it
  instead of waiting for the promotion timeout.

Load: with an `engine_id`, every step end reports the scheduler's queues to
the daemon (`report_load`), which streams them to subscribed routers. A
failed report is logged once and never fails the step.
"""

from __future__ import annotations

import time
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field

from vllm.logger import init_logger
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
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.metrics.cache_hit_source import CacheHitSource

from kvpool_vllm.client import KEY_BYTES, KvPoolClient, KvPoolDisconnected, KvPoolError
from kvpool_vllm.keys import ZERO_KEY, group_namespace, request_salt

import kvpool_native

logger = init_logger(__name__)

# Slot values of the daemon's acquire/poll replies besides real slot ids.
_PENDING = -1
_GONE = -2
_BUSY = -3


def _pending(slot: int) -> bool:
    return slot in (_PENDING, _BUSY)


@dataclass(frozen=True)
class GroupLayout:
    tokens_per_chunk: int
    # Full-attention groups are read as a prefix, so one daemon lookup answers
    # a whole scan. Sliding-window and recurrent groups are scanned from the
    # end and may have holes, so they are resolved key by key.
    prefix_lookup: bool


class _Held:
    """A block this session has pinned in the daemon."""

    __slots__ = ("slot", "since", "from_disk", "holders")

    def __init__(self, slot: int, now: float):
        self.slot = slot
        self.since = now
        self.from_disk = slot < 0
        self.holders = 0


@dataclass(eq=False)
class _Request:
    req_id: str
    request: object | None
    salt: bytes
    offloadable: bool
    namespaces: dict[int, int] = field(default_factory=dict)
    chains: dict[int, bytearray] = field(default_factory=dict)
    # (group, chunk) -> daemon key, pinned by a lookup and not loaded yet.
    lookup_holds: dict[tuple[int, int], bytes] = field(default_factory=dict)
    # Presence answers of the current step; misses must be re-asked every step.
    known: dict[tuple[int, int], bool] = field(default_factory=dict)
    known_step: int = -1
    pending_step: int = -1
    load_holds: dict[OffloadKey, bytes] = field(default_factory=dict)
    stores: dict[OffloadKey, bytes] = field(default_factory=dict)
    finished: bool = False


class KvPoolManager(OffloadingManager):
    def __init__(
        self,
        client: KvPoolClient,
        fingerprint: int,
        groups: Mapping[int, GroupLayout],
        promote_timeout_s: float = 20.0,
        prefix_batch: int = 8192,
        window_batch: int = 64,
        engine_id: str | None = None,
    ):
        self._client = client
        self._fingerprint = fingerprint
        self._groups = dict(groups)
        self._promote_timeout_s = promote_timeout_s
        self._prefix_batch = prefix_batch
        self._window_batch = window_batch
        self._held: dict[bytes, _Held] = {}
        # Held blocks whose promotion into the host pool has not finished.
        self._num_pending = 0
        self._requests: dict[str, _Request] = {}
        self._looked_up: dict[str, _Request] = {}
        self._step = 0
        self._polled_step = -1
        # Pins and reservations of jobs a cache reset abandoned; workers may
        # still be copying them until on_reset_flushed().
        self._fenced_loads: list[bytes] = []
        self._fenced_stores: list[bytes] = []
        self._engine_id = engine_id
        self._load_seq = 0
        self._load_report_failed = False
        # Set when the daemon connection is lost: the replica keeps serving
        # without the pool (every lookup misses, nothing is stored) until the
        # engine restarts and attaches to the daemon again.
        self._detached = False

    # --- keys ---------------------------------------------------------------

    def _ensure_chain(self, r: _Request, g: int, n: int) -> int:
        """Extends group `g`'s key chain to `n` chunks (fewer if the request
        has fewer tokens). Returns the number of chunks with keys."""
        chain = r.chains.setdefault(g, bytearray())
        have = len(chain) // KEY_BYTES
        if have >= n:
            return have
        tpc = self._groups[g].tokens_per_chunk
        tokens = r.request.all_token_ids[have * tpc : n * tpc]
        if len(tokens) >= tpc:
            ns = r.namespaces.get(g)
            if ns is None:
                ns = r.namespaces[g] = group_namespace(self._fingerprint, r.salt, g)
            parent = bytes(chain[-KEY_BYTES:]) if have else b""
            chain += kvpool_native.extend_keys(ns, parent, list(tokens), tpc)
        return len(chain) // KEY_BYTES

    def _key(self, r: _Request, g: int, i: int) -> bytes:
        if self._ensure_chain(r, g, i + 1) <= i:
            raise KvPoolError(f"request {r.req_id} has no tokens for chunk {i} of group {g}")
        chain = r.chains[g]
        return bytes(chain[i * KEY_BYTES : (i + 1) * KEY_BYTES])

    def _locate(self, key: OffloadKey, req_context: ReqContext) -> tuple[_Request, int, int] | None:
        """(request, group, chunk index) of an offload key, or None when the
        key cannot be served from the pool."""
        r = req_context.get_state(_Request)
        if r is None or not r.offloadable:
            return None
        g = get_offload_group_idx(key)
        layout = self._groups.get(g)
        end = req_context.get_offload_key_position(key)
        if layout is None or end is None or end <= 0 or end % layout.tokens_per_chunk:
            return None
        return r, g, end // layout.tokens_per_chunk - 1

    # --- pins ---------------------------------------------------------------

    def _detach(self, error: KvPoolError) -> None:
        """Stops using the daemon. Pinned blocks stay readable: workers map
        the host pool memory, which outlives the daemon, so loads already
        prepared finish; blocks still being promoted never will."""
        if not self._detached:
            logger.error("kvpool: lost the daemon (%s); serving without the KV pool until the engine restarts", error)
            self._detached = True
        for h in self._held.values():
            if _pending(h.slot):
                h.slot = _GONE
        self._num_pending = 0

    def _hold(self, dks: list[bytes]) -> list[bool]:
        """Pins blocks, once per manager. Returns which ones are now held;
        blocks the daemon no longer has are not."""
        fresh = list(dict.fromkeys(k for k in dks if k not in self._held))
        if fresh and not self._detached:
            try:
                slots, _ = self._client.acquire(b"".join(fresh))
            except KvPoolDisconnected as e:
                self._detach(e)
                slots = [_GONE] * len(fresh)
            now = time.monotonic()
            for k, s in zip(fresh, slots):
                if s != _GONE:
                    self._held[k] = _Held(s, now)
                    self._num_pending += _pending(s)
        held = []
        for k in dks:
            h = self._held.get(k)
            if h is not None:
                h.holders += 1
            held.append(h is not None)
        return held

    def _release(self, dks: Iterable[bytes]) -> None:
        done = []
        for k in dks:
            h = self._held[k]
            h.holders -= 1
            if h.holders == 0:
                del self._held[k]
                self._num_pending -= _pending(h.slot)
                done.append(k)
        if done and not self._detached:
            try:
                self._client.release(b"".join(done))
            except KvPoolDisconnected as e:
                self._detach(e)

    def _refresh_pending(self, force: bool = False) -> None:
        """Re-reads the slots of pinned blocks that were still being promoted,
        at most once per step unless forced."""
        if self._polled_step == self._step and not force:
            return
        self._polled_step = self._step
        if not self._num_pending:
            return
        pending = [k for k, h in self._held.items() if h.slot == _PENDING]
        busy = [k for k, h in self._held.items() if h.slot == _BUSY]
        try:
            updates = []
            if pending:
                slots, _ = self._client.poll(b"".join(pending))
                updates.extend(zip(pending, slots))
            if busy:
                # BUSY owns no daemon pin. Acquire again when admission frees
                # up; polling an unpinned key would incorrectly turn it into MISS.
                slots, _ = self._client.acquire(b"".join(busy))
                updates.extend(zip(busy, slots))
        except KvPoolDisconnected as e:
            self._detach(e)
            return
        for k, s in updates:
            self._held[k].slot = s
            if not _pending(s):
                # A ready slot, or _GONE: the fill failed and the pin guards nothing.
                self._num_pending -= 1

    def _drop_lookup_holds(self, r: _Request) -> None:
        if r.lookup_holds:
            holds = list(r.lookup_holds.values())
            r.lookup_holds.clear()
            self._release(holds)

    # --- lookup -------------------------------------------------------------

    def _known(self, r: _Request) -> dict[tuple[int, int], bool]:
        if r.known_step != self._step:
            r.known.clear()
            r.known_step = self._step
        return r.known

    def _resolve(self, r: _Request, g: int, i: int) -> None:
        """Asks the daemon about chunk `i` of group `g` and its neighbours in
        scan order, pinning the leading run of a prefix group."""
        known = self._known(r)
        if self._groups[g].prefix_lookup:
            hi = self._ensure_chain(r, g, i + self._prefix_batch)
            if hi <= i:
                known[(g, i)] = False
                return
            chain = r.chains[g]
            hits, _ = self._client.lookup(bytes(chain[i * KEY_BYTES : hi * KEY_BYTES]))
            run = [j for j in range(i, i + hits) if (g, j) not in r.lookup_holds]
            for j in range(i, i + hits):
                known[(g, j)] = True
            if i + hits < hi:
                known[(g, i + hits)] = False
            self._hold_for_lookup(r, g, run)
        else:
            lo = max(0, i - self._window_batch + 1)
            if self._ensure_chain(r, g, i + 1) <= i:
                known[(g, i)] = False
                return
            idxs = [j for j in range(lo, i + 1) if (g, j) not in known and (g, j) not in r.lookup_holds]
            answers = self._client.lookup_each(b"".join(self._key(r, g, j) for j in idxs))
            for j, (present, _) in zip(idxs, answers):
                known[(g, j)] = present

    def _hold_for_lookup(self, r: _Request, g: int, chunks: list[int]) -> None:
        if not chunks:
            return
        dks = [self._key(r, g, j) for j in chunks]
        for j, dk, held in zip(chunks, dks, self._hold(dks)):
            if held:
                r.lookup_holds[(g, j)] = dk

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        if self._detached:
            return LookupResult.MISS
        try:
            return self._lookup(key, req_context)
        except KvPoolDisconnected as e:
            self._detach(e)
            return LookupResult.MISS

    def _lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        loc = self._locate(key, req_context)
        if loc is None:
            return LookupResult.MISS
        r, g, i = loc
        self._looked_up[r.req_id] = r
        dk = r.lookup_holds.get((g, i))
        if dk is None:
            known = self._known(r)
            if (g, i) not in known:
                self._resolve(r, g, i)
            if known.get((g, i)) and (g, i) not in r.lookup_holds:
                self._hold_for_lookup(r, g, [i])
            dk = r.lookup_holds.get((g, i))
            if dk is None:
                return LookupResult.MISS
        h = self._held[dk]
        if _pending(h.slot):
            self._refresh_pending()
        if h.slot >= 0:
            return LookupResult.HIT
        if h.slot == _GONE:
            return LookupResult.MISS
        if time.monotonic() - h.since > self._promote_timeout_s:
            logger.warning(
                "kvpool: block of request %s still not in the host pool after %.1fs; treating it as a miss",
                r.req_id,
                self._promote_timeout_s,
            )
            return LookupResult.MISS
        r.pending_step = self._step
        return LookupResult.HIT_PENDING

    def get_load_source(self, key: OffloadKey, req_context: ReqContext) -> CacheHitSource:
        loc = self._locate(key, req_context)
        if loc is None:
            return CacheHitSource.EXTERNAL_UNSPECIFIED
        r, g, i = loc
        dk = r.lookup_holds.get((g, i)) or r.load_holds.get(key)
        h = self._held.get(dk) if dk is not None else None
        if h is None:
            return CacheHitSource.EXTERNAL_UNSPECIFIED
        return CacheHitSource.DISK if h.from_disk else CacheHitSource.HOST

    # --- load ---------------------------------------------------------------

    def prepare_load(self, keys: Collection[OffloadKey], req_context: ReqContext) -> LoadStoreSpec:
        dks: list[bytes] = []
        unpinned: list[bytes] = []
        duplicates: list[bytes] = []
        for key in keys:
            loc = self._locate(key, req_context)
            if loc is None:
                raise KvPoolError(f"cannot load offload key {key.hex()}: not a kvpool block")
            r, g, i = loc
            dk = r.lookup_holds.pop((g, i), None)
            if dk is None:
                dk = self._key(r, g, i)
                unpinned.append(dk)
            if key in r.load_holds:
                duplicates.append(dk)
            r.load_holds[key] = dk
            dks.append(dk)
        if unpinned and not all(self._hold(unpinned)):
            raise KvPoolError("blocks to load are no longer on this node")
        if duplicates:
            self._release(duplicates)
        if any(_pending(self._held[k].slot) for k in dks):
            self._refresh_pending(force=True)
        slots = [self._held[k].slot for k in dks]
        if any(s < 0 for s in slots):
            raise KvPoolError(f"{sum(s < 0 for s in slots)} blocks to load are not in the host pool")
        return CPULoadStoreSpec(slots)

    def complete_load(self, keys: Collection[OffloadKey], req_context: ReqContext) -> None:
        r = req_context.get_state(_Request)
        if r is None:
            return
        self._release([r.load_holds.pop(k) for k in keys if k in r.load_holds])
        self._maybe_forget(r)

    def touch(self, keys: Collection[OffloadKey], req_context: ReqContext) -> None:
        dks = []
        for key in keys:
            loc = self._locate(key, req_context)
            if loc is not None:
                r, g, i = loc
                dks.append(self._key(r, g, i))
        if dks and not self._detached:
            try:
                self._client.touch(b"".join(dks))
            except KvPoolDisconnected as e:
                self._detach(e)

    # --- store --------------------------------------------------------------

    def prepare_store(self, keys: Collection[OffloadKey], req_context: ReqContext) -> PrepareStoreOutput | None:
        r = req_context.get_state(_Request)
        candidates: list[tuple[OffloadKey, bytes, bytes]] = []
        for key in keys:
            loc = self._locate(key, req_context)
            if loc is None or key in loc[0].stores:
                continue
            _, g, i = loc
            parent = self._key(r, g, i - 1) if i > 0 else ZERO_KEY
            candidates.append((key, self._key(r, g, i), parent))
        if not candidates or self._detached:
            return PrepareStoreOutput(keys_to_store=[], store_spec=CPULoadStoreSpec([]), evicted_keys=[])
        try:
            slots, _ = self._client.store(b"".join(c[1] for c in candidates), b"".join(c[2] for c in candidates))
        except KvPoolDisconnected as e:
            self._detach(e)
            return PrepareStoreOutput(keys_to_store=[], store_spec=CPULoadStoreSpec([]), evicted_keys=[])
        keys_to_store: list[OffloadKey] = []
        store_slots: list[int] = []
        for (key, dk, _), slot in zip(candidates, slots):
            if slot >= 0:
                r.stores[key] = dk
                keys_to_store.append(key)
                store_slots.append(slot)
        return PrepareStoreOutput(
            keys_to_store=keys_to_store,
            store_spec=CPULoadStoreSpec(store_slots),
            evicted_keys=[],
        )

    def complete_store(self, keys: Collection[OffloadKey], req_context: ReqContext, success: bool = True) -> None:
        r = req_context.get_state(_Request)
        if r is None:
            return
        dks = [r.stores.pop(k) for k in keys if k in r.stores]
        if dks:
            self._commit(dks, success)
        self._maybe_forget(r)

    def _commit(self, dks: list[bytes], ok: bool) -> None:
        if self._detached:
            return
        try:
            self._client.commit(b"".join(dks), ok=ok)
        except KvPoolDisconnected as e:
            self._detach(e)

    # --- request lifecycle --------------------------------------------------

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        request = req_context.request
        offloadable = (
            request is not None
            and not getattr(request, "mm_features", None)
            and getattr(request, "prompt_embeds", None) is None
        )
        salt = b""
        if request is not None:
            lora = getattr(request, "lora_request", None)
            salt = request_salt(
                getattr(request, "cache_salt", None),
                getattr(lora, "lora_name", None) if lora else None,
                getattr(lora, "lora_path", None) if lora else None,
            )
        r = _Request(req_id=req_context.req_id, request=request, salt=salt, offloadable=offloadable)
        req_context.set_state(r)
        self._requests[r.req_id] = r
        return RequestOffloadingContext()

    def on_request_finished(self, req_context: ReqContext) -> None:
        r = req_context.get_state(_Request)
        if r is None:
            return
        r.finished = True
        self._drop_lookup_holds(r)
        self._maybe_forget(r)

    def _maybe_forget(self, r: _Request) -> None:
        if r.finished and not r.load_holds and not r.stores and not r.lookup_holds:
            self._requests.pop(r.req_id, None)
            self._looked_up.pop(r.req_id, None)

    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        for r in self._looked_up.values():
            if r.pending_step != self._step:
                self._drop_lookup_holds(r)
        self._looked_up.clear()
        self._step += 1
        load = getattr(context, "load", None)
        if load is not None and self._engine_id is not None:
            self._report_load(load)

    def _report_load(self, load) -> None:
        """Sends the step's `SchedulerLoad`. The daemon's step fields describe
        the replica's last measured step: the tokens the previous step
        scheduled and the time from it to this one."""
        self._load_seq += 1
        try:
            self._client.report_load(
                self._engine_id,
                self._load_seq,
                load.waiting,
                load.prefilling,
                load.num_decoding,
                load.decoding_kv_tokens,
                load.kv_cache_usage,
                load.prev_step_tokens,
                load.prev_step_s * 1e3,
            )
        except (KvPoolError, OSError) as e:
            if not self._load_report_failed:
                logger.warning("kvpool: cannot report load of engine %s (%s); routing sees stale load", self._engine_id, e)
                self._load_report_failed = True
            return
        if self._load_report_failed:
            logger.info("kvpool: load reports of engine %s resumed", self._engine_id)
            self._load_report_failed = False

    def has_pending_work(self) -> bool:
        return self._num_pending > 0

    def reset_cache(self) -> None:
        # The pool is shared by every replica on the node, so a reset only
        # forgets this engine's pins and reservations; blocks stay published.
        for r in list(self._requests.values()):
            self._drop_lookup_holds(r)
            self._fenced_loads.extend(r.load_holds.values())
            self._fenced_stores.extend(r.stores.values())
            r.load_holds.clear()
            r.stores.clear()
            r.pending_step = -1
            self._maybe_forget(r)
        self._looked_up.clear()

    def on_reset_flushed(self) -> None:
        loads, self._fenced_loads = self._fenced_loads, []
        stores, self._fenced_stores = self._fenced_stores, []
        self._release(loads)
        if stores:
            self._commit(stores, False)

    def take_events(self) -> Iterable[OffloadingEvent]:
        # The pool is node-wide and evicts on its own; per-replica events would
        # announce blocks other replicas also serve and never their removal.
        return ()

    def shutdown(self) -> None:
        self._client.close()
