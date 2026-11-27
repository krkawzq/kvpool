"""Mock engine adapter for end-to-end tests (package I).

It plays the role an engine adapter plays in production, using only the
public `kvpool` API: a scheduler side driving a `CacheSession` (query,
acquire, reserve, commit, touch, report, flush, woken by `wakeup_fd`), a
worker side moving bytes between a CPU "GPU cache" and the host pool it
maps through `PoolHandle` (standing in for `TransferEngine`), and a
frontend side using a `RouterClient` that computes keys locally. Nothing
here may import an inference backend.

Block contents are a pure function of the block key (`payload`), so every
block read from the pool can be checked byte for byte against what its
writer computed.
"""

from __future__ import annotations

import ctypes
import hashlib
import select
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field

import kvpool

HEADER_BYTES = 512
_MAGIC = b"KVPOOL01"


def payload(key: bytes, nbytes: int) -> bytes:
    """The data a block with `key` holds (what the model would compute)."""
    return hashlib.shake_128(key).digest(nbytes)


def split_keys(keys: bytes) -> list[bytes]:
    return [keys[i : i + 16] for i in range(0, len(keys), 16)]


def parents_of(keys: Sequence[bytes], first_parent: bytes = b"") -> bytes:
    """Parents parallel to `keys`: the chain predecessor of each."""
    prev = first_parent or b"\0" * 16
    out = bytearray()
    for k in keys:
        out += prev
        prev = k
    return bytes(out)


class MockGpuCache:
    """Paged KV cache in host memory: one buffer per tensor ("layer"), each
    holding `num_blocks` pages of that tensor's `page_bytes`."""

    def __init__(self, num_blocks: int, page_bytes: Sequence[int]) -> None:
        self.num_blocks = num_blocks
        self.page_bytes = list(page_bytes)
        self.data = [bytearray(num_blocks * pb) for pb in self.page_bytes]
        # ctypes views keep the buffers' addresses stable and exported.
        self._views = [(ctypes.c_char * len(d)).from_buffer(d) for d in self.data]
        self.addrs = [ctypes.addressof(v) for v in self._views]

    @property
    def block_bytes(self) -> int:
        return sum(self.page_bytes)

    def layout(self, group_id: int, blocks_per_slot: int) -> kvpool.KvLayout:
        """A `KvLayout` describing `data` (device -1: host memory)."""
        tensors = [kvpool.TensorLayout(a, self.num_blocks, pb, pb) for a, pb in zip(self.addrs, self.page_bytes)]
        return kvpool.KvLayout(-1, [kvpool.GroupLayout(group_id, blocks_per_slot, tensors)])

    def page_addr(self, tensor: int, block: int) -> int:
        return self.addrs[tensor] + block * self.page_bytes[tensor]

    def write_block(self, block: int, data: bytes) -> None:
        off = 0
        for t, pb in enumerate(self.page_bytes):
            ctypes.memmove(self.page_addr(t, block), data[off : off + pb], pb)
            off += pb

    def read_block(self, block: int) -> bytes:
        return b"".join(ctypes.string_at(self.page_addr(t, block), pb) for t, pb in enumerate(self.page_bytes))


@dataclass
class _Job:
    id: int
    ok: bool
    error: str | None
    nbytes: int


class MockTransfer:
    """CPU stand-in for `TransferEngine` with the same job semantics: jobs
    carry the epoch of their slots, a pool of another epoch is refused
    with `EpochChanged`, and every job is reported exactly once by `poll`.
    Copies follow the frozen slot data layout (contract §6): per tensor,
    per GPU block of the slot, one page."""

    def __init__(self, pool: kvpool.PoolHandle, gpu: MockGpuCache, group: int, blocks_per_slot: int) -> None:
        self.gpu = gpu
        self.group = group
        self.bps = blocks_per_slot
        self.section = gpu.block_bytes * blocks_per_slot
        self._next = 1
        self._done: list[_Job] = []
        self.h2d_bytes = 0
        self.d2h_bytes = 0
        self.busy_us = 0
        self.remap(pool)

    @property
    def epoch(self) -> int:
        return self.pool.epoch

    def remap(self, pool: kvpool.PoolHandle) -> None:
        cls = next(c for c in pool.classes() if self.group in c["groups"])
        if cls["data_bytes"] != self.section:
            raise kvpool.BadRequest(f"slot data of {cls['data_bytes']} bytes, layout section of {self.section}")
        self.pool = pool
        self.slot_bytes = int(cls["slot_bytes"])

    def _check(self, epoch: int, slots: Sequence[int], gpu_blocks: Sequence[int]) -> None:
        if epoch != self.pool.epoch:
            raise kvpool.EpochChanged(f"engine epoch {self.pool.epoch}, request epoch {epoch}")
        if len(gpu_blocks) != len(slots) * self.bps:
            raise kvpool.BadRequest(f"{len(gpu_blocks)} GPU blocks for {len(slots)} slots of {self.bps}")

    def _segments(self, slot: int, gpu_blocks: Sequence[int]) -> list[tuple[int, int, int]]:
        """(slot address, page address, bytes) of one slot's pages, in slot data order."""
        base = self.pool.slot_addr(self.group, slot)
        out, off = [], 0
        for t, pb in enumerate(self.gpu.page_bytes):
            for b in gpu_blocks:
                out.append((base + off, self.gpu.page_addr(t, b), pb))
                off += pb
        return out

    def _run(self, slots: Sequence[int], gpu_blocks: Sequence[int], to_gpu: bool) -> int:
        t0 = time.perf_counter()
        n = 0
        for i, s in enumerate(slots):
            for slot_addr, page_addr, pb in self._segments(s, gpu_blocks[i * self.bps : (i + 1) * self.bps]):
                if to_gpu:
                    ctypes.memmove(page_addr, slot_addr, pb)
                else:
                    ctypes.memmove(slot_addr, page_addr, pb)
                n += pb
        job = _Job(self._next, True, None, n)
        self._next += 1
        self._done.append(job)
        self.busy_us += int((time.perf_counter() - t0) * 1e6)
        return job.id

    def load(self, epoch: int, slots: Sequence[int], gpu_blocks: Sequence[int]) -> int:
        self._check(epoch, slots, gpu_blocks)
        job = self._run(slots, gpu_blocks, to_gpu=True)
        self.h2d_bytes += self._done[-1].nbytes
        return job

    def store(self, epoch: int, gpu_blocks: Sequence[int], slots: Sequence[int]) -> int:
        self._check(epoch, slots, gpu_blocks)
        job = self._run(slots, gpu_blocks, to_gpu=False)
        self.d2h_bytes += self._done[-1].nbytes
        return job

    def poll(self) -> list[tuple[int, bool]]:
        done, self._done = self._done, []
        return [(j.id, j.ok) for j in done]

    def slot_header(self, slot: int) -> tuple[bytes, int, bytes]:
        """(magic, fingerprint, key) from a slot's header."""
        h = ctypes.string_at(self.pool.slot_addr(self.group, slot) + self.slot_bytes - HEADER_BYTES, 40)
        return h[:8], int.from_bytes(h[16:24], "little"), h[24:40]


@dataclass
class Served:
    """What the engine actually reused for one request."""

    id: str
    prompt_tokens: int
    gpu_blocks: int = 0
    pool_blocks: int = 0
    computed_blocks: int = 0
    stored_blocks: int = 0
    # Tiers of the pool hit as the daemon's query reported them.
    tiers: dict[str, int] = field(default_factory=dict)
    waited_ms: float = 0.0
    discarded_blocks: int = 0

    def reused_tokens(self, block_tokens: int) -> int:
        return (self.gpu_blocks + self.pool_blocks) * block_tokens


class DataMismatch(AssertionError):
    pass


class MockEngine:
    """One replica: scheduler session (with the replica registration),
    worker session (with the pool mapping), CPU transfers, GPU block
    events and load reports."""

    def __init__(
        self,
        socket: str,
        schema: kvpool.Schema,
        replica: kvpool.ReplicaSpec,
        gpu: MockGpuCache,
        *,
        group: int = 0,
        deadline_ms: float = 2000.0,
        lease_ttl_ms: int = 30_000,
        pending_wait_s: float = 10.0,
        reconnect_max_ms: float = 200.0,
    ) -> None:
        self.schema = schema
        self.group = group
        self.replica = replica
        self.name = replica.name
        self.gpu = gpu
        self.bt = schema.group_block_tokens(group)
        self.data_bytes = schema.group(group).bytes_per_block
        self.lease_ttl_ms = lease_ttl_ms
        self.pending_wait_s = pending_wait_s
        common = dict(default_deadline_ms=deadline_ms, connect_timeout_ms=10_000.0, reconnect_max_ms=reconnect_max_ms)
        self.sched = kvpool.CacheSession.connect(
            socket, schema, "scheduler", client_name=f"{self.name}-sched", replica=replica, lease_ttl_ms=lease_ttl_ms, **common  # type: ignore[arg-type]
        )
        self.worker = kvpool.CacheSession.connect(socket, schema, "worker", client_name=f"{self.name}-worker", **common)  # type: ignore[arg-type]
        pool = self.worker.pool()
        assert pool is not None, f"{self.name}: worker session has no pool (state {self.worker.state})"
        self.xfer = MockTransfer(pool, gpu, group, 1)
        # GPU residency: key -> GPU block, in LRU order (oldest first).
        self.resident: OrderedDict[bytes, int] = OrderedDict()
        self.free_blocks = list(range(gpu.num_blocks))
        self.events: list[kvpool.GpuEvent] = []
        self.resync = True
        self.seq = 0
        self.notify = 0
        self.wakeups: list[kvpool.Wakeup] = []
        self.verified_blocks = 0
        self.epoch_changes = 0

    # ---- housekeeping ----------------------------------------------------

    def poll_wakeups(self) -> list[kvpool.Wakeup]:
        got = self.sched.drain_wakeups()
        for w in got:
            if w.kind == "gpu_resync_requested":
                self.resync = True
        self.wakeups += got
        return got

    def sync_pool(self) -> bool:
        """Remaps the transfers when the worker session is in a new epoch."""
        pool = self.worker.pool()
        if pool is not None and pool.epoch != self.xfer.epoch:
            self.xfer.remap(pool)
            self.epoch_changes += 1
            return True
        return False

    def _wait_query(self, tag: int, timeout: float) -> bool:
        """Waits on `wakeup_fd` for `query_ready{tag}`."""
        end = time.monotonic() + timeout
        while True:
            for w in self.poll_wakeups():
                if w.kind == "query_ready" and w.id == tag:
                    return True
            left = end - time.monotonic()
            if left <= 0:
                return False
            select.select([self.sched.wakeup_fd], [], [], min(left, 0.2))

    # ---- GPU blocks ------------------------------------------------------

    def gpu_prefix(self, keys: list[bytes]) -> int:
        n = 0
        while n < len(keys) and keys[n] in self.resident:
            n += 1
        return n

    def _alloc(self, n: int, keep: set[bytes]) -> list[int]:
        """`n` free GPU blocks, evicting the least recently used others."""
        removed: list[bytes] = []
        while len(self.free_blocks) < n:
            victim = next((k for k in self.resident if k not in keep), None)
            if victim is None:
                raise RuntimeError(f"{self.name}: GPU cache of {self.gpu.num_blocks} blocks cannot hold {n} more")
            self.free_blocks.append(self.resident.pop(victim))
            removed.append(victim)
        if removed:
            self.events.append(kvpool.GpuEvent.removed(self.group, b"".join(removed)))
        out, self.free_blocks = self.free_blocks[:n], self.free_blocks[n:]
        return out

    def _resident(self, keys: list[bytes], blocks: list[int], parent: bytes) -> None:
        for k, b in zip(keys, blocks):
            old = self.resident.pop(k, None)
            if old is not None:
                # Recomputed behind an evicted predecessor: one copy is enough.
                self.free_blocks.append(old)
            self.resident[k] = b
        if keys:
            self.events.append(kvpool.GpuEvent.stored(self.group, parent, b"".join(keys)))

    def drop_gpu(self, keys: list[bytes]) -> None:
        """Frees GPU blocks (e.g. data that had to be discarded)."""
        gone = [k for k in keys if k in self.resident]
        for k in gone:
            self.free_blocks.append(self.resident.pop(k))
        if gone:
            self.events.append(kvpool.GpuEvent.removed(self.group, b"".join(gone)))

    # ---- one request -----------------------------------------------------

    def keys(self, tokens: Sequence[int], extras: kvpool.Extras = ()) -> list[bytes]:
        return split_keys(self.schema.keys(self.group, tokens, extras=extras))

    def serve(self, rid: str, tokens: Sequence[int], *, cacheable: bool = True, extras: kvpool.Extras = (), lease_ttl_ms: int | None = None) -> Served:
        """Prefill of one request: GPU prefix, pool prefix (waiting for
        pending blocks on `wakeup_fd`), computation of the rest, store of
        what was computed; then the step's report and flush."""
        self.poll_wakeups()
        self.sync_pool()
        keys = self.keys(tokens, extras)
        out = Served(rid, len(tokens))
        g = self.gpu_prefix(keys) if cacheable else 0
        for k in keys[:g]:
            self.resident.move_to_end(k)
        out.gpu_blocks = g
        if g:
            self.sched.touch(self.group, b"".join(keys[:g]))
        pos = g
        if cacheable and g < len(keys):
            pos += self._load(keys, g, out, lease_ttl_ms)
        rest = keys[pos:]
        if rest:
            blocks = self._alloc(len(rest), set(keys[:pos]))
            for k, b in zip(rest, blocks):
                self.gpu.write_block(b, payload(k, self.data_bytes))
            self._resident(rest, blocks, keys[pos - 1] if pos else b"")
            out.computed_blocks = len(rest)
            if cacheable:
                out.stored_blocks = self._store(rest, blocks, keys[pos - 1] if pos else b"")
        self.end_step(prefilling=[(rid, len(tokens), (g + out.pool_blocks) * self.bt)])
        return out

    def _load(self, keys: list[bytes], g: int, out: Served, lease_ttl_ms: int | None) -> int:
        rest = b"".join(keys[g:])
        self.notify += 1
        p = self.sched.query(self.group, rest, notify=self.notify)
        out.tiers = dict(p.tiers)
        if p.status != "ok" or p.ready + p.pending == 0:
            return 0
        if p.pending:
            t0 = time.monotonic()
            self._wait_query(self.notify, self.pending_wait_s)
            out.waited_ms = (time.monotonic() - t0) * 1e3
        lease = self.sched.acquire(self.group, rest[: (p.ready + p.pending) * 16], lease_ttl_ms, notify=False)
        n = lease.ready
        if lease.status != "ok" or n == 0:
            return 0
        lkeys = keys[g : g + n]
        blocks = self._alloc(n, set(keys[:g]))
        self.xfer.load(lease.epoch or 0, lease.slots, blocks)
        self.xfer.poll()
        # Data read under a lease that ended without a release (expired,
        # gone with its session) may come from a reused slot: discard it.
        st = self.sched.lease_state(lease)
        if st is not None and st.lost is not None:
            self.free_blocks += blocks
            out.discarded_blocks = n
            self.sched.release(lease)
            return 0
        for k, b, s in zip(lkeys, blocks, lease.slots):
            self.verify(k, b, s)
        self.sched.release(lease)
        self._resident(lkeys, blocks, keys[g - 1] if g else b"")
        out.pool_blocks = n
        return n

    def verify(self, key: bytes, block: int, slot: int) -> None:
        magic, fp, hkey = self.xfer.slot_header(slot)
        if magic != _MAGIC or fp != self.schema.fingerprint or hkey != key:
            raise DataMismatch(f"{self.name}: slot {slot} header ({magic!r}, {fp:#x}, {hkey.hex()}) for key {key.hex()}")
        if self.gpu.read_block(block) != payload(key, self.data_bytes):
            raise DataMismatch(f"{self.name}: data of key {key.hex()} (slot {slot}) differs")
        self.verified_blocks += 1

    def _store(self, keys: list[bytes], blocks: list[int], parent: bytes) -> int:
        r = self.sched.reserve(self.group, b"".join(keys), parents_of(keys, parent))
        if r.status != "ok":
            return 0
        pairs = [(s, b) for s, b in zip(r.slots, blocks) if s is not None]
        if pairs and r.epoch == self.xfer.epoch:
            self.xfer.store(r.epoch, [b for _, b in pairs], [s for s, _ in pairs])
            self.xfer.poll()
            self.sched.commit(r)
            return len(pairs)
        self.sched.commit(r, ok=False)
        return 0

    def decode(self, rid: str, tokens: Sequence[int]) -> int:
        """Decode up to `tokens` (prompt + generated): the blocks it fills
        become GPU-resident and are stored. Returns the blocks stored."""
        keys = self.keys(tokens)
        have = self.gpu_prefix(keys)
        new = keys[have:]
        if not new:
            return 0
        blocks = self._alloc(len(new), set(keys[:have]))
        for k, b in zip(new, blocks):
            self.gpu.write_block(b, payload(k, self.data_bytes))
        parent = keys[have - 1] if have else b""
        self._resident(new, blocks, parent)
        stored = self._store(new, blocks, parent)
        self.end_step(decoding=1, decoding_kv_tokens=len(tokens))
        return stored

    def end_step(self, **load: object) -> None:
        """The step's load report and GPU events, then one flush."""
        self.poll_wakeups()
        if self.resync:
            events = [kvpool.GpuEvent.snapshot(self.group, b"".join(self.resident))]
            self.resync = False
        else:
            events = self.events
        self.events = []
        self.seq += 1
        report = kvpool.LoadReport(
            self.name,
            self.seq,
            kv_usage=len(self.resident) / self.gpu.num_blocks,
            step_ms=1.0,
            h2d_bytes=self.xfer.h2d_bytes,
            d2h_bytes=self.xfer.d2h_bytes,
            h2d_busy_us=self.xfer.busy_us,
            **load,  # type: ignore[arg-type]
        )
        self.sched.report(report, events)
        self.sched.flush()

    def close(self) -> None:
        self.sched.close()
        self.worker.close()


class MockFrontend:
    """Frontend side: routes token prompts through `RouterClient`, which
    computes the keys locally from the schema."""

    def __init__(self, endpoints: Sequence[str], schema: kvpool.Schema, *, timeout_ms: float = 2000.0, **kw: object) -> None:
        self.schema = schema
        self.rc = kvpool.RouterClient(list(endpoints), timeout_ms=timeout_ms, schemas=[schema], client_name="e2e-frontend", **kw)  # type: ignore[arg-type]

    def route(self, rid: str, tokens: Sequence[int], *, candidates: Sequence[str] = (), cacheable: bool = True, extras: kvpool.Extras = ()) -> kvpool.RouteDecision:
        req = kvpool.RouteRequest(rid, self.schema.name, tokens=list(tokens), candidates=list(candidates), cacheable=cacheable, extra_block_hashes=extras)
        return self.rc.route(req)

    def close(self) -> None:
        self.rc.close()


def conversation_tokens(seed: int, n: int, start: int = 0) -> list[int]:
    """Deterministic pseudo-random token ids, distinct per seed."""
    return [((seed * 0x9E3779B1) ^ ((start + i) * 2654435761)) & 0x7FFFFFFF for i in range(n)]
