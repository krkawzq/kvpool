"""A `HiCacheStorage`-shaped L3 backend over kvpool, for the SGLang mapping
consistency test (docs/v2/sglang-mapping.md). It lives in the test tree
only: it shows that the mapping needs nothing beyond the public `kvpool`
API, and pins down the semantics the mapping document describes.

SGLang's types are replaced by stand-ins so that nothing imports SGLang or
torch: a "tensor" is any writable buffer, the host KV pool is `HostPool`
(page-first layout, one contiguous page per index), and the TP collective
is a function the caller passes in.
"""

from __future__ import annotations

import ctypes
import hashlib
import select
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import kvpool

PrefetchPolicy = Literal["best_effort", "wait_complete", "timeout"]


def page_hash(tokens: Sequence[int], prior: str | None) -> str:
    """SGLang-style chained page hash (hex SHA-256 of the prior digest and
    the page's token ids). Only its shape matters here: keys arrive as
    opaque strings whose chain order is the call order."""
    h = hashlib.sha256(bytes.fromhex(prior) if prior else b"")
    for t in tokens:
        h.update(int(t).to_bytes(4, "little", signed=False))
    return h.hexdigest()


def chain_hashes(tokens: Sequence[int], page_size: int, prior: str | None = None) -> list[str]:
    out = []
    for i in range(0, len(tokens) - page_size + 1, page_size):
        prior = page_hash(tokens[i : i + page_size], prior)
        out.append(prior)
    return out


@dataclass
class StorageConfig:
    """The fields of `HiCacheStorageConfig` the mapping uses."""

    tp_rank: int = 0
    tp_size: int = 1
    is_mla_model: bool = False
    model_name: str = "e2e"

    @property
    def is_storage_writer(self) -> bool:
        # MLA pages are identical on every rank: rank 0 writes them.
        return not self.is_mla_model or self.tp_rank == 0


class HostPool:
    """Stand-in for SGLang's host KV pool in page-first layout: page `p`
    occupies `[p * page_bytes, (p + 1) * page_bytes)` of one buffer and is
    addressed by token index `p * page_size` (`host_indices`)."""

    def __init__(self, pages: int, page_size: int, page_bytes: int) -> None:
        self.page_size = page_size
        self.page_bytes = page_bytes
        self.buf = bytearray(pages * page_bytes)
        self._view = (ctypes.c_char * len(self.buf)).from_buffer(self.buf)
        self.base = ctypes.addressof(self._view)

    def page_addr(self, token_index: int) -> int:
        return self.base + (token_index // self.page_size) * self.page_bytes

    def page(self, p: int) -> bytes:
        return bytes(self.buf[p * self.page_bytes : (p + 1) * self.page_bytes])


class KvpoolHiCacheStorage:
    """L3 storage on kvpool: `exists`/`get`/`set` and their batch forms.

    - Keys: an SGLang page hash becomes a kvpool block key (its first 16
      bytes; for non-MLA models the rank is mixed in, since each rank stores
      its own head shard). Parents follow the call order, chained from
      `prefix_keys`.
    - `batch_exists` is a prefetching `query`: ready plus admitted pending
      blocks (disk promotions, remote pulls) count as existing.
    - `get` waits for pending blocks according to the prefetch policy, then
      copies under a lease from the mapped host pool.
    - `set` reserves slots, copies into them and commits; keys already
      present count as stored.
    """

    def __init__(
        self,
        socket: str,
        schema: kvpool.Schema,
        group: int,
        config: StorageConfig,
        *,
        prefetch_policy: PrefetchPolicy = "best_effort",
        prefetch_timeout_s: float = 1.0,
        deadline_ms: float = 2000.0,
    ) -> None:
        self.schema = schema
        self.group = group
        self.config = config
        self.page_size = schema.group_block_tokens(group)
        self.page_bytes = schema.group(group).bytes_per_block
        self.policy = prefetch_policy
        self.prefetch_timeout_s = prefetch_timeout_s
        self.sess = kvpool.CacheSession.connect(
            socket, schema, "worker", client_name=f"hicache-tp{config.tp_rank}", default_deadline_ms=deadline_ms, connect_timeout_ms=10_000.0, reconnect_max_ms=200.0
        )
        self.mem_pool_host: HostPool | None = None
        self._notify = 0
        self._ready_tags: set[int] = set()
        self.stats = {"exists_calls": 0, "hits": 0, "sets": 0, "set_present": 0, "set_failed": 0, "waited_ms": 0.0}

    # ---- keys -----------------------------------------------------------

    def key(self, h: str) -> bytes:
        raw = bytes.fromhex(h)
        if not self.config.is_mla_model:
            raw = hashlib.sha256(raw + b"\0tp:%d/%d" % (self.config.tp_rank, self.config.tp_size)).digest()
        k = raw[:16]
        return k if any(k) else b"\x01" + k[1:]

    def _keys(self, hashes: Sequence[str]) -> bytes:
        return b"".join(self.key(h) for h in hashes)

    def _parents(self, hashes: Sequence[str], prefix_keys: Sequence[str] | None) -> bytes:
        prev = self.key(prefix_keys[-1]) if prefix_keys else b"\0" * 16
        out = bytearray()
        for h in hashes:
            out += prev
            prev = self.key(h)
        return bytes(out)

    # ---- registration ---------------------------------------------------

    def register_mem_pool_host(self, mem_pool_host: HostPool) -> None:
        assert mem_pool_host.page_bytes == self.page_bytes and mem_pool_host.page_size == self.page_size
        self.mem_pool_host = mem_pool_host

    # ---- lookups --------------------------------------------------------

    def exists(self, key: str) -> bool:
        return self.batch_exists([key]) == 1

    def batch_exists(self, keys: Sequence[str], extra_info: object = None) -> int:
        """Consecutive leading keys that exist (or are being fetched into
        this node's pool by an admitted promotion or pull)."""
        self.stats["exists_calls"] += 1
        if not keys:
            return 0
        self._notify += 1
        p = self.sess.query(self.group, self._keys(keys), notify=self._notify)
        if p.status != "ok":
            return 0
        self._last_query = (self._notify, p.ready, p.pending)
        return p.ready + p.pending

    def _wait_pending(self, timeout_s: float) -> None:
        tag = getattr(self, "_last_query", (0, 0, 0))[0]
        end = time.monotonic() + timeout_s
        t0 = time.monotonic()
        while tag and tag not in self._ready_tags:
            for w in self.sess.drain_wakeups():
                if w.kind == "query_ready":
                    self._ready_tags.add(w.id)
            left = end - time.monotonic()
            if tag in self._ready_tags or left <= 0:
                break
            select.select([self.sess.wakeup_fd], [], [], min(left, 0.1))
        self.stats["waited_ms"] += (time.monotonic() - t0) * 1e3

    # ---- reads ----------------------------------------------------------

    def _read(self, keys: Sequence[str], dsts: Sequence[int | None]) -> list[bool]:
        """Copies the leading available pages to `dsts` (addresses);
        returns per-key success, False from the first miss on."""
        if not keys:
            return []
        n_pending = getattr(self, "_last_query", (0, 0, 0))[2]
        if n_pending and self.policy == "wait_complete":
            self._wait_pending(30.0)
        elif n_pending and self.policy == "timeout":
            self._wait_pending(self.prefetch_timeout_s)
        lease = self.sess.acquire(self.group, self._keys(keys), notify=False)
        ok = [False] * len(keys)
        if lease.status != "ok" or lease.ready == 0:
            return ok
        pool = self.sess.pool()
        if pool is None or pool.epoch != lease.epoch:
            self.sess.release(lease)
            return ok
        for i in range(lease.ready):
            dst = dsts[i]
            if dst is not None:
                ctypes.memmove(dst, pool.slot_addr(self.group, lease.slots[i]), self.page_bytes)
            ok[i] = True
        st = self.sess.lease_state(lease)
        self.sess.release(lease)
        self.sess.flush()
        if st is not None and st.lost is not None:
            return [False] * len(keys)  # read under a lost lease: discard
        self.stats["hits"] += sum(ok)
        return ok

    def get(self, key: str, target_location: bytearray | None = None, target_sizes: object = None) -> bytes | None:
        out = self.batch_get([key], [target_location] if target_location is not None else None)
        return out[0] if out else None

    def batch_get(self, keys: Sequence[str], target_locations: Sequence[bytearray] | None = None, target_sizes: object = None) -> list[bytes | None]:
        bufs = list(target_locations) if target_locations is not None else [bytearray(self.page_bytes) for _ in keys]
        views = [(ctypes.c_char * len(b)).from_buffer(b) for b in bufs]
        ok = self._read(keys, [ctypes.addressof(v) for v in views])
        del views
        return [bytes(b) if hit else None for b, hit in zip(bufs, ok)]

    def batch_get_v1(self, keys: Sequence[str], host_indices: Sequence[int], extra_info: object = None) -> list[bool]:
        """Zero-copy form: pages land directly in the registered host pool."""
        assert self.mem_pool_host is not None
        hp = self.mem_pool_host
        return self._read(keys, [hp.page_addr(host_indices[i * self.page_size]) for i in range(len(keys))])

    # ---- writes ---------------------------------------------------------

    def _write(self, keys: Sequence[str], srcs: Sequence[int], prefix_keys: Sequence[str] | None) -> list[bool]:
        if not keys:
            return []
        if not self.config.is_storage_writer:
            return [True] * len(keys)  # the writer rank stores replicated pages
        kb = self._keys(keys)
        r = self.sess.reserve(self.group, kb, self._parents(keys, prefix_keys))
        if r.status != "ok":
            self.stats["set_failed"] += len(keys)
            return [False] * len(keys)
        pool = self.sess.pool()
        if pool is None or pool.epoch != r.epoch:
            self.sess.commit(r, ok=False)
            return [False] * len(keys)
        for slot, src in zip(r.slots, srcs):
            if slot is not None:
                ctypes.memmove(pool.slot_addr(self.group, slot), src, self.page_bytes)
        self.sess.commit(r)
        self.sess.flush()
        ok = [s is not None for s in r.slots]
        self.stats["sets"] += sum(ok)
        if not all(ok):
            # A key without a slot is already present (or being written), or
            # the pool had no room: only the former counts as stored.
            p = self.sess.query(self.group, kb, prefetch=False)
            for i, s in enumerate(r.slots):
                if s is None and i < p.ready:
                    ok[i] = True
                    self.stats["set_present"] += 1
        self.stats["set_failed"] += ok.count(False)
        return ok

    def set(self, key: str, value: bytes | None = None, target_location: object = None, target_sizes: object = None) -> bool:
        assert value is not None
        return self.batch_set([key], [value])

    def batch_set(self, keys: Sequence[str], values: Sequence[bytes] | None = None, target_locations: object = None, target_sizes: object = None, prefix_keys: Sequence[str] | None = None) -> bool:
        assert values is not None and all(len(v) == self.page_bytes for v in values)
        bufs = [ctypes.create_string_buffer(bytes(v), self.page_bytes) for v in values]
        return all(self._write(keys, [ctypes.addressof(b) for b in bufs], prefix_keys))

    def batch_set_v1(self, keys: Sequence[str], host_indices: Sequence[int], extra_info: object = None, prefix_keys: Sequence[str] | None = None) -> list[bool]:
        assert self.mem_pool_host is not None
        hp = self.mem_pool_host
        return self._write(keys, [hp.page_addr(host_indices[i * self.page_size]) for i in range(len(keys))], prefix_keys)

    # ---- misc -----------------------------------------------------------

    def clear(self) -> None:
        """kvpool owns eviction; an L3 clear is not offered to engines."""

    def close(self) -> None:
        self.sess.close()

    def get_stats(self) -> dict[str, float]:
        return dict(self.stats)


def tp_min(values: Sequence[int]) -> int:
    """`all_reduce(MIN)` over the TP group."""
    return min(values)


def prefetch(ranks: Sequence[KvpoolHiCacheStorage], hashes: Sequence[str], hosts: Sequence[HostPool], first_page: int = 0, reduce: Callable[[Sequence[int]], int] = tp_min) -> int:
    """SGLang's prefetch on every rank: hit query, MIN across ranks, read
    the agreed pages into each rank's host pool, MIN of what completed.
    Returns the pages every rank now holds."""
    hit = reduce([r.batch_exists(hashes) for r in ranks])
    done = []
    for r, hp in zip(ranks, hosts):
        idx = [(first_page + i) * hp.page_size for i in range(hit)]
        res = r.batch_get_v1(hashes[:hit], [t for i in idx for t in range(i, i + hp.page_size)])
        done.append(next((i for i, x in enumerate(res) if not x), len(res)))
    return reduce(done)
