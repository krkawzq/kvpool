"""GPU prefix cache events in pool keys.

vLLM's block pool announces blocks entering and leaving the GPU prefix cache
by vLLM block hash. The router needs them as pool keys, which follow the
kvpool chain rule over the same tokens, so each stored block's pool key is
derived from its parent's pool key and its tokens. A bounded map from (group,
vLLM block hash) to pool key holds what is resident; it answers removals and
is the snapshot sent after registration and on ``gpu_resync_requested``.

Blocks whose KV depends on more than token ids and the cache salt (LoRA,
multimodal items, prompt embeddings), partial blocks and blocks of unpooled
groups are not reported, nor are their descendants.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import kvpool

from kvpool_vllm.keys import KEY_BYTES, NO_PARENT


def _hash_id(h: Any) -> Any:
    return bytes(h) if isinstance(h, (bytes, bytearray, memoryview)) else h


class _Entry:
    __slots__ = ("key", "ns")

    def __init__(self, key: bytes, ns: int):
        self.key = key
        self.ns = ns


class GpuEventTranslator:
    def __init__(self, schema: kvpool.Schema, block_tokens: Mapping[int, int], max_blocks: int):
        self._schema = schema
        self._block_tokens = dict(block_tokens)
        self._max = max(1, max_blocks)
        self._map: OrderedDict[tuple[int, Any], _Entry] = OrderedDict()
        self._pending: list[kvpool.GpuEvent] = []
        self._ns_cache: dict[tuple[int, bytes], int] = {}
        self.skipped = 0

    def __len__(self) -> int:
        return len(self._map)

    @property
    def pending(self) -> bool:
        return bool(self._pending)

    def take(self) -> list[kvpool.GpuEvent]:
        out, self._pending = self._pending, []
        return out

    def observe(self, events: Iterable[Any]) -> None:
        for ev in events:
            kind = type(ev).__name__
            if kind == "BlockStored":
                self._stored(ev)
            elif kind == "BlockRemoved":
                self._removed(ev)
            elif kind == "AllBlocksCleared":
                self._map.clear()
                self._pending.append(kvpool.GpuEvent.cleared())

    def snapshot(self) -> list[kvpool.GpuEvent]:
        """Replaces every queued event with one snapshot per pooled group."""
        snapshot = getattr(kvpool.GpuEvent, "snapshot", None)
        if snapshot is None:
            raise RuntimeError("this kvpool build has no GpuEvent.snapshot")
        self._pending = [snapshot(g, self.resident(g)) for g in self._block_tokens]
        return list(self._pending)

    def resident(self, group: int) -> bytes:
        """Distinct pool keys of ``group`` in the GPU prefix cache, oldest first."""
        keys = dict.fromkeys(e.key for (g, _), e in self._map.items() if g == group)
        return b"".join(keys)

    def _namespace(self, group: int, extra: Sequence[Any] | None, lora: Any) -> int | None:
        """Namespace of a chain from its first block's event extra keys, or
        None when the chain is not pooled. The untagged extra keys are, in
        order: LoRA name, ``(mm id, offset)`` pairs, cache salt, prompt
        embedding digests."""
        if lora is not None:
            return None
        salt = b""
        for item in extra or ():
            if isinstance(item, str) and not salt:
                salt = item.encode()
            else:
                return None
        cached = self._ns_cache.get((group, salt))
        if cached is None:
            cached = self._ns_cache[(group, salt)] = self._schema.namespace(group, salt)
        return cached

    def _stored(self, ev: Any) -> None:
        g = ev.group_idx
        bt = self._block_tokens.get(g) if g is not None else None
        hashes = list(ev.block_hashes or ())
        if bt is None or not hashes or ev.block_size != bt or len(ev.token_ids) < len(hashes) * bt:
            self.skipped += len(hashes)
            return
        if getattr(ev, "medium", None) not in (None, "GPU"):
            return
        extras = ev.extra_keys or [None] * len(hashes)
        if ev.parent_block_hash is None:
            ns = self._namespace(g, extras[0], ev.lora_name)
            parent = NO_PARENT
            if ns is None:
                self.skipped += len(hashes)
                return
        else:
            pe = self._map.get((g, _hash_id(ev.parent_block_hash)))
            if pe is None:
                self.skipped += len(hashes)
                return
            ns, parent = pe.ns, pe.key
            if ev.lora_name is not None:
                self.skipped += len(hashes)
                return
        # Blocks after the chain's first carry extra keys only for inputs
        # beyond token ids; the run stops at the first such block.
        n = len(hashes)
        for i in range(0 if ev.parent_block_hash is not None else 1, len(hashes)):
            if extras[i]:
                n = i
                break
        if n:
            keys = kvpool.chain_keys(ns, list(ev.token_ids[: n * bt]), bt, parent=b"" if parent == NO_PARENT else parent)
            evicted: dict[int, bytearray] = {}
            for i in range(n):
                self._put((g, _hash_id(hashes[i])), _Entry(keys[i * KEY_BYTES : (i + 1) * KEY_BYTES], ns), evicted)
            self._pending.append(kvpool.GpuEvent.stored(g, parent, keys))
            # Keep the router's view a subset of the resident set.
            for eg, ek in evicted.items():
                self._pending.append(kvpool.GpuEvent.removed(eg, bytes(ek)))
        self.skipped += len(hashes) - n

    def _put(self, ident: tuple[int, Any], entry: _Entry, evicted: dict[int, bytearray]) -> None:
        self._map[ident] = entry
        self._map.move_to_end(ident)
        if len(self._map) > self._max:
            (g, _), old = self._map.popitem(last=False)
            evicted.setdefault(g, bytearray()).extend(old.key)

    def _removed(self, ev: Any) -> None:
        g = ev.group_idx
        if g not in self._block_tokens:
            return
        keys = bytearray()
        for h in ev.block_hashes or ():
            e = self._map.pop((g, _hash_id(h)), None)
            if e is not None:
                keys += e.key
        if keys:
            self._pending.append(kvpool.GpuEvent.removed(g, bytes(keys)))
