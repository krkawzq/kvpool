"""GPU prefix cache events in pool keys.

vLLM's block pool announces blocks entering and leaving the GPU prefix cache
by vLLM block hash. The router needs them as pool keys, which follow the
kvpool chain rule over the same tokens, so each stored block's pool key is
derived from its parent's pool key and its tokens. A bounded map from (group,
vLLM block hash) to pool key holds what is resident; it answers removals and
is the snapshot sent after registration and on ``gpu_resync_requested``.

Multimodal blocks carry their items as ``(mm hash, offset in block)`` in the
event's extra keys; they become the block's extra by the core rule
(``kvpool.multimodal_extra``, the per-block step of
``kvpool.multimodal_block_extras`` that routed keys use), so the reported
keys match routed keys. Blocks whose KV depends on more (LoRA, prompt
embeddings), partial blocks and blocks of unpooled groups are not reported,
nor are their descendants.

A stored run is handled in bulk: a run without extra keys skips the
per-block split, its keys come from one ``chain_keys`` call (or, for the
blocks of a request the scheduler has keyed already, from that request via
``known``, with no hashing) and enter the map with one update.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import kvpool

from kvpool_vllm.keys import KEY_BYTES, NO_PARENT


def _hash_id(h: Any) -> Any:
    if type(h) is bytes:
        return h
    return bytes(h) if isinstance(h, (bytearray, memoryview)) else h


# A resident block: (pool key, chain namespace).
_Entry = tuple[bytes, int]


# (group, block hashes of a stored run, pool key of its parent or None for a
# run from the first block) -> the run's pool keys and namespace, when known.
KnownRun = Callable[[int, Sequence[Any], "bytes | None"], "tuple[bytes, int] | None"]


class GpuEventTranslator:
    def __init__(self, schema: kvpool.Schema, block_tokens: Mapping[int, int], max_blocks: int, known: KnownRun | None = None):
        self._known = known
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
        self._pending = [kvpool.GpuEvent.snapshot(g, self.resident(g)) for g in self._block_tokens]
        return list(self._pending)

    def resident(self, group: int) -> bytes:
        """Distinct pool keys of ``group`` in the GPU prefix cache, oldest first."""
        keys = dict.fromkeys(e[0] for (g, _), e in self._map.items() if g == group)
        return b"".join(keys)

    def _salt(self, group: int, salt: bytes) -> int:
        cached = self._ns_cache.get((group, salt))
        if cached is None:
            cached = self._ns_cache[(group, salt)] = self._schema.namespace(group, salt)
        return cached

    @staticmethod
    def _split(extra: Sequence[Any] | None, first: bool) -> tuple[bytes | None, bytes] | None:
        """(block extra, cache salt) of one block's untagged event extra keys,
        or None when the block is not pooled. The keys are, in order: LoRA
        name, ``(mm id, offset)`` pairs, cache salt (a chain's first block
        only), prompt embedding digests. Without LoRA the mm id is the item's
        ``mm_hash``."""
        items: list[tuple[bytes, int]] = []
        others: list[Any] = []
        for item in extra or ():
            if isinstance(item, tuple) and len(item) == 2 and not others:
                ident, offset = item
                items.append((str(ident).encode(), int(offset)))
            else:
                others.append(item)
        if others and not (first and len(others) == 1 and isinstance(others[0], str)):
            return None
        salt = others[0].encode() if others else b""
        return (kvpool.multimodal_extra(items) if items else None), salt

    def _stored(self, ev: Any) -> None:
        g = ev.group_idx
        bt = self._block_tokens.get(g) if g is not None else None
        hashes = ev.block_hashes or ()
        nh = len(hashes)
        tokens = ev.token_ids
        if bt is None or not nh or ev.block_size != bt or len(tokens) < nh * bt:
            self.skipped += nh
            return
        if getattr(ev, "medium", None) not in (None, "GPU"):
            return
        if ev.lora_name is not None:
            self.skipped += nh
            return
        root = ev.parent_block_hash is None
        if root:
            parent = NO_PARENT
            ns = None
        else:
            pe = self._map.get((g, _hash_id(ev.parent_block_hash)))
            if pe is None:
                self.skipped += nh
                return
            parent, ns = pe
        extras = ev.extra_keys
        block_extras: list[tuple[int, bytes]] = []
        n = nh
        keys: bytes | None = None
        if self._known is not None and not (extras and any(extras)):
            got = self._known(g, hashes, None if root else parent)
            if got is not None:
                keys, ns = got
        if keys is not None:
            pass
        elif extras and any(extras):
            # The run stops at the first block that cannot be keyed.
            for i in range(nh):
                split = self._split(extras[i], root and i == 0)
                if split is None or (split[1] and not (root and i == 0)):
                    n = i
                    break
                extra, salt = split
                if root and i == 0:
                    ns = self._salt(g, salt)
                if extra is not None:
                    block_extras.append((i, extra))
        elif root:
            ns = self._salt(g, b"")
        if not n or ns is None:
            self.skipped += nh
            return
        if keys is None:
            span = n * bt
            run = tokens if len(tokens) == span else tokens[:span]
            keys = kvpool.chain_keys(ns, run, bt, extras=block_extras, parent=b"" if parent == NO_PARENT else parent)
        m = self._map
        idents = [(g, _hash_id(h)) for h in hashes[:n]]
        # A block stored again moves to the young end.
        for ident in idents:
            m.pop(ident, None)
        m.update(zip(idents, [(keys[o : o + KEY_BYTES], ns) for o in range(0, n * KEY_BYTES, KEY_BYTES)]))
        self._pending.append(kvpool.GpuEvent.stored(g, parent, keys))
        if len(m) > self._max:
            evicted: dict[int, bytearray] = {}
            while len(m) > self._max:
                (eg, _), old = m.popitem(last=False)
                evicted.setdefault(eg, bytearray()).extend(old[0])
            # Keep the router's view a subset of the resident set.
            for eg, ek in evicted.items():
                self._pending.append(kvpool.GpuEvent.removed(eg, bytes(ek)))
        self.skipped += nh - n

    def _removed(self, ev: Any) -> None:
        g = ev.group_idx
        if g not in self._block_tokens:
            return
        pop = self._map.pop
        keys = b"".join([e[0] for e in (pop((g, _hash_id(h)), None) for h in ev.block_hashes or ()) if e is not None])
        if keys:
            self._pending.append(kvpool.GpuEvent.removed(g, bytes(keys)))
