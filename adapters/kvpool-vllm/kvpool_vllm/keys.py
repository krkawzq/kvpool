"""Pool keys of a request.

A request's keys in group ``g`` are ``Schema.keys`` over its token ids with
the inputs vLLM mixes into its own block hashes, by the rules the frontend
uses too (``kvpool_dynamo.identity``), so routed keys and stored keys agree
bit for bit:

- tenant salt: the request's ``cache_salt`` (UTF-8), empty without one;
- adapter id: ``lora_name \\0 lora_path`` for LoRA, ``None`` otherwise;
- extras: ``kvpool.multimodal_block_extras`` over the multimodal items'
  ``(mm_hash, offset, length)``: every full block overlapping an item's
  placeholder range gets ``combine_extra`` of, for each overlapping item in
  prompt order, its ``mm_hash`` and its offset relative to the block start
  (8-byte little-endian, signed), mirroring vLLM's ``("mm", hash, offset)``
  block-hash keys.

Requests with prompt embeddings, or a multimodal item without a content
hash, are not pooled: their token ids do not determine their KV.
"""

from __future__ import annotations

from array import array
from collections.abc import Sequence
from typing import Any

import kvpool

KEY_BYTES = 16
NO_PARENT = bytes(KEY_BYTES)


def block_extras(block_tokens: int, spans: Sequence[tuple[int, int, Any]], num_tokens: int) -> list[tuple[int, bytes]] | None:
    """Extras of the full blocks of a ``num_tokens`` prompt overlapped by
    ``spans`` = ``(offset, length, content hash)``; None when an item has no
    content hash."""
    if block_tokens <= 0:
        raise ValueError("block_tokens must be positive")
    items: list[tuple[bytes, int, int]] = []
    for offset, length, content in spans:
        if not content:
            return None
        if offset >= 0 and length > 0:
            items.append((content.encode() if isinstance(content, str) else bytes(content), offset, length))
    return kvpool.multimodal_block_extras(items, block_tokens, max(num_tokens, 0))


def media_spans(request: Any) -> list[tuple[int, int, Any]]:
    out = []
    for f in getattr(request, "mm_features", None) or ():
        pos = f.mm_position
        out.append((int(pos.offset), int(pos.length), getattr(f, "mm_hash", None)))
    return out


def request_identity(request: Any) -> tuple[bytes, bytes | None]:
    """(tenant salt, adapter id) of a vLLM request."""
    tenant = (getattr(request, "cache_salt", None) or "").encode()
    lora = getattr(request, "lora_request", None)
    adapter = None
    if lora is not None:
        adapter = (getattr(lora, "lora_name", "") or "").encode() + b"\0" + (getattr(lora, "lora_path", "") or "").encode()
    return tenant, adapter


def poolable(request: Any) -> bool:
    if request is None or getattr(request, "prompt_embeds", None) is not None:
        return False
    return all(content for _, _, content in media_spans(request))


class RequestKeys:
    """Incrementally extended key chains of one request, per group."""

    __slots__ = ("_namespaces", "_chains", "_keys", "_block_tokens", "_extras", "plain")

    def __init__(
        self,
        schema: kvpool.Schema,
        block_tokens: dict[int, int],
        tenant: bytes,
        adapter: bytes | None,
        spans: Sequence[tuple[int, int, Any]] = (),
        num_prompt_tokens: int = 0,
    ):
        self._block_tokens = block_tokens
        self._extras: dict[int, list[tuple[int, bytes]]] = {}
        for g, bt in block_tokens.items():
            extras = block_extras(bt, spans, num_prompt_tokens) if spans else []
            if extras is None:
                raise ValueError("a multimodal item has no content hash")
            self._extras[g] = extras
        self._namespaces = {g: schema.namespace(g, tenant, adapter) for g in block_tokens}
        # Keys over tokens and tenant only (no LoRA, no multimodal extras):
        # the keys GPU events of the same blocks give.
        self.plain = adapter is None and not any(self._extras.values())
        self._chains: dict[int, kvpool.KeyChain] = {}
        self._keys: dict[int, bytearray] = {}

    def namespace(self, group: int) -> int:
        return self._namespaces[group]

    def count(self, group: int) -> int:
        return len(self._keys.get(group, b"")) // KEY_BYTES

    def extend(self, group: int, tokens: Any, blocks: int) -> int:
        """Extends ``group``'s chain to ``blocks`` keys if ``tokens`` (the
        request's token ids) has that many full blocks. Returns the number of
        keys known."""
        have = self.count(group)
        if have >= blocks:
            return have
        bt = self._block_tokens[group]
        end = min(blocks, len(tokens) // bt)
        if end <= have:
            return have
        chain = self._chains.get(group)
        if chain is None:
            chain = self._chains[group] = kvpool.KeyChain(self._namespaces[group], bt)
            self._keys[group] = bytearray()
        new: bytes | list[int]
        if isinstance(tokens, array) and tokens.itemsize == 4:
            # vLLM keeps token ids in an int32 array: hand over its bytes.
            new = memoryview(tokens)[have * bt : end * bt].tobytes()
        else:
            got = tokens[have * bt : end * bt]
            new = got if isinstance(got, list) else list(got)
        extras = [(b, h) for b, h in self._extras.get(group, ()) if have <= b < end]
        self._keys[group] += chain.extend(new, extras)
        return self.count(group)

    def keys(self, group: int, start: int, end: int) -> bytes:
        return bytes(self._keys[group][start * KEY_BYTES : end * KEY_BYTES])

    def key(self, group: int, index: int) -> bytes:
        return self.keys(group, index, index + 1)

    def parent(self, group: int, index: int) -> bytes:
        return NO_PARENT if index == 0 else self.key(group, index - 1)

    def parents(self, group: int, start: int, end: int) -> bytes:
        """Parents of keys ``[start, end)``."""
        if start == 0:
            return NO_PARENT + self.keys(group, 0, end - 1) if end > 0 else b""
        return self.keys(group, start - 1, end - 1)
