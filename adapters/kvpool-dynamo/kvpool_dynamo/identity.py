"""The cache identity of a prompt, as the engine side must compute it too.

kvpool keys (contract §2.1) depend on the tenant salt, the adapter id and
per-block extra hashes. The frontend and the vLLM adapter compute them
independently, so both follow these rules exactly:

- ``tenant`` = the engine's cache salt (UTF-8), empty without one.
- ``adapter`` = ``lora_name ‖ "\\0" ‖ lora_path`` (UTF-8), ``None`` without
  LoRA (``adapter_id`` below).
- Multimodal extras (``block_extras``): every full block of the route group
  that overlaps a media item's placeholder range gets
  ``combine_extra(parts)``, where ``parts`` lists, for each overlapping item
  in prompt order (by offset, ties in request order), the item's content
  hash (vLLM ``mm_hash``, UTF-8) followed by the item's offset relative to
  the block start as 8-byte little-endian signed integer. This mirrors
  vLLM's own block-hash extra keys ``("mm", mm_hash, offset - block_start)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import kvpool


@dataclass(frozen=True)
class MediaSpan:
    """One multimodal item: its placeholder range and content hash."""

    offset: int
    length: int
    content: str | bytes | None


def tenant_bytes(salt: str | bytes | None) -> bytes:
    if not salt:
        return b""
    return salt.encode() if isinstance(salt, str) else bytes(salt)


def adapter_id(name: str | None, path: str | None = None) -> bytes | None:
    """kvpool adapter id of a LoRA (v1-compatible: ``name\\0path``)."""
    if name is None:
        return None
    return f"{name}\0{path or ''}".encode()


def block_extras(
    block_tokens: int, spans: Sequence[MediaSpan], num_tokens: int
) -> list[tuple[int, bytes]] | None:
    """Per-block extras of ``spans`` over the full blocks of a prompt of
    ``num_tokens`` tokens; ``None`` when an item has no content hash (such a
    prompt cannot be keyed, see B9)."""
    if block_tokens <= 0:
        raise ValueError("block_tokens must be positive")
    full = num_tokens // block_tokens
    parts: dict[int, list[bytes]] = {}
    for span in sorted(spans, key=lambda s: s.offset):
        content = span.content
        if not content:
            return None
        data = content.encode() if isinstance(content, str) else bytes(content)
        if span.length <= 0 or span.offset < 0:
            continue
        first = span.offset // block_tokens
        last = min((span.offset + span.length - 1) // block_tokens, full - 1)
        for block in range(first, last + 1):
            relative = span.offset - block * block_tokens
            parts.setdefault(block, []).extend(
                (data, relative.to_bytes(8, "little", signed=True))
            )
    return [(block, kvpool.combine_extra(p)) for block, p in sorted(parts.items())]


__all__ = ["MediaSpan", "adapter_id", "block_extras", "tenant_bytes"]
