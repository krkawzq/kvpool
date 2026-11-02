"""Block-key rule shared by replicas and routers.

A KV cache group stores one daemon block per chunk of `tokens_per_chunk`
tokens. Its keys are the kvpool chain over the request's token ids in chunks
of that size, in a namespace that mixes the model/layout fingerprint, the
tenant salt and the group id. Groups need separate namespaces because every
group stores its own row for the same token span, and groups with equal chunk
sizes would otherwise produce equal keys.
"""

from __future__ import annotations

from collections.abc import Sequence

import kvpool_native

ZERO_KEY = bytes(16)


def request_salt(cache_salt: str | None, lora_name: str | None = None, lora_path: str | None = None) -> bytes:
    """Tenant salt of a request: everything besides token ids that vLLM mixes
    into its block hashes for text-only prompts."""
    salt = (cache_salt or "").encode()
    if lora_name is not None:
        salt += b"\x00lora:" + lora_name.encode() + b"\x00" + (lora_path or "").encode()
    return salt


def group_namespace(fingerprint: int, salt: bytes, group_id: int) -> int:
    return kvpool_native.namespace(fingerprint, salt + b"\x00kvgroup:" + str(group_id).encode())


def group_keys(fingerprint: int, salt: bytes, group_id: int, tokens: Sequence[int], tokens_per_chunk: int) -> bytes:
    """Keys of every full chunk of `tokens` for one group, concatenated."""
    ns = group_namespace(fingerprint, salt, group_id)
    return kvpool_native.chain_keys(ns, list(tokens), tokens_per_chunk)
