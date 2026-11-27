"""Mock engine adapter for end-to-end tests (package I).

It plays the role an engine adapter plays in production, using only the
public `kvpool` API: a scheduler side driving a `CacheSession`, a worker side
moving bytes between a CPU "GPU cache" and the host pool, and a frontend side
using a `RouterClient`. Nothing here may import an inference backend.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import kvpool


@dataclass
class MockGpuCache:
    """Paged KV cache in host memory: `num_blocks` blocks per tensor."""

    num_blocks: int
    page_bytes: Sequence[int]
    data: list[bytearray] = field(default_factory=list)

    def layout(self, group_id: int, blocks_per_slot: int) -> kvpool.KvLayout:
        """A `KvLayout` describing `data` (device -1: host memory)."""
        raise NotImplementedError("package I")


class MockTransfer:
    """CPU stand-in for `TransferEngine` with the same job semantics."""

    def __init__(self, pool: kvpool.PoolHandle, gpu: MockGpuCache, group: int, blocks_per_slot: int) -> None:
        raise NotImplementedError("package I")

    def load(self, epoch: int, slots: Sequence[int], gpu_blocks: Sequence[int]) -> int:
        raise NotImplementedError("package I")

    def store(self, epoch: int, gpu_blocks: Sequence[int], slots: Sequence[int]) -> int:
        raise NotImplementedError("package I")

    def poll(self) -> list[tuple[int, bool]]:
        raise NotImplementedError("package I")


class MockEngine:
    """One replica: scheduler session, worker session, transfers, reports."""

    def __init__(self, socket: str, schema: kvpool.Schema, replica: kvpool.ReplicaSpec, gpu: MockGpuCache) -> None:
        raise NotImplementedError("package I")

    def step(self, requests: Sequence[tuple[str, Sequence[int]]]) -> dict[str, int]:
        """One scheduling step: query, acquire, load, compute (fill blocks
        deterministically from token ids), store, commit, report, flush.
        Returns the reused tokens per request id."""
        raise NotImplementedError("package I")

    def close(self) -> None:
        raise NotImplementedError("package I")
