"""Tensor-parallel sharded loads.

The transfer engine splits a load of a replicated group across the ``ranks``
ranks of a replica: each rank stages its shard of the slots into a device
gather area, the adapter all-gathers the areas over NVLink, and every rank
scatters the gathered slots into its KV cache. The engine knows nothing about
the collective library; the adapter supplies it through ``CollectiveHook``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from kvpool._native import CudaError, Staged, TransferEngine, shard_range


@runtime_checkable
class CollectiveHook(Protocol):
    """All-gather over the replica's tensor-parallel group."""

    @property
    def rank(self) -> int: ...

    @property
    def world_size(self) -> int: ...

    def all_gather(self, staged: Staged, stream: int) -> None:
        """In-place all-gather of ``staged``'s gather area on ``stream``.

        Every rank's shard is at ``rank * staged.shard_bytes`` (its own one at
        ``staged.shard_offset``); afterwards every rank's area holds all
        shards. The call only enqueues work on ``stream``; it must not wait.
        """
        ...


def load_sharded(
    engine: TransferEngine,
    hook: CollectiveHook,
    group: int,
    epoch: int,
    slots: Sequence[int],
    gpu_blocks: Sequence[int],
    stream: int,
    *,
    expedited: bool = True,
) -> int:
    """Loads ``slots`` into ``gpu_blocks`` with each rank reading 1/ranks of
    the host data: stage this rank's shard, wait for it, all-gather on
    ``stream``, then scatter everything after ``stream`` (0 is the legacy
    default stream). Returns the scatter job; the staging area is released
    when it completes.

    Every rank of the group must call it with the same ``slots`` and
    ``gpu_blocks`` order. A hook of world size 1 loads directly.

    The call blocks on the stage, so by default every transfer is submitted
    ``expedited`` and does not queue behind normal loads and stores.
    """
    total = len(slots)
    if hook.world_size <= 1:
        return engine.load(group, epoch, slots, gpu_blocks, after_stream=stream, expedited=expedited)
    start, end = shard_range(total, hook.world_size, hook.rank)
    staged = engine.stage(group, epoch, slots[start:end], total, after_stream=stream, expedited=expedited)
    try:
        done = engine.wait([staged.job])
        if not done:
            raise CudaError(f"staging job {staged.job} did not complete")
        if not done[0].ok:
            raise CudaError(f"staging job {staged.job} failed: {done[0].error}")
        hook.all_gather(staged, stream)
    except BaseException:
        engine.release_staging(staged.id)
        raise
    return engine.scatter(
        group,
        staged.gather_ptr,
        staged.gather_bytes,
        total,
        gpu_blocks,
        after_stream=stream,
        release=staged.id,
        expedited=expedited,
    )
