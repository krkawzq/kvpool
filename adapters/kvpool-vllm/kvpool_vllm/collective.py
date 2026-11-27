"""Tensor-parallel collectives for sharded loads.

``TpCollective`` implements ``kvpool.CollectiveHook`` over vLLM's
tensor-parallel group: the in-place all-gather of staged gather areas, and a
CPU (gloo) all-reduce agreeing on each segment's outcome, so every rank takes
the same path even when one rank's staging failed.

The all-gather is enqueued on the stream the caller names, which the worker
makes vLLM's compute stream. It goes through the communicator the model's own
TP all-gathers use (vLLM's PyNccl) when there is one, else through the
group's torch NCCL process group. Either way it is ordered on one stream
with the model's collectives, so every rank runs all of them in the same
order; two communicators issuing on concurrent streams could interleave
differently per rank and deadlock.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.distributed as dist


class TpCollective:
    def __init__(
        self,
        rank: int,
        world_size: int,
        device_group: Any,
        cpu_group: Any,
        device: torch.device,
        pynccl: Any = None,
    ):
        self._rank = rank
        self._world = world_size
        self._device_group = device_group
        self._cpu_group = cpu_group
        self._device = device
        self._pynccl = pynccl

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world

    def all_gather(self, staged: Any, stream: int) -> None:
        """In place on ``stream``: every rank's shard sits at ``rank *
        shard_bytes`` of the gather area; the call only enqueues work."""
        area = torch.as_tensor(staged, device=self._device)
        mine = area[staged.shard_offset : staged.shard_offset + staged.shard_bytes]
        s: torch.cuda.Stream
        if stream:
            s = torch.cuda.ExternalStream(stream, device=self._device)  # type: ignore[no-untyped-call]
        else:
            s = torch.cuda.default_stream(self._device)
        pynccl = self._pynccl
        if pynccl is not None and not getattr(pynccl, "disabled", True):
            pynccl.all_gather(area, mine, stream=s)
            return
        with torch.cuda.stream(s):
            dist.all_gather_into_tensor(area, mine, group=self._device_group)

    def agree(self, oks: Sequence[bool]) -> list[bool]:
        """Element-wise AND of ``oks`` over the group (blocking, CPU)."""
        if self._world <= 1 or not oks:
            return list(oks)
        t = torch.tensor([1 if ok else 0 for ok in oks], dtype=torch.uint8)
        dist.all_reduce(t, op=dist.ReduceOp.MIN, group=self._cpu_group)
        return [bool(v) for v in t.tolist()]


def vllm_tp_collective(device: torch.device) -> TpCollective | None:
    """The collective of this worker's vLLM tensor-parallel group, or None
    without one (world size 1 or no initialized group)."""
    try:
        from vllm.distributed.parallel_state import get_tp_group
    except ImportError:
        return None
    try:
        tp = get_tp_group()
    except (AssertionError, RuntimeError):
        return None
    if tp.world_size <= 1:
        return None
    pynccl = getattr(getattr(tp, "device_communicator", None), "pynccl_comm", None)
    return TpCollective(tp.rank_in_group, tp.world_size, tp.device_group, tp.cpu_group, device, pynccl)
