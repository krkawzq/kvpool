"""The load/store spec the manager hands to workers."""

from __future__ import annotations

from vllm.v1.kv_offload.base import LoadStoreSpec


class KvPoolSlots(LoadStoreSpec):
    """Pool slots per group, in the order of the group's GPU blocks.

    ``valid`` is false when the manager could not pin every block of a load
    (a lease ended between lookup and load); workers fail such a job so the
    scheduler recomputes the request instead of reading unpinned slots.
    """

    __slots__ = ("epoch", "slots", "valid")

    def __init__(self, epoch: int, slots: dict[int, list[int]], valid: bool = True):
        self.epoch = epoch
        self.slots = slots
        self.valid = valid

    def __getstate__(self) -> tuple[int, dict[int, list[int]], bool]:
        return self.epoch, self.slots, self.valid

    def __setstate__(self, state: tuple[int, dict[int, list[int]], bool]) -> None:
        self.epoch, self.slots, self.valid = state

    def __repr__(self) -> str:
        n = sum(len(s) for s in self.slots.values())
        return f"KvPoolSlots(epoch={self.epoch}, groups={sorted(self.slots)}, slots={n}, valid={self.valid})"
