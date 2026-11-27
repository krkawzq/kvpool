"""``load_sharded`` drives the engine and the hook in the documented order;
exercised with stand-ins (the real engine needs a GPU)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import pytest

import kvpool
from kvpool.collective import load_sharded


@dataclass
class FakeStaged:
    id: int = 41
    job: int = 7
    gather_ptr: int = 0x1000
    gather_bytes: int = 4096
    shard_offset: int = 0
    shard_bytes: int = 1024
    shard_slots: int = 1


@dataclass
class FakeResult:
    job: int
    ok: bool = True
    error: str | None = None


@dataclass
class FakeEngine:
    stage_ok: bool = True
    calls: list[tuple[str, Any]] = field(default_factory=list)

    def load(self, group: int, epoch: int, slots: Sequence[int], gpu_blocks: Sequence[int], *, after_stream: int | None = None, expedited: bool = False) -> int:
        self.calls.append(("load", (list(slots), expedited)))
        return 1

    def stage(self, group: int, epoch: int, slots: Sequence[int], total_slots: int, *, after_stream: int | None = None, expedited: bool = False) -> FakeStaged:
        self.calls.append(("stage", (list(slots), total_slots, after_stream, expedited)))
        return FakeStaged()

    def wait(self, jobs: Sequence[int], timeout_ms: float | None = None) -> list[FakeResult]:
        self.calls.append(("wait", list(jobs)))
        return [FakeResult(j, self.stage_ok, None if self.stage_ok else "boom") for j in jobs]

    def scatter(
        self, group: int, ptr: int, nbytes: int, total: int, gpu_blocks: Sequence[int], *, after_stream: int | None = None, release: int | None = None, expedited: bool = False
    ) -> int:
        self.calls.append(("scatter", (ptr, total, list(gpu_blocks), after_stream, release, expedited)))
        return 99

    def release_staging(self, staging: int) -> None:
        self.calls.append(("release", staging))


@dataclass
class FakeHook:
    rank: int
    world_size: int
    gathered: list[int] = field(default_factory=list)

    def all_gather(self, staged: Any, stream: int) -> None:
        self.gathered.append(stream)


def test_rank_stages_its_shard_then_scatters_everything() -> None:
    eng, hook = FakeEngine(), FakeHook(rank=1, world_size=4)
    assert isinstance(hook, kvpool.CollectiveHook)
    job = load_sharded(eng, hook, 8, 3, list(range(10)), list(range(100, 110)), stream=5)  # type: ignore[arg-type]
    assert job == 99
    assert eng.calls == [
        ("stage", ([3, 4, 5], 10, 5, True)),
        ("wait", [7]),
        ("scatter", (0x1000, 10, list(range(100, 110)), 5, 41, True)),
    ]
    assert hook.gathered == [5]


def test_failed_stage_releases_the_area() -> None:
    eng, hook = FakeEngine(stage_ok=False), FakeHook(rank=0, world_size=2)
    with pytest.raises(kvpool.CudaError):
        load_sharded(eng, hook, 8, 3, [1, 2], [10, 11], stream=0)  # type: ignore[arg-type]
    assert eng.calls[-1] == ("release", 41)
    assert hook.gathered == []


def test_single_rank_loads_directly() -> None:
    eng = FakeEngine()
    assert load_sharded(eng, FakeHook(rank=0, world_size=1), 8, 3, [1, 2], [10, 11], stream=0) == 1  # type: ignore[arg-type]
    assert eng.calls == [("load", ([1, 2], True))]


def test_sharded_loads_can_be_normal_priority() -> None:
    eng = FakeEngine()
    load_sharded(eng, FakeHook(rank=0, world_size=2), 8, 3, [1, 2], [10, 11], stream=0, expedited=False)  # type: ignore[arg-type]
    assert [c[1][-1] for c in eng.calls if c[0] in ("stage", "scatter")] == [False, False]
