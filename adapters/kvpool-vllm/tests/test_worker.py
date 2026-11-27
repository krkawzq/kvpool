"""KvPoolWorker's job bookkeeping and sharded paths, with a stand-in engine
and collective (the real engine needs a GPU; see gpu/tp_shard_check.py)."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import time

import numpy as np
import pytest

import kvpool
from conftest import GROUP, SLOT_BYTES, offloading_config
from kvpool_vllm.config import Settings, pool_groups
from kvpool_vllm.spec_types import KvPoolSlots
from kvpool_vllm.worker import KvPoolWorker, group_blocks
from vllm.v1.kv_offload.base import DevicePointers

BASE = 1 << 40
STRIDE = 1 << 20


def pointers(blocks: list[int]) -> DevicePointers:
    return DevicePointers(
        ptrs=np.array([BASE + b * STRIDE for b in blocks], dtype=np.uint64),
        sizes=np.full(len(blocks), SLOT_BYTES, dtype=np.uint64),
        group_block_counts=(len(blocks),),
        group_data_ref_counts=(1,),
        block_indices=(0,),
    )


@dataclass
class Result:
    job: int
    ok: bool = True
    error: str | None = None
    bytes: int = 1
    elapsed_us: int = 5


@dataclass
class Staged:
    id: int
    job: int
    shard_offset: int = 0
    shard_bytes: int = 0
    gather_ptr: int = 0x1000
    gather_bytes: int = 0


@dataclass
class FakeEngine:
    epoch: int = 1
    stage_fails: bool = False
    exhausted: int = 0
    calls: list[tuple[str, Any]] = field(default_factory=list)
    done: list[Result] = field(default_factory=list)
    next_job: int = 100
    released: list[int] = field(default_factory=list)

    def _job(self, ok: bool = True) -> int:
        self.next_job += 1
        self.done.append(Result(self.next_job, ok))
        return self.next_job

    def _check(self, epoch: int) -> None:
        if epoch != self.epoch:
            raise kvpool.EpochChanged(f"engine {self.epoch}, request {epoch}")

    def load(self, group: int, epoch: int, slots: list[int], blocks: list[int], *, after_stream: int | None = None, expedited: bool = False) -> int:
        self._check(epoch)
        if self.exhausted:
            self.exhausted -= 1
            err = kvpool.CudaError("staging exhausted")
            err.code = 107
            raise err
        self.calls.append(("load", (list(slots), list(blocks), after_stream, expedited)))
        return self._job()

    def store(self, group: int, epoch: int, blocks: list[int], slots: list[int], *, after_stream: int | None = None) -> int:
        self._check(epoch)
        self.calls.append(("store", (list(blocks), list(slots), after_stream)))
        return self._job()

    def stage(self, group: int, epoch: int, slots: list[int], total: int, *, after_stream: int | None = None, expedited: bool = False) -> Staged:
        self._check(epoch)
        self.calls.append(("stage", (list(slots), total, after_stream)))
        jid = self._job(ok=not self.stage_fails)
        return Staged(id=jid + 1000, job=jid)

    def scatter(
        self, group: int, ptr: int, nbytes: int, total: int, blocks: list[int], *, after_stream: int | None = None, release: int | None = None, expedited: bool = False
    ) -> int:
        self.calls.append(("scatter", (total, list(blocks), after_stream, release)))
        return self._job()

    def remap(self, pool: Any) -> None:
        self.calls.append(("remap", pool.epoch))
        self.epoch = pool.epoch

    def release_staging(self, sid: int) -> None:
        self.released.append(sid)

    def wait(self, jobs: list[int], timeout_ms: float | None = None) -> list[Result]:
        out = [r for r in self.done if r.job in jobs]
        self.done = [r for r in self.done if r.job not in jobs]
        return out

    def stats(self) -> dict[str, float]:
        return {
            'kvpool_transfer_bytes_total{dir="h2d"}': 1000.0,
            'kvpool_transfer_busy_seconds_total{dir="h2d"}': 0.5,
            'kvpool_transfer_jobs_total{dir="d2h"}': 3.0,
            'kvpool_transfer_jobs_failed_total{kind="load",reason="epoch"}': 2.0,
        }

    def poll(self) -> list[Result]:
        out, self.done = self.done, []
        return out


@dataclass
class FakeCollective:
    rank: int
    world_size: int
    peer_fails: bool = False
    gathered: list[int] = field(default_factory=list)

    def all_gather(self, staged: Any, stream: int) -> None:
        self.gathered.append(stream)

    def agree(self, oks: list[bool]) -> list[bool]:
        return [ok and not self.peer_fails for ok in oks]


class Stream(SimpleNamespace):
    def wait_stream(self, other: Any) -> None:
        self.waited = other


class StubWorker(KvPoolWorker):
    compute = 11

    def _compute_stream(self) -> Any:
        return Stream(cuda_stream=self.compute)



class Session(SimpleNamespace):
    """A worker session whose pool epoch a test moves (daemon restart)."""

    def pool(self) -> Any:
        return SimpleNamespace(epoch=self.epoch) if self.epoch else None

    def close(self) -> None:
        pass


def make_worker(rank: int = 1, world: int = 4, collective: FakeCollective | None = None, **extra: Any) -> tuple[StubWorker, FakeEngine]:
    settings = Settings.from_extra({"kvpool_socket": "/s", "kvpool_fingerprint": "1", **extra})
    groups = pool_groups(offloading_config(tp=world), settings)
    session = Session(epoch=0, state="connected")
    w = StubWorker(session, None, [(BASE, STRIDE)], groups, settings, rank=rank, world_size=world, device=None, collective=collective)  # type: ignore[arg-type]
    eng = FakeEngine()
    w._engine = eng  # type: ignore[assignment]
    session.epoch = eng.epoch
    return w, eng


def spec(slots: list[int], epoch: int = 1, valid: bool = True) -> KvPoolSlots:
    return KvPoolSlots(epoch, {GROUP: slots}, valid)


def test_pointers_map_back_to_blocks() -> None:
    assert list(group_blocks(pointers([7, 3, 9]), [(BASE, STRIDE)])) == [(0, 0, [7, 3, 9])]


def test_store_writes_only_this_ranks_shard() -> None:
    w, eng = make_worker(rank=1, world=4)
    w.submit_store(5, pointers(list(range(10))), spec(list(range(100, 110))))
    # shard_range(10, 4, 1) == (3, 6)
    assert eng.calls == [("store", ([3, 4, 5], [103, 104, 105], 11))]
    (r,) = w.get_finished()
    assert (r.job_id, r.success) == (5, True)


def test_unsharded_load_and_failures() -> None:
    w, eng = make_worker(rank=0, world=4, kvpool_sharded_loads=False)
    w.submit_load(1, spec([4, 5]), pointers([8, 9]))
    w.submit_load(2, spec([4, 5], valid=False), pointers([8, 9]))
    w.submit_load(3, spec([4], epoch=9), pointers([8]))
    w.submit_load(4, spec([4, 5]), pointers([8]))
    assert eng.calls == [("load", ([4, 5], [8, 9], 11, False))]
    results = {r.job_id: r.success for r in w.get_finished()}
    assert results == {1: True, 2: False, 3: False, 4: False}


def test_sharded_load_stages_then_gathers_at_the_step_boundary() -> None:
    hook = FakeCollective(rank=2, world_size=4)
    w, eng = make_worker(rank=2, world=4, collective=hook)
    w.submit_load(7, spec(list(range(10))), pointers(list(range(50, 60))))
    # shard_range(10, 4, 2) == (6, 8)
    assert eng.calls == [("stage", ([6, 7], 10, None))]
    assert hook.gathered == []
    (r,) = w.get_finished()
    # Gathered on the compute stream, where the model's TP collectives run.
    assert r.success and hook.gathered == [11]
    assert eng.calls[1] == ("scatter", (10, list(range(50, 60)), 11, 1101))


def test_the_legacy_default_stream_is_a_dependency_and_staging_has_none() -> None:
    hook = FakeCollective(rank=0, world_size=4)
    w, eng = make_worker(rank=0, world=4, collective=hook)
    w.compute = 0
    w.submit_store(1, pointers([1, 2, 3, 4]), spec([5, 6, 7, 8]))
    w.submit_load(2, spec([1, 2, 3, 4]), pointers([5, 6, 7, 8]))
    w.get_finished()
    assert eng.calls[0] == ("store", ([1], [5], 0))
    # Staging reads host memory only: no stream to follow.
    assert eng.calls[1] == ("stage", ([1], 4, None))
    assert hook.gathered == [0]
    assert eng.calls[-1][0] == "scatter" and eng.calls[-1][1][2] == 0


def test_sharded_load_falls_back_when_any_rank_failed_to_stage() -> None:
    hook = FakeCollective(rank=0, world_size=4, peer_fails=True)
    w, eng = make_worker(rank=0, world=4, collective=hook)
    w.submit_load(7, spec([1, 2, 3, 4]), pointers([5, 6, 7, 8]), expedited=True)
    # Expedited: completed within the call, as a full load on every rank.
    assert hook.gathered == []
    assert eng.calls[1] == ("load", ([1, 2, 3, 4], [5, 6, 7, 8], 11, True))
    assert eng.released == [1101]
    w.wait({7})
    (r,) = w.get_finished()
    assert r.success


def test_long_sharded_loads_are_cut_into_segments() -> None:
    hook = FakeCollective(rank=0, world_size=4)
    w, eng = make_worker(rank=0, world=4, collective=hook, kvpool_gpu_staging_mib=128, kvpool_staging_mib=64)
    seg = w._segment_slots[GROUP]
    n = 2 * seg + 3
    w.submit_load(1, spec(list(range(n))), pointers(list(range(n))))
    def stages() -> list[int]:
        return [c[1][1] for c in eng.calls if c[0] == "stage"]

    # Two gather areas fit: two segments stage at submit, the third once the
    # first two have scattered.
    assert stages() == [seg, seg]
    assert w.get_finished() == []
    assert stages() == [seg, seg, 3] and len(hook.gathered) == 2
    (r,) = w.get_finished()
    assert r.success and len(hook.gathered) == 3


def test_waiting_drains_every_segment() -> None:
    hook = FakeCollective(rank=0, world_size=4)
    w, eng = make_worker(rank=0, world=4, collective=hook, kvpool_gpu_staging_mib=128, kvpool_staging_mib=64)
    n = 5 * w._segment_slots[GROUP]
    w.submit_load(1, spec(list(range(n))), pointers(list(range(n))))
    w.wait({1})
    assert len(hook.gathered) == 5
    (r,) = w.get_finished()
    assert r.success


def test_exhausted_staging_is_retried() -> None:
    w, eng = make_worker(rank=0, world=1)
    eng.exhausted = 1
    w.submit_load(3, spec([1]), pointers([2]))
    assert eng.calls == []
    (r,) = w.get_finished()
    assert r.job_id == 3 and r.success and eng.calls[0][0] == "load"


@pytest.mark.parametrize("world", [1, 4])
def test_wait_collects_results_for_get_finished(world: int) -> None:
    w, eng = make_worker(rank=0, world=world, kvpool_sharded_loads=False)
    w.submit_load(9, spec([1, 2]), pointers([3, 4]), expedited=True)
    w.wait({9})
    assert [r.job_id for r in w.get_finished()] == [9]


def test_new_pool_epoch_remaps_and_old_slots_are_refused() -> None:
    hook = FakeCollective(rank=0, world_size=4)
    w, eng = make_worker(rank=0, world=4, collective=hook)
    w._session.epoch = 2  # the daemon restarted; the session has the new pool
    w.submit_store(1, pointers([1, 2, 3, 4]), spec([5, 6, 7, 8], epoch=2))
    assert eng.calls[0] == ("remap", 2) and eng.epoch == 2
    # Jobs naming the old epoch fail on every rank, sharded loads included.
    w.submit_load(2, spec([5, 6, 7, 8], epoch=1), pointers([9, 10, 11, 12]))
    w.submit_store(3, pointers([1]), spec([5], epoch=1))
    results = {r.job_id: r.success for r in w.get_finished()}
    assert results == {1: True, 2: False, 3: False}
    assert hook.gathered == []


def test_a_job_the_engine_reports_failed_fails() -> None:
    w, eng = make_worker(rank=0, world=1)
    w.submit_load(4, spec([1, 2]), pointers([3, 4]))
    eng.done[0].ok = False  # e.g. EpochChanged for a job in flight at a remap
    (r,) = w.get_finished()
    assert (r.job_id, r.success) == (4, False)


def test_backend_stats_are_the_engine_transfer_counters() -> None:
    w, _ = make_worker(rank=0, world=1)
    stats = w.get_backend_stats()
    assert stats is not None
    assert (stats["h2d_bytes"], stats["h2d_busy_us"], stats["d2h_jobs"], stats["h2d_failures"], stats["d2h_failures"]) == (1000.0, 5e5, 3.0, 2.0, 0.0)
    assert stats["d2h_bytes"] == 0.0


def test_a_store_of_an_epoch_the_worker_reconnects_to_waits_for_it() -> None:
    w, eng = make_worker(rank=0, world=1)
    # The scheduler reconnected to the restarted daemon; this worker's
    # session has not yet.
    w._session.state = "detached"
    w.submit_store(1, pointers([1, 2]), spec([5, 6], epoch=2))
    w.submit_load(2, spec([7], epoch=2), pointers([3]))
    assert eng.calls == [] and w.get_finished() == []
    w._session.epoch, w._session.state = 2, "connected"
    results = {r.job_id: r.success for r in w.get_finished()}
    assert eng.calls[0] == ("remap", 2)
    assert [c[0] for c in eng.calls[1:]] == ["store", "load"]
    results.update({r.job_id: r.success for r in w.get_finished()})
    assert results == {1: True, 2: True}


def test_a_waiting_store_fails_after_epoch_wait_ms() -> None:
    w, eng = make_worker(rank=0, world=1, kvpool_epoch_wait_ms=5)
    w._session.state = "detached"
    w.submit_store(1, pointers([1]), spec([5], epoch=2))
    time.sleep(0.02)
    (r,) = w.get_finished()
    assert (r.job_id, r.success) == (1, False) and eng.calls == []


def test_a_sharded_load_reports_its_whole_transfer_time() -> None:
    hook = FakeCollective(rank=0, world_size=4)
    w, eng = make_worker(rank=0, world=4, collective=hook)
    w.submit_load(7, spec(list(range(8))), pointers(list(range(8))))
    time.sleep(0.02)
    # Stage at submission, all-gather and scatter now: the time covers all.
    (r,) = w.get_finished()
    assert r.success and r.transfer_time is not None and r.transfer_time >= 0.02
