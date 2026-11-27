"""TransferEngine through the bindings. Needs the kvpool-cuda implementation
and a GPU; enabled with KVPOOL_CUDA_TESTS=1."""

from __future__ import annotations

import os

import pytest

import kvpool
from conftest import FakeServer

pytestmark = pytest.mark.skipif(os.environ.get("KVPOOL_CUDA_TESTS") != "1", reason="needs a GPU and the kvpool-cuda implementation")


def test_engine_round_trip(daemon: FakeServer, schema: kvpool.Schema) -> None:
    import ctypes

    with kvpool.CacheSession.connect(daemon.endpoint, schema, role="worker") as s:
        pool = s.pool()
        assert pool is not None
        cudart = ctypes.CDLL("libcudart.so")
        ptr = ctypes.c_void_p()
        assert cudart.cudaMalloc(ctypes.byref(ptr), 16 * 4096) == 0
        layout = kvpool.KvLayout(0, [kvpool.GroupLayout(8, 1, [kvpool.TensorLayout(ptr.value or 0, 16, 4096, 4096)])])
        eng = kvpool.TransferEngine(pool, layout)
        assert eng.epoch == 1
        ctypes.memset(pool.slot_addr(8, 0), 0x33, 4096)
        # 0 is the legacy default stream, a dependency like any other.
        job = eng.load(8, 1, [0], [3], after_stream=0)
        assert [r.ok for r in eng.wait([job])] == [True]
        job = eng.store(8, 1, [3], [1])
        assert [r.ok for r in eng.wait([job])] == [True]
        assert ctypes.string_at(pool.slot_addr(8, 1), 4) == b"3333"
        with pytest.raises(kvpool.EpochChanged):
            eng.load(8, 2, [0], [3])
        stats = eng.stats()
        assert stats["kvpool_transfer_bytes_total{dir=\"h2d\"}"] >= 4096
        assert stats['kvpool_transfer_jobs_failed_total{kind="load",reason="epoch"}'] == 1
        assert stats['kvpool_transfer_job_seconds_count{kind="store"}'] == 1
        assert stats['kvpool_transfer_bandwidth_bytes_per_second_bucket{dir="d2h",le="+Inf"}'] == 1
        assert stats["kvpool_transfer_staging_exhausted_total"] == 0
        eng.shutdown()
        cudart.cudaFree(ptr)


def test_sharded_load_expedited(daemon: FakeServer, schema: kvpool.Schema) -> None:
    import ctypes

    with kvpool.CacheSession.connect(daemon.endpoint, schema, role="worker") as s:
        pool = s.pool()
        assert pool is not None
        cudart = ctypes.CDLL("libcudart.so")
        ptr = ctypes.c_void_p()
        assert cudart.cudaMalloc(ctypes.byref(ptr), 16 * 4096) == 0
        base = ptr.value or 0
        layout = kvpool.KvLayout(0, [kvpool.GroupLayout(8, 1, [kvpool.TensorLayout(base, 16, 4096, 4096)])])
        eng = kvpool.TransferEngine(pool, layout)
        for slot in (2, 3):
            ctypes.memset(pool.slot_addr(8, slot), 0x40 + slot, 4096)
        staged = eng.stage(8, 1, [2, 3], 2, expedited=True)
        assert [r.ok for r in eng.wait([staged.job])] == [True]
        job = eng.scatter(8, staged.gather_ptr, staged.gather_bytes, 2, [5, 6], release=staged.id, expedited=True)
        assert [r.ok for r in eng.wait([job])] == [True]
        back = ctypes.create_string_buffer(2 * 4096)
        assert cudart.cudaMemcpy(back, ctypes.c_void_p(base + 5 * 4096), 2 * 4096, 2) == 0
        assert back.raw[0] == 0x42 and back.raw[4096] == 0x43
        stats = eng.stats()
        assert stats['kvpool_transfer_job_seconds_count{kind="stage"}'] == 1
        assert stats['kvpool_transfer_job_seconds_count{kind="scatter"}'] == 1
        assert stats["kvpool_transfer_gpu_staging_in_use_bytes"] == 0
        eng.shutdown()
        cudart.cudaFree(ptr)
