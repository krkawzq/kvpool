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
        job = eng.load(8, 1, [0], [3])
        assert [r.ok for r in eng.wait([job])] == [True]
        job = eng.store(8, 1, [3], [1])
        assert [r.ok for r in eng.wait([job])] == [True]
        assert ctypes.string_at(pool.slot_addr(8, 1), 4) == b"3333"
        with pytest.raises(kvpool.EpochChanged):
            eng.load(8, 2, [0], [3])
        assert eng.stats()["kvpool_transfer_bytes_total{dir=\"h2d\"}"] >= 4096
        eng.shutdown()
