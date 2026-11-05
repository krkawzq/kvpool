"""KvPoolSpec selection and startup checks against a real daemon. Only the
CUDA-specific worker construction is stubbed."""

from types import SimpleNamespace

import pytest
import torch

from conftest import DATA_BYTES, FINGERPRINT, SLOT_BYTES
import kvpool_vllm.spec as spec_module
from kvpool_vllm.manager import KvPoolManager
from kvpool_vllm.spec import KvPoolSpec
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingGroupConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)
from vllm.v1.kv_offload.factory import OffloadingSpecFactory
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    CanonicalKVCacheRef,
    CanonicalKVCacheTensor,
    GPULoadStoreSpec,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec


def make_config(socket, fingerprint=FINGERPRINT, replicated=True, rank=0, world_size=4):
    return OffloadingConfig(
        groups=(
            OffloadingGroupConfig(tokens_per_block=64, layer_names=("full",), group_id=0),
            OffloadingGroupConfig(tokens_per_block=32, layer_names=("swa",), group_id=1, sliding_window_size_in_chunks=4),
        ),
        worker_kv_bytes_per_block=DATA_BYTES,
        enable_kv_cache_events=False,
        extra_config={
            "spec_name": "KvPoolSpec",
            "spec_module_path": "kvpool_vllm.spec",
            "kvpool_socket": socket,
            "kvpool_fingerprint": f"{fingerprint:x}",
            "blocks_per_chunk": 1,
        },
        engine_id="test-engine",
        model=OffloadingModelConfig(name="test", dtype="fp8_ds_mla"),
        cache=OffloadingCacheConfig(tokens_per_hash=32, blocks_per_chunk=1),
        parallel=OffloadingParallelConfig(
            rank=rank,
            world_size=world_size,
            tp_size=world_size,
            pp_size=1,
            pcp_size=1,
            dcp_size=1,
            data_parallel_index=0,
            data_parallel_size=1,
            data_parallel_rank_local=None,
            is_parallelism_agnostic=False,
        ),
        replicated_layout=replicated,
    )


def test_factory_selects_spec_and_manager_uses_group_layouts(start_daemon):
    d = start_daemon(host_slots=8)
    spec = OffloadingSpecFactory.create_spec(make_config(d.socket))
    assert isinstance(spec, KvPoolSpec) and spec.replicated_layout
    manager = spec.get_manager()
    assert isinstance(manager, KvPoolManager)
    assert {g: (l.tokens_per_chunk, l.prefix_lookup) for g, l in manager._groups.items()} == {0: (64, True), 1: (32, False)}
    manager.shutdown()


def test_startup_rejects_a_daemon_for_another_model_or_layout(start_daemon):
    d = start_daemon(host_slots=8)
    with pytest.raises(ValueError, match="fingerprint"):
        KvPoolSpec(make_config(d.socket, fingerprint=FINGERPRINT + 1))
    # Without the replicated layout every rank stores its own copy, which
    # does not fit a single-copy slot.
    with pytest.raises(ValueError, match=f"--data-bytes {4 * DATA_BYTES}"):
        KvPoolSpec(make_config(d.socket, replicated=False))


def test_every_rank_maps_the_pool_at_the_single_copy(start_daemon, monkeypatch):
    d = start_daemon(host_slots=8)
    built = []
    monkeypatch.setattr(spec_module, "current_platform", SimpleNamespace(is_cuda_alike=lambda: True, is_rocm=lambda: False))
    monkeypatch.setattr(spec_module, "CPUOffloadingWorker", lambda **kw: built.append(kw) or kw)
    spec = KvPoolSpec(make_config(d.socket, rank=2))
    spec.get_worker(kv_caches=None)
    (kw,) = built
    region = kw["mmap_region"]
    assert kw["num_cpu_chunks"] == 8 and kw["blocks_per_chunk"] == 1
    assert (region.num_chunks, region._row_stride, region.rank, region.cpu_page_size) == (8, SLOT_BYTES, 0, DATA_BYTES)
    region.cleanup()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("expedited", [False, True])
def test_pageable_pool_roundtrip(start_daemon, expedited):
    """Real daemon slots retain GPU bytes through both load queues without
    registering the shared pool in CUDA."""
    d = start_daemon(host_slots=8)
    spec = KvPoolSpec(make_config(d.socket))
    expected = torch.arange(4 * DATA_BYTES, device="cuda").to(torch.int8).view(4, DATA_BYTES)
    data = expected.clone()
    caches = CanonicalKVCaches(
        tensors=[CanonicalKVCacheTensor(data, DATA_BYTES)],
        group_data_refs=[[CanonicalKVCacheRef(0, DATA_BYTES)]],
    )
    worker = spec.get_worker(caches)
    gpu = GPULoadStoreSpec([0, 1, 2, 3], group_sizes=(4,), block_indices=(0,))
    cpu = CPULoadStoreSpec([1, 3, 5, 7])
    try:
        assert not worker._mmap_region.is_pinned
        assert worker.submit_store(1, gpu, cpu)
        worker.wait({1})
        assert [(r.job_id, r.success) for r in worker.get_finished()] == [(1, True)]
        data.zero_()
        assert worker.submit_load(2, cpu, gpu, expedited=expedited)
        worker.wait({2})
        assert [(r.job_id, r.success) for r in worker.get_finished()] == [(2, True)]
        assert torch.equal(data, expected)
    finally:
        worker.shutdown()
