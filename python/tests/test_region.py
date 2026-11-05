"""The worker-side region maps the daemon's pool so that vLLM's CPU worker
views address daemon slots. CUDA host registration is replaced by a recorder."""


import torch

from conftest import DATA_BYTES, SLOT_BYTES, keys_of, map_pool, pattern, read_slot, write_slot
from kvpool_vllm.region import KvPoolRegion
from vllm.v1.kv_offload.cpu import gpu_worker, shared_offload_region


def _region(client, rank=0, cpu_page_size=DATA_BYTES):
    info = client.info
    return KvPoolRegion(client.take_pool_fds(), info.nslots, info.slot_bytes, info.segment_slots, cpu_page_size, rank)


def test_worker_view_rows_are_daemon_slots(start_daemon):
    d = start_daemon(host_slots=16)
    with d.client("raw") as raw, d.client("worker") as worker:
        pool = map_pool(raw)
        region = _region(worker)
        view = region.create_next_worker_view(DATA_BYTES)
        assert view.shape == (16, DATA_BYTES) and view.stride() == (SLOT_BYTES, 1)

        # A block published through the daemon reads back through the view.
        k = keys_of(2, "region")
        slots, _ = raw.store(b"".join(k), bytes(32))
        write_slot(pool, slots[0], pattern(k[0]))
        raw.commit(k[0])
        assert bytes(view[slots[0]].numpy()) == pattern(k[0])

        # A worker's copy into the view lands in the daemon slot.
        view[slots[1]].copy_(torch.frombuffer(bytearray(pattern(k[1])), dtype=torch.int8))
        raw.commit(k[1])
        assert read_slot(pool, slots[1]) == pattern(k[1])
        del view
        region.cleanup()
        pool.close()


def test_per_rank_views_start_at_the_rank_offset(start_daemon):
    d = start_daemon(host_slots=4)
    with d.client() as c:
        region = _region(c, rank=1, cpu_page_size=DATA_BYTES // 2)
        view = region.create_next_worker_view(DATA_BYTES // 2)
        assert view.storage_offset() == DATA_BYTES // 2
        del view
        region.cleanup()


def test_pinning_registers_the_whole_pool_and_cleanup_unregisters(start_daemon, monkeypatch):
    d = start_daemon(host_slots=16)
    registered, unregistered = [], []
    monkeypatch.setattr(gpu_worker, "host_register", lambda ptr, n: registered.append((ptr, n)) or True)
    monkeypatch.setattr(shared_offload_region, "host_unregister", unregistered.append)
    with d.client() as c:
        region = _region(c)
        base = region._base.data_ptr()
        gpu_worker.pin_mmap_region(region, worker_slot_only=True)
        assert region.is_pinned
        # The per-row header gap is too small to skip, so the pool is
        # registered as one contiguous range.
        assert registered == [(base, 16 * SLOT_BYTES)]
        region.cleanup()
        assert unregistered == [base]


def test_segments_map_back_to_back_into_one_region(start_daemon):
    # Over 2 GiB, so the daemon splits the pool into two memfds.
    d = start_daemon(host_slots=20_000)
    with d.client("a") as a, d.client("b") as b:
        assert 0 < a.info.segment_slots < a.info.nslots
        first, second = _region(a), _region(b)
        writer = first.create_next_worker_view(DATA_BYTES)
        reader = second.create_next_worker_view(DATA_BYTES)
        k = keys_of(3, "segments")
        boundary = a.info.segment_slots
        for slot, key in zip([0, boundary - 1, boundary], k):
            writer[slot].copy_(torch.frombuffer(bytearray(pattern(key)), dtype=torch.int8))
        for slot, key in zip([0, boundary - 1, boundary], k):
            assert bytes(reader[slot].numpy()) == pattern(key)
        del writer, reader
        first.cleanup()
        second.cleanup()
