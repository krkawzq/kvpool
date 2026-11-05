"""The worker-side region maps the daemon's pool so that vLLM's CPU worker
views address daemon slots. CUDA host registration is replaced by a recorder."""

import os
import subprocess
import sys

import pytest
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


def test_registration_guard_excludes_same_pool_but_not_other_pools(start_daemon):
    d, other = start_daemon(host_slots=4), start_daemon(host_slots=4)
    with d.client() as a, d.client() as b, other.client() as c:
        first, second, unrelated = _region(a), _region(b), _region(c)
    try:
        with first.registration_guard(), unrelated.registration_guard(timeout_s=0):
            with pytest.raises(TimeoutError, match="waiting to register"):
                with second.registration_guard(timeout_s=0):
                    pytest.fail("the same pool must not register concurrently")
        with second.registration_guard(timeout_s=0):
            with pytest.raises(TimeoutError):
                with first.registration_guard(timeout_s=0):
                    pytest.fail("a timed-out waiter must still acquire later")
    finally:
        first.cleanup()
        second.cleanup()
        unrelated.cleanup()


def test_registration_guard_releases_after_exception(start_daemon):
    d = start_daemon(host_slots=4)
    with d.client() as a, d.client() as b:
        first, second = _region(a), _region(b)
    try:
        with pytest.raises(ValueError, match="registration failed"):
            with first.registration_guard():
                raise ValueError("registration failed")
        with second.registration_guard(timeout_s=0):
            assert second.total_size_bytes == 4 * SLOT_BYTES
    finally:
        first.cleanup()
        second.cleanup()


def test_registration_guard_recovers_when_holder_process_dies(start_daemon):
    d = start_daemon(host_slots=4)
    with d.client() as c:
        region = _region(c)
    path = f"/proc/{os.getpid()}/fd/{region._registration_fd}"
    code = """
import fcntl, os, sys
fd = os.open(sys.argv[1], os.O_RDONLY)
fcntl.flock(fd, fcntl.LOCK_EX)
print('locked', flush=True)
sys.stdin.read(1)
"""
    child = subprocess.Popen([sys.executable, "-c", code, path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "locked"
        with pytest.raises(TimeoutError):
            with region.registration_guard(timeout_s=0):
                pytest.fail("a different process holds this pool's lock")
        child.kill()
        child.wait(timeout=10)
        with region.registration_guard(timeout_s=1):
            assert region.total_size_bytes == 4 * SLOT_BYTES
    finally:
        if child.poll() is None:
            child.kill()
        child.communicate(timeout=10)
        region.cleanup()
