import multiprocessing
import os
import sys
import time

import pytest

from conftest import (
    DATA_BYTES,
    FINGERPRINT,
    SLOT_BYTES,
    keys_of,
    map_pool,
    pattern,
    read_slot,
    wait_written_back,
    write_slot,
)
from kvpool_vllm.client import KvPoolClient, KvPoolError
import kvpool_native


@pytest.mark.parametrize("extend", [False, True])
def test_native_keys_reject_zero_size_and_skip_incomplete_blocks(extend):
    fn = kvpool_native.extend_keys if extend else kvpool_native.chain_keys
    args = (42, b"", [1, 2]) if extend else (42, [1, 2])
    with pytest.raises(ValueError, match="block_tokens must be positive"):
        fn(*args, block_tokens=0)
    assert fn(*args, block_tokens=2 * sys.maxsize + 1) == b""


def _read_blocks_in_other_process(socket_path: str, keys: list[bytes], out) -> None:
    with KvPoolClient(socket_path, name="reader") as c:
        pool = map_pool(c)
        slots, ready = c.acquire(b"".join(keys))
        out.put((ready, [read_slot(pool, s) == pattern(k) for k, s in zip(keys, slots)]))
        c.release(b"".join(keys))


def _eventually(fn, timeout: float = 5.0):
    """The daemon tears a session down on its own connection thread, so a
    peer sees the effect shortly after close() returns."""
    deadline = time.monotonic() + timeout
    while True:
        value = fn()
        if value or time.monotonic() > deadline:
            return value
        time.sleep(0.01)


def test_hello_reports_pool_and_hands_over_memfd(start_daemon):
    d = start_daemon(host_slots=16)
    with d.client() as c:
        info = c.info
        assert (info.fingerprint, info.data_len, info.slot_bytes, info.nslots) == (FINGERPRINT, DATA_BYTES, SLOT_BYTES, 16)
        assert info.data_len + info.header_bytes <= info.slot_bytes
        assert info.segment_slots == info.nslots, "a small pool is one segment"
        (fd,) = c.take_pool_fds()
        try:
            assert os.fstat(fd).st_size == info.nslots * info.slot_bytes
        finally:
            os.close(fd)
        with pytest.raises(KvPoolError):
            c.take_pool_fds()


def test_populating_hello_allocates_the_pool_once_and_keeps_data(start_daemon):
    d = start_daemon(host_slots=16)
    with d.client("writer") as w:
        pool = map_pool(w)
        k = keys_of(1, "kept")
        (slot,), _ = w.store(k[0], bytes(16))
        write_slot(pool, slot, pattern(k[0]))
        w.commit(k[0])
        for _ in range(2):
            with KvPoolClient(d.socket, name="worker", populate=True) as worker:
                assert worker.info.nslots == 16
        assert read_slot(pool, slot) == pattern(k[0])
        assert "host pool allocated" in open(d.log_path).read()
        pool.close()


def test_committed_blocks_are_visible_to_another_process(start_daemon):
    d = start_daemon(host_slots=16)
    keys = keys_of(3, "visible")
    with d.client("writer") as c:
        pool = map_pool(c)
        slots, _ = c.store(b"".join(keys), bytes(16) + b"".join(keys[:-1]))
        assert all(s >= 0 for s in slots) and len(set(slots)) == 3
        for k, s in zip(keys, slots):
            write_slot(pool, s, pattern(k))
        assert c.lookup(b"".join(keys)) == (0, 0), "uncommitted blocks are not visible"
        c.commit(b"".join(keys))
        assert c.lookup(b"".join(keys)) == (3, 3)

        ctx = multiprocessing.get_context("spawn")
        out = ctx.Queue()
        p = ctx.Process(target=_read_blocks_in_other_process, args=(d.socket, keys, out))
        p.start()
        ready, matches = out.get(timeout=60)
        p.join(timeout=60)
        assert p.exitcode == 0
        assert ready == 3 and all(matches)


def test_disconnect_drops_pins_and_unfinished_stores(start_daemon):
    d = start_daemon(host_slots=4, disk_slots=16)
    with d.client("probe") as probe:
        # Unfinished stores hold every slot until their session goes away.
        a = d.client("a")
        reserved = keys_of(4, "reserved")
        slots, _ = a.store(b"".join(reserved), bytes(16 * 4))
        assert all(s >= 0 for s in slots)
        extra = keys_of(1, "extra")
        assert probe.store(extra[0], bytes(16))[0] == [-1]
        a.close()
        assert _eventually(lambda: probe.store(extra[0], bytes(16))[0][0] >= 0)
        probe.commit(extra[0], ok=False)

        # Pins keep committed blocks in the host pool until the session ends.
        b = d.client("b")
        pinned = keys_of(4, "pinned")
        slots, _ = b.store(b"".join(pinned), bytes(16 * 4))
        b.commit(b"".join(pinned))
        assert b.acquire(b"".join(pinned))[1] == 4
        wait_written_back(probe, 4)
        newcomer = keys_of(1, "newcomer")
        assert probe.store(newcomer[0], bytes(16))[0] == [-1], "every host slot is pinned"
        b.close()
        assert _eventually(lambda: probe.store(newcomer[0], bytes(16))[0][0] >= 0)


def test_acquire_and_poll_tell_missing_blocks_from_pending_ones(start_daemon):
    d = start_daemon(host_slots=4)
    with d.client("writer") as w, d.client("reader") as r:
        present = keys_of(1, "present")
        slots, _ = w.store(present[0], bytes(16))
        w.commit(present[0])
        missing = keys_of(1, "missing")
        slots, ready = r.acquire(present[0] + missing[0])
        assert slots[0] >= 0 and slots[1] == -2 and ready == 1, "a missing block is gone, not pending"
        assert r.poll(present[0] + missing[0])[0] == [slots[0], -2]
        assert w.poll(present[0])[0] == [-2], "a block this session never pinned is not pending for it"
        r.release(present[0])


def test_lookup_each_reports_holes(start_daemon):
    d = start_daemon(host_slots=16)
    k = keys_of(3, "holes")
    with d.client() as c:
        c.store(k[0] + k[2], bytes(32))
        c.commit(k[0] + k[2])
        assert c.lookup(b"".join(k)) == (1, 1)
        assert c.lookup_each(b"".join(k)) == [(True, True), (False, False), (True, True)]


def test_daemon_errors_raise_and_keep_the_session(start_daemon):
    d = start_daemon(host_slots=16)
    with d.client() as c:
        with pytest.raises(KvPoolError, match="multiple of 16"):
            c.lookup(b"x" * 15)
        assert c.lookup(keys_of(1, "after-error")[0]) == (0, 0)
