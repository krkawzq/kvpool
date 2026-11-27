from __future__ import annotations

import asyncio
import ctypes
import select
import threading
import time
from pathlib import Path

import pytest

import kvpool
import kvpool.aio
from conftest import FakeServer, keys_of, parents_of, wait_for


def connect(daemon: FakeServer, schema: kvpool.Schema, **kw: object) -> kvpool.CacheSession:
    kw.setdefault("default_deadline_ms", 500.0)
    kw.setdefault("reconnect_max_ms", 50.0)
    s = kvpool.CacheSession.connect(daemon.endpoint, schema, **kw)  # type: ignore[arg-type]
    assert s.state == "connected"
    return s


def test_query_acquire_release(daemon: FakeServer, schema: kvpool.Schema) -> None:
    k = keys_of(schema, 5, 1)
    daemon.cmd("put " + k[: 4 * 16].hex())
    with connect(daemon, schema, client_name="py") as s:
        assert s.epoch == 1 and s.schema == schema
        p = s.query(8, k)
        assert (p.ready, p.pending, p.status, p.state, p.busy_retry_ms) == (4, 0, "ok", "ready", 0)
        assert p.tiers["host"] == 4
        lease = s.acquire(8, k)
        assert (lease.ready, lease.status, len(lease.slots), lease.epoch) == (4, "ok", 4, 1)
        st = lease.state
        assert st is not None and st.ready == 4 and st.lost is None
        assert st.slots_range(1, 3) == lease.slots[1:3]
        assert st.slots_range(2, 99) == lease.slots[2:] and st.slots_range(5, 9) == []
        assert daemon.stats()["leases"] == 1
        s.release(lease)
        assert lease.state is None
        s.flush()
        assert wait_for(lambda: daemon.stats()["leases"] == 0)
        stats = s.stats()
        assert stats["kvpool_sdk_round_trips_total"] >= 3
    assert s.state == "closed"
    assert s.query(8, k).status == "closed"


def test_misses_for_short_and_useless_hits(daemon: FakeServer, schema: kvpool.Schema) -> None:
    k = keys_of(schema, 6, 2)
    daemon.cmd("put " + k[: 2 * 16].hex())
    with connect(daemon, schema) as s:
        assert s.query(8, k[:32]).status == "skipped"
        p = s.query(8, k)
        assert (p.status, p.state, p.ready) == ("ok", "absent", 0)
        lease = s.acquire(8, k)
        assert lease.ready == 0 and lease.state is None
        assert wait_for(lambda: daemon.stats()["leases"] == 0)


def test_deadline_and_late_grant(daemon: FakeServer, schema: kvpool.Schema) -> None:
    k = keys_of(schema, 4, 3)
    daemon.cmd("put " + k.hex())
    with connect(daemon, schema) as s:
        daemon.cmd("delay 300")
        lease = s.acquire(8, k, deadline_ms=5)
        assert lease.status == "timeout"
        assert s.state == "connected"
        assert wait_for(lambda: daemon.stats()["ops"].get("release", 0) == 1)
        assert s.stats()['kvpool_sdk_timeouts_total{op="acquire"}'] == 1


def test_deadline_grows_with_the_keys(daemon: FakeServer, schema: kvpool.Schema) -> None:
    k = keys_of(schema, 40, 33)
    daemon.cmd("put " + k.hex())
    with connect(daemon, schema, default_deadline_ms=5.0, deadline_per_key_us=2000.0, max_deadline_ms=1000.0) as s:
        daemon.cmd("delay 40")
        assert s.acquire(8, k[: 4 * 16]).status == "timeout"
        assert s.acquire(8, k).status == "ok"


def test_busy_backs_off(daemon: FakeServer, schema: kvpool.Schema) -> None:
    k = keys_of(schema, 4, 4)
    with connect(daemon, schema) as s:
        daemon.cmd("busy 8 400")
        assert s.query(8, k).status == "busy"
        daemon.cmd("busy 8 0")
        batches = daemon.stats()["batches"]
        assert s.query(8, k).status == "busy"
        assert daemon.stats()["batches"] == batches
        time.sleep(0.45)
        assert s.query(8, k).status == "ok"


def test_reserve_commit_and_deferred_ops(daemon: FakeServer, schema: kvpool.Schema) -> None:
    k = keys_of(schema, 3, 5)
    with connect(daemon, schema) as s:
        r = s.reserve(8, k, parents_of(k))
        assert r.status == "ok" and all(x is not None for x in r.slots)
        before = daemon.stats()["batches"]
        s.commit(r, failed=[1])
        s.touch(8, k)
        s.pin_prefix(8, k, 1000)
        load = kvpool.LoadReport("n0/r0", 1, decoding=2, waiting=[("a", 100, 0)], h2d_bytes=4096, h2d_jobs=3, d2h_jobs=1, h2d_failures=2)
        assert load.transfer == {"h2d_bytes": 4096, "h2d_busy_us": 0, "h2d_jobs": 3, "d2h_bytes": 0, "d2h_busy_us": 0, "d2h_jobs": 1, "h2d_failures": 2, "d2h_failures": 0}
        s.report(load, [kvpool.GpuEvent.cleared()])
        s.flush()
        assert wait_for(lambda: daemon.stats()["ops"].get("gpu_events", 0) == 1)
        st = daemon.stats()
        assert st["batches"] == before + 1
        assert st["blocks"] == 2 and st["reports"] == 1
        again = s.reserve(8, k, parents_of(k))
        assert (again.present, again.full) == (2, 0)
        assert again.slots[0] is None and again.slots[1] is not None and again.slots[2] is None
        s.commit(again, ok=False)
        big = keys_of(schema, 300, 50)
        over = s.reserve(8, big, parents_of(big))
        assert over.status == "ok" and over.present == 0
        assert over.full == sum(x is None for x in over.slots) == 48, "the fake pool has 256 slots, 4 in use"
        s.commit(over, ok=False)
        snap = kvpool.GpuEvent.snapshot(8, k)
        s.report(None, [snap, kvpool.GpuEvent.stored(8, b"", k), kvpool.GpuEvent.removed(8, k[:16])])
        s.flush()
        assert wait_for(lambda: daemon.stats()["gpu_events"] == 4)


def test_batch(daemon: FakeServer, schema: kvpool.Schema) -> None:
    k = keys_of(schema, 4, 6)
    fresh = keys_of(schema, 2, 60)
    daemon.cmd("put " + k.hex())
    with connect(daemon, schema) as s:
        b = s.batch()
        assert b.query(8, k) == 0
        assert b.acquire(8, k) == 1
        assert b.reserve(8, fresh, parents_of(fresh)) == 2
        before = daemon.stats()["batches"]
        out = b.send()
        assert daemon.stats()["batches"] == before + 1
        assert isinstance(out[0], kvpool.Prefix) and out[0].ready == 4
        assert isinstance(out[1], kvpool.Lease) and out[1].ready == 4
        assert isinstance(out[2], kvpool.Reservation) and len(out[2].slots) == 2


def test_wakeups(daemon: FakeServer, schema: kvpool.Schema) -> None:
    k = keys_of(schema, 5, 7)
    daemon.cmd("put " + k[:32].hex())
    daemon.cmd("fill " + k[32:].hex())
    with connect(daemon, schema) as s:
        s.drain_wakeups()
        p = s.query(8, k, notify=9)
        assert (p.state, p.ready, p.pending) == ("pending", 2, 3)
        lease = s.acquire(8, k)
        daemon.cmd("complete")
        r, _, _ = select.select([s.wakeup_fd], [], [], 5)
        assert r
        kinds: set[tuple[str, int]] = set()
        assert wait_for(lambda: kinds.update((w.kind, w.id) for w in s.drain_wakeups()) or len(kinds) >= 2)
        assert ("lease_updated", lease.id) in kinds and ("query_ready", 9) in kinds
        st = s.lease_state(lease.id)
        assert st is not None and st.ready == 5
        daemon.cmd("event gpu_resync")
        got = asyncio.run(kvpool.aio.wakeups(s))
        assert [w.kind for w in got] == ["gpu_resync_requested"]


def test_reconnect_registers_again(daemon: FakeServer, schema: kvpool.Schema) -> None:
    k = keys_of(schema, 4, 8)
    daemon.cmd("put " + k.hex())
    spec = kvpool.ReplicaSpec("n0/r0", "n0", schema.fingerprint, 100, {"dp_rank": "0"})
    with connect(daemon, schema, replica=spec) as s:
        lease = s.acquire(8, k)
        assert daemon.stats()["generations"] == {"n0/r0": 1}
        daemon.cmd("stop")
        assert wait_for(lambda: s.state == "detached")
        assert s.query(8, k).status == "detached"
        st = lease.state
        assert st is not None and st.lost == "gone"
        kinds = [w.kind for w in s.drain_wakeups()]
        assert "lease_lost" in kinds and "state_changed" in kinds
        daemon.cmd("resume")
        assert wait_for(lambda: s.state == "connected")
        assert daemon.stats()["generations"] == {"n0/r0": 2}
        assert "gpu_resync_requested" in [w.kind for w in s.drain_wakeups()]
        assert s.stats()["kvpool_sdk_reconnects_total"] == 1


def test_epoch_change_remaps_the_pool(daemon: FakeServer, schema: kvpool.Schema) -> None:
    with connect(daemon, schema, role="worker") as s:
        pool = s.pool()
        assert pool is not None and pool.epoch == 1
        classes = pool.classes()
        assert classes[0]["groups"] == [8, 9] and classes[0]["nslots"] == 256
        addr = pool.slot_addr(8, 5)
        ctypes.memset(addr, 0x5A, 4096)
        assert ctypes.string_at(addr, 2) == b"ZZ"
        daemon.cmd("restart")
        assert wait_for(lambda: s.epoch == 2)
        new = s.pool()
        assert new is not None and new.epoch == 2 and new.slot_addr(8, 5) != addr
        assert ctypes.string_at(addr, 2) == b"ZZ", "the old mapping lives while its handle does"
        with pytest.raises(kvpool.BadRequest):
            new.slot_addr(8, 10_000)


def test_workers_map_the_pool_with_or_without_populate(daemon: FakeServer, schema: kvpool.Schema) -> None:
    for map_populate in (True, False):
        with connect(daemon, schema, role="worker", map_populate=map_populate) as s:
            pool = s.pool()
            assert pool is not None
            addr = pool.slot_addr(8, 1)
            ctypes.memset(addr, 0x11, 64)
            assert ctypes.string_at(addr, 2) == b"\x11\x11"


def test_unreachable_and_refused(sock_dir: Path, schema: kvpool.Schema) -> None:
    s = kvpool.CacheSession.connect(str(sock_dir / "none.sock"), schema, reconnect_max_ms=20)
    assert s.state == "detached"
    assert s.acquire(8, keys_of(schema, 4)).status == "detached"
    s.close()
    with pytest.raises(ValueError):
        kvpool.CacheSession.connect(str(sock_dir / "none.sock"), schema, role="router")  # type: ignore[arg-type]


def test_schema_mismatch_is_raised(sock_dir: Path) -> None:
    from conftest import make_schema

    served = make_schema()
    f = sock_dir / "schema.json"
    f.write_text(served.to_json())
    d = FakeServer(["daemon", str(sock_dir / "m.sock"), str(f)])
    try:
        with pytest.raises(kvpool.SchemaMismatch):
            kvpool.CacheSession.connect(d.endpoint, make_schema(fingerprint=7))
    finally:
        d.close()


def test_calls_release_the_gil(daemon: FakeServer, schema: kvpool.Schema) -> None:
    k = keys_of(schema, 4, 9)
    daemon.cmd("put " + k.hex())
    with connect(daemon, schema) as s:
        daemon.cmd("delay 300")
        results: list[str] = []

        def call() -> None:
            results.append(s.acquire(8, k, deadline_ms=2000).status)

        t0 = time.monotonic()
        threads = [threading.Thread(target=call) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert results == ["ok"] * 4
        assert time.monotonic() - t0 < 1.0, "the four calls waited concurrently"
