"""Fault injection through the full stack, each with the semantics the
contract promises: daemon crash and restart, a lost peer, a crashed
primary router, lease expiry, a full fill budget, a failing disk,
uncacheable requests and repeated re-registration."""

from __future__ import annotations

import os
import select
import threading
import time

import pytest

import kvpool
from conftest import BLOCK_TOKENS, GROUP, Cluster, make_schema, wait_until
from mock_engine import MockEngine, MockFrontend, MockGpuCache, conversation_tokens, payload
from workload import PAGES, Conversation, Workload, start_engines, wait_directory


def engine(cluster: Cluster, daemon_socket: str, node: str, name: str, gpu_blocks: int = 512, **kw: object) -> MockEngine:
    spec = kvpool.ReplicaSpec(name, node, cluster.schema.fingerprint, gpu_blocks)
    e = MockEngine(daemon_socket, cluster.schema, spec, MockGpuCache(gpu_blocks, PAGES), group=GROUP, **kw)  # type: ignore[arg-type]
    e.end_step()
    return e


def prompt(seed: int, blocks: int) -> list[int]:
    return conversation_tokens(seed, blocks * BLOCK_TOKENS + 5)


def kinds(e: MockEngine) -> set[str]:
    return {w.kind for w in e.wakeups}


# ---- daemon crash -----------------------------------------------------------------


def test_daemon_sigkill_detaches_sessions_and_restart_warm_starts_from_disk(cluster: Cluster) -> None:
    (na,) = cluster.nodes(["na"])
    router = cluster.router("router-1")
    e = engine(cluster, na.socket, "na", "na/r0")
    toks = prompt(1, 40)
    keys = e.keys(toks)
    assert e.serve("warm", toks).stored_blocks == len(keys)
    wait_until(lambda: na.stat("kvpool_daemon_writeback_blocks_total", result="ok") >= len(keys), 20, "write-back")
    held = e.sched.acquire(GROUP, b"".join(keys))
    assert held.ready == len(keys)
    old_epoch = e.sched.epoch
    router.wait_stat("kvpool_router_replica_state", lambda v: v == 1, replica="na/r0", state="attached")
    e.wakeups.clear()

    na.kill()
    wait_until(lambda: e.sched.state == "detached" and e.worker.state == "detached", 10, "sessions detached")
    st = held.state
    assert st is not None and st.lost == "gone", "a lease dies with its connection"
    e.poll_wakeups()
    assert {"lease_lost", "state_changed"} <= kinds(e)
    # Detached: every call is a miss, nothing raises, the engine keeps serving.
    assert e.sched.query(GROUP, b"".join(keys)).status == "detached"
    assert e.sched.reserve(GROUP, keys[0], b"\0" * 16).status == "detached"
    s = e.serve("detached", prompt(2, 8))
    assert (s.pool_blocks, s.stored_blocks, s.computed_blocks) == (0, 0, 8)
    router.wait_stat("kvpool_router_daemon_connected", lambda v: v == 0, node="na")

    na.start()
    wait_until(lambda: e.sched.state == "connected" and e.worker.state == "connected", 20, "sessions reconnected")
    assert e.sched.epoch != old_epoch
    pool = e.worker.pool()
    assert pool is not None and pool.epoch == e.sched.epoch
    # Slots of the new epoch are refused by transfers on the old mapping.
    with pytest.raises(kvpool.EpochChanged):
        e.xfer.load(pool.epoch, [0], [0])
    assert e.sync_pool() and e.xfer.epoch == pool.epoch
    wait_until(lambda: "gpu_resync_requested" in {w.kind for w in e.poll_wakeups()} or "gpu_resync_requested" in kinds(e), 10, "GPU resync request")
    assert e.resync
    e.drop_gpu(list(e.resident))  # the replica lost its GPU cache as well
    e.end_step()
    router.wait_stat("kvpool_router_daemon_connected", lambda v: v == 1, node="na")
    router.wait_stat("kvpool_router_replica_state", lambda v: v == 1, replica="na/r0", state="attached")
    router.wait_stat("kvpool_router_directory_entries", lambda v: v >= len(keys), node="na")

    # The slot file survived the crash: the router prices the prefix from
    # the recovered directory and the engine loads it, promoted from disk.
    fe = MockFrontend([router.addr], cluster.schema)
    d = fe.route("after", toks)
    assert d.replica == "na/r0" and d.cached["gpu"] == 0, d.cached
    assert d.cached["host"] + d.cached["disk"] == len(keys) * BLOCK_TOKENS, d.cached
    s = e.serve("after", toks)
    # The router's gather may have promoted the blocks before the engine asks.
    assert s.tiers["disk"] + s.tiers["host"] == len(keys) and s.pool_blocks == len(keys), s
    assert na.stat("kvpool_daemon_promotions_total", result="ok") >= len(keys)
    fe.rc.finished("after")
    fe.close()
    e.close()


# ---- peer loss --------------------------------------------------------------------


def test_a_lost_peer_is_dropped_from_the_directory_and_only_it_backs_off(cluster: Cluster) -> None:
    na, nb, nc = cluster.nodes(["na", "nb", "nc"])
    ea = engine(cluster, na.socket, "na", "na/r0")
    eb = engine(cluster, nb.socket, "nb", "nb/r0")
    ec = engine(cluster, nc.socket, "nc", "nc/r0")
    tb, tc = prompt(11, 24), prompt(12, 24)
    assert eb.serve("b", tb).stored_blocks == 24 and ec.serve("c", tc).stored_blocks == 24
    wait_until(lambda: na.stat("kvpool_daemon_directory_entries") >= 48, 20, "peer directory on na")
    b_addr, c_addr = nb.spec.peer_addr, nc.spec.peer_addr

    nb.kill()
    wait_until(lambda: na.stat("kvpool_daemon_peer_up", peer=b_addr) == 0, 20, "nb down on na")
    wait_until(lambda: na.stat("kvpool_daemon_directory_entries") == 24, 20, "nb's entries removed")
    p = ea.sched.query(GROUP, b"".join(ea.keys(tb)))
    assert (p.ready, p.pending, p.tiers["remote"]) == (0, 0, 0), "nothing is promised from a lost peer"
    m = na.metrics()
    assert m.get(f'kvpool_daemon_peer_up{{peer="{c_addr}"}}') == 1
    assert m.get(f'kvpool_daemon_peer_backoff_seconds{{peer="{c_addr}"}}', 0.0) == 0

    s = ea.serve("c-on-a", tc)
    assert (s.tiers["remote"], s.pool_blocks) == (24, 24), s
    assert na.stat("kvpool_daemon_rdma_pull_bytes_total", peer=c_addr) >= 24 * 8192
    assert na.stat("kvpool_daemon_rdma_pull_failures_total", scope="peer") == 0

    # Back with its disk tier: the peer's recovered blocks return to the directory.
    nb.start()
    wait_until(lambda: na.stat("kvpool_daemon_peer_up", peer=b_addr) == 1, 30, "nb up again on na")
    wait_until(lambda: na.stat("kvpool_daemon_directory_entries") >= 48, 30, "nb's recovered entries")
    for e in (ea, eb, ec):
        e.close()


# ---- router failover --------------------------------------------------------------


def test_the_client_fails_over_to_the_standby_which_then_gathers(cluster: Cluster) -> None:
    na, nb = cluster.nodes(["na", "nb"])
    prior = ["--prefill-ms-per-ktok", "200"]
    r1 = cluster.router("router-1", extra=prior)
    r2 = cluster.router("router-2", standby=True, extra=prior)
    engines = start_engines(cluster, [na, nb], per_node=1, gpu_blocks=512)
    for r in (r1, r2):
        for n in engines:
            r.wait_stat("kvpool_router_gpu_view_mode", lambda v: v == 1, mode="events", replica=n)
    fe = MockFrontend([r1.addr, r2.addr], cluster.schema, failover_after=2, probe_interval_ms=500.0)
    w = Workload(fe, engines)
    a, b = Conversation(21), Conversation(22)
    for c in (a, b):
        w.turn(c, candidates=["na/r0"])
        w.turn(c)
    for r in (r1, r2):
        wait_directory(r, na)
    t = w.turn(a, candidates=["nb/r0"])
    assert t.cached["remote"] > 0 and t.source == "router", (t, len(a.history) // BLOCK_TOKENS, r1.stat("kvpool_router_directory_entries", node="na"), na.stat("kvpool_daemon_blocks_held"))
    wait_until(lambda: r1.stat("kvpool_router_gathers_total", result="ok") >= 1, 10, "gather from the primary")
    assert r2.stat("kvpool_router_gathers_total") == 0 and r2.stat("kvpool_router_active") == 0

    r1.kill()
    t0 = time.monotonic()
    t = w.turn(b, candidates=["nb/r0"])
    failover_s = time.monotonic() - t0
    assert fe.rc.active_endpoint == 1
    assert t.source == "router" and t.cached["remote"] > 0, t
    assert t.served.pool_blocks * BLOCK_TOKENS == t.cached["remote"], t.served
    r2.wait_stat("kvpool_router_gathers_total", lambda v: v >= 1, result="ok")
    r2.wait_stat("kvpool_router_active", lambda v: v == 1)
    st = fe.rc.stats()
    assert st["kvpool_sdk_router_failovers_total"] >= 1
    assert failover_s < 5, failover_s
    fe.close()
    for e in engines.values():
        e.close()


# ---- lease expiry -----------------------------------------------------------------


def test_an_expired_lease_is_reclaimed_and_its_data_discarded(cluster: Cluster) -> None:
    (na,) = cluster.nodes(["na"])
    e = engine(cluster, na.socket, "na", "na/r0")
    toks = prompt(31, 12)
    keys = b"".join(e.keys(toks))
    e.serve("store", toks)

    short = e.sched.acquire(GROUP, keys, 300)
    kept = e.sched.acquire(GROUP, keys, 300)
    assert short.ready == kept.ready == 12
    e.sched.extend(kept, 10_000)
    e.sched.flush()
    # The session marks the lease expired at its TTL on its own clock; the
    # daemon reaps it and drops its pins.
    wait_until(lambda: short.state is not None and short.state.lost == "expired", 10, "lease expiry")
    wait_until(lambda: na.stat("kvpool_daemon_lease_expired_total") >= 1, 10, "daemon reaps the lease")
    assert kept.state is not None and kept.state.lost is None, "an extended lease lives on"
    e.sched.release(short)  # idempotent for an expired lease
    e.sched.release(kept)
    e.sched.flush()
    wait_until(lambda: na.stat("kvpool_daemon_leases") == 0 and na.stat("kvpool_daemon_host_pinned_slots") == 0, 10, "pins released")

    # An engine whose copy outlives its lease discards what it read and
    # recomputes; the blocks it then holds are correct.
    e.drop_gpu(list(e.resident))
    load = e.xfer.load

    def slow_load(*a: object) -> int:
        time.sleep(1.5)
        return load(*a)  # type: ignore[arg-type]

    e.xfer.load = slow_load  # type: ignore[method-assign]
    s = e.serve("late", toks, lease_ttl_ms=300)
    e.xfer.load = load  # type: ignore[method-assign]
    assert (s.discarded_blocks, s.pool_blocks, s.computed_blocks) == (12, 0, 12), s
    for k in e.keys(toks):
        assert e.gpu.read_block(e.resident[k]) == payload(k, e.data_bytes)
    assert e.sched.stats().get('kvpool_sdk_deferred_errors_total{op="release"}', 0.0) == 0
    e.close()


# ---- fill budget ------------------------------------------------------------------


def test_a_full_fill_budget_rejects_pulls_without_promising_them(cluster: Cluster) -> None:
    budget = 8
    na, nb = cluster.nodes(["na", "nb"], extra=["--fill-inflight-blocks", str(budget)])
    eb = engine(cluster, nb.socket, "nb", "nb/r0", gpu_blocks=1024)
    chains = [prompt(100 + i, budget) for i in range(24)]
    for i, c in enumerate(chains):
        eb.serve(f"s{i}", c)
    long_chain = prompt(99, 3 * budget)
    eb.serve("long", long_chain)
    wait_until(lambda: na.stat("kvpool_daemon_directory_entries") >= 27 * budget, 20, "directory on na")

    # Many sessions query distinct remote chains at once: only admitted
    # fills are pending (B3), the budget admits leading parts of runs, each
    # pending query completes, and a cut or refused run is reported busy.
    sessions = [kvpool.CacheSession.connect(na.socket, cluster.schema, "scheduler", default_deadline_ms=2000.0) for _ in range(6)]
    results: list[tuple[int, kvpool.Prefix, bool, kvpool.Prefix | None]] = []
    lock = threading.Lock()

    def run(si: int) -> None:
        s = sessions[si]
        for ci in range(si, len(chains), len(sessions)):
            keys = s.schema.keys(GROUP, chains[ci])
            p = s.query(GROUP, keys, notify=ci + 1)
            # Within the back-off the SDK does not ask for the refused key
            # again: the same query is cut before it (or not sent at all).
            again = s.query(GROUP, keys) if p.busy_retry_ms > 0 else None
            done = True
            if p.pending:
                done = _wait_query(s, ci + 1, 10)
            with lock:
                results.append((ci, p, done, again))

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(sessions))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == len(chains)
    m = na.metrics()
    ok = m.get('kvpool_daemon_fills_total{origin="query",result="ok"}', 0.0)
    rejected = m.get('kvpool_daemon_fills_total{origin="query",result="rejected"}', 0.0)
    pending = sum(p.pending for _, p, _, _ in results)
    assert all(p.status == "ok" and p.ready == 0 and p.pending <= budget for _, p, _, _ in results), [(p.status, p.ready, p.pending) for _, p, _, _ in results]
    assert all(done for _, _, done, _ in results)
    assert ok == pending and ok + rejected == len(chains) * budget, (ok, rejected, pending)
    busy = [(p, again) for _, p, _, again in results if p.busy_retry_ms > 0]
    assert busy, "a full budget is reported as a busy back-off"
    assert all(p.pending < budget for p, _ in busy)
    for p, again in busy:
        assert again is not None
        assert again.status == "busy" if p.pending == 0 else (again.status == "ok" and again.ready + again.pending <= p.pending and again.busy_retry_ms > 0), (p.pending, again.status, again.pending)
    assert sum(s.stats().get("kvpool_sdk_query_cuts_total", 0.0) for s in sessions) >= len(busy)
    assert na.stat("kvpool_daemon_query_busy_total") >= len(busy)
    for ci, p, _, _ in results:
        ready = sessions[0].query(GROUP, sessions[0].schema.keys(GROUP, chains[ci]), prefetch=False).ready
        assert ready == p.pending, (ci, ready, p.pending)
    # A run longer than the budget is never pending beyond it, and is pulled
    # in parts by queries that follow the back-off.
    s = sessions[0]
    keys = s.schema.keys(GROUP, long_chain)
    p = s.query(GROUP, keys)
    assert p.pending <= budget
    end = time.monotonic() + 20
    while p.ready < 3 * budget:
        assert time.monotonic() < end, (p.ready, p.pending, p.busy_retry_ms)
        time.sleep(max(p.busy_retry_ms, p.eta_ms, 5) / 1000)
        p = s.query(GROUP, keys)
        assert p.ready + p.pending <= 3 * budget and p.pending <= budget
    for s in sessions:
        s.close()
    eb.close()


def test_concurrent_queries_of_one_remote_run_all_see_it_pending(cluster: Cluster) -> None:
    na, nb = cluster.nodes(["na", "nb"])
    eb = engine(cluster, nb.socket, "nb", "nb/r0", gpu_blocks=2048)
    rounds, blocks = 40, 6
    chains = [prompt(300 + i, blocks) for i in range(rounds + 1)]
    for i, c in enumerate(chains):
        eb.serve(f"c{i}", c)
    wait_until(lambda: na.stat("kvpool_daemon_directory_entries") >= (rounds + 1) * blocks, 20, "directory on na")
    sessions = [kvpool.CacheSession.connect(na.socket, cluster.schema, "scheduler", default_deadline_ms=2000.0) for _ in range(2)]
    # The first pull from a peer sets up its link; the rounds below then
    # race on pulls that each finish in milliseconds instead of queueing
    # behind that setup (a full pull queue answers overloaded, a miss).
    warm = sessions[0].schema.keys(GROUP, chains.pop())
    sessions[0].query(GROUP, warm)
    wait_until(lambda: sessions[0].query(GROUP, warm, prefetch=False).ready == blocks, 20, "first pull")
    barrier = threading.Barrier(len(sessions))
    seen: list[list[tuple[int, int]]] = [[] for _ in sessions]

    def run(si: int) -> None:
        s = sessions[si]
        for c in chains:
            keys = s.schema.keys(GROUP, c)
            barrier.wait()
            p = s.query(GROUP, keys)
            seen[si].append((p.ready, p.pending))

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(sessions))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for si, got in enumerate(seen):
        assert got == [(r, blocks - r) for r, _ in got], (si, got)
    for c in chains:
        keys = sessions[0].schema.keys(GROUP, c)
        wait_until(lambda: sessions[0].query(GROUP, keys, prefetch=False).ready == blocks, 10, "pulled once, readable by both")
    m = na.metrics()
    assert m.get('kvpool_daemon_fills_total{origin="query",result="ok"}', 0.0) == (rounds + 1) * blocks
    for s in sessions:
        s.close()
    eb.close()


def _wait_query(s: kvpool.CacheSession, tag: int, timeout: float) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if any(w.kind == "query_ready" and w.id == tag for w in s.drain_wakeups()):
            return True
        select.select([s.wakeup_fd], [], [], 0.1)
    return False


# ---- disk I/O errors --------------------------------------------------------------


def test_a_disk_read_error_takes_only_that_device_offline(cluster: Cluster) -> None:
    (na,) = cluster.nodes(["na"], disks=[("d0", 0.0625), ("d1", 0.0625)])
    e = engine(cluster, na.socket, "na", "na/r0", gpu_blocks=1024)
    old = [prompt(200 + i, 32) for i in range(8)]
    for i, t in enumerate(old):
        e.serve(f"old{i}", t)
    wait_until(lambda: na.stat("kvpool_daemon_writeback_blocks_total", result="ok") >= 8 * 32 and na.stat("kvpool_daemon_writeback_backlog") == 0, 30, "write-back")
    m = na.metrics()
    assert m['kvpool_daemon_disk_used_slots{class="0",dev="0"}'] > 0 and m['kvpool_daemon_disk_used_slots{class="0",dev="1"}'] > 0
    e.close()
    na.stop()
    na.start()
    # The device's slot file loses its contents under the running daemon:
    # every later read of it is short, an I/O error.
    os.truncate(na.slot_file(disk=0), 0)
    e = engine(cluster, na.socket, "na", "na/r0", gpu_blocks=1024)
    served = [e.serve(f"again{i}", t) for i, t in enumerate(old)]
    wait_until(lambda: na.stat("kvpool_daemon_disk_device_up", dev="0") == 0, 20, "device 0 offline")
    m = na.metrics()
    assert m['kvpool_daemon_disk_device_up{dev="1"}'] == 1
    assert m['kvpool_daemon_disk_io_errors_total{dev="0",op="read"}'] >= 1
    assert m.get('kvpool_daemon_promotions_total{result="error"}', 0.0) >= 1
    assert m['kvpool_daemon_disk_used_slots{class="0",dev="0"}'] == 0
    # Whatever was loaded was verified byte for byte by the engine; the
    # rest was recomputed (its chain was cut at the failed block).
    assert all(s.pool_blocks + s.computed_blocks == 32 for s in served)

    # The other device keeps serving: new blocks are written back to it
    # only and come back after a restart.
    fresh = prompt(300, 32)
    e.serve("fresh", fresh)
    wait_until(lambda: na.stat("kvpool_daemon_writeback_backlog") == 0, 30, "write-back to d1")
    assert na.stat("kvpool_daemon_disk_used_slots", dev="0") == 0
    e.close()
    na.stop()
    na.start()
    e = engine(cluster, na.socket, "na", "na/r0", gpu_blocks=1024)
    s = e.serve("fresh-again", fresh)
    assert (s.tiers["disk"], s.pool_blocks) == (32, 32), s
    assert na.stat("kvpool_daemon_disk_used_slots", dev="1") >= 32
    e.close()


# ---- uncacheable requests ---------------------------------------------------------


def test_uncacheable_requests_are_placed_by_load_only(cluster: Cluster) -> None:
    na, nb = cluster.nodes(["na", "nb"])
    router = cluster.router("router-1", extra=["--prefill-ms-per-ktok", "200"])
    engines = start_engines(cluster, [na, nb], per_node=1, gpu_blocks=512)
    for n in engines:
        router.wait_stat("kvpool_router_gpu_view_mode", lambda v: v == 1, mode="events", replica=n)
    fe = MockFrontend([router.addr], cluster.schema)
    toks = prompt(41, 64)
    d = fe.route("seed", toks, candidates=["na/r0"])
    engines["na/r0"].serve("seed", toks)
    fe.rc.started("seed")
    fe.rc.finished("seed")
    engines["na/r0"].end_step()

    # A cacheable twin of an in-flight request may be held; an uncacheable
    # one never is, and is never matched against any prefix.
    first = fe.route("inflight", prompt(42, 64))
    fe.rc.started("inflight")
    held: list[kvpool.RouteDecision] = []
    twin = threading.Thread(target=lambda: held.append(fe.route("twin", prompt(42, 64))))
    twin.start()
    t0 = time.monotonic()
    d = fe.route("plain", prompt(42, 64), cacheable=False)
    assert time.monotonic() - t0 < 1.0 and d.held_ms == 0
    assert d.cached_tokens == 0 and sum(d.cached.values()) == 0
    eng = engines[first.replica]
    eng.serve("inflight", prompt(42, 64))
    fe.rc.finished("inflight")
    eng.end_step()
    twin.join(30)
    assert held and held[0].source == "router"
    fe.rc.finished("twin")
    fe.rc.finished("plain")

    # A prefix held only on na is neither priced nor gathered to nb for an
    # uncacheable request, and the engine does not touch the pool for it.
    gathers = router.stat("kvpool_router_gathers_total")
    fills = nb.stat("kvpool_daemon_fills_total")
    ops = {op: nb.stat("kvpool_daemon_requests_total", op=op) for op in ("query", "acquire", "reserve")}
    d = fe.route("nb-plain", toks, candidates=["nb/r0"], cacheable=False)
    assert d.replica == "nb/r0" and sum(d.cached.values()) == 0 and d.held_ms == 0
    s = engines["nb/r0"].serve("nb-plain", toks, cacheable=False)
    assert (s.pool_blocks, s.stored_blocks, s.tiers) == (0, 0, {})
    fe.rc.finished("nb-plain")
    time.sleep(0.5)
    assert router.stat("kvpool_router_gathers_total") == gathers
    assert nb.stat("kvpool_daemon_fills_total") == fills
    assert router.stat("kvpool_router_routes_total", cacheable="false", result="held") == 0
    assert router.stat("kvpool_router_routes_total", cacheable="false", result="routed") == 2
    # The uncacheable prefill only reported its step: no query, acquire or reserve.
    assert {op: nb.stat("kvpool_daemon_requests_total", op=op) for op in ops} == ops
    fe.close()
    for e in engines.values():
        e.close()


def test_extra_block_hashes_keep_multimodal_prefixes_apart(cluster: Cluster) -> None:
    (na,) = cluster.nodes(["na"])
    router = cluster.router("router-1")
    e = engine(cluster, na.socket, "na", "na/r0")
    router.wait_stat("kvpool_router_gpu_view_mode", lambda v: v == 1, mode="events", replica="na/r0")
    fe = MockFrontend([router.addr], cluster.schema)
    toks = prompt(51, 16)
    image_a = [(2, kvpool.combine_extra([b"image-a"]))]
    image_b = [(2, kvpool.combine_extra([b"image-b"]))]
    fe.route("a", toks, extras=image_a)
    s = e.serve("a", toks, extras=image_a)
    assert s.computed_blocks == 16
    fe.rc.finished("a")
    e.end_step()
    probes = iter(range(1000))

    def gpu_view_has_a() -> bool:
        rid = f"probe{next(probes)}"
        hit = fe.route(rid, toks, extras=image_a).cached["gpu"] == 16 * BLOCK_TOKENS
        fe.rc.finished(rid)
        return hit

    wait_until(gpu_view_has_a, 5, "GPU view of request a")
    d = fe.route("b", toks, extras=image_b)
    assert d.cached["gpu"] == 2 * BLOCK_TOKENS, d.cached  # shared up to the image block
    s = e.serve("b", toks, extras=image_b)
    assert (s.gpu_blocks, s.pool_blocks, s.computed_blocks) == (2, 0, 14), s
    fe.rc.finished("b")
    fe.close()
    e.close()


# ---- re-registration --------------------------------------------------------------


def test_a_replica_reregistered_a_hundred_times_is_routed_normally(cluster: Cluster) -> None:
    (na,) = cluster.nodes(["na"])
    router = cluster.router("router-1")
    stable = engine(cluster, na.socket, "na", "na/r0")
    spec = kvpool.ReplicaSpec("na/r9", "na", cluster.schema.fingerprint, 512, {"dynamo.instance_id": "9"})
    schema = make_schema()
    toks = prompt(61, 20)
    keys = schema.keys(GROUP, toks)
    for i in range(100):
        s = kvpool.CacheSession.connect(na.socket, schema, "scheduler", replica=spec, default_deadline_ms=2000.0, connect_timeout_ms=10_000.0)
        assert s.state == "connected"
        s.report(kvpool.LoadReport("na/r9", 1), [kvpool.GpuEvent.snapshot(GROUP, keys)])
        s.flush()
        if i < 99:
            s.close()
    router.wait_stat("kvpool_router_replica_generation", lambda v: v == 100, replica="na/r9")
    assert router.stat("kvpool_router_replica_reregistrations_total") >= 99
    router.wait_stat("kvpool_router_replica_state", lambda v: v == 1, replica="na/r9", state="attached")
    router.wait_stat("kvpool_router_gpu_view_mode", lambda v: v == 1, mode="events", replica="na/r9")
    assert router.proc.running and na.stat("kvpool_daemon_replicas", state="attached") == 2
    fe = MockFrontend([router.addr], schema)
    d = fe.route("r9", toks)
    assert d.replica == "na/r9" and d.attrs.get("dynamo.instance_id") == "9" and d.cached["gpu"] == 20 * BLOCK_TOKENS, (d.replica, d.cached)
    fe.rc.finished("r9")
    d = fe.route("r0", prompt(62, 20), candidates=["na/r0"])
    assert d.replica == "na/r0"
    fe.rc.finished("r0")
    fe.close()
    s.close()
    stable.close()
    router.wait_stat("kvpool_router_replica_state", lambda v: v == 1, replica="na/r9", state="detached")


def test_an_expired_ready_lease_raises_lease_lost(cluster: Cluster) -> None:
    (na,) = cluster.nodes(["na"])
    e = engine(cluster, na.socket, "na", "na/r0")
    toks = prompt(32, 4)
    e.serve("store", toks)
    lease = e.sched.acquire(GROUP, b"".join(e.keys(toks)), 200, notify=True)
    assert lease.ready == 4 and lease.pending == 0
    wait_until(lambda: na.stat("kvpool_daemon_lease_expired_total") >= 1, 10, "daemon reaps the lease")
    time.sleep(0.5)
    e.poll_wakeups()
    assert any(w.kind == "lease_lost" and w.id == lease.id and w.reason == "expired" for w in e.wakeups)
    e.close()
