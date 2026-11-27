"""Mock engines serving multi-turn conversations through the full stack:
two daemons peered over `ucx`, a primary and a standby router, four
replicas, one frontend. Doubles as the backend-independence proof (design
§4.3): the whole run happens with every inference backend import blocked."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

from conftest import BLOCK_TOKENS, Cluster, backend_modules, wait_until
from mock_engine import MockFrontend
from workload import Conversation, Workload, start_engines, write_report


def test_conversations_stick_hit_tiers_and_gather_across_nodes(cluster: Cluster) -> None:
    na, nb = cluster.nodes(["na", "nb"])
    # Prompts are short (a few hundred tokens): a slow prefill prior makes
    # every pool hit worth more than recomputing, so placement is decided
    # by where the prefix is, not by the recompute threshold.
    prior = ["--prefill-ms-per-ktok", "200"]
    primary = cluster.router("router-1", extra=prior)
    standby = cluster.router("router-2", standby=True, extra=prior)
    engines = start_engines(cluster, [na, nb], per_node=2, gpu_blocks=256)
    for r in (primary, standby):
        for name in engines:
            r.wait_stat("kvpool_router_gpu_view_mode", lambda v: v == 1.0, mode="events", replica=name)
    fe = MockFrontend([primary.addr, standby.addr], cluster.schema)
    w = Workload(fe, engines)
    convs = [Conversation(seed) for seed in range(1, 9)]

    # Phase 1: first turns are spread over the replicas by their candidate
    # lists; every follow-up turn, sent right after the previous one
    # finished, goes to the replica whose GPU holds the history. The router
    # knows the previous prompt's blocks there at once; the reply's blocks
    # only once the replica's events arrive, so its GPU estimate is at most
    # what the engine reuses.
    names = sorted(engines)
    for i in range(4):
        for j, c in enumerate(convs):
            t = w.turn(c, candidates=[names[j % 4]] if i == 0 else ())
            assert t.source == "router"
            assert sum(t.cached.values()) <= t.prompt_tokens
            if t.previous is not None:
                assert t.replica == t.previous, f"{t.rid} left {t.previous} for {t.replica}: {t.cached} "
                assert 0 < t.cached["gpu"] <= t.served.gpu_blocks * BLOCK_TOKENS, t
                assert t.served.pool_blocks == 0
    assert [c.replica for c in convs] == [names[j % 4] for j in range(len(convs))]

    # Phase 2: a replica loses its GPU cache (preemption); its conversations
    # come back as host-pool hits on the same node, priced as such.
    victim = convs[0].replica
    assert victim is not None
    node = victim.split("/")[0]
    eng = engines[victim]
    eng.drop_gpu(list(eng.resident))
    eng.end_step()
    for r in (primary, standby):
        r.wait_stat("kvpool_router_gpu_view_mode", lambda v: v == 1.0, mode="events", replica=victim)
    host_turns = []
    for c in [c for c in convs if c.replica == victim]:
        before = len(c.history) // BLOCK_TOKENS
        t = w.turn(c)
        host_turns.append(t)
        assert t.replica.split("/")[0] == node, t
        assert t.cached["gpu"] == 0 and t.cached["host"] + t.cached["disk"] == before * BLOCK_TOKENS, t
        assert t.served.pool_blocks == before and t.served.gpu_blocks == 0, t
        assert t.served.tiers.get("host", 0) + t.served.tiers.get("disk", 0) >= before
    assert host_turns

    # Phase 3: restricted to the other node, a conversation is priced as a
    # remote hit, gathered there ahead of the request and read there intact;
    # its next turn sticks to the new replica's GPU.
    gathers = primary.stat("kvpool_router_gathers_total", result="ok")
    for c in convs[1:4]:
        assert c.replica is not None
        here = c.replica.split("/")[0]
        other = next(n for n in engines if n.split("/")[0] != here)
        dst = na if other.startswith("na/") else nb
        fills = dst.stat("kvpool_daemon_fills_total", origin="gather", result="ok")
        before = len(c.history) // BLOCK_TOKENS
        t = w.turn(c, candidates=[other])
        assert t.replica == other and t.cached["remote"] == before * BLOCK_TOKENS, t
        assert t.served.pool_blocks == before, (t.cached, t.served)
        assert dst.stat("kvpool_daemon_fills_total", origin="gather", result="ok") > fills or t.served.tiers.get("remote", 0) > 0
        t2 = w.turn(c)
        assert t2.replica == other and t2.cached["gpu"] > 0, t2
    wait_until(lambda: primary.stat("kvpool_router_gathers_total", result="ok") >= gathers + 3, 10, "gathers counted")
    assert standby.stat("kvpool_router_gathers_total") == 0, "the standby sends no gather"
    assert standby.stat("kvpool_router_active") == 0 and primary.stat("kvpool_router_active") == 1

    s = w.summary()
    s["host_turns"] = len(host_turns)
    s["router_routes"] = primary.stat("kvpool_router_routes_total")
    s["router_cached_tokens_total"] = {t: primary.stat("kvpool_router_cached_tokens_total", tier=t) for t in ("gpu", "host", "disk", "remote")}
    s["daemon_fills"] = {d.name: d.stat("kvpool_daemon_fills_total", result="ok") for d in (na, nb)}
    s["rdma_pull_bytes"] = {d.name: d.stat("kvpool_daemon_rdma_pull_bytes_total") for d in (na, nb)}
    write_report("workload", s)
    assert s["verified_blocks"] > 0

    # Router accounting settles once every request finished.
    primary.wait_stat("kvpool_router_inflight", lambda v: v == 0)
    assert primary.stat("kvpool_router_held") == 0
    fe.close()
    for e in engines.values():
        e.close()
    for d in (na, nb):
        wait_until(lambda: d.stat("kvpool_daemon_leases") == 0 and d.stat("kvpool_daemon_host_pinned_slots") == 0, 10, f"{d.name} unpinned")
    assert backend_modules() == []


def test_back_to_back_turns_stick_to_the_replica_holding_the_history(cluster: Cluster) -> None:
    # One replica per node: the other replica's copy would be a remote hit,
    # so the GPU estimate (not a tie between equal host hits) is what keeps
    # the conversation where it is.
    nodes = cluster.nodes(["na", "nb"])
    router = cluster.router("router-1", extra=["--prefill-ms-per-ktok", "200"])
    engines = start_engines(cluster, nodes, per_node=1, gpu_blocks=256)
    for name in engines:
        router.wait_stat("kvpool_router_gpu_view_mode", lambda v: v == 1.0, mode="events", replica=name)
    fe = MockFrontend([router.addr], cluster.schema)
    w = Workload(fe, engines)
    first = sorted(engines)[1]
    c = Conversation(42)
    w.turn(c, candidates=[first])
    for _ in range(10):
        before = len(c.history) // BLOCK_TOKENS
        t = w.turn(c)
        assert t.replica == first, (t.rid, t.replica, t.cached)
        assert 0 < t.cached["gpu"] <= t.served.gpu_blocks * BLOCK_TOKENS, t
        assert t.served.gpu_blocks == before and t.served.pool_blocks == 0, t
    fe.close()
    for e in engines.values():
        e.close()


def test_core_and_mock_engine_import_no_backend() -> None:
    """A fresh interpreter imports the package and the test adapters
    without pulling in any backend module."""
    here = Path(__file__).parent
    code = textwrap.dedent(
        """
        import sys
        import kvpool, kvpool.aio, kvpool.collective, kvpool.fallback
        import mock_engine, hicache_kvpool, workload
        bad = sorted(m for m in sys.modules if m.split(".")[0] in ("vllm", "dynamo", "sglang", "torch"))
        assert not bad, bad
        print("ok")
        """
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=here, capture_output=True, text=True, env={"PYTHONPATH": str(here)})
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr
