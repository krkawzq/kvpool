"""The metrics registry (`docs/v2/metrics.md`) against what the running
components export: every series a daemon's or router's `/metrics`, an SDK
session's or a router client's `stats()` carries is a registered name of
its section, and every registered daemon and router name is exported once
the components did some work (a few routed turns, a gather across nodes,
write-back, an expired lease)."""

from __future__ import annotations

import re
import time
from pathlib import Path

import kvpool
from conftest import BLOCK_TOKENS, GROUP, Cluster, wait_until
from mock_engine import MockFrontend
from workload import Conversation, Workload, start_engines, wait_directory

REGISTRY = Path(__file__).resolve().parents[2] / "docs" / "v2" / "metrics.md"
_ROW = re.compile(r"^\| `(kvpool_[a-z0-9_]+)` \|")
_HIST = ("_bucket", "_sum", "_count")

# Registered names that only exist under conditions this cluster does not
# create, with the reason.
CONDITIONAL = {
    # Rail and peer health series exist per configured rail/peer; this
    # cluster has them, but a peer link only backs off after a failure.
    "kvpool_daemon_peer_backoff_seconds": "a peer back-off needs an unreachable peer",
}


def registry() -> dict[str, set[str]]:
    """Registered names by section title."""
    sections: dict[str, set[str]] = {}
    title = ""
    for line in REGISTRY.read_text().splitlines():
        if line.startswith("## "):
            title = line[3:].strip()
            continue
        m = _ROW.match(line)
        if m and title:
            sections.setdefault(title, set()).add(m.group(1))
    return sections


def section(prefix: str) -> set[str]:
    names = {n for names in registry().values() for n in names if n.startswith(prefix)}
    assert names, f"no {prefix} names in {REGISTRY}"
    return names


def names(series: dict[str, float], registered: set[str]) -> set[str]:
    """Metric names of `series` keys (labels and histogram suffixes dropped)."""
    out = set()
    for key in series:
        name = key.split("{", 1)[0]
        if name not in registered:
            for suffix in _HIST:
                if name.endswith(suffix) and name[: -len(suffix)] in registered:
                    name = name[: -len(suffix)]
                    break
        out.add(name)
    return out


def check(what: str, exported: set[str], registered: set[str], prefix: str, *, complete: bool = True) -> None:
    """`complete`: the component exports every registered name up front (the
    SDK creates a series at its first event instead)."""
    ours = {n for n in exported if n.startswith(prefix)}
    unregistered = sorted(ours - registered)
    assert not unregistered, f"{what} exports names missing from {REGISTRY.name}: {unregistered}"
    if complete:
        missing = sorted(registered - ours - set(CONDITIONAL))
        assert not missing, f"{what} does not export registered names: {missing}"


def test_exported_metric_names_match_the_registry(cluster: Cluster) -> None:
    na, nb = cluster.nodes(["na", "nb"])
    prior = ["--prefill-ms-per-ktok", "200"]
    primary = cluster.router("router-1", extra=prior)
    standby = cluster.router("router-2", standby=True, extra=prior)
    engines = start_engines(cluster, [na, nb], per_node=1, gpu_blocks=256)
    for name in engines:
        primary.wait_stat("kvpool_router_gpu_view_mode", lambda v: v == 1.0, mode="events", replica=name)
    fe = MockFrontend([primary.addr, standby.addr], cluster.schema)
    w = Workload(fe, engines)
    a, b = sorted(engines)

    # Turns on one node, then the same conversation restricted to the other
    # (a remote hit gathered there), and an uncacheable request.
    c = Conversation(5)
    for _ in range(3):
        w.turn(c, candidates=[a] if c.replica is None else ())
    wait_directory(primary, na)
    w.turn(c, candidates=[b])
    w.turn(c)
    fe.route("plain", list(range(4 * BLOCK_TOKENS)), cacheable=False)
    fe.rc.finished("plain")
    eng = engines[a]
    wait_until(lambda: na.stat("kvpool_daemon_writeback_blocks_total", result="ok") > 0, 20, "write-back on na")

    # A notify lease that expires.
    keys = b"".join(eng.keys(c.history)[:2])
    lease = eng.sched.acquire(GROUP, keys, 50, notify=True)
    assert lease.ready == 2
    wait_until(lambda: na.stat("kvpool_daemon_lease_expired_total") >= 1, 10, "lease expiry")
    eng.poll_wakeups()
    # A deferred op the daemon refuses (an op error): a load report for a
    # replica this session did not register.
    eng.sched.report(kvpool.LoadReport("na/unregistered", 1))
    eng.sched.flush()
    wait_until(lambda: na.stat("kvpool_daemon_op_errors_total") >= 1, 10, "op error")
    eng.end_step()
    time.sleep(1.2)  # one node_stats period, so routers saw every node

    registered = {
        "daemon": section("kvpool_daemon_"),
        "router": section("kvpool_router_"),
        "sdk": section("kvpool_sdk_"),
    }
    daemon_names = names(na.metrics(), registered["daemon"]) | names(nb.metrics(), registered["daemon"])
    check("daemons", daemon_names, registered["daemon"], "kvpool_daemon_")
    router_names = names(primary.metrics(), registered["router"]) | names(standby.metrics(), registered["router"])
    check("routers", router_names, registered["router"], "kvpool_router_")
    # SDK names come from both a scheduler session and a router client; the
    # registry section covers both.
    sdk = names(eng.sched.stats(), registered["sdk"]) | names(eng.worker.stats(), registered["sdk"]) | names(fe.rc.stats(), registered["sdk"])
    check("SDK sessions and router client", sdk, registered["sdk"], "kvpool_sdk_", complete=False)

    fe.close()
    for e in engines.values():
        e.close()
