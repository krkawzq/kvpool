"""Concurrent soak: four mock replicas on two nodes serve requests that six
frontend threads route through a primary router, while every replica also
issues random cache operations of its own (reserve and abort, query,
acquire held across steps or left to expire, touch, soft pins). At the end
nothing may be left pinned, filling, reserved or leaked, and the router may
have nothing in flight.

`KVPOOL_E2E_SOAK_S` sets the duration (default 240 s)."""

from __future__ import annotations

import os
import queue
import random
import threading
import time
import traceback
from collections import Counter
from dataclasses import dataclass, field

import pytest

import kvpool
from conftest import BLOCK_TOKENS, GROUP, Cluster, Daemon, make_schema, wait_until
from mock_engine import DataMismatch, MockEngine, MockFrontend, conversation_tokens, split_keys
from workload import start_engines, write_report

DURATION_S = float(os.environ.get("KVPOOL_E2E_SOAK_S", "240"))
FRONTENDS = 6


@dataclass
class Job:
    rid: str
    prompt: list[int]
    full: list[int]
    cacheable: bool
    done: threading.Event = field(default_factory=threading.Event)
    error: str | None = None
    pool_blocks: int = 0
    dropped: bool = False


class Soak:
    def __init__(self, fe: MockFrontend, engines: dict[str, MockEngine], seed: int) -> None:
        self.fe = fe
        self.engines = engines
        self.queues: dict[str, queue.Queue[Job]] = {n: queue.Queue() for n in engines}
        self.stop = threading.Event()
        self.errors: list[str] = []
        self.lock = threading.Lock()
        self.known: list[bytes] = []  # stored chains (concatenated keys), any node
        self.counts: Counter[str] = Counter()
        self.seed = seed

    def fail(self, where: str) -> None:
        with self.lock:
            self.errors.append(f"{where}:\n{traceback.format_exc()}")
        self.stop.set()

    def count(self, what: str, n: int = 1) -> None:
        with self.lock:
            self.counts[what] += n

    # ---- frontends --------------------------------------------------------

    def frontend(self, i: int) -> None:
        rng = random.Random(self.seed * 100 + i)
        names = sorted(self.engines)
        convs = [[] for _ in range(4)]  # token histories
        seeds = [i * 1000 + j for j in range(4)]
        n = 0
        try:
            while not self.stop.is_set():
                c = rng.randrange(len(convs))
                if len(convs[c]) > 60 * BLOCK_TOKENS:
                    convs[c], seeds[c] = [], seeds[c] + 10_000
                hist = convs[c]
                user = conversation_tokens(seeds[c], rng.randint(16, 120), len(hist))
                prompt = hist + user
                full = prompt + conversation_tokens(seeds[c] + 50_000, rng.randint(1, 40), len(prompt))
                n += 1
                rid = f"f{i}-{n}"
                cacheable = rng.random() > 0.1
                cands = [rng.choice(names)] if rng.random() < 0.3 else []
                d = self.fe.route(rid, prompt, candidates=cands, cacheable=cacheable)
                self.count(f"route_{d.source}")
                self.count("cached_tokens", d.cached_tokens)
                if rng.random() < 0.05:
                    self.fe.rc.finished(rid, "cancelled")
                    self.count("cancelled")
                    continue
                job = Job(rid, prompt, full, cacheable)
                self.queues[d.replica].put(job)
                if not job.done.wait(60):
                    raise AssertionError(f"{rid} not served by {d.replica} within 60 s")
                if job.error:
                    raise AssertionError(job.error)
                if job.dropped:
                    self.fe.rc.finished(rid, "cancelled")
                    break
                self.fe.rc.finished(rid, "completed")
                self.count("completed")
                convs[c] = full if cacheable else []
        except Exception:
            self.fail(f"frontend {i}")

    # ---- replicas ---------------------------------------------------------

    def replica(self, name: str) -> None:
        e = self.engines[name]
        rng = random.Random(hash((self.seed, name)) & 0xFFFF)
        held: list[tuple[kvpool.Lease, float]] = []
        try:
            while not self.stop.is_set():
                if rng.random() < 0.2:
                    self.random_op(e, rng, held)
                try:
                    job = self.queues[name].get(timeout=0.01)
                except queue.Empty:
                    self.random_op(e, rng, held)
                    continue
                try:
                    s = e.serve(job.rid, job.prompt, cacheable=job.cacheable)
                    self.fe.rc.started(job.rid)
                    if job.cacheable:
                        e.decode(job.rid, job.full)
                        with self.lock:
                            self.known.append(b"".join(e.keys(job.full)))
                    e.end_step()
                    job.pool_blocks = s.pool_blocks
                    self.count("pool_blocks", s.pool_blocks)
                    self.count("gpu_blocks", s.gpu_blocks)
                    self.count("discarded_blocks", s.discarded_blocks)
                except DataMismatch as x:
                    job.error = str(x)
                    raise
                finally:
                    job.done.set()
            for lease, _ in held:
                e.sched.release(lease)
            e.sched.flush()
            self.drop_queued(name)
        except Exception:
            self.fail(f"replica {name}")
            self.drop_queued(name)

    def drop_queued(self, name: str) -> None:
        """Answers the jobs still queued at the end of the run."""
        while True:
            try:
                job = self.queues[name].get_nowait()
            except queue.Empty:
                return
            job.dropped = True
            job.done.set()

    def random_op(self, e: MockEngine, rng: random.Random, held: list[tuple[kvpool.Lease, float]]) -> None:
        now = time.monotonic()
        for lease, until in list(held):
            if until <= now:
                e.sched.release(lease)
                held.remove((lease, until))
        with self.lock:
            chain = rng.choice(self.known) if self.known else None
        x = rng.random()
        if x < 0.25:
            keys = split_keys(e.schema.keys(GROUP, conversation_tokens(rng.getrandbits(30), rng.randint(1, 8) * BLOCK_TOKENS)))
            r = e.sched.reserve(GROUP, b"".join(keys), b"\0" * 16 + b"".join(keys[:-1]))
            e.sched.commit(r, ok=False)
            self.count("aborted_reservations")
        elif chain is not None and x < 0.55:
            p = e.sched.query(GROUP, chain)
            self.count(f"query_{p.status}")
            lease = e.sched.acquire(GROUP, chain, rng.choice([500, 2000, 30_000]))
            if lease.ready:
                if rng.random() < 0.3:
                    self.count("leases_left_to_expire")  # never released: reaped at TTL
                elif rng.random() < 0.5:
                    held.append((lease, now + rng.uniform(0.05, 1.0)))
                else:
                    e.sched.release(lease, start=rng.randrange(lease.ready) if lease.ready > 1 and rng.random() < 0.3 else 0)
                    e.sched.release(lease)
        elif chain is not None and x < 0.7:
            e.sched.touch(GROUP, chain)
        elif chain is not None and x < 0.75:
            e.sched.pin_prefix(GROUP, chain[: 16 * 4], 1000)
            self.count("soft_pins")
        e.end_step()


def host_ready_keys(d: Daemon, keys: set[bytes]) -> int:
    """Keys host-ready on `d`, asked one key at a time (a chain's prefix
    answer would stop at its first evicted block)."""
    s = kvpool.CacheSession.connect(d.socket, make_schema(), "scheduler", default_deadline_ms=10_000.0)
    try:
        ready = 0
        ks = sorted(keys)
        for i in range(0, len(ks), 128):
            b = s.batch()
            for k in ks[i : i + 128]:
                b.query(GROUP, k, prefetch=False)
            ready += sum(p.ready for p in b.send(10_000.0))  # type: ignore[union-attr]
        return ready
    finally:
        s.close()


@pytest.mark.slow
def test_concurrent_soak_leaves_nothing_pinned_or_leaked(cluster: Cluster) -> None:
    na, nb = cluster.nodes(["na", "nb"], host_gib=0.03125, disks=[("d0", 0.0625)])
    primary = cluster.router("router-1", extra=["--prefill-ms-per-ktok", "200", "--max-hold-s", "2"])
    cluster.router("router-2", standby=True)
    engines = start_engines(cluster, [na, nb], per_node=2, gpu_blocks=512)
    fe = MockFrontend([primary.addr], cluster.schema, timeout_ms=5000.0)
    soak = Soak(fe, engines, seed=1)
    threads = [threading.Thread(target=soak.replica, args=(n,), name=n) for n in engines]
    threads += [threading.Thread(target=soak.frontend, args=(i,), name=f"fe{i}") for i in range(FRONTENDS)]
    t0 = time.monotonic()
    for t in threads:
        t.start()
    while time.monotonic() - t0 < DURATION_S and not soak.stop.is_set():
        time.sleep(0.5)
        for d in (na, nb):
            d.proc.assert_running()
        for r in cluster.routers:
            r.proc.assert_running()
    soak.stop.set()
    end = time.monotonic() + 90
    while any(t.is_alive() for t in threads) and time.monotonic() < end:
        for n in engines:
            soak.drop_queued(n)
        time.sleep(0.05)
    assert not soak.errors, "\n".join(soak.errors)
    assert soak.counts["completed"] > 100, soak.counts

    primary.wait_stat("kvpool_router_inflight", lambda v: v == 0, timeout=30)
    assert primary.stat("kvpool_router_held") == 0
    stored = {k for c in soak.known for k in split_keys(c)}
    for e in engines.values():
        e.close()
    fe.close()
    report: dict[str, object] = {"duration_s": round(time.monotonic() - t0, 1), "counts": dict(soak.counts), "distinct_keys": len(stored)}
    for d in (na, nb):
        wait_until(
            lambda: d.stat("kvpool_daemon_leases") == 0 and d.stat("kvpool_daemon_reservations") == 0 and d.stat("kvpool_daemon_soft_pins") == 0,
            40,
            f"{d.name}: leases, reservations and soft pins end",
        )
        m = d.metrics()
        assert m.get("kvpool_daemon_host_pinned_slots", 0.0) == 0 and m.get('kvpool_daemon_host_pinned_slots{class="0"}', 0.0) == 0
        assert m.get('kvpool_daemon_host_filling_slots{class="0"}', 0.0) == 0
        assert m.get('kvpool_daemon_retired_slots{class="0"}', 0.0) == 0
        errors = {k: v for k, v in m.items() if k.startswith("kvpool_daemon_op_errors_total") and v}
        # A lease reaped at its TTL is still released by its holder, and a
        # late release of a lease lost with the session finds it gone.
        unexpected = {k: v for k, v in errors.items() if 'code="expired"' not in k and 'code="gone"' not in k}
        assert not unexpected, errors
        used = d.stat("kvpool_daemon_host_used_slots")
        ready = host_ready_keys(d, stored)
        assert d.stat("kvpool_daemon_host_used_slots") == used
        assert used == ready, f"{d.name}: {used} host slots in use, {ready} host-ready blocks"
        report[d.name] = {"host_used_slots": used, "op_errors": errors, "fills_ok": metric_sum(m, "kvpool_daemon_fills_total", 'result="ok"'), "evictions": metric_sum(m, "kvpool_daemon_evictions_total", "")}
    report["router"] = {k: v for k, v in primary.metrics().items() if k.startswith(("kvpool_router_routes_total", "kvpool_router_cached_tokens_total", "kvpool_router_gathers_total", "kvpool_router_hold"))}
    write_report("soak", report)


def metric_sum(m: dict[str, float], name: str, label: str) -> float:
    return sum(v for k, v in m.items() if k.startswith(name) and label in k)
