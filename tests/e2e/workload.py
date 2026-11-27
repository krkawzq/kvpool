"""Multi-turn conversation workload over mock engines and a router."""

from __future__ import annotations

import json
import random
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import kvpool
from conftest import BLOCK_TOKENS, GROUP, SCRATCH, Cluster, Daemon
from mock_engine import MockEngine, MockFrontend, MockGpuCache, Served, conversation_tokens

PAGES = (3840, 3840)  # two "layers" of one 7680-byte block


@dataclass
class Conversation:
    seed: int
    history: list[int] = field(default_factory=list)
    replica: str | None = None
    turns: int = 0


@dataclass
class Turn:
    conv: int
    rid: str
    prompt_tokens: int
    replica: str
    previous: str | None
    cached: dict[str, int]
    source: str
    served: Served


def start_engines(cluster: Cluster, daemons: Sequence[Daemon], per_node: int, gpu_blocks: int, **kw: object) -> dict[str, MockEngine]:
    engines = {}
    for d in daemons:
        for r in range(per_node):
            name = f"{d.name}/r{r}"
            spec = kvpool.ReplicaSpec(name, d.name, cluster.schema.fingerprint, gpu_blocks, {"e2e.index": str(len(engines))})
            engines[name] = MockEngine(d.socket, cluster.schema, spec, MockGpuCache(gpu_blocks, PAGES), group=GROUP, **kw)  # type: ignore[arg-type]
    for e in engines.values():
        e.end_step()  # first report: load and the GPU snapshot of the new generation
    return engines


class Workload:
    def __init__(self, frontend: MockFrontend, engines: dict[str, MockEngine], seed: int = 7) -> None:
        self.fe = frontend
        self.engines = engines
        self.rng = random.Random(seed)
        self.turns: list[Turn] = []
        self.n = 0
        self.gather_waits_timed_out = 0

    def turn(self, conv: Conversation, *, candidates: Sequence[str] = (), user: int | None = None, reply: int = 24, think_s: float = 0.05) -> Turn:
        user = user if user is not None else self.rng.randint(48, 80)
        start = len(conv.history)
        prompt = conv.history + conversation_tokens(conv.seed, user, start)
        self.n += 1
        rid = f"c{conv.seed}-t{conv.turns}-{self.n}"
        d = self.fe.route(rid, prompt, candidates=candidates)
        eng = self.engines[d.replica]
        if d.cached["remote"]:
            gpu = d.cached["gpu"] // BLOCK_TOKENS
            self.wait_gather(eng, prompt, sum(d.cached.values()) // BLOCK_TOKENS - gpu, gpu)
        served = eng.serve(rid, prompt)
        self.fe.rc.started(rid)
        full = prompt + conversation_tokens(conv.seed + 10_000, reply, start + user)
        eng.decode(rid, full)
        self.fe.rc.finished(rid)
        eng.end_step()  # the replica is idle again
        # The user's think time: the replica's GPU events reach the router
        # asynchronously, after the request finished (see the package I report).
        time.sleep(think_s)
        t = Turn(conv.seed, rid, len(prompt), d.replica, conv.replica, dict(d.cached), d.source, served)
        self.turns.append(t)
        conv.history, conv.replica = full, d.replica
        conv.turns += 1
        return t

    def wait_gather(self, eng: MockEngine, prompt: list[int], blocks: int, skip: int, timeout: float = 5.0) -> None:
        """Lets the router's gather begin before the request reaches the
        engine, as the frontend-to-engine hop does in a deployment: the
        engine's own prefetching query issued while the gather is starting
        the same fills is answered absent (see the package I report)."""
        keys = b"".join(eng.keys(prompt)[skip : skip + blocks])
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            p = eng.sched.query(GROUP, keys, prefetch=False)
            if p.ready + p.pending >= blocks:
                return
            time.sleep(0.002)
        self.gather_waits_timed_out += 1

    def summary(self) -> dict[str, object]:
        tiers: Counter[str] = Counter()
        for t in self.turns:
            tiers.update(t.cached)
        sticky = [t for t in self.turns if t.previous is not None]
        return {
            "turns": len(self.turns),
            "routed_by_router": sum(t.source == "router" for t in self.turns),
            "placements": Counter(t.replica for t in self.turns),
            "sticky_turns": sum(t.replica == t.previous for t in sticky),
            "follow_up_turns": len(sticky),
            "prompt_tokens": sum(t.prompt_tokens for t in self.turns),
            "router_cached_tokens": dict(tiers),
            "engine_gpu_tokens": sum(t.served.gpu_blocks for t in self.turns) * BLOCK_TOKENS,
            "engine_pool_tokens": sum(t.served.pool_blocks for t in self.turns) * BLOCK_TOKENS,
            "engine_computed_tokens": sum(t.served.computed_blocks for t in self.turns) * BLOCK_TOKENS,
            "verified_blocks": sum(e.verified_blocks for e in self.engines.values()),
        }


def write_report(name: str, data: dict[str, object]) -> Path:
    out = SCRATCH / "reports" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, default=lambda o: dict(o) if isinstance(o, Counter) else str(o)))
    return out
