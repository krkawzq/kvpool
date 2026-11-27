"""Multi-turn conversation workload over mock engines and a router."""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import kvpool
from conftest import BLOCK_TOKENS, GROUP, SCRATCH, Cluster, Daemon, Router, wait_until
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


def wait_directory(router: Router, daemon: Daemon, timeout: float = 10.0) -> None:
    """Waits until `router`'s directory holds every block `daemon` holds.
    Blocks a node stored reach routers asynchronously (directory flips), so
    a turn restricted to another node right after one on `daemon` must wait
    for them to be priced as remote hits."""
    wait_until(lambda: router.stat("kvpool_router_directory_entries", node=daemon.name) == daemon.stat("kvpool_daemon_blocks_held"), timeout, f"{router.name} directory of {daemon.name}")


class Workload:
    def __init__(self, frontend: MockFrontend, engines: dict[str, MockEngine], seed: int = 7) -> None:
        self.fe = frontend
        self.engines = engines
        self.rng = random.Random(seed)
        self.turns: list[Turn] = []
        self.n = 0

    def turn(self, conv: Conversation, *, candidates: Sequence[str] = (), user: int | None = None, reply: int = 24) -> Turn:
        """One turn, back to back with the previous one: the router learns
        the replica's new GPU blocks from its own completion bookkeeping and
        the replica's events whenever they arrive; a gathered prefix is
        fetched while the engine's own query for it may already run."""
        user = user if user is not None else self.rng.randint(48, 80)
        start = len(conv.history)
        prompt = conv.history + conversation_tokens(conv.seed, user, start)
        self.n += 1
        rid = f"c{conv.seed}-t{conv.turns}-{self.n}"
        d = self.fe.route(rid, prompt, candidates=candidates)
        eng = self.engines[d.replica]
        served = eng.serve(rid, prompt)
        self.fe.rc.started(rid)
        full = prompt + conversation_tokens(conv.seed + 10_000, reply, start + user)
        eng.decode(rid, full)
        self.fe.rc.finished(rid)
        eng.end_step()  # the replica is idle again
        t = Turn(conv.seed, rid, len(prompt), d.replica, conv.replica, dict(d.cached), d.source, served)
        self.turns.append(t)
        conv.history, conv.replica = full, d.replica
        conv.turns += 1
        return t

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
