"""The plugin's exported series match the registry in docs/metrics.md."""

from __future__ import annotations

import asyncio
import random
import re
from pathlib import Path
from typing import Any

from conftest import ENDPOINT

import kvpool
from kvpool_dynamo import LearnedDirectory, MediaSpan, Placer, replica_attrs
from kvpool_dynamo.testing import FakeRouter, routed

METRICS_MD = Path(__file__).resolve().parents[3] / "docs" / "metrics.md"
SECTION = "## Dynamo frontend plugin"
PREFIX = "kvpool_dynamo_"


def registered_names(text: str, heading: str) -> set[str]:
    """Metric names in the first column of the tables under ``heading``."""
    lines = text.splitlines()
    assert heading in lines, f"{heading!r} is missing from {METRICS_MD}"
    names: set[str] = set()
    for line in lines[lines.index(heading) + 1 :]:
        if line.startswith("## "):
            break
        m = re.match(r"\|\s*`([a-z0-9_]+)`", line)
        if m:
            names.add(m.group(1))
    return names


def exported_names(stats: dict[str, float]) -> set[str]:
    return {k.split("{", 1)[0] for k in stats if k.startswith(PREFIX)}


def test_exported_series_are_the_registered_ones(sock_dir: Path, schema: kvpool.Schema) -> None:
    registered = registered_names(METRICS_MD.read_text(encoding="utf-8"), SECTION)
    assert registered and all(n.startswith(PREFIX) for n in registered)

    def decide(route: dict[str, Any]) -> Any:
        if route["id"] == "miss":
            return routed(route, "n9/r0", replica_attrs(99, ENDPOINT))
        return routed(route, "n0/r0", replica_attrs(7, ENDPOINT), cached={"gpu": 64, "host": 64})

    with FakeRouter(sock_dir / "r.sock", decide) as router:
        p = Placer([str(router.path)], schema=schema, endpoint=ENDPOINT, rng=random.Random(0), timeout_ms=500)

        async def body() -> None:
            await p.place("a", [7], tokens=list(range(200)))
            await p.place("m", [7], tokens=list(range(200)), media=[MediaSpan(10, 20, None)])
            await p.place("miss", [7], tokens=list(range(200)))
            await p.lookup(list(range(200)))

        asyncio.run(body())
        p.observe_reused("a", 64)
        stats = p.stats()
        p.close()

    exported = exported_names(stats)
    assert exported <= registered, f"exported but not registered: {sorted(exported - registered)}"
    expected = set(registered)
    if not isinstance(p.directory, LearnedDirectory):
        expected.discard("kvpool_dynamo_directory_replicas")
    assert expected <= exported, f"registered but never exported: {sorted(expected - exported)}"
