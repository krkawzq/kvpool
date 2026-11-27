from __future__ import annotations

import os
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

import kvpool

ENDPOINT = "dynamo.backend.generate"


def make_schema() -> kvpool.Schema:
    return kvpool.Schema(
        "test-schema",
        0xFEED,
        64,
        64,
        [
            kvpool.GroupSpec(8, "full", 4096, "replicated", 1),
            kvpool.GroupSpec(9, "sliding", 4096, "per_rank", 2, window_tokens=128),
        ],
    )


@pytest.fixture
def schema() -> kvpool.Schema:
    return make_schema()


@pytest.fixture
def sock_dir() -> Iterator[Path]:
    # Unix socket names are limited to 108 bytes.
    base = Path("/tmp") / f"kvdyn-{os.getpid()}-{time.monotonic_ns()}"
    base.mkdir()
    yield base
    for p in base.iterdir():
        p.unlink()
    base.rmdir()
