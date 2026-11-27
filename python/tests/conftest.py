"""Fixtures: a schema and fake daemon/router processes.

The fakes are the Rust ones of ``kvpool_sdk::testing``, run through the
``fake_server`` example binary (``cargo build -p kvpool-sdk --example
fake_server --features testing``); ``KVPOOL_FAKE_SERVER`` names it.
"""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import json
import pytest

import kvpool


def fake_server_binary() -> str:
    path = os.environ.get("KVPOOL_FAKE_SERVER", "")
    if not path or not os.access(path, os.X_OK):
        pytest.skip("KVPOOL_FAKE_SERVER does not name the fake_server binary")
    return path


class FakeServer:
    """One fake daemon or router process, steered over stdin."""

    def __init__(self, args: list[str]) -> None:
        self.proc = subprocess.Popen(
            [fake_server_binary(), *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
        )
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline().strip()
        assert line.startswith("ready "), line
        self.endpoint = line.split(" ", 1)[1]

    def cmd(self, line: str) -> str:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        answer = self.proc.stdout.readline().strip()
        assert not answer.startswith("error"), answer
        return answer

    def stats(self) -> dict[str, Any]:
        out: dict[str, Any] = json.loads(self.cmd("stats"))
        return out

    def close(self) -> None:
        if self.proc.poll() is None:
            assert self.proc.stdin is not None
            self.proc.stdin.close()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def wait_for(cond: Callable[[], bool], timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.002)
    return cond()


def make_schema(fingerprint: int = 0xFEED) -> kvpool.Schema:
    return kvpool.Schema(
        "test-schema",
        fingerprint,
        64,
        192,
        [
            kvpool.GroupSpec(8, "full", 4096, "replicated", 1),
            kvpool.GroupSpec(9, "sliding", 4096, "per_rank", 2, window_tokens=128),
        ],
    )


@pytest.fixture
def schema() -> kvpool.Schema:
    return make_schema()


def keys_of(schema: kvpool.Schema, blocks: int, seed: int = 0) -> bytes:
    tokens = [(t * 31 + seed) % (1 << 31) for t in range(blocks * 64)]
    return schema.keys(8, tokens)


def parents_of(keys: bytes) -> bytes:
    return (b"\0" * 16 + keys)[: len(keys)]


@pytest.fixture
def sock_dir() -> Iterator[Path]:
    # Short paths: Unix socket names are limited to 108 bytes.
    base = Path("/tmp") / f"kvpy-{os.getpid()}-{time.monotonic_ns()}"
    base.mkdir()
    yield base
    for p in base.iterdir():
        p.unlink()
    base.rmdir()


@pytest.fixture
def daemon(sock_dir: Path, schema: kvpool.Schema) -> Iterator[FakeServer]:
    schema_file = sock_dir / "schema.json"
    schema_file.write_text(schema.to_json())
    d = FakeServer(["daemon", str(sock_dir / "d.sock"), str(schema_file), "256"])
    yield d
    d.close()


@pytest.fixture
def router(sock_dir: Path) -> Iterator[FakeServer]:
    r = FakeServer(["router", str(sock_dir / "r.sock")])
    yield r
    r.close()
