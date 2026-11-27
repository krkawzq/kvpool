from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

import kvpool


class Collect(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def collect() -> Iterator[Collect]:
    h = Collect()
    root = logging.getLogger("kvtest")
    root.addHandler(h)
    root.setLevel(logging.DEBUG)
    yield h
    root.removeHandler(h)
    kvpool.init_logging()


def wait_records(h: Collect, pred: Callable[[logging.LogRecord], bool], timeout: float = 5.0) -> list[logging.LogRecord]:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        got = [r for r in h.records if pred(r)]
        if got:
            return got
        time.sleep(0.01)
    return []


def unreachable(schema: kvpool.Schema, tmp_path: Path) -> None:
    with kvpool.CacheSession.connect(str(tmp_path / "none.sock"), schema, connect_timeout_ms=50.0, reconnect_max_ms=20.0) as s:
        assert s.state == "detached"


def test_sdk_events_reach_python_loggers(collect: Collect, schema: kvpool.Schema, tmp_path: Path) -> None:
    assert kvpool.init_logging(logger="kvtest.pool", level="DEBUG") is False  # installed at import
    unreachable(schema, tmp_path)
    got = wait_records(collect, lambda r: "daemon not reachable" in r.getMessage())
    assert got, [r.getMessage() for r in collect.records]
    r = got[0]
    assert r.name == "kvtest.pool.sdk.session" and r.levelno == logging.DEBUG
    assert "socket=" in r.getMessage()


def test_the_level_filters_native_events(collect: Collect, schema: kvpool.Schema, tmp_path: Path) -> None:
    kvpool.init_logging(logger="kvtest.quiet", level="warning")
    unreachable(schema, tmp_path)
    time.sleep(0.3)
    assert not [r for r in collect.records if r.name.startswith("kvtest.quiet") and r.levelno < logging.WARNING]
    # A directive per module turns one target up.
    kvpool.init_logging(logger="kvtest.loud", level="warn,kvpool_sdk::session=debug")
    unreachable(schema, tmp_path)
    assert wait_records(collect, lambda r: r.name == "kvtest.loud.sdk.session" and r.levelno == logging.DEBUG)


def test_an_invalid_level_is_refused() -> None:
    with pytest.raises(ValueError):
        kvpool.init_logging(level="kvpool_sdk=loudest")
