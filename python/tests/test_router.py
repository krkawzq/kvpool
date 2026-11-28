from __future__ import annotations

import asyncio
import sys
import threading
from collections.abc import Sequence
from pathlib import Path

import pytest

import kvpool
import kvpool.aio
from conftest import FakeServer, wait_for


def request(id: str, tokens: int = 200, **kw: object) -> kvpool.RouteRequest:
    kw.setdefault("candidates", ["n0/r0", "n0/r1"])
    kw.setdefault("tenant", b"t")
    return kvpool.RouteRequest(id, "test-schema", tokens=list(range(tokens)), **kw)  # type: ignore[arg-type]


def test_routes_with_local_keys(router: FakeServer, schema: kvpool.Schema) -> None:
    rc = kvpool.RouterClient([router.endpoint], timeout_ms=500, schemas=[schema])
    d = rc.route(request("a"))
    assert (d.source, d.replica, d.node, d.fallback_reason) == ("router", "n0/r0", "n0", None)
    assert d.cached == {"gpu": 64, "host": 128, "disk": 0, "remote": 0} and d.cached_tokens == 192
    assert d.attrs["dynamo.instance_id"] == "n0/r0-id"
    assert d.keys == schema.keys(8, list(range(200)), b"t")
    assert router.stats()["inputs"] == ["keys"]
    rc.started("a")
    rc.finished("a", "failed")
    assert wait_for(lambda: router.stats()["finished"] == [["a", "failed"]])
    assert rc.active_endpoint == 0
    rc.close()


def test_unknown_schema_sends_tokens(router: FakeServer) -> None:
    rc = kvpool.RouterClient([router.endpoint], timeout_ms=500)
    d = rc.route(request("a", tokens=130))
    assert d.keys is not None and len(d.keys) == 16
    assert router.stats()["inputs"] == ["tokens"]


def test_timeout_and_rejection_fall_back(router: FakeServer, schema: kvpool.Schema) -> None:
    rc = kvpool.RouterClient([router.endpoint], timeout_ms=300, schemas=[schema], fallback=kvpool.Random(seed=1))
    rc.route(request("warm"))
    router.cmd("silent")
    d = rc.route(request("t"))
    assert (d.source, d.fallback_reason) == ("fallback", "timeout")
    assert d.replica in ("n0/r0", "n0/r1") and d.keys is not None
    router.cmd("error")
    assert rc.route(request("e")).fallback_reason == "rejected"
    with pytest.raises(kvpool.BadRequest):
        rc.route(request("n", candidates=[]))
    assert rc.stats()['kvpool_sdk_route_fallback_total{reason="timeout"}'] == 1
    rc.close()


def test_lookup_returns_replicas(router: FakeServer, schema: kvpool.Schema) -> None:
    rc = kvpool.RouterClient([router.endpoint], timeout_ms=500, schemas=[schema])
    r = rc.lookup("test-schema", tokens=list(range(200)), tenant=b"t")
    assert (r["prompt_tokens"], r["hit_tokens"], r["endpoint"]) == (200, 100, 0)
    (rep,) = r["replicas"]
    assert rep["name"] == "n0/r0" and rep["attached"] and rep["queued_tokens"] == 1000
    raw = b"".join(t.to_bytes(4, "little") for t in range(200))
    assert rc.lookup("test-schema", token_bytes=raw, tenant=b"t")["prompt_tokens"] == 200
    assert router.stats()["lookups"] == ["keys", "keys"]
    assert router.stats()["routes"] == 0
    with pytest.raises(ValueError):
        rc.lookup("test-schema", tokens=[1], token_bytes=raw)
    with pytest.raises(kvpool.BadRequest):
        rc.lookup("test-schema", token_bytes=b"\x00\x01")
    router.cmd("error")
    with pytest.raises(kvpool.BadRequest):
        rc.lookup("test-schema", tokens=[1, 2, 3])
    router.cmd("silent")
    with pytest.raises(kvpool.KvpoolError):
        rc.lookup("test-schema", tokens=[1, 2, 3])
    rc.close()


def test_aio_lookup(router: FakeServer) -> None:
    rc = kvpool.RouterClient([router.endpoint], timeout_ms=500)
    r = asyncio.run(kvpool.aio.lookup(rc, "other", tokens=list(range(64))))
    assert r["hit_tokens"] == 32
    assert router.stats()["lookups"] == ["tokens"]
    rc.close()


def test_probe_interval_is_configurable(router: FakeServer) -> None:
    rc = kvpool.RouterClient([router.endpoint], probe_interval_ms=50.0)
    assert rc.active_endpoint == 0
    with pytest.raises(ValueError):
        kvpool.RouterClient([router.endpoint], probe_interval_ms=-1.0)
    rc.close()


class Recorder:
    """A Python fallback: picks the last candidate and records calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.lock = threading.Lock()

    def pick(self, request: kvpool.RouteRequest, candidates: Sequence[str]) -> str | None:
        with self.lock:
            self.calls.append(("pick", request.id))
        return candidates[-1] if candidates else None

    def started(self, id: str, replica: str) -> None:
        with self.lock:
            self.calls.append(("started", f"{id}@{replica}"))

    def finished(self, id: str) -> None:
        with self.lock:
            self.calls.append(("finished", id))


def test_python_fallbacks_are_injected(sock_dir: Path) -> None:
    rec = Recorder()
    assert isinstance(rec, kvpool.Fallback)
    rc = kvpool.RouterClient([str(sock_dir / "absent.sock")], timeout_ms=50, fallback=rec)
    d = rc.route(request("p"))
    assert (d.source, d.fallback_reason, d.replica) == ("fallback", "unreachable", "n0/r1")
    rc.finished("p")
    assert rec.calls == [("pick", "p"), ("started", "p@n0/r1"), ("finished", "p")]
    assert rc.active_endpoint is None


class Broken:
    def pick(self, request: kvpool.RouteRequest, candidates: Sequence[str]) -> str | None:
        raise RuntimeError("policy bug")

    def started(self, id: str, replica: str) -> None:
        pass

    def finished(self, id: str) -> None:
        pass


def test_a_failing_fallback_picks_the_first_candidate(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[BaseException | None] = []
    monkeypatch.setattr(sys, "unraisablehook", lambda u: seen.append(u.exc_value))
    rc = kvpool.RouterClient([], fallback=Broken())
    d = rc.route(request("b"))
    assert (d.replica, d.fallback_reason) == ("n0/r0", "no_router")
    assert len(seen) == 1 and isinstance(seen[0], RuntimeError)


def test_failover_to_the_backup(sock_dir: Path, router: FakeServer, schema: kvpool.Schema) -> None:
    primary = FakeServer(["router", str(sock_dir / "p.sock")])
    try:
        primary.cmd("silent")
        router.cmd("route n9/r9 n9 0")
        rc = kvpool.RouterClient([primary.endpoint, router.endpoint], timeout_ms=300, failover_after=2, schemas=[schema])
        assert rc.route(request("1")).fallback_reason == "timeout"
        assert rc.route(request("2")).fallback_reason == "timeout"
        assert rc.active_endpoint == 1
        d = rc.route(request("3"))
        assert (d.source, d.replica) == ("router", "n9/r9")
    finally:
        primary.close()


def test_asyncio_route(router: FakeServer, schema: kvpool.Schema) -> None:
    rc = kvpool.RouterClient([router.endpoint], timeout_ms=500, schemas=[schema], fallback=kvpool.LeastInflight())

    async def main() -> list[kvpool.RouteDecision]:
        return await asyncio.gather(*(kvpool.aio.route(rc, request(f"r{i}")) for i in range(8)))

    out = asyncio.run(main())
    assert [d.source for d in out] == ["router"] * 8


def test_route_request_validation() -> None:
    with pytest.raises(ValueError):
        kvpool.RouteRequest("x", "s")
    with pytest.raises(ValueError):
        kvpool.RouteRequest("x", "s", keys=b"\0" * 16)
    with pytest.raises(kvpool.BadRequest):
        kvpool.RouteRequest("x", "s", tokens=[1], candidates=["bad name"])
    r = kvpool.RouteRequest("x", "s", keys=b"\0" * 32, group=8, candidates=["a/b"])
    assert (r.id, r.candidates) == ("x", ["a/b"])
