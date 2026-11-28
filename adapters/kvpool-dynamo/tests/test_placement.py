from __future__ import annotations

import asyncio
import random
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from conftest import ENDPOINT

import kvpool
from kvpool_dynamo import MediaSpan, Placer, block_extras, replica_attrs
from kvpool_dynamo.testing import FakeRouter, error, held, looked_up, routed

TOKENS = list(range(200))


def attrs(instance: int, rank: int | None = None) -> dict[str, str]:
    return replica_attrs(instance, ENDPOINT, dp_rank=rank)


def make_placer(endpoints: Sequence[Path | str], schema: kvpool.Schema | str, **kw: Any) -> Placer:
    kw.setdefault("timeout_ms", 500)
    return Placer(
        [str(e) for e in endpoints],
        schema=schema,
        endpoint=ENDPOINT,
        rng=random.Random(0),
        **kw,
    )


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def lifecycle(router: FakeRouter) -> list[tuple[str, str, str | None]]:
    return [(r["op"], r["id"], r.get("outcome")) for r in router.requests if r["op"] in ("started", "finished")]


def test_router_choice_maps_to_its_instance_with_local_keys(sock_dir: Path, schema: kvpool.Schema) -> None:
    def decide(route: dict[str, Any]) -> Any:
        return routed(route, "n0/r1", attrs(9, 0), cached={"gpu": 64, "host": 64})

    with FakeRouter(sock_dir / "r.sock", decide) as router:
        p = make_placer([router.path], schema)
        placement = run(
            p.place("a", [7, 9], tokens=TOKENS, tenant="dynamo-cache-salt:s", lora=("ad", "/p"), session="s1")
        )
        assert (placement.source, placement.instance_id, placement.dp_rank, placement.replica) == ("router", 9, 0, "n0/r1")
        assert placement.cached == {"gpu": 64, "host": 64, "disk": 0, "remote": 0} and placement.cached_tokens == 128
        expected = schema.keys(8, TOKENS, b"dynamo-cache-salt:s", b"ad\0/p")
        assert placement.keys == expected
        [route] = router.ops("route")
        assert route["input"] == {"type": "keys", "group": 8, "keys": expected}
        assert (route["tenant"], route["adapter"], route["session"]) == (b"dynamo-cache-salt:s", b"ad\0/p", "s1")
        assert route["cacheable"] is True and route["prompt_tokens"] == len(TOKENS)
        # Nothing is known about instances 7 and 9 yet: any replica may serve.
        assert route["candidates"] == []
        p.started("a")
        p.finished("a", "failed")
        assert router.wait_for(lambda r: len(lifecycle(r)) == 2)
        assert lifecycle(router) == [("started", "a", None), ("finished", "a", "failed")]
        assert not p.live()
        p.close()


def test_learned_replicas_become_exact_candidates(sock_dir: Path, schema: kvpool.Schema) -> None:
    unconstrained = 0

    def decide(route: dict[str, Any]) -> Any:
        nonlocal unconstrained
        if route["candidates"]:
            name = sorted(route["candidates"])[0]
        else:
            name = "n0/r0" if unconstrained == 0 else "n0/r1"
            unconstrained += 1
        return routed(route, name, attrs(7 if name == "n0/r0" else 9))

    with FakeRouter(sock_dir / "r.sock", decide) as router:
        p = make_placer([router.path], schema)

        async def body() -> None:
            for i in range(3):
                await p.place(f"r{i}", [7, 9], tokens=TOKENS)
            await p.place("new", [7, 9, 11], tokens=TOKENS)
            p.retain([9])
            await p.place("after", [9], tokens=TOKENS)

        run(body())
        routes = router.ops("route")
        assert [sorted(r["candidates"]) for r in routes] == [[], [], ["n0/r0", "n0/r1"], [], ["n0/r1"]]
        assert p.live()["after"].instance_id == 9


def test_multimodal_prompts_carry_block_extras(sock_dir: Path, schema: kvpool.Schema) -> None:
    tokens = list(range(256))
    with FakeRouter(sock_dir / "r.sock", lambda route: routed(route, "n0/r0", attrs(7))) as router:
        p = make_placer([router.path], schema)

        async def body() -> list[Any]:
            a = await p.place("a", [7], tokens=tokens, media=[MediaSpan(70, 100, "img-a")])
            b = await p.place("b", [7], tokens=tokens, media=[MediaSpan(70, 100, "img-b")])
            return [a, b]

        a, b = run(body())
        extras = block_extras(64, [MediaSpan(70, 100, "img-a")], len(tokens))
        assert extras is not None and [blk for blk, _ in extras] == [1, 2]
        assert a.keys == schema.keys(8, tokens, extras=extras)
        plain = schema.keys(8, tokens)
        # Same placeholder tokens, different images: keys differ from block 1 on.
        assert a.keys[:16] == b.keys[:16] == plain[:16]
        assert a.keys[16:32] != b.keys[16:32] and a.keys[16:32] != plain[16:32]
        assert [r["input"]["keys"] for r in router.ops("route")] == [a.keys, b.keys]


def test_media_without_a_hash_is_placed_by_load_only(sock_dir: Path, schema: kvpool.Schema) -> None:
    with FakeRouter(sock_dir / "r.sock", lambda route: routed(route, "n0/r0", attrs(7))) as router:
        p = make_placer([router.path], schema)
        placement = run(p.place("m", [7], tokens=TOKENS, media=[MediaSpan(10, 20, None)]))
        assert (placement.source, placement.cacheable, placement.keys) == ("router", False, None)
        [route] = router.ops("route")
        assert route["cacheable"] is False and route["input"]["keys"] == b""
        assert p.stats()['kvpool_dynamo_uncacheable_total{reason="media_without_hash"}'] == 1


def test_media_needs_the_schema_to_be_keyed(sock_dir: Path) -> None:
    with FakeRouter(sock_dir / "r.sock", lambda route: routed(route, "n0/r0", attrs(7))) as router:
        p = make_placer([router.path], "test-schema")
        assert run(p.place("t", [7], tokens=TOKENS)).cacheable
        assert not run(p.place("m", [7], tokens=TOKENS, media=[MediaSpan(0, 8, "img")])).cacheable
        routes = router.ops("route")
        assert routes[0]["input"]["type"] == "tokens" and routes[0]["cacheable"] is True
        assert routes[1]["cacheable"] is False


@pytest.mark.parametrize(
    ("replica_attrs_", "miss"),
    [(attrs(99), "unreachable_replica"), (replica_attrs(7, "other.backend.generate"), "unknown_replica")],
)
def test_a_choice_this_frontend_cannot_reach_is_placed_locally(
    sock_dir: Path, schema: kvpool.Schema, replica_attrs_: dict[str, str], miss: str
) -> None:
    with FakeRouter(sock_dir / "r.sock", lambda route: routed(route, "n9/r0", replica_attrs_)) as router:
        p = make_placer([router.path], schema)
        placement = run(p.place("x", [7, 9], tokens=TOKENS))
        assert (placement.source, placement.reason) == ("local", miss)
        assert placement.instance_id in (7, 9) and placement.keys is None
        # The router is told at once that its choice does not run.
        assert router.wait_for(lambda r: lifecycle(r) == [("finished", "x", "cancelled")])
        p.started("x")
        p.finished("x")
        assert not router.wait_for(lambda r: len(lifecycle(r)) > 1, timeout=0.2)


def test_a_silent_router_falls_back_among_known_replicas(sock_dir: Path, schema: kvpool.Schema) -> None:
    with FakeRouter(sock_dir / "r.sock") as router:
        p = make_placer([router.path], schema, timeout_ms=100)
        p.directory.learn("n0/r0", attrs(7))
        p.directory.learn("n0/r1", attrs(9))

        async def body() -> list[Any]:
            a = await p.place("a", [7, 9], tokens=TOKENS)
            b = await p.place("b", [7, 9], tokens=TOKENS)
            p.finished("a")
            c = await p.place("c", [7, 9], tokens=TOKENS)
            return [a, b, c]

        a, b, c = run(body())
        assert {x.source for x in (a, b, c)} == {"fallback"} and a.reason == "timeout"
        assert {a.instance_id, b.instance_id} == {7, 9}
        assert c.instance_id == a.instance_id
        assert a.keys == schema.keys(8, TOKENS)


def test_unreachable_routers_and_unknown_instances_place_by_local_load(sock_dir: Path, schema: kvpool.Schema) -> None:
    p = make_placer([sock_dir / "absent.sock"], schema, timeout_ms=50)

    async def body() -> list[Any]:
        return [await p.place(f"l{i}", [7, 9], tokens=TOKENS) for i in range(4)]

    placed = run(body())
    assert {(x.source, x.reason) for x in placed} == {("local", "no_candidates")}
    assert sorted(x.instance_id for x in placed) == [7, 7, 9, 9]
    assert p.stats()['kvpool_dynamo_placements_total{source="local"}'] == 4


class Last:
    """A Python fallback: the last candidate."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.lock = threading.Lock()

    def pick(self, request: kvpool.RouteRequest, candidates: Sequence[str]) -> str | None:
        with self.lock:
            self.calls.append(f"pick {sorted(candidates)}")
        return sorted(candidates)[-1] if candidates else None

    def started(self, id: str, replica: str) -> None:
        with self.lock:
            self.calls.append(f"started {id}@{replica}")

    def finished(self, id: str) -> None:
        with self.lock:
            self.calls.append(f"finished {id}")


def test_an_injected_fallback_places_when_no_router_answers(sock_dir: Path, schema: kvpool.Schema) -> None:
    fallback = Last()
    p = make_placer([sock_dir / "absent.sock"], schema, timeout_ms=50, fallback=fallback)
    p.directory.learn("n0/r0", attrs(7))
    p.directory.learn("n0/r1", attrs(9, 1))
    placement = run(p.place("f", [7, 9], tokens=TOKENS))
    assert (placement.source, placement.reason, placement.instance_id, placement.dp_rank) == ("fallback", "unreachable", 9, 1)
    p.finished("f")
    assert fallback.calls == ["pick ['n0/r0', 'n0/r1']", "started f@n0/r1", "finished f"]


def test_a_hold_extends_the_wait_for_the_router(sock_dir: Path, schema: kvpool.Schema) -> None:
    def decide(route: dict[str, Any]) -> Any:
        return [held(route, 400), 0.2, routed(route, "n0/r1", attrs(9), held_ms=200)]

    with FakeRouter(sock_dir / "r.sock", decide):
        p = make_placer([sock_dir / "r.sock"], schema, timeout_ms=50)
        placement = run(p.place("h", [7, 9], tokens=TOKENS))
        assert (placement.source, placement.instance_id, placement.held_ms) == ("router", 9, 200)


def test_a_cancelled_placement_releases_its_route(sock_dir: Path, schema: kvpool.Schema) -> None:
    def decide(route: dict[str, Any]) -> Any:
        return [held(route, 1000), 0.2, routed(route, "n0/r0", attrs(7))]

    with FakeRouter(sock_dir / "r.sock", decide) as router:
        p = make_placer([router.path], schema, timeout_ms=50)

        async def body() -> None:
            task = asyncio.create_task(p.place("c", [7], tokens=TOKENS))
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            # The decision arrives on the route thread after the cancellation.
            await asyncio.sleep(0.5)

        run(body())
        assert router.wait_for(lambda r: lifecycle(r) == [("finished", "c", "cancelled")])
        assert not p.live()


def test_the_backup_router_serves_while_the_primary_is_down(sock_dir: Path, schema: kvpool.Schema) -> None:
    with FakeRouter(sock_dir / "b.sock", lambda route: routed(route, "n1/r0", attrs(9))) as backup:
        p = make_placer([sock_dir / "absent.sock", backup.path], schema, route_threads=2)
        placement = run(p.place("b", [7, 9], tokens=TOKENS))
        assert (placement.source, placement.instance_id) == ("router", 9)
        assert p.active_endpoint == 1
        p.close()


def test_worker_reuse_is_compared_with_the_router_estimate(sock_dir: Path, schema: kvpool.Schema) -> None:
    with FakeRouter(sock_dir / "r.sock", lambda route: routed(route, "n0/r0", attrs(7), cached={"gpu": 64, "host": 64})):
        p = make_placer([sock_dir / "r.sock"], schema)
        run(p.place("a", [7], tokens=TOKENS))
        p.observe_reused("a", 64)
        p.observe_reused("a", 0)
        stats = p.stats()
        assert stats["kvpool_dynamo_reuse_compared_total"] == 1
        assert stats['kvpool_dynamo_cached_tokens_total{source="router"}'] == 128
        assert stats['kvpool_dynamo_cached_tokens_total{source="worker"}'] == 64
        assert stats['kvpool_dynamo_cached_tokens_error_total{direction="over"}'] == 64
        assert any(k.startswith("kvpool_sdk_route_seconds") for k in stats)


def test_duplicate_ids_and_empty_instance_lists_are_rejected(sock_dir: Path, schema: kvpool.Schema) -> None:
    p = make_placer([sock_dir / "absent.sock"], schema, timeout_ms=50)

    async def body() -> None:
        with pytest.raises(ValueError):
            await p.place("e", [], tokens=TOKENS)
        await p.place("d", [7], tokens=TOKENS)
        with pytest.raises(ValueError):
            await p.place("d", [7], tokens=TOKENS)

    run(body())


def test_long_prompts_are_prepared_off_the_event_loop(sock_dir: Path, schema: kvpool.Schema) -> None:
    from concurrent.futures import ThreadPoolExecutor

    tokens = list(range(4096))
    with ThreadPoolExecutor(4) as pool, FakeRouter(sock_dir / "r.sock", lambda route: routed(route, "n0/r0", attrs(7))):
        p = make_placer([sock_dir / "r.sock"], schema, executor=pool, build_in_thread_tokens=1024)
        placement = run(p.place("long", [7], tokens=tokens))
        assert placement.source == "router" and placement.keys == schema.keys(8, tokens)


def test_lookup_asks_the_router_with_local_keys(sock_dir: Path, schema: kvpool.Schema) -> None:
    def answer(lookup: dict[str, Any]) -> Any:
        return looked_up(lookup, {"n0/r0": {"hit_tokens": 128, "queued_tokens": 7}, "n0/r1": {"hit_tokens": 64}})

    with FakeRouter(sock_dir / "r.sock", answer_lookup=answer) as router:
        p = make_placer([router.path], schema)
        raw = b"".join(t.to_bytes(4, "little") for t in TOKENS)
        r = run(p.lookup(raw, tenant="dynamo-cache-salt:s"))
        assert (r["prompt_tokens"], r["hit_tokens"]) == (len(TOKENS), 128)
        assert [x["name"] for x in r["replicas"]] == ["n0/r0", "n0/r1"]
        assert r["replicas"][0]["queued_tokens"] == 7
        [lookup] = router.ops("lookup")
        assert lookup["input"] == {"type": "keys", "group": 8, "keys": schema.keys(8, TOKENS, b"dynamo-cache-salt:s")}
        assert lookup["candidates"] == [] and lookup["prompt_tokens"] == len(TOKENS)
        assert run(p.lookup(TOKENS))["hit_tokens"] == 128, "token ids work as well"
        assert not router.ops("route") and not p.live()
        router.answer_lookup = lambda lookup: error("unknown variant `lookup`")
        with pytest.raises(kvpool.BadRequest):
            run(p.lookup(TOKENS))
        stats = p.stats()
        assert stats['kvpool_dynamo_lookups_total{result="ok"}'] == 2
        assert stats['kvpool_dynamo_lookups_total{result="error"}'] == 1
        with pytest.raises(ValueError):
            run(Placer([router.path], schema="by-name", endpoint=ENDPOINT).lookup(TOKENS, media=[MediaSpan(0, 4, b"h" * 16)]))
        p.close()
