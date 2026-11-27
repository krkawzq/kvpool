"""KvPoolManager against the SDK's fake daemon."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest

import kvpool
from conftest import BLOCK_TOKENS, GROUP, Ctx, FakeDaemon, FakeRequest, offloading_config, tokens, wait_for
from kvpool_vllm.config import Settings, build_schema, pool_groups
from kvpool_vllm.manager import KvPoolManager
from kvpool_vllm.spec_types import KvPoolSlots
from vllm.distributed.kv_events import BlockStored
from vllm.v1.kv_offload.base import LookupResult, ScheduleEndContext, make_offload_key
from vllm.v1.metrics.cache_hit_source import CacheHitSource

EXTRA = {"kvpool_socket": "/s", "kvpool_fingerprint": "d5f41a64", "kvpool_deadline_ms": 500}


@pytest.fixture
def settings() -> Settings:
    return Settings.from_extra(EXTRA)


@pytest.fixture
def schema(settings: Settings) -> kvpool.Schema:
    return build_schema(offloading_config(), settings)


@pytest.fixture
def daemon(sock_dir: Path, schema: kvpool.Schema) -> Iterator[FakeDaemon]:
    d = FakeDaemon(sock_dir / "d.sock", schema)
    yield d
    d.close()


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def make_manager(daemon: FakeDaemon, schema: kvpool.Schema, settings: Settings, replica: str | None = None, clock: Clock | None = None) -> KvPoolManager:
    spec = kvpool.ReplicaSpec(replica, "n0", schema.fingerprint, 100, {"dynamo.instance_id": "7"}) if replica else None
    session = kvpool.CacheSession.connect(daemon.endpoint, schema, "scheduler", default_deadline_ms=500.0, reconnect_max_ms=50.0, replica=spec)
    assert session.state == "connected"
    return KvPoolManager(session, pool_groups(offloading_config(), settings), settings, replica=replica, clock=clock or Clock())


def new_request(m: KvPoolManager, req_id: str, toks: list[int]) -> Ctx:
    ctx = Ctx(req_id, FakeRequest(toks))
    m.on_new_request(ctx)
    return ctx


def end_step(m: KvPoolManager, new: tuple[str, ...] = (), load: object | None = None) -> None:
    m.on_schedule_end(ScheduleEndContext(new_req_ids=new, preempted_req_ids=(), load=load))  # type: ignore[arg-type]


def put(daemon: FakeDaemon, schema: kvpool.Schema, toks: list[int], blocks: int) -> None:
    daemon.cmd("put " + schema.keys(GROUP, toks)[: blocks * 16].hex())


def test_lookup_load_release(daemon: FakeDaemon, schema: kvpool.Schema, settings: Settings) -> None:
    toks = tokens(8, 1)
    put(daemon, schema, toks, 5)
    m = make_manager(daemon, schema, settings)
    ctx = new_request(m, "a", toks)
    # The GPU holds the first block; the pool answers from block 1 on.
    results = [m.lookup(k, ctx) for k in ctx.chunk_keys(1, 8)]
    assert results == [LookupResult.HIT] * 4 + [LookupResult.MISS] * 3
    assert daemon.stats()["batches"] == 1
    assert daemon.stats()["leases"] == 1
    spec = m.prepare_load(ctx.chunk_keys(1, 4), ctx)
    assert isinstance(spec, KvPoolSlots) and spec.valid and spec.epoch == 1
    assert len(spec.slots[GROUP]) == 3
    assert [m.get_load_source(k, ctx) for k in ctx.chunk_keys(1, 4)] == [CacheHitSource.HOST] * 3
    assert m.complete_load(ctx.chunk_keys(1, 4), ctx) == set()
    m.on_request_finished(ctx)
    assert m.has_pending_work()
    end_step(m)
    assert wait_for(lambda: daemon.stats()["leases"] == 0)
    assert not m.has_pending_work()


def per_key_prefix(m: KvPoolManager, keys: list[bytes], ctx: Ctx) -> list[LookupResult]:
    out: list[LookupResult] = []
    for k in keys:
        out.append(m.lookup(k, ctx))
        if out[-1] is LookupResult.MISS:
            break
    return out


def test_a_prefix_lookup_answers_like_per_key_lookups(daemon: FakeDaemon, schema: kvpool.Schema, settings: Settings) -> None:
    toks = tokens(8, 3)
    put(daemon, schema, toks, 5)
    m = make_manager(daemon, schema, settings)
    names = ("lookups", "hit_blocks", "pending_blocks", "acquires")
    for run in (lambda ks: ks, lambda ks: ks[:2] + ks[3:]):
        a, b = new_request(m, f"a{id(run)}", toks), new_request(m, f"b{id(run)}", toks)
        c0 = m.counters
        expected = per_key_prefix(m, run(b.chunk_keys(1, 8)), b)
        c1 = m.counters
        assert m.lookup_prefix(run(a.chunk_keys(1, 8)), a) == expected
        c2 = m.counters
        assert [c2[n] - c1[n] for n in names] == [c1[n] - c0[n] for n in names]
    assert expected[:2] == [LookupResult.HIT] * 2 and expected[-1] is LookupResult.MISS
    assert per_key_prefix(m, a.chunk_keys(1, 8), a) == [LookupResult.HIT] * 4 + [LookupResult.MISS]
    keys = a.chunk_keys(1, 5)
    assert m.get_load_sources(keys, a) == [m.get_load_source(k, a) for k in keys] == [CacheHitSource.HOST] * 4
    assert m.lookup_prefix([], a) == []


def test_lease_and_miss_survive_steps_without_round_trips(daemon: FakeDaemon, schema: kvpool.Schema, settings: Settings) -> None:
    toks = tokens(6, 2)
    put(daemon, schema, toks, 4)
    clock = Clock()
    m = make_manager(daemon, schema, settings, clock=clock)
    hit = new_request(m, "hit", toks)
    miss = new_request(m, "miss", tokens(6, 9))
    for _ in range(3):
        assert m.lookup(hit.chunk_key(0), hit) == LookupResult.HIT
        assert m.lookup(miss.chunk_key(0), miss) == LookupResult.MISS
        end_step(m)
    assert daemon.stats()["ops"]["acquire"] == 2
    clock.t += 1.0
    assert m.lookup(miss.chunk_key(0), miss) == LookupResult.MISS
    assert daemon.stats()["ops"]["acquire"] == 3
    # Once scheduled, the unused lease is released.
    end_step(m, new=("hit",))
    assert wait_for(lambda: daemon.stats()["leases"] == 0)


def test_pending_blocks_wait_for_the_lease_update(daemon: FakeDaemon, schema: kvpool.Schema, settings: Settings) -> None:
    toks = tokens(6, 3)
    keys = schema.keys(GROUP, toks)
    daemon.cmd("put " + keys[:32].hex())
    daemon.cmd("fill " + keys[32:64].hex())
    m = make_manager(daemon, schema, settings)
    ctx = new_request(m, "p", toks)
    assert [m.lookup(k, ctx) for k in ctx.chunk_keys(0, 5)] == [LookupResult.HIT] * 2 + [LookupResult.HIT_PENDING] * 2 + [LookupResult.MISS]
    end_step(m)
    batches = daemon.stats()["batches"]
    assert m.lookup(ctx.chunk_key(2), ctx) == LookupResult.HIT_PENDING
    assert daemon.stats()["batches"] == batches
    daemon.cmd("complete")
    assert wait_for(m.has_pending_work)
    end_step(m)
    assert [m.lookup(k, ctx) for k in ctx.chunk_keys(0, 4)] == [LookupResult.HIT] * 4
    assert len(m.prepare_load(ctx.chunk_keys(0, 4), ctx).slots[GROUP]) == 4  # type: ignore[attr-defined]


def test_short_hits_are_not_asked(daemon: FakeDaemon, schema: kvpool.Schema, settings: Settings) -> None:
    toks = tokens(4, 4)
    put(daemon, schema, toks, 4)
    m = make_manager(daemon, schema, settings)
    ctx = new_request(m, "s", toks)
    # Two blocks left: under min_useful_hit_tokens (192), not sent at all.
    assert m.lookup(ctx.chunk_key(2), ctx) == LookupResult.MISS
    assert daemon.stats()["ops"].get("acquire", 0) == 0


def test_store_then_hit(daemon: FakeDaemon, schema: kvpool.Schema, settings: Settings) -> None:
    toks = tokens(4, 5)
    m = make_manager(daemon, schema, settings)
    ctx = new_request(m, "w", toks)
    out = m.prepare_store(ctx.chunk_keys(0, 4), ctx)
    assert out is not None and out.keys_to_store == ctx.chunk_keys(0, 4)
    assert isinstance(out.store_spec, KvPoolSlots) and len(out.store_spec.slots[GROUP]) == 4
    # Already being written: nothing more to store.
    again = m.prepare_store(ctx.chunk_keys(0, 4), ctx)
    assert again is not None and again.keys_to_store == []
    m.complete_store(ctx.chunk_keys(0, 2), ctx)
    m.complete_store(ctx.chunk_keys(2, 4), ctx)
    end_step(m)
    assert wait_for(lambda: daemon.stats()["blocks"] == 4)
    other = new_request(m, "r", toks)
    assert [m.lookup(k, other) for k in other.chunk_keys(0, 4)] == [LookupResult.HIT] * 4


def test_failed_store_publishes_nothing(daemon: FakeDaemon, schema: kvpool.Schema, settings: Settings) -> None:
    toks = tokens(3, 6)
    m = make_manager(daemon, schema, settings)
    ctx = new_request(m, "f", toks)
    out = m.prepare_store(ctx.chunk_keys(0, 3), ctx)
    assert out is not None and len(out.keys_to_store) == 3
    m.complete_store(out.keys_to_store, ctx, success=False)
    end_step(m)
    assert wait_for(lambda: daemon.stats()["reservations"] == 0)
    assert daemon.stats()["blocks"] == 0


def test_lost_lease_fails_the_load(daemon: FakeDaemon, schema: kvpool.Schema, settings: Settings) -> None:
    toks = tokens(5, 7)
    put(daemon, schema, toks, 5)
    m = make_manager(daemon, schema, settings)
    ctx = new_request(m, "l", toks)
    assert m.lookup(ctx.chunk_key(0), ctx) == LookupResult.HIT
    daemon.cmd("restart")
    assert wait_for(lambda: m._session.epoch == 2)
    spec = m.prepare_load(ctx.chunk_keys(0, 3), ctx)
    assert isinstance(spec, KvPoolSlots) and not spec.valid


def test_detached_daemon_means_misses_and_no_stores(sock_dir: Path, schema: kvpool.Schema, settings: Settings) -> None:
    session = kvpool.CacheSession.connect(str(sock_dir / "none.sock"), schema, "scheduler", connect_timeout_ms=20.0)
    m = KvPoolManager(session, pool_groups(offloading_config(), settings), settings)
    ctx = new_request(m, "d", tokens(4))
    assert m.lookup(ctx.chunk_key(0), ctx) == LookupResult.MISS
    out = m.prepare_store(ctx.chunk_keys(0, 4), ctx)
    assert out is not None and out.keys_to_store == []
    end_step(m)
    m.shutdown()


def test_gpu_hits_touch_and_replica_reports(daemon: FakeDaemon, schema: kvpool.Schema, settings: Settings) -> None:
    toks = tokens(4, 8)
    m = make_manager(daemon, schema, settings, replica="n0/r1")
    assert m.wants_gpu_prefix_hits and m.wants_gpu_kv_events
    ctx = new_request(m, "g", toks)
    m.on_gpu_prefix_hit(ctx.chunk_keys(0, 3), ctx)
    m.on_gpu_kv_events(
        [
            BlockStored(
                block_hashes=[b"h0", b"h1"],
                parent_block_hash=None,
                token_ids=toks[: 2 * BLOCK_TOKENS],
                block_size=BLOCK_TOKENS,
                lora_id=None,
                medium="GPU",
                lora_name=None,
                group_idx=GROUP,
            )
        ]
    )
    load = SimpleNamespace(
        waiting=[("q", 100, 0)], prefilling=[], num_decoding=2, decoding_kv_tokens=300, kv_cache_usage=0.5, prev_step_tokens=10, prev_step_s=0.02
    )
    end_step(m, load=load)
    # Registration asks for a resync, so the first GPU report is a snapshot.
    assert wait_for(lambda: daemon.stats()["reports"] >= 1 and daemon.stats()["gpu_events"] >= 1)
    stats = daemon.stats()
    assert stats["ops"]["touch"] == 1 and stats["generations"]["n0/r1"] == 1
    daemon.cmd("event gpu_resync")
    assert wait_for(m.has_pending_work)
    before = daemon.stats()["gpu_events"]
    end_step(m)
    assert wait_for(lambda: daemon.stats()["gpu_events"] == before + 1)


def test_daemon_restart_drops_old_pins_and_serves_the_new_epoch(daemon: FakeDaemon, schema: kvpool.Schema, settings: Settings) -> None:
    toks = tokens(5, 11)
    put(daemon, schema, toks, 5)
    m = make_manager(daemon, schema, settings)
    ctx = new_request(m, "e", toks)
    out = m.prepare_store(ctx.chunk_keys(0, 5), ctx)
    assert out is not None and out.keys_to_store == []  # already present
    writer = new_request(m, "w", tokens(4, 12))
    stored = m.prepare_store(writer.chunk_keys(0, 4), writer)
    assert stored is not None and len(stored.keys_to_store) == 4
    assert m.lookup(ctx.chunk_key(0), ctx) == LookupResult.HIT
    daemon.cmd("restart")
    assert wait_for(lambda: m._session.epoch == 2 and m._session.state == "connected")
    # A store whose reservation the restart voided completes without effect.
    m.complete_store(stored.keys_to_store, writer)
    put(daemon, schema, toks, 5)
    end_step(m)
    # The lost lease is replaced by a lease of the new epoch.
    assert m.lookup(ctx.chunk_key(0), ctx) == LookupResult.HIT
    spec = m.prepare_load(ctx.chunk_keys(0, 3), ctx)
    assert isinstance(spec, KvPoolSlots) and spec.valid and spec.epoch == 2
    assert daemon.stats()["blocks"] == 5


@pytest.mark.parametrize("loss", ["disconnect", "ttl", "epoch"])
def test_blocks_whose_lease_ended_during_the_load_are_void(daemon: FakeDaemon, schema: kvpool.Schema, settings: Settings, loss: str) -> None:
    toks = tokens(6, 13)
    put(daemon, schema, toks, 6)
    clock = Clock()
    m = make_manager(daemon, schema, settings, clock=clock)
    ctx = new_request(m, "v", toks)
    assert m.lookup(ctx.chunk_key(0), ctx) == LookupResult.HIT
    keys = ctx.chunk_keys(0, 4)
    spec = m.prepare_load(keys, ctx)
    assert isinstance(spec, KvPoolSlots) and spec.valid
    # The workers are copying the slots when the pin goes away.
    if loss == "disconnect":
        daemon.cmd("kill")
        assert wait_for(lambda: daemon.stats()["leases"] == 0)
        # The session learns of the loss once it reads the closed connection.
        r = m._state(ctx)
        assert r is not None
        lease = next(iter(r.loads.values())).lease
        assert wait_for(lambda: lease.state is None or lease.state.lost is not None)
    elif loss == "ttl":
        clock.t += settings.lease_ttl_ms / 1e3 + 1
    else:
        daemon.cmd("restart")
        assert wait_for(lambda: m._session.epoch == 2)
    assert m.complete_load(keys, ctx) == set(keys)
    assert m.counters["lost_loads"] == 1


def test_transfer_counters_sum_bytes_and_take_the_busiest_rank(daemon: FakeDaemon, schema: kvpool.Schema, settings: Settings) -> None:
    m = make_manager(daemon, schema, settings, replica="n0/r0")
    m.on_worker_stats({0: {"h2d_bytes": 100.0, "h2d_busy_us": 10.0, "h2d_jobs": 9.0, "d2h_bytes": 4.0, "d2h_busy_us": 1.0}})
    m.on_worker_stats({1: {"h2d_bytes": 300.0, "h2d_busy_us": 30.0, "h2d_jobs": 3.0, "d2h_jobs": 1.0, "h2d_failures": 2.0}, 0: {"h2d_bytes": 200.0, "h2d_busy_us": 20.0, "h2d_jobs": 4.0, "d2h_failures": 1.0}})
    totals = m._transfer_totals()
    assert totals == {"h2d_bytes": 500, "h2d_busy_us": 30, "h2d_jobs": 7, "d2h_bytes": 0, "d2h_busy_us": 0, "d2h_jobs": 1, "h2d_failures": 2, "d2h_failures": 1}
    assert kvpool.LoadReport("n0/r0", 1, **totals).transfer == totals


def test_held_leases_are_extended_whether_ready_or_pending(daemon: FakeDaemon, schema: kvpool.Schema, settings: Settings) -> None:
    toks = tokens(6, 14)
    put(daemon, schema, toks, 5)
    clock = Clock()
    m = make_manager(daemon, schema, settings, clock=clock)
    looked = new_request(m, "looked", toks)
    queued = new_request(m, "queued", toks)
    assert m.lookup(looked.chunk_key(0), looked) == LookupResult.HIT
    assert m.lookup(queued.chunk_key(0), queued) == LookupResult.HIT
    end_step(m)
    clock.t += settings.lease_ttl_ms / 3e3 + 0.1
    # One request is looked up again, the other waits behind a blocked queue.
    assert m.lookup(looked.chunk_key(0), looked) == LookupResult.HIT
    end_step(m)
    assert wait_for(lambda: daemon.stats()["ops"].get("extend", 0) == 2)
    end_step(m)
    assert daemon.stats()["ops"]["extend"] == 2
    # Still pinned past the original TTL: the load stays valid.
    clock.t += settings.lease_ttl_ms * 2 / 3e3
    keys = queued.chunk_keys(0, 3)
    assert m.prepare_load(keys, queued).valid  # type: ignore[attr-defined]
    assert m.complete_load(keys, queued) == set()


def test_a_queued_request_touches_its_gpu_hit_once(daemon: FakeDaemon, schema: kvpool.Schema, settings: Settings) -> None:
    toks = tokens(6, 15)
    m = make_manager(daemon, schema, settings)
    ctx = new_request(m, "t", toks)
    for _ in range(3):
        m.on_gpu_prefix_hit(ctx.chunk_keys(0, 3), ctx)
        end_step(m)
    m.on_gpu_prefix_hit(ctx.chunk_keys(0, 5), ctx)
    end_step(m)
    assert wait_for(lambda: daemon.stats()["ops"].get("touch", 0) == 2)
    assert m.counters["touched_blocks"] == 5


class _EpochSession(SimpleNamespace):
    """Reservations that come back from two pool epochs (the daemon restarted
    between the groups' reserves)."""

    def reserve(self, group: int, keys: bytes, parents: bytes, ttl_ms: int, *, deadline_ms: float | None = None) -> SimpleNamespace:
        return SimpleNamespace(status="ok", epoch=self.epochs.pop(0), slots=list(range(len(keys) // 16)), group=group)

    def commit(self, res: SimpleNamespace, ok: bool = True, failed: tuple[int, ...] = ()) -> None:
        self.commits.append((res.group, ok))


def test_a_reservation_of_another_epoch_is_given_back_at_once() -> None:
    extra = {**EXTRA, "kvpool_group_bytes": {str(GROUP): 1000, "9": 2000}}
    s = Settings.from_extra(extra)
    full = offloading_config().groups[0]
    two = SimpleNamespace(group_id=9, tokens_per_block=BLOCK_TOKENS, layer_names=("m",), sliding_window_size_in_chunks=None)
    config = offloading_config(groups=[full, two])
    schema = build_schema(config, s)
    session = _EpochSession(schema=schema, epochs=[1, 2], commits=[])
    m = KvPoolManager(session, pool_groups(config, s), s)  # type: ignore[arg-type]
    ctx = new_request(m, "x", tokens(4, 16))
    out = m.prepare_store([*ctx.chunk_keys(0, 4), *ctx.chunk_keys(0, 4, group=9)], ctx)
    assert out is not None and out.keys_to_store == ctx.chunk_keys(0, 4)
    assert out.store_spec.epoch == 1  # type: ignore[attr-defined]
    assert session.commits == [(9, False)]


def test_a_lookup_that_times_out_is_retried_next_step_then_misses(daemon: FakeDaemon, schema: kvpool.Schema) -> None:
    settings = Settings.from_extra({**EXTRA, "kvpool_deadline_ms": 5, "kvpool_max_deadline_ms": 5, "kvpool_lookup_retries": 2})
    toks = tokens(6, 17)
    put(daemon, schema, toks, 6)
    clock = Clock()
    m = make_manager(daemon, schema, settings, clock=clock)
    ctx = new_request(m, "slow", toks)
    daemon.cmd("delay 200")
    for _ in range(2):
        # The first key asks; the rest of the step does not ask again.
        assert [m.lookup(k, ctx) for k in ctx.chunk_keys(0, 3)] == [LookupResult.RETRY, LookupResult.MISS, LookupResult.MISS]
        end_step(m)
    assert m.lookup(ctx.chunk_key(0), ctx) == LookupResult.MISS
    assert (m.counters["lookup_timeouts"], m.counters["timeout_misses"]) == (3, 1)
    daemon.cmd("delay 0")
    end_step(m)
    assert m.lookup(ctx.chunk_key(0), ctx) == LookupResult.MISS, "the miss stands for miss_recheck_ms"
    clock.t += 1.0
    assert m.lookup(ctx.chunk_key(0), ctx) == LookupResult.HIT


class _CountingLease:
    """A lease that counts reads of its state."""

    def __init__(self, lease: kvpool.Lease) -> None:
        self._lease = lease
        self.reads = 0

    @property
    def state(self) -> kvpool.LeaseState | None:
        self.reads += 1
        return self._lease.state

    @property
    def epoch(self) -> int | None:
        return self._lease.epoch


def test_a_step_reads_a_lease_state_once(daemon: FakeDaemon, schema: kvpool.Schema, settings: Settings) -> None:
    toks = tokens(64, 18)
    put(daemon, schema, toks, 64)
    m = make_manager(daemon, schema, settings)
    ctx = new_request(m, "long", toks)
    assert m.lookup(ctx.chunk_key(0), ctx) == LookupResult.HIT
    lr = m._requests["long"].leases[GROUP]
    counting = _CountingLease(lr.lease)
    lr.lease = counting  # type: ignore[assignment]
    end_step(m)
    assert all(m.lookup(k, ctx) == LookupResult.HIT for k in ctx.chunk_keys(0, 64))
    assert counting.reads == 1
    spec = m.prepare_load(ctx.chunk_keys(0, 64), ctx)
    assert isinstance(spec, KvPoolSlots) and spec.valid and len(spec.slots[GROUP]) == 64
    assert counting.reads == 2


@pytest.mark.parametrize("as_int", [False, True])
def test_gpu_events_of_a_keyed_request_reuse_its_keys(
    daemon: FakeDaemon, schema: kvpool.Schema, settings: Settings, monkeypatch: pytest.MonkeyPatch, as_int: bool
) -> None:
    toks = tokens(6, 19)
    m = make_manager(daemon, schema, settings, replica="n0/r1")
    ctx = new_request(m, "k", toks)
    hashes = [hashlib.sha256(b"k%d" % i).digest() for i in range(6)]
    keys = [make_offload_key(h, GROUP) for h in hashes]
    for i, k in enumerate(keys):
        ctx.set_offload_key_position(k, (i + 1) * BLOCK_TOKENS)
    # The scheduler looked the blocks up (they missed and were computed).
    assert all(m.lookup(k, ctx) == LookupResult.MISS for k in keys)
    # vLLM publishes 64-bit int block hashes unless told otherwise.
    published = [int.from_bytes(h, "big") & ((1 << 64) - 1) for h in hashes] if as_int else hashes

    def ev(lo: int, hi: int) -> BlockStored:
        return BlockStored(
            block_hashes=published[lo:hi],
            parent_block_hash=published[lo - 1] if lo else None,
            token_ids=toks[lo * BLOCK_TOKENS : hi * BLOCK_TOKENS],
            block_size=BLOCK_TOKENS,
            lora_id=None,
            medium="GPU",
            lora_name=None,
            group_idx=GROUP,
        )

    import kvpool_vllm.events as events

    def no_hashing(*a: object, **k: object) -> bytes:
        raise AssertionError("the request's keys are known")

    monkeypatch.setattr(events.kvpool, "chain_keys", no_hashing)
    m.on_gpu_kv_events([ev(0, 4), ev(4, 6)])
    assert m._events is not None and m._events.resident(GROUP) == schema.keys(GROUP, toks)
    monkeypatch.undo()
    # A run no live request resolved is hashed from its tokens.
    other = tokens(3, 20)
    m.on_gpu_kv_events([BlockStored(block_hashes=[b"o0", b"o1", b"o2"], parent_block_hash=None, token_ids=other, block_size=BLOCK_TOKENS,
                                    lora_id=None, medium="GPU", lora_name=None, group_idx=GROUP)])
    assert m._events.resident(GROUP) == schema.keys(GROUP, toks) + schema.keys(GROUP, other)


def test_a_gpu_hit_touches_each_block_once_in_one_run(daemon: FakeDaemon, schema: kvpool.Schema, settings: Settings) -> None:
    toks = tokens(8, 21)
    m = make_manager(daemon, schema, settings)
    ctx = new_request(m, "h", toks)
    m.on_gpu_prefix_hit(ctx.chunk_keys(0, 5), ctx)
    m.on_gpu_prefix_hit(ctx.chunk_keys(0, 8), ctx)
    # Not a contiguous run: resolved key by key.
    m.on_gpu_prefix_hit([ctx.chunk_key(0), ctx.chunk_key(7)], ctx)
    assert m.counters["touched_blocks"] == 8
