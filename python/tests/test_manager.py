"""KvPoolManager against a real daemon, driven the way vLLM's offloading
scheduler drives it. The worker's DMA is replaced by writes into the mapped
host pool."""

from __future__ import annotations

import hashlib
import time
from types import SimpleNamespace

import pytest

from conftest import FINGERPRINT, keys_of, map_pool, pattern, read_slot, wait_written_back, write_slot
from kvpool_vllm.keys import group_keys, request_salt
from kvpool_vllm.manager import GroupLayout, KvPoolManager
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import _VllmReqContext
from vllm.v1.kv_offload.base import LookupResult, ScheduleEndContext, make_offload_key
from vllm.v1.metrics.cache_hit_source import CacheHitSource

FULL, WINDOW = 0, 3
GROUPS = {FULL: GroupLayout(tokens_per_chunk=64, prefix_lookup=True), WINDOW: GroupLayout(tokens_per_chunk=32, prefix_lookup=False)}
STEP_END = ScheduleEndContext(new_req_ids=(), preempted_req_ids=())


class FakeScheduler:
    """Stands in for vLLM's OffloadingConnectorScheduler: owns the request
    table that `_VllmReqContext.request` reads."""

    def __init__(self):
        self._req_status = {}

    def add(self, manager, req_id, tokens, cache_salt=None, mm_features=()):
        req = SimpleNamespace(
            request_id=req_id,
            all_token_ids=list(tokens),
            cache_salt=cache_salt,
            lora_request=None,
            mm_features=list(mm_features),
            prompt_embeds=None,
        )
        ctx = _VllmReqContext(req_id=req_id, _scheduler=self)
        self._req_status[req_id] = SimpleNamespace(req=req)
        keys = {}
        for g, layout in GROUPS.items():
            tpc = layout.tokens_per_chunk
            keys[g] = []
            for i in range(len(tokens) // tpc):
                # Offload keys stand for vLLM block hashes: a function of the prefix.
                h = hashlib.sha256(repr((cache_salt, tokens[: (i + 1) * tpc])).encode()).digest()
                key = make_offload_key(h, g)
                ctx.set_offload_key_position(key, (i + 1) * tpc)
                keys[g].append(key)
        manager.on_new_request(ctx)
        return ctx, keys


def daemon_keys(tokens, g, salt=b""):
    raw = group_keys(FINGERPRINT, salt, g, tokens, GROUPS[g].tokens_per_chunk)
    return [raw[i : i + 16] for i in range(0, len(raw), 16)]


def store_request(manager, pool, ctx, keys, tokens, salt=b""):
    """prepare_store, the worker's copy into the slots, complete_store."""
    flat = keys[FULL] + keys[WINDOW]
    out = manager.prepare_store(flat, ctx)
    assert out.keys_to_store == flat
    expected = {k: dk for g in GROUPS for k, dk in zip(keys[g], daemon_keys(tokens, g, salt))}
    for key, slot in zip(out.keys_to_store, out.store_spec.block_ids):
        write_slot(pool, int(slot), pattern(expected[key]))
    manager.complete_store(out.keys_to_store, ctx, success=True)


def scan_prefix(manager, ctx, keys):
    results = []
    for k in keys:
        results.append(manager.lookup(k, ctx))
        if results[-1] is LookupResult.MISS:
            break
    return results


def tokens_of(n, seed):
    return [(seed * 7919 + i * 104729) % 129_000 for i in range(n)]


@pytest.fixture
def setup(start_daemon):
    def make(host_slots=32, disk_slots=64):
        d = start_daemon(host_slots=host_slots, disk_slots=disk_slots)
        manager = KvPoolManager(d.client("scheduler"), FINGERPRINT, GROUPS, promote_timeout_s=10.0)
        raw = d.client("raw")
        return d, manager, raw, map_pool(raw), FakeScheduler()

    made = []
    yield lambda **kw: made.append(make(**kw)) or made[-1]
    for _, manager, raw, pool, _ in made:
        manager.shutdown()
        pool.close()
        raw.close()


def test_store_then_load_round_trip(setup):
    _, manager, raw, pool, sched = setup()
    tokens = tokens_of(256, 1)
    a, a_keys = sched.add(manager, "a", tokens)
    store_request(manager, pool, a, a_keys, tokens)
    manager.on_request_finished(a)
    manager.on_schedule_end(STEP_END)

    # The daemon holds exactly the keys a router computes from the tokens.
    assert raw.lookup(b"".join(daemon_keys(tokens, FULL))) == (4, 4)
    assert raw.lookup(b"".join(daemon_keys(tokens, WINDOW))) == (8, 8)

    longer = tokens + tokens_of(64, 2)
    b, b_keys = sched.add(manager, "b", longer)
    assert scan_prefix(manager, b, b_keys[FULL]) == [LookupResult.HIT] * 4 + [LookupResult.MISS]
    # Sliding-window groups are scanned from the end of the hit range.
    assert [manager.lookup(k, b) for k in reversed(b_keys[WINDOW][:8])] == [LookupResult.HIT] * 8
    assert manager.lookup(b_keys[WINDOW][8], b) is LookupResult.MISS
    assert manager.get_load_source(b_keys[FULL][0], b) is CacheHitSource.HOST

    to_load = b_keys[FULL][:4] + b_keys[WINDOW][6:8]
    spec = manager.prepare_load(to_load, b)
    want = daemon_keys(longer, FULL)[:4] + daemon_keys(longer, WINDOW)[6:8]
    assert [read_slot(pool, int(s)) == pattern(dk) for s, dk in zip(spec.block_ids, want)] == [True] * 6
    manager.complete_load(set(to_load), b)

    # Already-published chunks are skipped; only the new tail is stored.
    out = manager.prepare_store(b_keys[FULL] + b_keys[WINDOW], b)
    assert out.keys_to_store == [b_keys[FULL][4], b_keys[WINDOW][8], b_keys[WINDOW][9]]
    manager.complete_store(out.keys_to_store, b, success=True)
    manager.on_request_finished(b)
    manager.on_schedule_end(STEP_END)
    assert manager._held == {} and manager._requests == {}


def test_salt_and_multimodal_requests_do_not_share_blocks(setup):
    _, manager, _, pool, sched = setup()
    tokens = tokens_of(128, 3)
    a, a_keys = sched.add(manager, "a", tokens)
    store_request(manager, pool, a, a_keys, tokens)

    other_tenant, t_keys = sched.add(manager, "t", tokens, cache_salt="tenant-2")
    assert manager.lookup(t_keys[FULL][0], other_tenant) is LookupResult.MISS
    out = manager.prepare_store(t_keys[FULL], other_tenant)
    assert out.keys_to_store == t_keys[FULL], "another tenant's blocks are stored separately"
    salt = request_salt("tenant-2")
    for key, slot, dk in zip(out.keys_to_store, out.store_spec.block_ids, daemon_keys(tokens, FULL, salt)):
        write_slot(pool, int(slot), pattern(dk))
    manager.complete_store(out.keys_to_store, other_tenant)
    assert manager.lookup(t_keys[FULL][1], other_tenant) is LookupResult.HIT

    # Image placeholders make token ids ambiguous, so such requests bypass the pool.
    mm, mm_keys = sched.add(manager, "mm", tokens, mm_features=[object()])
    assert manager.lookup(mm_keys[FULL][0], mm) is LookupResult.MISS
    assert manager.prepare_store(mm_keys[FULL], mm).keys_to_store == []


def test_lookup_pins_until_the_load_completes(setup):
    d, manager, raw, pool, sched = setup(host_slots=8, disk_slots=64)
    tokens = tokens_of(256, 4)
    a, a_keys = sched.add(manager, "a", tokens)
    out = manager.prepare_store(a_keys[FULL], a)
    for key, slot, dk in zip(out.keys_to_store, out.store_spec.block_ids, daemon_keys(tokens, FULL)):
        write_slot(pool, int(slot), pattern(dk))
    manager.complete_store(out.keys_to_store, a)
    manager.on_request_finished(a)
    wait_written_back(raw, 4)

    b, b_keys = sched.add(manager, "b", tokens)
    assert scan_prefix(manager, b, b_keys[FULL]) == [LookupResult.HIT] * 4
    spec = manager.prepare_load(b_keys[FULL], b)
    manager.on_schedule_end(STEP_END)

    # Another replica fills the pool: the four pinned blocks cannot be evicted.
    others = keys_of(8, "other-replica")
    slots, _ = raw.store(b"".join(others), bytes(16 * 8))
    assert sum(s >= 0 for s in slots) == 4
    raw.commit(b"".join(k for k, s in zip(others, slots) if s >= 0))
    assert [read_slot(pool, int(s)) == pattern(dk) for s, dk in zip(spec.block_ids, daemon_keys(tokens, FULL))] == [True] * 4

    manager.complete_load(set(b_keys[FULL]), b)
    wait_written_back(raw, 8)
    late = keys_of(4, "after-release")
    assert all(s >= 0 for s in raw.store(b"".join(late), bytes(16 * 4))[0])


def test_unused_lookup_pins_are_dropped_at_step_end(setup):
    _, manager, raw, pool, sched = setup(host_slots=4, disk_slots=0)
    tokens = tokens_of(256, 5)
    a, a_keys = sched.add(manager, "a", tokens)
    out = manager.prepare_store(a_keys[FULL], a)
    manager.complete_store(out.keys_to_store, a)

    b, b_keys = sched.add(manager, "b", tokens)
    assert scan_prefix(manager, b, b_keys[FULL]) == [LookupResult.HIT] * 4
    newcomer = keys_of(1, "newcomer")
    assert raw.store(newcomer[0], bytes(16))[0] == [-1], "lookup pins protect the hits"
    manager.on_schedule_end(STEP_END)
    assert raw.store(newcomer[0], bytes(16))[0][0] >= 0


def test_disk_only_blocks_are_pending_until_promoted(setup):
    _, manager, raw, pool, sched = setup(host_slots=8, disk_slots=64)
    tokens = tokens_of(256, 6)
    a, a_keys = sched.add(manager, "a", tokens)
    out = manager.prepare_store(a_keys[FULL], a)
    for key, slot, dk in zip(out.keys_to_store, out.store_spec.block_ids, daemon_keys(tokens, FULL)):
        write_slot(pool, int(slot), pattern(dk))
    manager.complete_store(out.keys_to_store, a)
    manager.on_request_finished(a)
    wait_written_back(raw, 4)

    # Newer blocks push the request's blocks out of the host pool.
    others = keys_of(8, "pressure")
    slots, _ = raw.store(b"".join(others), bytes(16 * 8))
    assert all(s >= 0 for s in slots)
    raw.commit(b"".join(others))
    wait_written_back(raw, 12)
    assert raw.lookup(b"".join(daemon_keys(tokens, FULL))) == (4, 0)

    b, b_keys = sched.add(manager, "b", tokens)
    assert scan_prefix(manager, b, b_keys[FULL]) == [LookupResult.HIT_PENDING] * 4
    assert manager.has_pending_work()
    manager.on_schedule_end(STEP_END)

    deadline = time.monotonic() + 10
    while True:
        results = scan_prefix(manager, b, b_keys[FULL])
        manager_done = results == [LookupResult.HIT] * 4
        if manager_done or time.monotonic() > deadline:
            break
        assert set(results) <= {LookupResult.HIT, LookupResult.HIT_PENDING}
        manager.on_schedule_end(STEP_END)
        time.sleep(0.01)
    assert manager_done
    assert not manager.has_pending_work()
    assert manager.get_load_source(b_keys[FULL][0], b) is CacheHitSource.DISK

    spec = manager.prepare_load(b_keys[FULL], b)
    assert [read_slot(pool, int(s)) == pattern(dk) for s, dk in zip(spec.block_ids, daemon_keys(tokens, FULL))] == [True] * 4
    manager.complete_load(set(b_keys[FULL]), b)
    manager.on_request_finished(b)
    manager.on_schedule_end(STEP_END)
    assert manager._held == {}


def test_failed_store_is_abandoned(setup):
    _, manager, raw, _, sched = setup()
    tokens = tokens_of(128, 7)
    a, a_keys = sched.add(manager, "a", tokens)
    out = manager.prepare_store(a_keys[FULL], a)
    manager.complete_store(out.keys_to_store, a, success=False)
    assert raw.lookup(b"".join(daemon_keys(tokens, FULL))) == (0, 0)
    b, b_keys = sched.add(manager, "b", tokens)
    assert manager.lookup(b_keys[FULL][0], b) is LookupResult.MISS
    assert manager.prepare_store(b_keys[FULL], b).keys_to_store == b_keys[FULL]


def test_reset_keeps_in_flight_jobs_until_workers_flush(setup):
    _, manager, raw, pool, sched = setup(host_slots=4, disk_slots=0)
    tokens = tokens_of(128, 8)
    a, a_keys = sched.add(manager, "a", tokens)
    out = manager.prepare_store(a_keys[FULL], a)
    assert len(out.keys_to_store) == 2

    manager.reset_cache()
    filler = keys_of(4, "filler")
    assert sum(s >= 0 for s in raw.store(b"".join(filler[:2]), bytes(32))[0]) == 2
    raw.commit(b"".join(filler[:2]), ok=False)
    # A worker may still be writing the reset's store slots.
    assert sum(s >= 0 for s in raw.store(b"".join(filler), bytes(64))[0]) == 2
    raw.commit(b"".join(filler), ok=False)

    manager.on_reset_flushed()
    assert all(s >= 0 for s in raw.store(b"".join(filler), bytes(64))[0])
    assert raw.lookup(b"".join(daemon_keys(tokens, FULL))) == (0, 0)


def _scheduler_load(**overrides):
    from vllm.v1.core.sched.output import SchedulerLoad

    fields = dict(
        waiting=[("w0", 9000, 0)],
        prefilling=[("p0", 4096, 1024)],
        num_decoding=7,
        decoding_kv_tokens=70000,
        kv_cache_usage=0.75,
        num_scheduled_tokens=1031,
        prev_step_tokens=1030,
        prev_step_s=0.025,
    )
    fields.update(overrides)
    return SchedulerLoad(**fields)


def test_losing_the_daemon_falls_back_to_serving_without_the_pool(setup):
    d, manager, _, pool, sched = setup()
    tokens = tokens_of(256, 4)
    a, a_keys = sched.add(manager, "a", tokens)
    store_request(manager, pool, a, a_keys, tokens)
    manager.on_request_finished(a)
    manager.on_schedule_end(STEP_END)
    b, b_keys = sched.add(manager, "b", tokens)
    assert manager.lookup(b_keys[FULL][0], b) is LookupResult.HIT
    spec = manager.prepare_load([b_keys[FULL][0]], b)

    d.process.kill()
    d.process.wait()

    # A load prepared before the loss still reads the mapped pool memory.
    assert read_slot(pool, int(spec.block_ids[0])) == pattern(daemon_keys(tokens, FULL)[0])
    manager.complete_load({b_keys[FULL][0]}, b)
    c, c_keys = sched.add(manager, "c", tokens)
    assert [manager.lookup(k, c) for k in c_keys[FULL]] == [LookupResult.MISS] * 4
    assert manager.prepare_store(c_keys[FULL] + c_keys[WINDOW], c).keys_to_store == []
    manager.touch(c_keys[FULL], c)
    manager.on_request_finished(b)
    manager.on_request_finished(c)
    manager.on_schedule_end(STEP_END)
    assert not manager.has_pending_work()


def test_step_end_reports_the_schedulers_load(start_daemon):
    d = start_daemon()
    manager = KvPoolManager(d.client("scheduler"), FINGERPRINT, GROUPS, engine_id="engine-7")
    router = d.client("router")
    frames = router.subscribe("router", telemetry=True)
    try:
        assert next(frames)["kind"] == "replicas"
        manager.on_schedule_end(ScheduleEndContext(new_req_ids=(), preempted_req_ids=(), load=_scheduler_load()))
        load = next(f for f in frames if f["kind"] == "replica_load")
        assert (load["engine_id"], load["seq"]) == ("engine-7", 1)
        assert [tuple(w) for w in load["waiting"]] == [("w0", 9000, 0)]
        assert [tuple(p) for p in load["prefilling"]] == [("p0", 4096, 1024)]
        assert (load["decoding"], load["decoding_kv_tokens"], load["step_tokens"]) == (7, 70000, 1030)
        assert abs(load["kv_usage"] - 0.75) < 1e-6 and abs(load["step_ms"] - 25.0) < 1e-3
        # A step without a snapshot reports nothing and changes no sequence number.
        manager.on_schedule_end(STEP_END)
        manager.on_schedule_end(ScheduleEndContext(new_req_ids=(), preempted_req_ids=(), load=_scheduler_load(num_decoding=8)))
        load = next(f for f in frames if f["kind"] == "replica_load")
        assert (load["seq"], load["decoding"]) == (2, 8)
    finally:
        manager.shutdown()
        router.close()


def test_a_failing_load_report_never_fails_the_step(start_daemon):
    d = start_daemon()
    manager = KvPoolManager(d.client("scheduler"), FINGERPRINT, GROUPS, engine_id="x" * 2000)
    try:
        # The daemon rejects the over-long engine id on every report.
        for _ in range(3):
            manager.on_schedule_end(ScheduleEndContext(new_req_ids=(), preempted_req_ids=(), load=_scheduler_load()))
        assert manager._step == 3
        # The session stays usable for the scheduler's own requests.
        assert manager._client.lookup(bytes(16)) == (0, 0)
    finally:
        manager.shutdown()


def test_busy_disk_hit_retries_acquire_and_shared_waiter_cancellation_keeps_it_live(setup):
    _, manager, raw, pool, sched = setup(host_slots=2, disk_slots=8)
    tokens = tokens_of(64, 901)
    seed, seed_keys = sched.add(manager, "seed", tokens)
    output = manager.prepare_store(seed_keys[FULL], seed)
    daemon_key = daemon_keys(tokens, FULL)[0]
    write_slot(pool, int(output.store_spec.block_ids[0]), pattern(daemon_key))
    manager.complete_store(output.keys_to_store, seed)
    manager.on_request_finished(seed)
    wait_written_back(raw, 1)
    others = keys_of(2, "busy-pinned-host")
    slots, _ = raw.store(b"".join(others), bytes(32))
    assert all(s >= 0 for s in slots)
    raw.commit(b"".join(others))
    wait_written_back(raw, 3)
    assert all(s >= 0 for s in raw.acquire(b"".join(others))[0])

    first, first_keys = sched.add(manager, "first", tokens)
    other, other_keys = sched.add(manager, "other", tokens)
    assert manager.lookup(first_keys[FULL][0], first) is LookupResult.HIT_PENDING
    assert manager.lookup(other_keys[FULL][0], other) is LookupResult.HIT_PENDING
    assert manager.has_pending_work()
    assert raw.stats()["acquire_busy"] > 0
    manager.on_request_finished(other)
    assert manager.has_pending_work(), "the shared waiter still needs admission"
    raw.release(b"".join(others))

    deadline = time.monotonic() + 5
    while True:
        manager.on_schedule_end(STEP_END)
        answer = manager.lookup(first_keys[FULL][0], first)
        assert answer is not LookupResult.MISS
        if answer is LookupResult.HIT:
            break
        assert time.monotonic() < deadline
        time.sleep(0.001)
    spec = manager.prepare_load(first_keys[FULL], first)
    assert read_slot(pool, int(spec.block_ids[0])) == pattern(daemon_key)
    manager.complete_load(set(first_keys[FULL]), first)
    manager.on_request_finished(first)
    manager.on_schedule_end(STEP_END)
    assert not manager.has_pending_work()
    assert manager._held == {}
