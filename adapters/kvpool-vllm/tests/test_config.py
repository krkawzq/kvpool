from __future__ import annotations

import json
import logging
import time
from array import array
from pathlib import Path
from types import SimpleNamespace

import pytest

import kvpool
from conftest import BLOCK_TOKENS, GROUP, SLOT_BYTES, offloading_config, tokens
from kvpool_vllm.config import Settings, build_schema, check_engine, gather_segment_slots, pool_groups
from kvpool_vllm.keys import RequestKeys, poolable, request_identity
from kvpool_vllm.spec import KvPoolSpec


def settings(**extra: object) -> Settings:
    return Settings.from_extra({"kvpool_socket": "/s", "kvpool_fingerprint": "d5f41a64", **extra})


def test_deepseek_layout_gives_one_replicated_group() -> None:
    schema = build_schema(offloading_config(), settings())
    assert (schema.fingerprint, schema.block_tokens) == (0xD5F41A64, BLOCK_TOKENS)
    # A hit must outlast the 128-token replay window by a block to save work.
    assert schema.min_useful_hit_tokens == 192
    assert schema.min_useful_blocks(GROUP) == 3
    (g,) = schema.groups
    assert (g.id, g.kind, g.bytes_per_block, g.replication, g.ranks, g.cacheable) == (GROUP, "full", SLOT_BYTES, "replicated", 4, True)
    assert schema.route_group() == g


def test_per_rank_layout_sums_the_ranks_sections() -> None:
    config = offloading_config(tp=2, replicated=False, worker_bytes=1000, replay=0)
    schema = build_schema(config, settings())
    (g,) = schema.groups
    assert (g.bytes_per_block, g.replication, g.ranks) == (2000, "per_rank", 2)
    assert schema.min_useful_hit_tokens == BLOCK_TOKENS
    (pg,) = pool_groups(config, settings())
    assert pg.section_bytes == 1000


def test_settings_parse_extra_config() -> None:
    s = settings(
        kvpool_replica_name="n0/r1",
        kvpool_replica_attrs='{"dynamo.instance_id": 17}',
        kvpool_lease_ttl_ms="5000",
        kvpool_sharded_loads="false",
        kvpool_min_useful_hit_tokens=256,
    )
    assert s.replica_name == "n0/r1" and s.replica_attrs == {"dynamo.instance_id": "17"}
    assert (s.lease_ttl_ms, s.sharded_loads, s.min_useful_hit_tokens) == (5000, False, 256)
    assert build_schema(offloading_config(), s).min_useful_hit_tokens == 256
    with pytest.raises(ValueError):
        Settings.from_extra({"kvpool_socket": "/s"})
    assert settings(kvpool_node_name="n3").node() == "n3"
    with pytest.raises(ValueError):
        settings(kvpool_zero_copy="sometimes")


# The schema file the deployment writes from kvpool.schema of config/deployment.json.
DEPLOYED = {
    "name": "dsv41-flash-tp4",
    "fingerprint": 0xD5F41A64,
    "block_tokens": 64,
    "min_useful_hit_tokens": 192,
    "groups": [
        {"id": 8, "kind": {"type": "full"}, "bytes_per_block": 116928, "replication": {"type": "replicated", "ranks": 4}, "cacheable": True}
    ],
}


def test_the_deployed_schema_file_is_used_as_is(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "schema.json"
    path.write_text(json.dumps(DEPLOYED))
    s = Settings.from_extra({"kvpool_socket": "/s", "kvpool_schema_file": str(path)})
    schema = build_schema(offloading_config(), s)
    assert (schema.name, schema.fingerprint) == ("dsv41-flash-tp4", 0xD5F41A64)
    assert schema == kvpool.Schema.from_json(path.read_text())


def test_a_schema_file_that_disagrees_with_vllm_is_refused(tmp_path) -> None:  # type: ignore[no-untyped-def]
    bad = json.loads(json.dumps(DEPLOYED))
    bad["min_useful_hit_tokens"] = 128
    bad["groups"][0]["bytes_per_block"] = 4096
    bad["groups"].append({"id": 3, "kind": {"type": "full"}, "bytes_per_block": 64, "replication": {"type": "replicated", "ranks": 4}, "cacheable": True})
    path = tmp_path / "schema.json"
    path.write_text(json.dumps(bad))
    s = Settings.from_extra({"kvpool_socket": "/s", "kvpool_schema_file": str(path)})
    with pytest.raises(kvpool.SchemaMismatch) as e:
        build_schema(offloading_config(), s)
    msg = str(e.value)
    assert "bytes_per_block is 4096" in msg and "group 3 is cacheable" in msg and "at least 129" in msg
    # Groups vLLM does not offload may be listed as not cacheable.
    bad = json.loads(json.dumps(DEPLOYED))
    bad["groups"].append({"id": 3, "kind": {"type": "full"}, "bytes_per_block": 64, "replication": {"type": "replicated", "ranks": 4}, "cacheable": False})
    path.write_text(json.dumps(bad))
    assert len(build_schema(offloading_config(), s).groups) == 2


def test_windowed_and_multi_group_configs_need_more() -> None:
    swa = SimpleNamespace(group_id=3, tokens_per_block=64, layer_names=("w",), sliding_window_size_in_chunks=2)
    full = offloading_config().groups[0]
    with pytest.raises(ValueError, match="full-attention"):
        build_schema(offloading_config(groups=[full, swa]), settings())
    two = SimpleNamespace(group_id=9, tokens_per_block=64, layer_names=("m",), sliding_window_size_in_chunks=None)
    with pytest.raises(ValueError, match="kvpool_group_bytes"):
        build_schema(offloading_config(groups=[full, two]), settings())
    schema = build_schema(offloading_config(groups=[full, two]), settings(kvpool_group_bytes={"8": 1000, "9": 2000}))
    assert [g.bytes_per_block for g in schema.groups] == [1000, 2000]


def test_segments_fit_two_gather_areas() -> None:
    s = settings()
    n = gather_segment_slots(s, SLOT_BYTES, 4)
    assert n % 4 == 0 and n > 0
    # Default 512 MiB device staging, 8 x 8 MiB chunk ring: 448 MiB of gather areas.
    assert 2 * n * SLOT_BYTES <= 448 << 20 < 2 * (n + 4) * SLOT_BYTES + 512
    assert gather_segment_slots(settings(kvpool_gpu_staging_mib=1024), SLOT_BYTES, 4) > 2 * n


def test_request_keys_follow_the_schema_rule() -> None:
    schema = build_schema(offloading_config(), settings())
    toks = tokens(5, 1)
    req = SimpleNamespace(cache_salt="tenant-a", lora_request=None, mm_features=None, prompt_embeds=None)
    tenant, adapter = request_identity(req)
    assert (tenant, adapter) == (b"tenant-a", None)
    keys = RequestKeys(schema, {GROUP: BLOCK_TOKENS}, tenant, adapter)
    assert keys.extend(GROUP, toks[: 2 * BLOCK_TOKENS + 10], 5) == 2
    assert keys.extend(GROUP, toks, 5) == 5
    assert keys.keys(GROUP, 0, 5) == schema.keys(GROUP, toks, tenant)
    assert keys.parent(GROUP, 0) == bytes(16) and keys.parent(GROUP, 3) == keys.key(GROUP, 2)
    assert keys.parents(GROUP, 0, 3) == b"".join(keys.parent(GROUP, i) for i in range(3))
    assert keys.parents(GROUP, 2, 5) == keys.keys(GROUP, 1, 4)
    # vLLM's int32 token buffer gives the same keys.
    packed = RequestKeys(schema, {GROUP: BLOCK_TOKENS}, tenant, adapter)
    assert packed.extend(GROUP, array("i", toks[: 3 * BLOCK_TOKENS]), 2) == 2
    assert packed.extend(GROUP, array("i", toks), 5) == 5 and packed.keys(GROUP, 0, 5) == keys.keys(GROUP, 0, 5)
    lora = SimpleNamespace(lora_name="ad", lora_path="/p")
    assert request_identity(SimpleNamespace(cache_salt=None, lora_request=lora)) == (b"", b"ad\0/p")
    no_hash = SimpleNamespace(mm_position=SimpleNamespace(offset=0, length=4), mm_hash=None)
    assert not poolable(SimpleNamespace(mm_features=[no_hash], prompt_embeds=None))
    assert not poolable(SimpleNamespace(mm_features=None, prompt_embeds=object()))
    assert poolable(req)


def test_multimodal_keys_match_the_frontend_identity() -> None:
    identity = pytest.importorskip("kvpool_dynamo.identity")
    from kvpool_vllm.keys import block_extras, media_spans

    schema = build_schema(offloading_config(), settings())
    toks = tokens(6, 2)
    spans = [(70, 200, "img-a"), (10, 30, "img-b"), (270, 64, "img-c")]
    mine = block_extras(BLOCK_TOKENS, spans, len(toks))
    theirs = identity.block_extras(BLOCK_TOKENS, [identity.MediaSpan(o, n, c) for o, n, c in spans], len(toks))
    assert mine == theirs and mine
    assert block_extras(BLOCK_TOKENS, [(0, 5, None)], 64) is None
    assert identity.adapter_id("ad", "/p") == request_identity(SimpleNamespace(cache_salt=None, lora_request=SimpleNamespace(lora_name="ad", lora_path="/p")))[1]
    assert identity.tenant_bytes("s") == request_identity(SimpleNamespace(cache_salt="s", lora_request=None))[0]
    # The request's chain uses those extras, in blocks of any extension size.
    feats = [SimpleNamespace(mm_position=SimpleNamespace(offset=o, length=n), mm_hash=c) for o, n, c in spans]
    req = SimpleNamespace(mm_features=feats, prompt_embeds=None)
    assert poolable(req) and media_spans(req)[0] == (70, 200, "img-a")
    keys = RequestKeys(schema, {GROUP: BLOCK_TOKENS}, b"", None, media_spans(req), len(toks))
    keys.extend(GROUP, toks, 2)
    keys.extend(GROUP, toks, 6)
    assert keys.keys(GROUP, 0, 6) == schema.keys(GROUP, toks, extras=theirs)
    assert keys.keys(GROUP, 0, 6) != schema.keys(GROUP, toks)


def test_engines_that_turn_a_lost_lease_into_an_error_are_refused() -> None:
    check_engine(offloading_config(extra={"sync_load_budget_bytes": 0}))
    with pytest.raises(ValueError, match="sync_load_budget_bytes"):
        KvPoolSpec(offloading_config(extra={"sync_load_budget_bytes": 1 << 30}))  # type: ignore[arg-type]
    config = offloading_config()
    config.cache.hisparse = True
    with pytest.raises(ValueError, match="HiSparse"):
        check_engine(config)


def _dp_config(index: int, attrs: dict[str, str]) -> SimpleNamespace:
    config = offloading_config(extra={"kvpool_replica_name": "n0/r1", "kvpool_node_name": "n0", "kvpool_replica_attrs": attrs})
    config.parallel.data_parallel_size = 2
    config.parallel.data_parallel_index = index
    return config


def test_data_parallel_replicas_are_distinct_frontend_targets() -> None:
    specs = [KvPoolSpec(_dp_config(i, {"dynamo.instance_id": "7"})).replica_spec() for i in (0, 1)]  # type: ignore[arg-type]
    assert [s.name for s in specs if s] == ["n0/r1/dp0", "n0/r1/dp1"]
    assert [(s.attrs["dynamo.instance_id"], s.attrs["dynamo.dp_rank"], s.attrs["dynamo.dp_size"]) for s in specs if s] == [
        ("7", "0", "2"),
        ("7", "1", "2"),
    ]
    # A worker pinned to one rank by the deployment keeps its own.
    pinned = KvPoolSpec(_dp_config(1, {"dynamo.instance_id": "8", "dynamo.dp_rank": "5"})).replica_spec()  # type: ignore[arg-type]
    assert pinned is not None and pinned.attrs["dynamo.dp_rank"] == "5" and "dynamo.dp_size" not in pinned.attrs


def test_sdk_log_events_appear_under_vllm(tmp_path: Path) -> None:
    got: list[logging.LogRecord] = []
    handler = logging.Handler(logging.DEBUG)
    handler.emit = got.append  # type: ignore[method-assign]
    sdk = logging.getLogger("vllm.kvpool")
    sdk.addHandler(handler)
    old = sdk.level
    sdk.setLevel(logging.DEBUG)
    try:
        spec = KvPoolSpec(offloading_config(extra={"kvpool_socket": str(tmp_path / "none.sock"), "kvpool_log_level": "debug"}))  # type: ignore[arg-type]
        with kvpool.CacheSession.connect(spec.settings.socket, spec.schema, connect_timeout_ms=50.0):
            pass
        end = time.monotonic() + 5
        while time.monotonic() < end and not any(r.name == "vllm.kvpool.sdk.session" for r in got):
            time.sleep(0.01)
        assert any(r.name == "vllm.kvpool.sdk.session" and "daemon not reachable" in r.getMessage() for r in got)
    finally:
        sdk.removeHandler(handler)
        sdk.setLevel(old)
        kvpool.init_logging(logger="vllm.kvpool")
