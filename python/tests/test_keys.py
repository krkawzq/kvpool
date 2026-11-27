from __future__ import annotations

from array import array

import pytest

import kvpool
from conftest import make_schema


def test_schema_accessors_and_rules(schema: kvpool.Schema) -> None:
    assert schema.name == "test-schema"
    assert [g.id for g in schema.groups] == [8, 9]
    g9 = schema.group(9)
    assert (g9.kind, g9.window_tokens, g9.replication, g9.ranks, g9.cacheable) == ("sliding", 128, "per_rank", 2, True)
    rg = schema.route_group()
    assert rg is not None and rg.id == 8
    assert schema.min_useful_blocks(8) == 3
    assert schema.group_block_tokens(9) == 64
    with pytest.raises(kvpool.BadRequest) as e:
        schema.group(1)
    assert e.value.code == 8


def test_invalid_and_incompatible_schemas_raise() -> None:
    with pytest.raises(kvpool.BadRequest):
        kvpool.Schema("x", 1, 0, 0, [kvpool.GroupSpec(0, "full", 16, "replicated", 1)])
    with pytest.raises(ValueError):
        kvpool.GroupSpec(0, "sliding", 16, "replicated", 1)
    other = make_schema(fingerprint=1)
    with pytest.raises(kvpool.SchemaMismatch) as e:
        make_schema().check_compatible(other)
    assert e.value.code == 6 and "fingerprint" in str(e.value)
    assert issubclass(kvpool.SchemaMismatch, kvpool.KvpoolError)


def test_json_round_trip(schema: kvpool.Schema) -> None:
    back = kvpool.Schema.from_json(schema.to_json())
    assert back == schema
    with pytest.raises(kvpool.BadRequest):
        kvpool.Schema.from_json("{}")


def test_schema_keys_follow_the_chain_rule(schema: kvpool.Schema) -> None:
    tokens = list(range(200))
    ns = kvpool.namespace(schema.fingerprint, 8, b"t", None)
    assert schema.namespace(8, b"t") == ns
    keys = schema.keys(8, tokens, b"t")
    assert len(keys) == 3 * 16
    assert keys == kvpool.chain_keys(ns, tokens, 64)
    chain = kvpool.KeyChain(ns, 64)
    assert chain.extend(tokens[:128]) + chain.extend(tokens[128:192]) == keys
    assert chain.blocks == 3 and chain.parent == keys[-16:]
    # The same ids as little-endian 32-bit bytes.
    packed = array("i", tokens).tobytes()
    assert schema.keys(8, packed, b"t") == keys == kvpool.chain_keys(ns, packed, 64)
    assert kvpool.KeyChain(ns, 64).extend(packed[: 192 * 4]) == keys
    with pytest.raises(ValueError):
        kvpool.chain_keys(ns, packed[:7], 64)
    extra = kvpool.combine_extra([b"image-1"])
    assert schema.keys(8, tokens, b"t", extras=[(1, extra)])[:16] == keys[:16]
    assert schema.keys(8, tokens, b"t", extras=[(1, extra)])[16:32] != keys[16:32]


def test_shards() -> None:
    assert kvpool.shard_range(10, 4, 3) == (8, 10)
    assert kvpool.padded_shard_slots(10, 4) == 3
    with pytest.raises(ValueError):
        kvpool.shard_range(10, 4, 4)


def reference_extras(items: list[tuple[bytes, int, int]], bt: int, num_tokens: int) -> list[tuple[int, bytes]]:
    """The multimodal extras rule written out by hand."""
    full = num_tokens // bt
    parts: dict[int, list[bytes]] = {}
    for h, start, length in sorted(items, key=lambda it: it[1]):
        if length <= 0:
            continue
        for block in range(start // bt, min((start + length - 1) // bt, full - 1) + 1):
            parts.setdefault(block, []).extend((h, (start - block * bt).to_bytes(8, "little", signed=True)))
    return [(b, kvpool.combine_extra(p)) for b, p in sorted(parts.items())]


def test_multimodal_block_extras_follow_the_rule() -> None:
    cases: list[tuple[list[tuple[bytes, int, int]], int, int]] = [
        ([(b"img-a", 70, 100)], 64, 256),
        ([(b"second", 40, 10), (b"first", 10, 10), (b"tie", 10, 3)], 64, 64),
        ([(b"x", 100, 50)], 64, 127),
        ([(b"x", 0, 0), (b"y", 5, 300), (b"z", 300, 1)], 16, 200),
        ([(bytes([i]) * 3, 37 * i, 20 + i) for i in range(12)], 32, 450),
    ]
    for items, bt, n in cases:
        assert kvpool.multimodal_block_extras(items, bt, n) == reference_extras(items, bt, n)
    got = kvpool.multimodal_block_extras([(b"img-a", 70, 100)], 64, 256)
    assert [b for b, _ in got] == [1, 2]
    assert got[0][1] == kvpool.multimodal_extra([(b"img-a", 6)])
    assert got[1][1] == kvpool.multimodal_extra([(b"img-a", -58)])
    # Without num_tokens every block an item overlaps is listed.
    assert [b for b, _ in kvpool.multimodal_block_extras([(b"x", 100, 50)], 64)] == [1, 2]
    with pytest.raises(ValueError):
        kvpool.multimodal_block_extras([(b"", 0, 4)], 64, 64)
    with pytest.raises(ValueError):
        kvpool.multimodal_block_extras([(b"a", 0, 4)], 0, 64)
    with pytest.raises(OverflowError):
        kvpool.multimodal_block_extras([(b"a", -1, 4)], 64, 64)


def test_multimodal_extras_key_the_chain(schema: kvpool.Schema) -> None:
    tokens = list(range(256))
    extras = kvpool.multimodal_block_extras([(b"img", 70, 100)], 64, len(tokens))
    keys = schema.keys(8, tokens, extras=extras)
    plain = schema.keys(8, tokens)
    assert keys[:16] == plain[:16] and keys[16:32] != plain[16:32]
