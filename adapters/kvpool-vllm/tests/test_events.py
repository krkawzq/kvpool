from __future__ import annotations

import re

import kvpool
from conftest import BLOCK_TOKENS, GROUP, offloading_config, tokens
from kvpool_vllm.config import Settings, build_schema
from kvpool_vllm.events import GpuEventTranslator
from vllm.distributed.kv_events import AllBlocksCleared, BlockRemoved, BlockStored

SCHEMA = build_schema(offloading_config(), Settings.from_extra({"kvpool_socket": "/s", "kvpool_fingerprint": "d5f41a64"}))


def stored(hashes: list[bytes], parent: bytes | None, toks: list[int], extra: list | None = None, group: int = GROUP, lora: str | None = None) -> BlockStored:
    return BlockStored(
        block_hashes=hashes,
        parent_block_hash=parent,
        token_ids=toks,
        block_size=BLOCK_TOKENS,
        lora_id=None,
        medium="GPU",
        lora_name=lora,
        extra_keys=extra,
        group_idx=group,
    )


def kinds(events: list[kvpool.GpuEvent]) -> list[str]:
    out = []
    for e in events:
        m = re.match(r"GpuEvent\((\w+)", repr(e))
        assert m, repr(e)
        out.append(m.group(1))
    return out


def translator(max_blocks: int = 1000) -> GpuEventTranslator:
    return GpuEventTranslator(SCHEMA, {GROUP: BLOCK_TOKENS}, max_blocks)


def test_stored_chains_map_to_pool_keys() -> None:
    t = translator()
    toks = tokens(4, 3)
    expected = SCHEMA.keys(GROUP, toks, b"salt")
    t.observe([stored([b"h0", b"h1"], None, toks[: 2 * BLOCK_TOKENS], [("salt",), None])])
    t.observe([stored([b"h2", b"h3"], b"h1", toks[2 * BLOCK_TOKENS :])])
    assert kinds(t.take()) == ["Stored", "Stored"]
    assert t.resident(GROUP) == expected
    t.observe([BlockRemoved(block_hashes=[b"h3", b"zz"], medium="GPU", group_idx=GROUP)])
    assert kinds(t.take()) == ["Removed"]
    assert t.resident(GROUP) == expected[:48]
    t.observe([AllBlocksCleared()])
    assert kinds(t.take()) == ["Cleared"] and len(t) == 0


def test_unpooled_blocks_and_their_descendants_are_skipped() -> None:
    t = translator()
    toks = tokens(3)
    # Prompt embeddings, LoRA, partial block, other group, unknown parent.
    t.observe([stored([b"a"], None, toks[:BLOCK_TOKENS], [("salt", "embeds-digest")])])
    t.observe([stored([b"b"], b"a", toks[BLOCK_TOKENS : 2 * BLOCK_TOKENS])])
    t.observe([stored([b"c"], None, toks[:BLOCK_TOKENS], lora="ad")])
    t.observe([stored([b"d"], None, toks[:BLOCK_TOKENS], group=3)])
    t.observe([stored([b"e"], b"missing", toks[:BLOCK_TOKENS])])
    assert t.take() == [] and len(t) == 0
    # A chain stops at its first block that cannot be keyed.
    t.observe([stored([b"f", b"g", b"h"], None, toks, [None, None, ("embeds-digest",)])])
    assert len(t) == 2 and t.resident(GROUP) == SCHEMA.keys(GROUP, toks)[:32]


def test_snapshot_replaces_queued_events_and_overflow_removes() -> None:
    t = translator(max_blocks=2)
    toks = tokens(3)
    t.observe([stored([b"x", b"y", b"z"], None, toks)])
    keys = SCHEMA.keys(GROUP, toks)
    # The oldest entry is dropped and announced as removed.
    assert kinds(t.take()) == ["Stored", "Removed"]
    assert t.resident(GROUP) == keys[16:]
    t.observe([BlockRemoved(block_hashes=[b"z"], medium="GPU", group_idx=GROUP)])
    snap = t.snapshot()
    assert kinds(snap) == ["Snapshot"] and kinds(t.take()) == ["Snapshot"]


def test_multimodal_blocks_use_the_frontend_extras() -> None:
    from kvpool_vllm.keys import block_extras

    t = translator()
    toks = tokens(4, 21)
    # img-a covers blocks 0-1 (offset 10, 100 tokens), img-b block 2.
    spans = [(10, 100, "img-a"), (140, 20, "img-b")]
    expected = SCHEMA.keys(GROUP, toks, extras=block_extras(BLOCK_TOKENS, spans, len(toks)))
    first = [(("img-a", 10), "salt-x"), (("img-a", 10 - 64),)]
    t.observe([stored([b"m0", b"m1"], None, toks[: 2 * BLOCK_TOKENS], first)])
    t.observe([stored([b"m2", b"m3"], b"m1", toks[2 * BLOCK_TOKENS :], [(("img-b", 140 - 128),), None])])
    salted = SCHEMA.keys(GROUP, toks, b"salt-x", extras=block_extras(BLOCK_TOKENS, spans, len(toks)))
    assert t.resident(GROUP) == salted and salted != expected
    # Prompt embeddings (a second untagged string) are not keyed.
    t.observe([stored([b"e0"], None, toks[:BLOCK_TOKENS], [("salt", "digest")])])
    assert len(t) == 4
