from __future__ import annotations

import kvpool
from kvpool_dynamo import MediaSpan, adapter_id, block_extras, tenant_bytes


def offset(n: int) -> bytes:
    return n.to_bytes(8, "little", signed=True)


def test_media_hashes_cover_the_blocks_of_their_placeholders() -> None:
    spans = [MediaSpan(70, 100, "img-a")]
    # Blocks 1 (64..127) and 2 (128..191) overlap tokens 70..169.
    assert block_extras(64, spans, 256) == [
        (1, kvpool.combine_extra([b"img-a", offset(6)])),
        (2, kvpool.combine_extra([b"img-a", offset(-58)])),
    ]


def test_items_sharing_a_block_combine_in_prompt_order() -> None:
    spans = [MediaSpan(40, 10, b"second"), MediaSpan(10, 10, "first")]
    assert block_extras(64, spans, 64) == [
        (0, kvpool.combine_extra([b"first", offset(10), b"second", offset(40)])),
    ]


def test_only_full_blocks_get_extras() -> None:
    assert block_extras(64, [MediaSpan(100, 50, "x")], 127) == []
    extras = block_extras(64, [MediaSpan(100, 50, "x")], 128)
    assert extras is not None and [b for b, _ in extras] == [1]


def test_empty_or_negative_ranges_overlap_nothing() -> None:
    assert block_extras(64, [MediaSpan(5, 0, "z"), MediaSpan(-3, 10, "n")], 128) == []


def test_an_item_without_a_content_hash_cannot_be_keyed() -> None:
    assert block_extras(64, [MediaSpan(0, 10, "a"), MediaSpan(20, 5, None)], 64) is None
    assert block_extras(64, [MediaSpan(0, 10, "")], 64) is None


def test_tenant_and_adapter_bytes() -> None:
    assert tenant_bytes(None) == b"" and tenant_bytes("") == b""
    assert tenant_bytes("dynamo-cache-salt:s") == b"dynamo-cache-salt:s"
    assert adapter_id(None) is None
    assert adapter_id("lora-a", "/models/a") == b"lora-a\0/models/a"
    assert adapter_id("lora-a") == b"lora-a\0"
