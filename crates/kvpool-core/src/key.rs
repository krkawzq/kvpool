//! Block identity shared by every kvpool component.
//!
//! A block key is a 128-bit XXH3 chain over the token ids of each full block:
//!
//! ```text
//! key_i = xxh3_128( ns_le64 || key_{i-1}_le128 || tokens_i as u32_le... [|| extra_i_le128] )
//! ns    = xxh3_64 ( fingerprint_le64 || tenant_salt [|| "\0lora:" || adapter_id] || "\0kvgroup:" || decimal(group_id) )
//! ```
//!
//! `key_{-1}` is zero, and a result of zero is mapped to one so zero can mean
//! "no parent". `extra_i` is an optional per-block content hash (for example
//! of the multimodal items whose placeholder tokens the block covers); a block
//! without extra hashes exactly the v1 input, so text-only keys are unchanged.
//! Because every block hashes a fixed number of token bytes, appending the
//! 16 extra bytes cannot collide with a block that has none.
//!
//! 128 bits keep accidental collisions negligible at billions of blocks, which
//! matters because a collision would silently serve wrong KV.
//!
//! This module is the only implementation of the rule; the SDK, the router
//! and the Python and C bindings call into it.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use xxhash_rust::xxh3::{xxh3_128, xxh3_64};

/// Number of directory and index shards. Fixed by the protocol: shard ids
/// travel in directory frames, so every component must agree on it.
pub const SHARDS: u16 = 64;

#[derive(Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockKey(pub u128);

impl BlockKey {
    /// "No parent": the predecessor of the first block of a sequence.
    pub const NONE: BlockKey = BlockKey(0);

    pub fn to_le_bytes(self) -> [u8; 16] {
        self.0.to_le_bytes()
    }

    pub fn from_le_bytes(b: [u8; 16]) -> Self {
        BlockKey(u128::from_le_bytes(b))
    }

    /// Shard of this key in indexes and directory streams. Uses the top bits,
    /// which are as uniform as any other bits of an XXH3 output and are not
    /// used by [`BlockKey::short`].
    pub fn shard(self) -> u16 {
        (self.0 >> 122) as u16 % SHARDS
    }

    /// Low 64 bits, for structures where a false match only misprices a
    /// decision (every loaded block is verified by its slot header).
    pub fn short(self) -> u64 {
        self.0 as u64
    }
}

impl fmt::Debug for BlockKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BlockKey({:032x})", self.0)
    }
}

impl fmt::Display for BlockKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:032x}", self.0)
    }
}

/// On the wire a key is a 16-byte little-endian byte string.
impl Serialize for BlockKey {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_bytes(&self.0.to_le_bytes())
    }
}

impl<'de> Deserialize<'de> for BlockKey {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let b = serde_bytes::ByteBuf::deserialize(d)?;
        let arr: [u8; 16] = b.as_slice().try_into().map_err(|_| serde::de::Error::invalid_length(b.len(), &"16 bytes"))?;
        Ok(BlockKey::from_le_bytes(arr))
    }
}

/// A list of keys that travels as one byte string of 16-byte little-endian
/// keys, which keeps large requests cheap to encode on both sides.
#[derive(Clone, Default, PartialEq, Eq, Hash)]
pub struct KeyList(pub Vec<BlockKey>);

impl KeyList {
    pub fn new(keys: Vec<BlockKey>) -> Self {
        KeyList(keys)
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn as_slice(&self) -> &[BlockKey] {
        &self.0
    }

    pub fn into_inner(self) -> Vec<BlockKey> {
        self.0
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        encode_keys(&self.0)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, KeyError> {
        decode_keys(bytes).map(KeyList)
    }
}

impl fmt::Debug for KeyList {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.0.iter()).finish()
    }
}

impl From<Vec<BlockKey>> for KeyList {
    fn from(v: Vec<BlockKey>) -> Self {
        KeyList(v)
    }
}

impl From<&[BlockKey]> for KeyList {
    fn from(v: &[BlockKey]) -> Self {
        KeyList(v.to_vec())
    }
}

impl std::ops::Deref for KeyList {
    type Target = [BlockKey];
    fn deref(&self) -> &[BlockKey] {
        &self.0
    }
}

impl Serialize for KeyList {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_bytes(&encode_keys(&self.0))
    }
}

impl<'de> Deserialize<'de> for KeyList {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let b = serde_bytes::ByteBuf::deserialize(d)?;
        KeyList::from_bytes(&b).map_err(serde::de::Error::custom)
    }
}

pub fn encode_keys(keys: &[BlockKey]) -> Vec<u8> {
    let mut out = Vec::with_capacity(keys.len() * 16);
    for k in keys {
        out.extend_from_slice(&k.0.to_le_bytes());
    }
    out
}

pub fn decode_keys(bytes: &[u8]) -> Result<Vec<BlockKey>, KeyError> {
    if bytes.len() % 16 != 0 {
        return Err(KeyError::KeyBytes(bytes.len()));
    }
    Ok(bytes.chunks_exact(16).map(|c| BlockKey::from_le_bytes(c.try_into().unwrap())).collect())
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum KeyError {
    #[error("block_tokens must be positive")]
    ZeroBlockTokens,
    #[error("key bytes length {0} is not a multiple of 16")]
    KeyBytes(usize),
    #[error("extra block hashes must be sorted by strictly increasing block index (at block {0})")]
    UnsortedExtras(u32),
    #[error("multimodal item {0} has an empty content hash")]
    EmptyMultimodalHash(usize),
}

/// Key namespace of one (model/layout fingerprint, KV group, tenant, adapter).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Namespace(pub u64);

/// Namespace of a KV group for one tenant salt and optional adapter.
///
/// `tenant_salt` is opaque (the engine cache salt as the engine receives it).
/// `adapter_id` is opaque too; to reproduce v1 keys of a LoRA request pass
/// `name || "\0" || path`, the v1 salt suffix after `"\0lora:"`.
pub fn namespace(fingerprint: u64, group_id: u32, tenant_salt: &[u8], adapter_id: Option<&[u8]>) -> Namespace {
    let group = group_id.to_string();
    let adapter_len = adapter_id.map_or(0, |a| 6 + a.len());
    let mut buf = Vec::with_capacity(8 + tenant_salt.len() + adapter_len + 9 + group.len());
    buf.extend_from_slice(&fingerprint.to_le_bytes());
    buf.extend_from_slice(tenant_salt);
    if let Some(a) = adapter_id {
        buf.extend_from_slice(b"\x00lora:");
        buf.extend_from_slice(a);
    }
    buf.extend_from_slice(b"\x00kvgroup:");
    buf.extend_from_slice(group.as_bytes());
    Namespace(xxh3_64(&buf))
}

/// Per-block extra content hash; `block` is the absolute index of the block
/// in its token sequence (block 0 covers tokens `0..block_tokens`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BlockExtra {
    pub block: u32,
    #[serde(with = "u128_le")]
    pub hash: u128,
}

/// Serde helper: a `u128` as 16 little-endian bytes. Wire messages use it
/// instead of native 128-bit integers, which msgpack lacks and serde cannot
/// buffer inside tagged enums.
pub mod u128_le {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &u128, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_bytes(&v.to_le_bytes())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<u128, D::Error> {
        let b = serde_bytes::ByteBuf::deserialize(d)?;
        let arr: [u8; 16] = b.as_slice().try_into().map_err(|_| serde::de::Error::invalid_length(b.len(), &"16 bytes"))?;
        Ok(u128::from_le_bytes(arr))
    }
}

/// Combines several content hashes (for example of every multimodal item a
/// block overlaps, in prompt order) into one deterministic extra hash. Each
/// part is length-prefixed so different splits never collide.
pub fn combine_extra(parts: &[&[u8]]) -> u128 {
    let mut buf = Vec::with_capacity(parts.iter().map(|p| 8 + p.len()).sum());
    for p in parts {
        buf.extend_from_slice(&(p.len() as u64).to_le_bytes());
        buf.extend_from_slice(p);
    }
    xxh3_128(&buf)
}

/// One multimodal item of a prompt: its content hash (vLLM's `mm_hash`) and
/// the token range `start..start + length` its placeholder tokens occupy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MultimodalItem<'a> {
    pub hash: &'a [u8],
    pub start: u64,
    pub length: u64,
}

/// Extra hash of one block from the multimodal items it overlaps, given in
/// prompt order as `(content hash, item start - block start)`: the parts
/// `[hash, offset as i64 LE]` of every item, combined by `combine_extra`.
/// This mirrors vLLM's block-hash extra keys `("mm", mm_hash, offset)`, so
/// an engine that only sees per-block pairs derives the same extra.
pub fn multimodal_extra(items: &[(&[u8], i64)]) -> u128 {
    let offsets: Vec<[u8; 8]> = items.iter().map(|(_, o)| o.to_le_bytes()).collect();
    let parts: Vec<&[u8]> = items.iter().zip(&offsets).flat_map(|((h, _), o)| [*h, o.as_slice()]).collect();
    combine_extra(&parts)
}

/// Per-block extras of a prompt of `num_tokens` tokens with multimodal
/// `items`: every full block overlapping an item's range gets
/// `multimodal_extra` of the items it overlaps.
///
/// - Items are taken in prompt order: by `start`, ties in the given order.
/// - Zero-length items overlap nothing; ranges are clipped to the full
///   blocks (a trailing partial block has no key, so it has no extra).
/// - An empty content hash is an error: such an item cannot be identified,
///   so the prompt must not be keyed.
///
/// The result lists only blocks with items, by increasing block index, as
/// `chain_keys` expects.
pub fn multimodal_block_extras(items: &[MultimodalItem<'_>], block_tokens: u32, num_tokens: u64) -> Result<Vec<BlockExtra>, KeyError> {
    if block_tokens == 0 {
        return Err(KeyError::ZeroBlockTokens);
    }
    if let Some(i) = items.iter().position(|it| it.hash.is_empty()) {
        return Err(KeyError::EmptyMultimodalHash(i));
    }
    let bt = u64::from(block_tokens);
    let full = (num_tokens / bt).min(u64::from(u32::MAX));
    let mut order: Vec<&MultimodalItem<'_>> = items.iter().filter(|it| it.length > 0 && it.start / bt < full).collect();
    order.sort_by_key(|it| it.start);
    let mut per_block: BTreeMap<u32, Vec<(&[u8], i64)>> = BTreeMap::new();
    for it in order {
        let first = it.start / bt;
        let last = (it.start.saturating_add(it.length - 1) / bt).min(full - 1);
        for block in first..=last {
            let offset = it.start.wrapping_sub(block * bt) as i64;
            per_block.entry(block as u32).or_default().push((it.hash, offset));
        }
    }
    Ok(per_block.into_iter().map(|(block, items)| BlockExtra { block, hash: multimodal_extra(&items) }).collect())
}

/// Key of one block given its parent's key.
pub fn block_key(ns: Namespace, parent: BlockKey, tokens: &[u32], extra: Option<u128>) -> BlockKey {
    let mut buf = Vec::with_capacity(24 + 4 * tokens.len() + 16);
    block_key_into(&mut buf, ns, parent, tokens, extra)
}

fn block_key_into(buf: &mut Vec<u8>, ns: Namespace, parent: BlockKey, tokens: &[u32], extra: Option<u128>) -> BlockKey {
    buf.clear();
    buf.extend_from_slice(&ns.0.to_le_bytes());
    buf.extend_from_slice(&parent.0.to_le_bytes());
    for t in tokens {
        buf.extend_from_slice(&t.to_le_bytes());
    }
    if let Some(e) = extra {
        buf.extend_from_slice(&e.to_le_bytes());
    }
    // Zero is reserved for "no parent".
    BlockKey(xxh3_128(buf).max(1))
}

fn check_extras(extras: &[BlockExtra]) -> Result<(), KeyError> {
    for w in extras.windows(2) {
        if w[1].block <= w[0].block {
            return Err(KeyError::UnsortedExtras(w[1].block));
        }
    }
    Ok(())
}

/// Incremental key computation over one token sequence. Feed tokens from a
/// block boundary; a trailing partial block has no key and is not buffered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyChain {
    ns: Namespace,
    block_tokens: u32,
    parent: BlockKey,
    blocks: u32,
}

impl KeyChain {
    pub fn new(ns: Namespace, block_tokens: u32) -> Result<Self, KeyError> {
        Self::resume(ns, block_tokens, BlockKey::NONE, 0)
    }

    /// Continues a chain whose last key is `parent` after `blocks_done` blocks.
    pub fn resume(ns: Namespace, block_tokens: u32, parent: BlockKey, blocks_done: u32) -> Result<Self, KeyError> {
        if block_tokens == 0 {
            return Err(KeyError::ZeroBlockTokens);
        }
        Ok(KeyChain { ns, block_tokens, parent, blocks: blocks_done })
    }

    pub fn parent(&self) -> BlockKey {
        self.parent
    }

    /// Blocks keyed so far, which is also the absolute index of the next block.
    pub fn blocks(&self) -> u32 {
        self.blocks
    }

    /// Keys of the full blocks of `tokens`. `extras` uses absolute block
    /// indexes, sorted strictly increasing; entries outside the blocks keyed
    /// by this call are ignored.
    pub fn extend(&mut self, tokens: &[u32], extras: &[BlockExtra]) -> Result<Vec<BlockKey>, KeyError> {
        check_extras(extras)?;
        let bt = self.block_tokens as usize;
        let mut keys = Vec::with_capacity(tokens.len() / bt);
        let mut buf = Vec::with_capacity(24 + 4 * bt + 16);
        let mut e = extras.partition_point(|x| x.block < self.blocks);
        for block in tokens.chunks_exact(bt) {
            let extra = match extras.get(e) {
                Some(x) if x.block == self.blocks => {
                    e += 1;
                    Some(x.hash)
                }
                _ => None,
            };
            self.parent = block_key_into(&mut buf, self.ns, self.parent, block, extra);
            self.blocks += 1;
            keys.push(self.parent);
        }
        Ok(keys)
    }
}

/// Keys of every full block of `tokens`, starting a new chain.
pub fn chain_keys(ns: Namespace, tokens: &[u32], block_tokens: u32, extras: &[BlockExtra]) -> Result<Vec<BlockKey>, KeyError> {
    KeyChain::new(ns, block_tokens)?.extend(tokens, extras)
}

/// Keys of the full blocks of `tokens`, continuing a chain whose last key is
/// `parent` and which already has `first_block` blocks.
pub fn extend_keys(
    ns: Namespace,
    parent: BlockKey,
    first_block: u32,
    tokens: &[u32],
    block_tokens: u32,
    extras: &[BlockExtra],
) -> Result<Vec<BlockKey>, KeyError> {
    KeyChain::resume(ns, block_tokens, parent, first_block)?.extend(tokens, extras)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FP: u64 = 0xd5f41a64;

    fn tokens() -> Vec<u32> {
        (0..200u32).map(|i| (i * 7919 + 13) % 129_280).collect()
    }

    /// The v1 rule, written out independently: `xxh3_64(fp || salt)` where a
    /// v1 group salt is `cache_salt [|| "\0lora:" name "\0" path] || "\0kvgroup:" group`.
    fn v1_namespace(fingerprint: u64, salt: &[u8]) -> u64 {
        let mut buf = fingerprint.to_le_bytes().to_vec();
        buf.extend_from_slice(salt);
        xxh3_64(&buf)
    }

    fn v1_chain(ns: u64, tokens: &[u32], bt: usize) -> Vec<u128> {
        let mut parent = 0u128;
        tokens
            .chunks_exact(bt)
            .map(|b| {
                let mut buf = ns.to_le_bytes().to_vec();
                buf.extend_from_slice(&parent.to_le_bytes());
                b.iter().for_each(|t| buf.extend_from_slice(&t.to_le_bytes()));
                parent = xxh3_128(&buf).max(1);
                parent
            })
            .collect()
    }

    #[test]
    fn text_keys_equal_the_v1_golden_values() {
        // Values computed by v1 (kvpool_native / router keys.rs) for
        // fingerprint 0xd5f41a64, group 8, 64-token blocks.
        let t = tokens();
        assert_eq!(namespace(FP, 8, b"tenant", None).0, 0x3e58e93b1d329332);
        assert_eq!(namespace(FP, 8, b"", None).0, 0xa013fe51cef8ca46);
        let k: Vec<u128> = chain_keys(namespace(FP, 8, b"tenant", None), &t, 64, &[]).unwrap().iter().map(|k| k.0).collect();
        assert_eq!(k, [0xef1788f8f2a884e2b25abc791faa1127, 0x4d66583280b960748fcb53d309bbdee8, 0xb0410ca1752fc193a420c18200726167]);
        let k: Vec<u128> = chain_keys(namespace(FP, 8, b"", None), &t, 64, &[]).unwrap().iter().map(|k| k.0).collect();
        assert_eq!(k, [0x7eb04f4682b3fa2c470e394d7abfa74e, 0xc72665118f9bef988e40e06a99f0d7c8, 0x196a61a6d17e536a75c3c86236832030]);
    }

    #[test]
    fn namespace_maps_the_v1_salt_composition() {
        let t = tokens();
        for (salt, adapter, v1_salt) in [
            (&b""[..], None, &b"\x00kvgroup:3"[..]),
            (b"s", Some(&b"ad\x00/p"[..]), b"s\x00lora:ad\x00/p\x00kvgroup:3"),
            (b"tenant", None, b"tenant\x00kvgroup:3"),
        ] {
            let ns = namespace(FP, 3, salt, adapter);
            assert_eq!(ns.0, v1_namespace(FP, v1_salt));
            let v2: Vec<u128> = chain_keys(ns, &t, 64, &[]).unwrap().iter().map(|k| k.0).collect();
            assert_eq!(v2, v1_chain(ns.0, &t, 64));
        }
        assert_ne!(namespace(FP, 8, b"", None), namespace(FP, 7, b"", None), "groups never share keys");
        assert_ne!(namespace(FP, 8, b"", None), namespace(FP + 1, 8, b"", None));
        assert_ne!(namespace(FP, 8, b"", Some(b"")), namespace(FP, 8, b"", None), "an empty adapter id is still an adapter");
    }

    #[test]
    fn chains_extend_and_propagate_changes() {
        let t = tokens();
        let ns = namespace(FP, 8, b"", None);
        let full = chain_keys(ns, &t, 64, &[]).unwrap();
        assert_eq!(full.len(), 3, "a partial tail block has no key");
        assert_eq!(chain_keys(ns, &t[..128], 64, &[]).unwrap(), full[..2]);
        assert_eq!(extend_keys(ns, full[1], 2, &t[128..], 64, &[]).unwrap(), full[2..]);
        let mut chain = KeyChain::new(ns, 64).unwrap();
        let mut inc = chain.extend(&t[..64], &[]).unwrap();
        inc.extend(chain.extend(&t[64..192], &[]).unwrap());
        assert_eq!(inc, full);
        assert_eq!((chain.blocks(), chain.parent()), (3, full[2]));

        let mut edited = t.clone();
        edited[70] = 9999;
        let other = chain_keys(ns, &edited, 64, &[]).unwrap();
        assert_eq!(other[0], full[0]);
        assert!(other[1] != full[1] && other[2] != full[2], "a change propagates down the chain");
        assert!(chain_keys(ns, &t, 0, &[]).is_err());
        assert!(chain_keys(ns, &t[..10], 64, &[]).unwrap().is_empty());
    }

    #[test]
    fn extras_change_only_their_block_and_its_successors() {
        let t = tokens();
        let ns = namespace(FP, 8, b"", None);
        let plain = chain_keys(ns, &t, 64, &[]).unwrap();
        let img = combine_extra(&[b"image-a"]);
        let with = chain_keys(ns, &t, 64, &[BlockExtra { block: 1, hash: img }]).unwrap();
        assert_eq!(with[0], plain[0]);
        assert_ne!(with[1], plain[1]);
        assert_ne!(with[2], plain[2]);
        assert_eq!(with[1], block_key(ns, plain[0], &t[64..128], Some(img)));
        let other = chain_keys(ns, &t, 64, &[BlockExtra { block: 1, hash: combine_extra(&[b"image-b"]) }]).unwrap();
        assert_ne!(other[1], with[1], "different content, same placeholder tokens");

        // Absolute indexes: continuing the chain applies the same extra.
        let tail = extend_keys(ns, with[0], 1, &t[64..], 64, &[BlockExtra { block: 1, hash: img }]).unwrap();
        assert_eq!(tail, with[1..]);
        let ignored = chain_keys(ns, &t, 64, &[BlockExtra { block: 9, hash: img }]).unwrap();
        assert_eq!(ignored, plain, "extras beyond the sequence are ignored");
        let bad = [BlockExtra { block: 2, hash: 1 }, BlockExtra { block: 2, hash: 2 }];
        assert_eq!(chain_keys(ns, &t, 64, &bad), Err(KeyError::UnsortedExtras(2)));
        assert_ne!(combine_extra(&[b"ab", b"c"]), combine_extra(&[b"a", b"bc"]));
    }

    #[test]
    fn keys_round_trip_as_byte_strings_and_spread_over_shards() {
        let keys: Vec<BlockKey> = (1..=4000u128).map(|i| block_key(Namespace(1), BlockKey(i), &[1, 2], None)).collect();
        let list = KeyList::from(keys.clone());
        let bytes = rmp_serde::to_vec(&list).unwrap();
        assert_eq!(bytes.len(), 3 + 16 * keys.len(), "msgpack bin16 header plus the raw keys");
        let back: KeyList = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(back.0, keys);
        let one: BlockKey = rmp_serde::from_slice(&rmp_serde::to_vec(&keys[7]).unwrap()).unwrap();
        assert_eq!(one, keys[7]);
        assert!(KeyList::from_bytes(&[0; 17]).is_err());
        let mut per = vec![0usize; SHARDS as usize];
        keys.iter().for_each(|k| per[k.shard() as usize] += 1);
        assert!(per.iter().all(|&n| n > 20), "every shard receives keys: {per:?}");
    }

    fn item(hash: &[u8], start: u64, length: u64) -> MultimodalItem<'_> {
        MultimodalItem { hash, start, length }
    }

    fn parts(items: &[(&[u8], i64)]) -> u128 {
        let off: Vec<[u8; 8]> = items.iter().map(|(_, o)| o.to_le_bytes()).collect();
        let mut p: Vec<&[u8]> = Vec::new();
        for ((h, _), o) in items.iter().zip(&off) {
            p.push(h);
            p.push(o);
        }
        combine_extra(&p)
    }

    #[test]
    fn multimodal_items_hash_into_the_full_blocks_they_overlap() {
        // Tokens 70..170 overlap blocks 1 (64..128) and 2 (128..192).
        let got = multimodal_block_extras(&[item(b"img-a", 70, 100)], 64, 256).unwrap();
        assert_eq!(got, [BlockExtra { block: 1, hash: parts(&[(b"img-a", 6)]) }, BlockExtra { block: 2, hash: parts(&[(b"img-a", -58)]) }]);
        assert_eq!(multimodal_extra(&[(b"img-a", 6)]), got[0].hash);

        // Prompt order by start, ties in the given order.
        let shared = [item(b"second", 40, 10), item(b"first", 10, 10), item(b"tie", 10, 3)];
        let got = multimodal_block_extras(&shared, 64, 64).unwrap();
        assert_eq!(got, [BlockExtra { block: 0, hash: parts(&[(b"first", 10), (b"tie", 10), (b"second", 40)]) }]);

        // Only full blocks; zero-length items and items past them add nothing.
        assert!(multimodal_block_extras(&[item(b"x", 100, 50)], 64, 127).unwrap().is_empty());
        assert_eq!(multimodal_block_extras(&[item(b"x", 100, 50)], 64, 128).unwrap().len(), 1);
        assert!(multimodal_block_extras(&[item(b"x", 3, 0), item(b"y", 640, 9)], 64, 300).unwrap().is_empty());
        assert!(multimodal_block_extras(&[], 64, 300).unwrap().is_empty());
        let huge = multimodal_block_extras(&[item(b"z", 60, u64::MAX)], 64, 200).unwrap();
        assert_eq!(huge.iter().map(|e| e.block).collect::<Vec<_>>(), [0, 1, 2]);

        assert_eq!(multimodal_block_extras(&[item(b"a", 0, 1), item(b"", 5, 1)], 64, 64), Err(KeyError::EmptyMultimodalHash(1)));
        assert_eq!(multimodal_block_extras(&[item(b"a", 0, 1)], 0, 64), Err(KeyError::ZeroBlockTokens));

        // The output is a valid extras list for the chain.
        let t = tokens();
        let ns = namespace(FP, 8, b"", None);
        let extras = multimodal_block_extras(&[item(b"img-a", 70, 100), item(b"img-b", 0, 2)], 64, t.len() as u64).unwrap();
        let keys = chain_keys(ns, &t, 64, &extras).unwrap();
        assert_ne!(keys, chain_keys(ns, &t, 64, &[]).unwrap());
    }
}
