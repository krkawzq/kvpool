//! Block identity shared by the router, the node daemons and the replicas.
//!
//! A block key is a 128-bit XXH3 chain over the token ids of each full block:
//! `key_i = xxh3_128(namespace, key_{i-1}, tokens_i)`. The namespace mixes the
//! model/layout fingerprint and the tenant salt, so blocks of different models,
//! layouts or tenants never share a key. 128 bits keep accidental collisions
//! negligible at billions of blocks, which matters because a collision would
//! silently serve wrong KV.

use xxhash_rust::xxh3::{xxh3_128, xxh3_64};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockKey(pub u128);

impl BlockKey {
    pub const NONE: BlockKey = BlockKey(0);
}

/// Namespace for one model/layout fingerprint and tenant salt.
pub fn namespace(fingerprint: u64, salt: &[u8]) -> u64 {
    let mut buf = Vec::with_capacity(8 + salt.len());
    buf.extend_from_slice(&fingerprint.to_le_bytes());
    buf.extend_from_slice(salt);
    xxh3_64(&buf)
}

/// Keys of every full `block_tokens`-token block of `tokens`; a trailing
/// partial block has no key.
pub fn chain_keys(ns: u64, tokens: &[u32], block_tokens: usize) -> Vec<BlockKey> {
    extend_keys(ns, BlockKey::NONE, tokens, block_tokens)
}

/// Keys of the full blocks of `tokens`, continuing a chain whose last key is
/// `parent` (`BlockKey::NONE` to start a new chain).
pub fn extend_keys(ns: u64, mut parent: BlockKey, tokens: &[u32], block_tokens: usize) -> Vec<BlockKey> {
    assert!(block_tokens > 0, "block_tokens must be positive");
    if tokens.len() < block_tokens {
        return Vec::new();
    }
    let mut keys = Vec::with_capacity(tokens.len() / block_tokens);
    let mut buf = Vec::with_capacity(24 + 4 * block_tokens);
    for block in tokens.chunks_exact(block_tokens) {
        buf.clear();
        buf.extend_from_slice(&ns.to_le_bytes());
        buf.extend_from_slice(&parent.0.to_le_bytes());
        for t in block {
            buf.extend_from_slice(&t.to_le_bytes());
        }
        // Zero is reserved for "no parent".
        parent = BlockKey(xxh3_128(&buf).max(1));
        keys.push(parent);
    }
    keys
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_chain_over_prefixes_and_separate_namespaces() {
        let tokens: Vec<u32> = (0..200).collect();
        let ns = namespace(1, b"");
        let full = chain_keys(ns, &tokens, 64);
        assert_eq!(full.len(), 3, "partial tail block has no key");
        assert_eq!(chain_keys(ns, &tokens[..128], 64), full[..2], "a prefix has the same leading keys");
        assert_eq!(extend_keys(ns, full[1], &tokens[128..], 64), full[2..], "a chain can be continued");

        let mut edited = tokens.clone();
        edited[70] = 9999;
        let other = chain_keys(ns, &edited, 64);
        assert_eq!(other[0], full[0]);
        assert_ne!(other[1], full[1]);
        assert_ne!(other[2], full[2], "a change propagates down the chain");

        assert_ne!(chain_keys(namespace(1, b"tenant-a"), &tokens, 64)[0], full[0]);
        assert_ne!(chain_keys(namespace(2, b""), &tokens, 64)[0], full[0]);
        assert!(chain_keys(ns, &tokens, usize::MAX).is_empty(), "an incomplete block needs no staging allocation");
    }
}
