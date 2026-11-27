//! Block keys of a request, computed exactly as the replicas compute them
//! (`python/kvpool_vllm/keys.py`): the `kvpool_core::key` chain over full
//! blocks of token ids, in a namespace of the layout fingerprint, the tenant
//! salt and the pooled KV group.

use anyhow::{ensure, Result};
use kvpool_core::key::{chain_keys, namespace};
use kvpool_core::BlockKey;

/// The pool layout every replica of the deployment shares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyLayout {
    pub fingerprint: u64,
    pub block_tokens: usize,
    /// KV cache group whose blocks are pooled.
    pub group: u32,
}

impl KeyLayout {
    /// Namespace of one tenant salt in the pooled group.
    pub fn namespace(&self, salt: &[u8]) -> u64 {
        let group = self.group.to_string();
        let mut s = Vec::with_capacity(salt.len() + 9 + group.len());
        s.extend_from_slice(salt);
        s.extend_from_slice(b"\x00kvgroup:");
        s.extend_from_slice(group.as_bytes());
        namespace(self.fingerprint, &s)
    }

    /// Keys of every full block of `tokens`.
    pub fn keys(&self, salt: &[u8], tokens: &[u32]) -> Vec<BlockKey> {
        chain_keys(self.namespace(salt), tokens, self.block_tokens)
    }
}

/// Tenant salt of a request: the engine cache salt exactly as vLLM receives
/// it, plus the adapter name and path for LoRA requests.
pub fn request_salt(cache_salt: Option<&str>, lora: Option<(&str, &str)>) -> Vec<u8> {
    let mut salt = cache_salt.unwrap_or("").as_bytes().to_vec();
    if let Some((name, path)) = lora {
        salt.extend_from_slice(b"\x00lora:");
        salt.extend_from_slice(name.as_bytes());
        salt.push(0);
        salt.extend_from_slice(path.as_bytes());
    }
    salt
}

/// Directory key of a block: its low 64 bits. A false match only misprices a
/// decision, because every loaded block is verified by its header.
pub fn short(key: BlockKey) -> u64 {
    key.0 as u64
}

pub fn decode_tokens(bytes: &[u8]) -> Result<Vec<u32>> {
    ensure!(bytes.len() % 4 == 0, "token bytes length {} is not a multiple of 4", bytes.len());
    Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}

pub fn encode_tokens(tokens: &[u32]) -> Vec<u8> {
    tokens.iter().flat_map(|t| t.to_le_bytes()).collect()
}

pub fn encode_keys(keys: &[BlockKey]) -> Vec<u8> {
    keys.iter().flat_map(|k| k.0.to_le_bytes()).collect()
}

pub fn decode_keys(bytes: &[u8]) -> Result<Vec<BlockKey>> {
    ensure!(bytes.len() % 16 == 0, "key bytes length {} is not a multiple of 16", bytes.len());
    Ok(bytes.chunks_exact(16).map(|c| BlockKey(u128::from_le_bytes(c.try_into().unwrap()))).collect())
}

/// Directory keys of a byte string of 16-byte keys.
pub fn decode_short_keys(bytes: &[u8]) -> Result<Vec<u64>> {
    ensure!(bytes.len() % 16 == 0, "key bytes length {} is not a multiple of 16", bytes.len());
    Ok(bytes.chunks_exact(16).map(|c| u64::from_le_bytes(c[..8].try_into().unwrap())).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    const LAYOUT: KeyLayout = KeyLayout { fingerprint: 0xd5f41a64, block_tokens: 64, group: 8 };

    fn tokens() -> Vec<u32> {
        (0..200u32).map(|i| (i * 7919 + 13) % 129_280).collect()
    }

    #[test]
    fn keys_follow_the_kvpool_core_rule_with_the_group_namespace() {
        let tokens = tokens();
        let salt = request_salt(Some("tenant"), None);
        let ns = kvpool_core::key::namespace(0xd5f41a64, b"tenant\x00kvgroup:8");
        assert_eq!(LAYOUT.namespace(&salt), ns);
        assert_eq!(LAYOUT.keys(&salt, &tokens), kvpool_core::key::chain_keys(ns, &tokens, 64));
        assert_eq!(LAYOUT.keys(&salt, &tokens[..130]), LAYOUT.keys(&salt, &tokens)[..2], "a prefix shares its leading keys");
        assert!(LAYOUT.keys(&salt, &tokens[..63]).is_empty(), "a partial block has no key");
        assert_ne!(LAYOUT.keys(b"", &tokens)[0], LAYOUT.keys(&salt, &tokens)[0], "tenants never share blocks");
        let other_group = KeyLayout { group: 7, ..LAYOUT };
        assert_ne!(other_group.keys(&salt, &tokens)[0], LAYOUT.keys(&salt, &tokens)[0]);
    }

    #[test]
    fn keys_match_the_replica_side_native_module() {
        // Computed with python/kvpool_native (kvpool_vllm.keys.group_keys) for
        // fingerprint 0xd5f41a64, group 8, 64-token blocks.
        let tokens = tokens();
        assert_eq!(LAYOUT.namespace(b"tenant"), 0x3e58e93b1d329332);
        assert_eq!(LAYOUT.namespace(b""), 0xa013fe51cef8ca46);
        let tenant: Vec<u128> = LAYOUT.keys(b"tenant", &tokens).iter().map(|k| k.0).collect();
        assert_eq!(tenant, [0xef1788f8f2a884e2b25abc791faa1127, 0x4d66583280b960748fcb53d309bbdee8, 0xb0410ca1752fc193a420c18200726167]);
        let none: Vec<u128> = LAYOUT.keys(b"", &tokens).iter().map(|k| k.0).collect();
        assert_eq!(none, [0x7eb04f4682b3fa2c470e394d7abfa74e, 0xc72665118f9bef988e40e06a99f0d7c8, 0x196a61a6d17e536a75c3c86236832030]);
    }

    #[test]
    fn salt_mirrors_the_replica_salt() {
        assert_eq!(request_salt(None, None), b"");
        assert_eq!(request_salt(Some("s"), Some(("ad", "/p"))), b"s\x00lora:ad\x00/p");
    }

    #[test]
    fn byte_strings_round_trip() {
        let t = vec![0, 1, u32::MAX, 129_279];
        assert_eq!(decode_tokens(&encode_tokens(&t)).unwrap(), t);
        assert!(decode_tokens(&[1, 2, 3]).is_err());
        let k = vec![BlockKey(1), BlockKey(u128::MAX - 5)];
        let bytes = encode_keys(&k);
        assert_eq!(decode_keys(&bytes).unwrap(), k);
        assert_eq!(decode_short_keys(&bytes).unwrap(), vec![1, (u128::MAX - 5) as u64]);
        assert!(decode_keys(&bytes[1..]).is_err());
    }
}
