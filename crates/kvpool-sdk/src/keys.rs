//! Native key computation. The rule lives in `kvpool_core::key`; this module
//! only re-exports it with the schema-level helper callers normally need.

pub use kvpool_core::key::{
    block_key, chain_keys, combine_extra, decode_keys, encode_keys, extend_keys, multimodal_block_extras, multimodal_extra, namespace, BlockExtra,
    BlockKey, KeyChain, KeyError, KeyList, MultimodalItem, Namespace, SHARDS,
};

use kvpool_core::{Schema, SchemaError};

/// Keys of every full block of `tokens` in `group` of `schema` for one
/// request (tenant salt, optional adapter id, per-block extra hashes).
pub fn request_keys(
    schema: &Schema,
    group: u32,
    tenant_salt: &[u8],
    adapter_id: Option<&[u8]>,
    tokens: &[u32],
    extras: &[BlockExtra],
) -> Result<Vec<BlockKey>, SchemaError> {
    schema.keys(group, tenant_salt, adapter_id, tokens, extras)
}
