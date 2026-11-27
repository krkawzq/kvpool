//! Pool description. An adapter builds the `Schema` from the model and engine
//! configuration; the daemon, the router and the SDK only ever see the
//! schema, never engine types.

use serde::{Deserialize, Serialize};

use crate::key::{chain_keys, namespace, BlockExtra, BlockKey, KeyError, Namespace};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Schema {
    /// Human-readable name, also the schema selector in route requests.
    pub name: String,
    /// Model, quantization and KV layout fingerprint. Pools with different
    /// fingerprints never share blocks.
    pub fingerprint: u64,
    /// Tokens per pool block for groups that do not override it.
    pub block_tokens: u32,
    /// A hit shorter than this is worthless to the engine (it would recompute
    /// it anyway), so the SDK neither queries nor pins for it.
    pub min_useful_hit_tokens: u32,
    pub groups: Vec<GroupSpec>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupSpec {
    /// Engine KV group id; part of every key namespace of the group.
    pub id: u32,
    pub kind: GroupKind,
    /// Data bytes of one pool block of this group: the whole slot payload,
    /// i.e. all rank sections for `PerRank` groups.
    pub bytes_per_block: u64,
    pub replication: Replication,
    /// Whether blocks of this group enter the pool at all.
    pub cacheable: bool,
    /// Overrides `Schema::block_tokens` for this group.
    #[serde(default)]
    pub block_tokens: Option<u32>,
}

/// What a block of the group means for reuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum GroupKind {
    /// Full attention: a hit needs every block of the prefix.
    Full,
    /// Sliding-window attention: a hit needs only the blocks covering the
    /// last `window_tokens` tokens of the prefix.
    Sliding { window_tokens: u32 },
    /// Recurrent state at the block boundary: a hit needs only the last block.
    State,
}

/// How the tensor-parallel ranks of a replica hold a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Replication {
    /// Every rank holds identical bytes; one copy is stored and loads may be
    /// sharded across the `ranks` ranks.
    Replicated { ranks: u32 },
    /// Every rank holds its own section; a slot holds `ranks` equal sections
    /// in rank order and rank `r` reads and writes only section `r`.
    PerRank { ranks: u32 },
}

impl Replication {
    pub fn ranks(self) -> u32 {
        match self {
            Replication::Replicated { ranks } | Replication::PerRank { ranks } => ranks,
        }
    }

    /// `(offset, len)` within the slot data that `rank` transfers.
    pub fn section(self, bytes_per_block: u64, rank: u32) -> (u64, u64) {
        match self {
            Replication::Replicated { .. } => (0, bytes_per_block),
            Replication::PerRank { ranks } => {
                let len = bytes_per_block / ranks as u64;
                (len * rank as u64, len)
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SchemaError {
    #[error("schema {0}: {1}")]
    Invalid(String, String),
    #[error("schema mismatch: {0}")]
    Mismatch(String),
    #[error("schema has no group {0}")]
    UnknownGroup(u32),
    #[error(transparent)]
    Key(#[from] KeyError),
}

impl Schema {
    pub fn validate(&self) -> Result<(), SchemaError> {
        let bad = |m: String| Err(SchemaError::Invalid(self.name.clone(), m));
        if self.name.is_empty() || self.name.len() > 128 {
            return bad("name must be 1..=128 bytes".into());
        }
        if self.block_tokens == 0 {
            return bad("block_tokens must be positive".into());
        }
        if self.groups.is_empty() {
            return bad("no groups".into());
        }
        for (i, g) in self.groups.iter().enumerate() {
            if self.groups[..i].iter().any(|o| o.id == g.id) {
                return bad(format!("duplicate group {}", g.id));
            }
            if g.block_tokens == Some(0) {
                return bad(format!("group {}: block_tokens must be positive", g.id));
            }
            let ranks = g.replication.ranks();
            if ranks == 0 {
                return bad(format!("group {}: ranks must be positive", g.id));
            }
            if g.cacheable && g.bytes_per_block == 0 {
                return bad(format!("group {}: cacheable groups need bytes_per_block", g.id));
            }
            if let Replication::PerRank { ranks } = g.replication {
                if g.bytes_per_block % ranks as u64 != 0 {
                    return bad(format!("group {}: bytes_per_block is not divisible into {ranks} rank sections", g.id));
                }
            }
            if let GroupKind::Sliding { window_tokens: 0 } = g.kind {
                return bad(format!("group {}: sliding window must be positive", g.id));
            }
        }
        Ok(())
    }

    pub fn group(&self, id: u32) -> Option<&GroupSpec> {
        self.groups.iter().find(|g| g.id == id)
    }

    pub fn group_block_tokens(&self, id: u32) -> Result<u32, SchemaError> {
        let g = self.group(id).ok_or(SchemaError::UnknownGroup(id))?;
        Ok(g.block_tokens.unwrap_or(self.block_tokens))
    }

    /// Group whose keys the router matches prefixes on: the first cacheable
    /// full-attention group.
    pub fn route_group(&self) -> Option<&GroupSpec> {
        self.groups.iter().find(|g| g.cacheable && g.kind == GroupKind::Full)
    }

    /// Fewest blocks of `group` worth querying for.
    pub fn min_useful_blocks(&self, group: u32) -> Result<u32, SchemaError> {
        let bt = self.group_block_tokens(group)?;
        Ok(self.min_useful_hit_tokens.div_ceil(bt))
    }

    /// Two components may share a pool only with identical schemas apart from
    /// the name; the error names the first difference.
    pub fn check_compatible(&self, other: &Schema) -> Result<(), SchemaError> {
        let diff = |m: String| Err(SchemaError::Mismatch(m));
        if self.fingerprint != other.fingerprint {
            return diff(format!("fingerprint {:x} != {:x}", self.fingerprint, other.fingerprint));
        }
        if self.block_tokens != other.block_tokens {
            return diff(format!("block_tokens {} != {}", self.block_tokens, other.block_tokens));
        }
        if self.min_useful_hit_tokens != other.min_useful_hit_tokens {
            return diff(format!("min_useful_hit_tokens {} != {}", self.min_useful_hit_tokens, other.min_useful_hit_tokens));
        }
        if self.groups.len() != other.groups.len() {
            return diff(format!("{} groups != {} groups", self.groups.len(), other.groups.len()));
        }
        for g in &self.groups {
            match other.group(g.id) {
                None => return diff(format!("group {} missing", g.id)),
                Some(o) if o != g => return diff(format!("group {}: {g:?} != {o:?}", g.id)),
                Some(_) => {}
            }
        }
        Ok(())
    }

    pub fn namespace(&self, group: u32, tenant_salt: &[u8], adapter_id: Option<&[u8]>) -> Result<Namespace, SchemaError> {
        self.group(group).ok_or(SchemaError::UnknownGroup(group))?;
        Ok(namespace(self.fingerprint, group, tenant_salt, adapter_id))
    }

    /// Keys of every full block of `tokens` in `group`.
    pub fn keys(
        &self,
        group: u32,
        tenant_salt: &[u8],
        adapter_id: Option<&[u8]>,
        tokens: &[u32],
        extras: &[BlockExtra],
    ) -> Result<Vec<BlockKey>, SchemaError> {
        let ns = self.namespace(group, tenant_salt, adapter_id)?;
        Ok(chain_keys(ns, tokens, self.group_block_tokens(group)?, extras)?)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub fn sample() -> Schema {
        Schema {
            name: "dsv41-flash-tp4".into(),
            fingerprint: 0xd5f41a64,
            block_tokens: 64,
            min_useful_hit_tokens: 192,
            groups: vec![
                GroupSpec {
                    id: 8,
                    kind: GroupKind::Full,
                    bytes_per_block: 116_928,
                    replication: Replication::Replicated { ranks: 4 },
                    cacheable: true,
                    block_tokens: None,
                },
                GroupSpec {
                    id: 9,
                    kind: GroupKind::Sliding { window_tokens: 128 },
                    bytes_per_block: 4096 * 4,
                    replication: Replication::PerRank { ranks: 4 },
                    cacheable: false,
                    block_tokens: Some(128),
                },
            ],
        }
    }

    #[test]
    fn schema_rules() {
        let s = sample();
        s.validate().unwrap();
        assert_eq!(s.route_group().unwrap().id, 8);
        assert_eq!(s.min_useful_blocks(8).unwrap(), 3);
        assert_eq!(s.min_useful_blocks(9).unwrap(), 2);
        assert_eq!(s.group_block_tokens(9).unwrap(), 128);
        assert_eq!(Replication::PerRank { ranks: 4 }.section(16384, 2), (8192, 4096));
        assert_eq!(Replication::Replicated { ranks: 4 }.section(100, 3), (0, 100));

        let mut renamed = s.clone();
        renamed.name = "other".into();
        s.check_compatible(&renamed).unwrap();
        let mut changed = s.clone();
        changed.groups[0].bytes_per_block += 1;
        assert!(matches!(s.check_compatible(&changed), Err(SchemaError::Mismatch(m)) if m.contains("group 8")));

        let mut bad = s.clone();
        bad.groups[1].bytes_per_block = 4097;
        assert!(bad.validate().is_err());
        bad.groups[1] = bad.groups[0].clone();
        assert!(bad.validate().is_err(), "duplicate group ids");

        let t: Vec<u32> = (0..300).collect();
        assert_eq!(s.keys(8, b"", None, &t, &[]).unwrap().len(), 4);
        assert_eq!(s.keys(9, b"", None, &t, &[]).unwrap().len(), 2);
        assert!(s.keys(1, b"", None, &t, &[]).is_err());

        let back: Schema = rmp_serde::from_slice(&rmp_serde::to_vec_named(&s).unwrap()).unwrap();
        assert_eq!(back, s);
    }
}
