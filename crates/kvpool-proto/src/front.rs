//! Frontend to router.
//!
//! A frontend says `hello` (role `frontend`), then sends `route` for every
//! request. The router answers with `routed`, possibly preceded by `held`
//! frames (`REPLY | MORE`) while it waits for a prefix being computed.
//! `started` (first token) and `finished` (completion, failure or
//! cancellation, also of a request still held) keep the router's view of the
//! replicas' work exact; they are answered with `ok`. `lookup` asks how long
//! a prefix the replicas can reuse and how busy they are, without changing
//! anything; it is answered with `lookup`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use kvpool_core::{BlockExtra, KeyList, ReplicaGeneration, ReplicaName};

/// Token ids as one byte string of u32 little-endian values.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TokenList(pub Vec<u32>);

impl Serialize for TokenList {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut b = Vec::with_capacity(self.0.len() * 4);
        for t in &self.0 {
            b.extend_from_slice(&t.to_le_bytes());
        }
        s.serialize_bytes(&b)
    }
}

impl<'de> Deserialize<'de> for TokenList {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let b = serde_bytes::ByteBuf::deserialize(d)?;
        if b.len() % 4 != 0 {
            return Err(serde::de::Error::custom(format!("token bytes length {} is not a multiple of 4", b.len())));
        }
        Ok(TokenList(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()))
    }
}

/// What the router matches prefixes on.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RouteInput {
    /// Keys the caller computed with the SDK, of `group` (normally the
    /// schema's route group).
    Keys { group: u32, keys: KeyList },
    /// Token ids; the router computes the route group's keys and returns
    /// them in `routed.keys`.
    Tokens { tokens: TokenList },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouteRequest {
    /// Request id, unique among the frontend's live requests.
    pub id: String,
    /// Schema name.
    pub schema: String,
    /// Tenant salt (engine cache salt); empty for none.
    #[serde(default, with = "serde_bytes")]
    pub tenant: Vec<u8>,
    /// Adapter id (see `kvpool_core::key::namespace`).
    #[serde(default)]
    pub adapter: Option<serde_bytes::ByteBuf>,
    pub input: RouteInput,
    pub prompt_tokens: u32,
    /// Per-block content hashes (multimodal); only used with `tokens` input.
    #[serde(default)]
    pub extra_block_hashes: Vec<BlockExtra>,
    /// False: placed by load only; no prefix matching, no hold, no gather.
    pub cacheable: bool,
    /// Replicas the frontend can reach now; empty means any.
    #[serde(default)]
    pub candidates: Vec<ReplicaName>,
    /// Client session id for affinity tie-breaks.
    #[serde(default)]
    pub session: Option<String>,
}

/// Cached prompt tokens of the chosen replica by tier. The sum is the count
/// the replica will actually reuse (and bill as cached).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CachedTokens {
    pub gpu: u32,
    pub host: u32,
    pub disk: u32,
    pub remote: u32,
}

impl CachedTokens {
    pub fn total(&self) -> u32 {
        self.gpu + self.host + self.disk + self.remote
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutedReplica {
    pub name: ReplicaName,
    pub node: String,
    pub generation: ReplicaGeneration,
    /// The replica's registered attributes, unchanged.
    pub attrs: BTreeMap<String, String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Routed {
    pub id: String,
    pub replica: RoutedReplica,
    pub cached: CachedTokens,
    pub prompt_tokens: u32,
    /// Time the request was held before this decision.
    pub held_ms: u32,
    /// The router's TTFT estimate for the chosen replica.
    pub est_ttft_ms: f32,
    /// Route-group keys the router computed (for `tokens` input), so the
    /// engine side need not hash the prompt again.
    #[serde(default)]
    pub keys: Option<KeyList>,
    /// A gather plan was sent to the replica's node.
    pub gathering: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Held {
    pub id: String,
    /// The decision follows within this many ms (a later `held` may extend it).
    pub until_ms: u32,
}

/// A question about a prompt that changes nothing in the router: how long a
/// prefix its replicas can reuse, and how busy each one is. No booking, hold,
/// gather or GPU-view entry follows, and it does not make a router active.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LookupRequest {
    pub schema: String,
    /// Tenant salt (engine cache salt); empty for none.
    #[serde(default, with = "serde_bytes")]
    pub tenant: Vec<u8>,
    #[serde(default)]
    pub adapter: Option<serde_bytes::ByteBuf>,
    pub input: RouteInput,
    /// 0: the token count of `tokens` input, else keys times block size.
    #[serde(default)]
    pub prompt_tokens: u32,
    /// Per-block content hashes (multimodal); only used with `tokens` input.
    #[serde(default)]
    pub extra_block_hashes: Vec<BlockExtra>,
    /// Replicas to report; empty means all of the schema.
    #[serde(default)]
    pub candidates: Vec<ReplicaName>,
}

/// One replica's answer to a lookup.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReplicaLookup {
    pub name: ReplicaName,
    pub attached: bool,
    /// Leading prompt tokens the replica can reuse (GPU, its node's pool,
    /// pullable from other nodes, or being published). At most
    /// `prompt_tokens - 1`; 0 below the schema's `min_useful_hit_tokens`.
    #[serde(default)]
    pub hit_tokens: u32,
    /// Leading prompt tokens resident in its GPU view (`<= hit_tokens`).
    #[serde(default)]
    pub gpu_tokens: u32,
    /// Prefill ahead of a new request, in zero-context tokens (the work the
    /// router's queue estimate is made of).
    #[serde(default)]
    pub queued_tokens: u64,
    /// Requests the router placed here that have not finished.
    #[serde(default)]
    pub inflight: u32,
    /// From the replica's latest fresh load report (0 without one).
    #[serde(default)]
    pub waiting: u32,
    #[serde(default)]
    pub prefilling: u32,
    #[serde(default)]
    pub decoding: u32,
    #[serde(default)]
    pub decoding_kv_tokens: u64,
    #[serde(default)]
    pub kv_usage: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LookupReply {
    pub prompt_tokens: u32,
    /// The largest `hit_tokens` of the attached replicas.
    pub hit_tokens: u32,
    pub replicas: Vec<ReplicaLookup>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Completed,
    Failed,
    Cancelled,
}
