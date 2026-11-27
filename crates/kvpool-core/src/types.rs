//! Identifiers and records shared by the daemon, the router and the SDK.
//! They are wire types too: `kvpool-proto` embeds them unchanged.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::key::{BlockKey, KeyList};

macro_rules! id_type {
    ($(#[$m:meta])* $name:ident($t:ty)) => {
        $(#[$m])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(pub $t);

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}", self.0)
            }
        }
    };
}

id_type!(
    /// Identity of one daemon incarnation's host pool. A restarted daemon has
    /// a new epoch; slots, leases and reservations of another epoch are void.
    PoolEpoch(u64)
);
id_type!(
    /// Daemon-assigned id of one connection. `SessionId(0)` is the daemon
    /// itself (fills it starts on its own behalf).
    SessionId(u64)
);
id_type!(
    /// Client-chosen id of a read lease, unique within its session. Choosing
    /// it on the client lets a caller that gave up waiting still release it.
    LeaseId(u64)
);
id_type!(
    /// Client-chosen id of a write reservation, unique within its session.
    ReservationId(u64)
);
id_type!(
    /// Slot class: one slot size with its own budget and LRU.
    ClassId(u16)
);
id_type!(
    /// Incarnation of a replica name; bumped on every re-registration.
    ReplicaGeneration(u64)
);

impl SessionId {
    pub const DAEMON: SessionId = SessionId(0);
}

/// Stable, deployment-assigned replica name such as `n0/r1`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct ReplicaName(String);

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("invalid replica name {0:?}: 1..=64 bytes of [A-Za-z0-9._:/-]")]
pub struct InvalidName(pub String);

impl ReplicaName {
    pub const MAX_LEN: usize = 64;

    pub fn new(name: impl Into<String>) -> Result<Self, InvalidName> {
        let name = name.into();
        let ok = !name.is_empty()
            && name.len() <= Self::MAX_LEN
            && name.bytes().all(|b| b.is_ascii_alphanumeric() || b".-_:/".contains(&b));
        if ok {
            Ok(ReplicaName(name))
        } else {
            Err(InvalidName(name))
        }
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for ReplicaName {
    type Error = InvalidName;
    fn try_from(s: String) -> Result<Self, InvalidName> {
        ReplicaName::new(s)
    }
}

impl From<ReplicaName> for String {
    fn from(n: ReplicaName) -> String {
        n.0
    }
}

impl fmt::Display for ReplicaName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// A replica as registered by its scheduler session.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplicaSpec {
    pub name: ReplicaName,
    /// Node (daemon) name the replica's workers run on.
    pub node: String,
    pub schema_fp: u64,
    /// GPU KV capacity, in blocks of the schema's route group.
    pub gpu_capacity_blocks: u64,
    /// Opaque backend data (for example `dynamo.instance_id`, `dp_rank`),
    /// stored and returned unchanged.
    #[serde(default)]
    pub attrs: BTreeMap<String, String>,
}

/// `(id, prompt_tokens, computed_tokens)` of a scheduler queue entry;
/// `prompt_tokens - computed_tokens` is the prefill still to run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueuedRequest(pub String, pub u32, pub u32);

/// Cumulative GPU<->host transfer counters of a replica since its session
/// started. Busy time counts wall time with at least one job in flight, so
/// `bytes / busy` is the effective bandwidth the router calibrates with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TransferCounters {
    pub h2d_bytes: u64,
    pub h2d_busy_us: u64,
    pub h2d_jobs: u64,
    pub d2h_bytes: u64,
    pub d2h_busy_us: u64,
    pub d2h_jobs: u64,
    /// Jobs that failed (host to GPU: loads and stages; GPU to host:
    /// stores), not counted in the bytes, busy time and jobs above.
    pub h2d_failures: u64,
    pub d2h_failures: u64,
}

/// One scheduling step's load of a replica.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoadReport {
    pub replica: ReplicaName,
    /// Increases by one per report of a session.
    pub seq: u64,
    /// Unix wall-clock ms at which the daemon received the report; set by
    /// the daemon, ignored in requests.
    #[serde(default)]
    pub at_ms: u64,
    #[serde(default)]
    pub waiting: Vec<QueuedRequest>,
    #[serde(default)]
    pub prefilling: Vec<QueuedRequest>,
    pub decoding: u32,
    pub decoding_kv_tokens: u64,
    /// GPU KV usage in [0, 1].
    pub kv_usage: f32,
    /// Tokens scheduled by the previous step and the wall time from that
    /// step to this one; the router learns prefill rates from them.
    pub step_tokens: u32,
    pub step_ms: f32,
    /// Of `step_tokens`, prompt tokens computed (not loaded) by prefill.
    #[serde(default)]
    pub step_prefill_tokens: u32,
    #[serde(default)]
    pub transfer: TransferCounters,
}

/// Change of the GPU-resident prefix cache of the reporting replica, in
/// kvpool keys. Adapters translate engine block events into these.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum GpuEvent {
    /// `keys` became resident, as a chain continuing from `parent`
    /// (`BlockKey::NONE` for a sequence start).
    Stored { group: u32, parent: BlockKey, keys: KeyList },
    Removed { group: u32, keys: KeyList },
    /// Everything was dropped (cache reset, restart of the engine core).
    Cleared,
    /// The complete set of resident keys of `group`; replaces the
    /// receiver's view of that group. Adapters send one after registering
    /// and whenever the daemon forwards a `gpu_resync_requested` event, so
    /// a receiver that saw a gap in the event sequence can recover exactly.
    Snapshot { group: u32, keys: KeyList },
}

/// Storage tier of a block copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tier {
    /// In the replica's GPU cache (owned by the engine).
    Gpu,
    /// In this node's host pool.
    Host,
    /// In one of this node's slot files.
    Disk,
    /// In another node's host pool.
    Remote,
}

/// Blocks (or tokens, where stated) per tier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TierCounts {
    pub gpu: u32,
    pub host: u32,
    pub disk: u32,
    pub remote: u32,
}

impl TierCounts {
    pub fn total(&self) -> u32 {
        self.gpu + self.host + self.disk + self.remote
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_validated_on_construction_and_decode() {
        assert!(ReplicaName::new("n0/r1").is_ok());
        assert!(ReplicaName::new("dynamo:abc.def-1_2").is_ok());
        assert!(ReplicaName::new("").is_err());
        assert!(ReplicaName::new("a b").is_err());
        assert!(ReplicaName::new("x".repeat(65)).is_err());
        let ok: ReplicaName = rmp_serde::from_slice(&rmp_serde::to_vec(&"n1/r0").unwrap()).unwrap();
        assert_eq!(ok.as_str(), "n1/r0");
        assert!(rmp_serde::from_slice::<ReplicaName>(&rmp_serde::to_vec(&"bad name").unwrap()).is_err());
    }
}
