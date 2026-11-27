//! Daemon-to-daemon reads over RDMA.
//!
//! A puller opens a TCP connection to the source's peer port, says `hello`
//! with role `peer`, then `net_hello` to exchange per-rail NIXL metadata and
//! the source's registered segments. Each pull is:
//!
//! 1. `peer_acquire`: the source pins the leading host-ready keys under a
//!    lease with a TTL and returns their slots and generations;
//! 2. RDMA reads of those slots, striped over the healthy rails;
//! 3. `peer_release` with the bytes actually read. `intact == false` means
//!    the lease expired before the release, so the slots may have been
//!    reused: the puller discards everything it read under the lease.
//!
//! The puller verifies every slot header (key, data CRC) as well. A source
//! that dies releases nothing; its leases expire with it. A puller that dies
//! is covered by the TTL.

use serde::{Deserialize, Serialize};

use kvpool_core::{ClassId, KeyList, LeaseId, PoolEpoch};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NetHello {
    pub node: String,
    /// Rails the caller has; the source answers with at most this many.
    pub rails: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NetHelloReply {
    pub node: String,
    pub epoch: PoolEpoch,
    pub rails: Vec<RailInfo>,
    pub classes: Vec<PeerClass>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RailInfo {
    /// Device name, for logs (e.g. `mlx5_3`).
    pub device: String,
    #[serde(with = "serde_bytes")]
    pub metadata: Vec<u8>,
}

/// A slot class as registered for remote reads.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerClass {
    pub class: ClassId,
    pub slot_bytes: u64,
    pub data_bytes: u64,
    pub nslots: u32,
    pub segments: Vec<RemoteSegment>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteSegment {
    pub numa: u16,
    pub first_slot: u32,
    pub nslots: u32,
    /// Registered address of slot `first_slot` in the source process.
    pub addr: u64,
    pub len: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerAcquire {
    /// Chosen by the puller, unique within its connection.
    pub lease: LeaseId,
    pub keys: KeyList,
    pub ttl_ms: u32,
}

/// The pinned leading run: `slots[i]` holds `keys[i]`. Shorter than the
/// request where the source does not hold a key ready in host memory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerGrant {
    pub lease: LeaseId,
    pub epoch: PoolEpoch,
    pub slots: Vec<PeerSlot>,
    pub ttl_ms: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerSlot {
    pub class: ClassId,
    pub slot: u32,
    pub generation: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerRelease {
    pub lease: LeaseId,
    /// Bytes the puller completed reading (counted as the source's
    /// `read_bytes`; granted bytes are counted at acquire).
    pub read_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerReleased {
    /// False if the lease had expired: discard everything read under it.
    pub intact: bool,
}
