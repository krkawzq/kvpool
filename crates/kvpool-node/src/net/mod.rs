//! Network plane (package C2): RDMA rails with pre-registered descriptors
//! and pooled transfer handles, striped pulls with source read leases and
//! post-read verification, failure isolation per key/run, rail and peer,
//! and the peer request handlers.

use std::sync::Arc;

use crate::iface::{LocalPool, RemotePlane};

pub mod nixl;
pub mod peer;
pub mod pull;
pub mod rails;

#[derive(Clone, Debug, Default)]
pub struct NetConfig {
    /// UCX devices, one rail each; empty disables RDMA.
    pub rails: Vec<String>,
    /// Peer daemons' peer ports (`host:port`).
    pub peers: Vec<String>,
    /// Control connections per peer for pulls.
    pub peer_connections: usize,
    /// Outstanding RDMA requests per rail.
    pub queue_depth: usize,
    /// TTL of source-side read leases requested by this node's pulls.
    pub read_lease_ttl_ms: u32,
    /// Peer back-off after transport failures: initial and cap.
    pub peer_backoff_ms: (u32, u32),
    /// Delta frames queued per subscriber shard before it is reset.
    pub subscriber_backlog: usize,
}

/// Starts the network plane over `local`. Called once by C1's `Node`.
pub fn start(local: Arc<dyn LocalPool>, cfg: NetConfig) -> anyhow::Result<Arc<dyn RemotePlane>> {
    let _ = (local, cfg);
    todo!("package C2")
}
