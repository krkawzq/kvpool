//! Internal contract between the daemon's local plane (package C1: server,
//! sessions, host pool, disks, write-back, promotions, telemetry) and its
//! network plane (package C2: RDMA rails, peer reads, directory of peers,
//! subscription publisher). Frozen by B0: C1 and C2 change it only through
//! the integrator.
//!
//! Ownership and start-up: C1's `Node` owns the index, the host pool and the
//! disks and implements [`LocalPool`]. It then calls
//! [`crate::net::start_plane`] with an `Arc<dyn LocalPool>` and keeps the
//! returned plane as `Arc<dyn RemotePlane>`; metrics labelled by peer and
//! rail are not part of [`RemotePlane`] and come from the concrete plane's
//! `NetPlane::metrics()` (registry names with labels), which the node merges
//! into `/metrics` and the stats reply. Neither side holds a lock while
//! calling the other.
//!
//! Connections: C1's server accepts every connection (Unix and TCP), runs
//! the hello exchange and dispatches by request:
//!
//! | request                                 | handled by |
//! |-----------------------------------------|------------|
//! | `batch`, `stats`, `ping`                | C1 (`stats` merges [`RemotePlane::net_stats`]) |
//! | `net_hello`, `peer_acquire`, `peer_release` | C2 via [`RemotePlane::handle_peer`] |
//! | `subscribe`, `resync`                   | C2 via [`RemotePlane::subscribe`] / [`RemotePlane::resync`] |
//! | `gather`                                | C1: promotions itself, pulls via [`RemotePlane::start_pull`] |
//!
//! When a connection closes, C1 calls `BlockIndex::close_session` and
//! [`RemotePlane::close_session`] for its session id.

use std::sync::Arc;

use kvpool_core::index::{FillOutcome, SlotRef};
use kvpool_core::{BlockIndex, BlockKey, ClassId, NowMs, PoolEpoch, Schema, SessionId};
use kvpool_proto::stream::{NodeStats, Replicas, Resync, Subscribe, XferStat};
use kvpool_proto::{DaemonRequest, DaemonResponse, WireError};

/// One registered host memory segment of a slot class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostSegment {
    pub class: ClassId,
    pub numa: u16,
    pub first_slot: u32,
    pub nslots: u32,
    pub base: *mut u8,
    pub len: usize,
}

// SAFETY: the segment describes memory owned by the host pool for the whole
// daemon lifetime; the pointer is only an address to register and copy into.
unsafe impl Send for HostSegment {}
unsafe impl Sync for HostSegment {}

/// Budget for host slots being filled by remote pulls. Dropping the permit
/// returns the unused part.
pub trait FillPermit: Send {
    /// Blocks the permit covers.
    fn blocks(&self) -> usize;
    /// Returns `n` blocks of the budget early (a pull started fewer fills).
    fn shrink(&mut self, n: usize);
}

/// The daemon's local state as the network plane sees it (implemented by C1).
pub trait LocalPool: Send + Sync {
    fn node_name(&self) -> &str;
    fn epoch(&self) -> PoolEpoch;
    fn schema(&self) -> &Schema;
    fn index(&self) -> &Arc<dyn BlockIndex>;
    fn class_of_group(&self, group: u32) -> Option<ClassId>;
    /// `(slot_bytes, data_bytes)` of a class.
    fn class_geometry(&self, class: ClassId) -> Option<(u64, u64)>;
    /// Every host segment, for RDMA registration at start-up.
    fn host_segments(&self) -> Vec<HostSegment>;
    /// Address of a slot's first byte.
    fn slot_ptr(&self, slot: SlotRef) -> *mut u8;
    /// Checks a slot filled by a pull: header magic, fingerprint, key and
    /// data CRC. Returns the canonical parent from the header.
    fn verify_slot(&self, slot: SlotRef, key: BlockKey) -> Option<BlockKey>;
    /// Admits up to `blocks` incoming remote fills: the permit covers the
    /// leading `permit.blocks()` (at least 1, at most `blocks`) of them, as
    /// much as the fill budget has left, so a run longer than the budget is
    /// pulled in parts. `None` when the budget is exhausted (the caller
    /// answers `busy` / counts a rejection).
    fn admit_fill(&self, blocks: usize) -> Option<Box<dyn FillPermit>>;
    /// Called after C2 finished fills with `BlockIndex::finish_fill` (or
    /// retired them with `BlockIndex::retire_fill`), so C1 can push lease
    /// updates and query completions to waiting sessions.
    fn fills_done(&self, outcomes: Vec<(BlockKey, FillOutcome)>);
    /// For a peer's read lease that ended before `keys`: brings the leading
    /// keys this node holds on disk only to the host pool (`DAEMON`
    /// promotions under the local promotion admission and budget, as for a
    /// session's query). Reports how many leading `keys` are now filling
    /// (promotions started here or fills already running) and their ETA.
    fn promote_for_peer(&self, keys: &[BlockKey]) -> PeerPromotion;
    /// Telemetry frames for router subscriptions.
    fn telemetry(&self) -> Arc<dyn TelemetrySource>;
    fn now_ms(&self) -> NowMs;
}

/// Answer of [`LocalPool::promote_for_peer`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PeerPromotion {
    /// Leading keys filling in the host pool (not pinned).
    pub filling: u32,
    /// Expected time until they are ready; 0 when `filling == 0`.
    pub eta_ms: u32,
}

/// Replica and load telemetry (implemented by C1, forwarded by C2's
/// subscription publisher to subscribers with `telemetry = true`).
pub trait TelemetrySource: Send + Sync {
    /// Current replica set, sent first and after every change.
    fn replicas(&self) -> Replicas;
    /// New telemetry frames (`replicas`, `replica_load`, `gpu_events`) in
    /// the order they happened. Each call returns a new watch that sees
    /// frames from now on; a watch that falls behind its bound loses the
    /// oldest frames and gets a fresh `replicas` frame. Dropping the watch
    /// ends it: the source stops queueing frames for it at once.
    fn watch(&self) -> TelemetryWatch;
    /// Local part of node statistics; the publisher adds the network fields
    /// from [`RemotePlane::net_stats`] and sends it every second.
    fn node_stats(&self) -> NodeStats;
}

/// A telemetry receiver ([`TelemetrySource::watch`]); dereferences to the
/// channel. The source keeps only a weak reference to `alive`, so it can
/// tell a dropped watch from a slow one without waiting for its queue.
pub struct TelemetryWatch {
    pub rx: crossbeam_channel::Receiver<DaemonResponse>,
    pub alive: Arc<()>,
}

impl std::ops::Deref for TelemetryWatch {
    type Target = crossbeam_channel::Receiver<DaemonResponse>;

    fn deref(&self) -> &Self::Target {
        &self.rx
    }
}

/// A leading run of keys held by one peer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoteRun {
    pub node: String,
    pub addr: String,
    /// `keys[from..to]` of the queried slice.
    pub from: usize,
    pub to: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PullOrigin {
    /// A session's query with prefetch.
    Query,
    /// A router gather plan.
    Gather,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PullRequest {
    pub class: ClassId,
    /// Peer port address of the source.
    pub addr: String,
    /// `(key, parent)` chain run to pull.
    pub blocks: Vec<(BlockKey, BlockKey)>,
    /// NUMA node to allocate destination slots on.
    pub numa: Option<u16>,
    pub origin: PullOrigin,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PullStarted {
    /// Leading blocks of the request now filling on this node (allocated
    /// with `BlockIndex::begin_fills` and queued for transfer).
    pub started: u32,
    pub eta_ms: u32,
    /// Non-zero when the fill budget cut the run after `started` blocks:
    /// the rest may be admitted after about this many milliseconds.
    pub busy_retry_ms: u32,
}

/// Network counters for `NodeStats` and the stats reply.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NetStats {
    pub pull: XferStat,
    pub granted_bytes: u64,
    pub read_bytes: u64,
    pub rails_up: u32,
    pub rails_total: u32,
    pub peers_up: u32,
    pub peers_total: u32,
    pub directory_entries: u64,
}

/// A subscription stream bound to one connection and `req_id` (provided by
/// C1's server). `send` never blocks; it fails once the connection is gone.
pub trait StreamSink: Send + Sync {
    fn send(&self, frame: DaemonResponse) -> Result<(), SinkClosed>;
    /// Frames queued on the connection and not yet written to the socket
    /// (everything the connection sends, not only this stream's frames).
    fn backlog(&self) -> usize;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SinkClosed;

/// Id of a subscription, unique within the daemon.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SubscriptionId(pub u64);

/// The network plane as the local plane sees it (implemented by C2).
pub trait RemotePlane: Send + Sync {
    /// Longest leading run of `keys[from..]` one healthy peer holds, from
    /// the peer directory. Pure lookup.
    fn locate(&self, keys: &[BlockKey], from: usize) -> Option<RemoteRun>;
    /// Starts pulling a run; returns at once. Fails with `busy` or
    /// `overloaded` (admission), `unsupported` (no rails); a peer known to
    /// be down yields `Ok` with `started == 0`.
    fn start_pull(&self, req: PullRequest) -> Result<PullStarted, WireError>;
    /// `net_hello`, `peer_acquire` and `peer_release` from session `session`.
    fn handle_peer(&self, session: SessionId, req: DaemonRequest) -> DaemonResponse;
    /// Starts streaming `sub` into `sink`; frames go out until the sink
    /// closes or `unsubscribe`.
    fn subscribe(&self, session: SessionId, sub: Subscribe, sink: Arc<dyn StreamSink>) -> Result<SubscriptionId, WireError>;
    /// A `resync` on the subscription's connection.
    fn resync(&self, id: SubscriptionId, req: Resync) -> Result<(), WireError>;
    fn unsubscribe(&self, id: SubscriptionId);
    /// Drops the peer leases of a closed connection.
    fn close_session(&self, session: SessionId);
    fn net_stats(&self) -> NetStats;
    /// Stops admission of peer read leases and local pulls.
    fn begin_draining(&self) {}
    /// Waits for read leases to be released or reach their TTL.
    fn wait_peer_reads(&self) {}
    fn shutdown(&self);
    /// Shuts down and returns the number of rail workers still running at the deadline.
    fn shutdown_with_status(&self) -> usize {
        self.shutdown();
        0
    }
}
