//! Subscription streams (daemon to router, daemon to peer daemon) and the
//! router's gather requests.
//!
//! # Directory synchronisation
//!
//! `subscribe` is answered by an endless stream of frames on its `req_id`
//! (`REPLY | MORE`). For each requested shard the daemon sends a snapshot
//! (`dir_snapshot` chunks with the same `seq`, the last one `last = true`),
//! then deltas. A shard's sequence number counts its holding flips; a
//! snapshot at `seq` contains every flip `<= seq`, and `dir_delta` covers the
//! flips `(base_seq, seq]`, with each key at most once (its final state).
//! A subscriber applies a delta only if `base_seq` equals the shard's
//! current sequence; a delta with `seq <=` the current sequence is stale and
//! skipped; any other `base_seq` is a gap, and the subscriber sends `resync`
//! for that shard (other shards continue). When a subscriber's connection
//! backlog (frames queued and not yet written, over the whole connection)
//! exceeds the daemon's `subscriber_backlog`, the daemon stops sending it
//! deltas, and once it has drained sends `dir_reset` and a fresh snapshot of
//! every shard that missed one, instead of closing the connection.
//! `heartbeat` carries, per shard, the sequence sent to this subscriber so
//! far, so silent gaps are detected too.

use serde::{Deserialize, Serialize};

use kvpool_core::{ClassId, GpuEvent, KeyList, PoolEpoch, ReplicaGeneration, ReplicaName, ReplicaSpec};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Subscribe {
    /// Subscriber name, for logs and metrics.
    pub subscriber: String,
    /// Directory snapshots and deltas.
    pub directory: bool,
    /// Replica, load, GPU event and node statistics frames (routers).
    pub telemetry: bool,
    /// Shards to synchronise; `None` for all.
    #[serde(default)]
    pub shards: Option<Vec<u16>>,
}

/// Requests a fresh snapshot of one shard on the connection's subscription;
/// answered with `ok`, the snapshot follows on the subscription stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Resync {
    pub shard: u16,
}

/// Router to daemon: ask the session that registered `replica` for a GPU
/// snapshot. The daemon forwards it as a `gpu_resync_requested` session
/// event and answers `ok`, or `gone` when no such replica is attached.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuResync {
    pub replica: ReplicaName,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirSnapshot {
    pub shard: u16,
    pub seq: u64,
    pub keys: KeyList,
    /// Last chunk of this shard's snapshot.
    pub last: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirDelta {
    pub shard: u16,
    pub base_seq: u64,
    pub seq: u64,
    /// Keys the node now holds.
    pub present: KeyList,
    /// Keys the node no longer holds.
    pub absent: KeyList,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResetReason {
    /// The subscriber's connection backlog exceeded the bound.
    Backlog,
    /// The subscriber asked with `resync`.
    Requested,
    /// The daemon's own flip buffer overflowed.
    Overflow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirReset {
    pub shard: u16,
    pub reason: ResetReason,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Heartbeat {
    pub node: String,
    pub epoch: PoolEpoch,
    pub at_ms: u64,
    /// Per subscribed shard, in shard order (all shards when the
    /// subscription covers all of them): the sequence this subscriber has
    /// been sent up to. A subscriber whose own sequence is lower lost a
    /// frame and resynchronises the shard; a lagging subscriber's shards
    /// stay behind the node's until it is reset.
    pub seqs: Vec<u64>,
}

/// A replica registered on the node.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplicaState {
    pub spec: ReplicaSpec,
    pub generation: ReplicaGeneration,
    /// False while the replica's scheduler session is disconnected; the
    /// router then prices it without a pool (`pool_detached`).
    pub attached: bool,
    /// Unix ms of the last change of this record.
    pub since_ms: u64,
}

/// Every replica of `node`, sent first and after every change.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Replicas {
    pub node: String,
    pub replicas: Vec<ReplicaState>,
}

/// GPU prefix cache changes of one replica generation, in report order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuEvents {
    pub replica: ReplicaName,
    pub generation: ReplicaGeneration,
    /// Increases by one per frame of this replica generation. On a gap the
    /// router marks the replica's GPU view suspect, sends `gpu_resync`, and
    /// replaces the view when the `snapshot` events arrive; until then it
    /// prices the suspect entries like speculative ones.
    pub seq: u64,
    pub events: Vec<GpuEvent>,
}

/// Cumulative transfer counters. `busy_us` is wall time with at least one
/// transfer in flight, so `bytes / busy_us` is the effective bandwidth.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct XferStat {
    pub bytes: u64,
    pub ops: u64,
    pub busy_us: u64,
    pub failures: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ClassUsage {
    pub class: ClassId,
    pub host_slots: u32,
    pub host_free: u32,
    pub disk_slots: u32,
    pub disk_free: u32,
}

/// Node statistics, every second. Counters are cumulative since `epoch`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct NodeStats {
    pub node: String,
    pub epoch: PoolEpoch,
    pub at_ms: u64,
    pub classes: Vec<ClassUsage>,
    /// Disk to host promotions.
    pub promote: XferStat,
    /// Host to disk write-back.
    pub writeback: XferStat,
    /// RDMA reads this node made from peers.
    pub rdma_pull: XferStat,
    /// Bytes of slots granted to peers' reads.
    pub rdma_granted_bytes: u64,
    /// Bytes peers reported as read.
    pub rdma_read_bytes: u64,
    pub rails_up: u32,
    pub rails_total: u32,
    pub devices_up: u32,
    pub devices_total: u32,
}

/// Router to daemon: bring blocks of a request to this node before its
/// replica asks for them. Disk-only blocks are promoted (if `promote`), and
/// `keys[from..to]` are pulled from each source. Pins nothing for anyone.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gather {
    pub group: u32,
    pub keys: KeyList,
    /// Parallel to `keys`.
    pub parents: KeyList,
    pub sources: Vec<GatherSource>,
    pub promote: bool,
    /// For traces.
    #[serde(default)]
    pub request_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GatherSource {
    pub node: String,
    /// Peer port address `host:port`.
    pub addr: String,
    pub from: u32,
    pub to: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gathered {
    pub promoting: u32,
    pub pulling: u32,
    /// Blocks not started because admission was full.
    pub rejected: u32,
}
