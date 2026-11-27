//! Scheduler and worker sessions: batched cache operations and the events a
//! daemon pushes to a session.
//!
//! A `batch` carries every operation of one scheduling step; the daemon
//! executes them in order and answers with one result per op, in op order.
//! Ops are independent: one failing does not stop the others. Leases and
//! reservations use client-chosen ids, so a client that gave up waiting for
//! a reply can still release what the daemon granted.
//!
//! Slots are slot indexes within the slot class of the op's group (see the
//! hello reply's `PoolInfo`), valid only in `epoch`.

use serde::{Deserialize, Serialize};

use kvpool_core::{GpuEvent, KeyList, LeaseId, LoadReport, PoolEpoch, ReplicaGeneration, ReplicaSpec, ReservationId, TierCounts};

use crate::error::WireError;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Batch {
    /// Epoch the client believes in. If it is set and differs from the
    /// daemon's, every op fails with `epoch_changed`.
    #[serde(default)]
    pub epoch: Option<PoolEpoch>,
    pub ops: Vec<Op>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BatchReply {
    /// Parallel to `Batch::ops`.
    pub results: Vec<OpResult>,
}

fn yes() -> bool {
    true
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Op {
    /// Where the leading `keys` stand. With `prefetch`, starts admitted
    /// fills (disk promotion, remote pull) for keys beyond the host-ready
    /// prefix; only fills actually admitted count as `pending`. With
    /// `notify != 0`, the daemon sends a `query_ready` event carrying it when
    /// the pending fills finish. Pins nothing.
    Query {
        group: u32,
        keys: KeyList,
        #[serde(default = "yes")]
        prefetch: bool,
        #[serde(default)]
        notify: u64,
    },
    /// Pins the leading host-ready or filling keys under `lease` for
    /// `ttl_ms`. Never starts a fill: blocks only on disk or remote end the
    /// pinned prefix (query them first). With `notify`, `lease_update` events
    /// report pending keys becoming ready (or the lease being cut).
    Acquire {
        group: u32,
        lease: LeaseId,
        keys: KeyList,
        ttl_ms: u32,
        #[serde(default)]
        notify: bool,
    },
    /// Current state of a lease.
    LeaseState { lease: LeaseId },
    /// Moves a lease's deadline to now + `ttl_ms`.
    Extend { lease: LeaseId, ttl_ms: u32 },
    /// Unpins the lease's keys from position `from` on; 0 ends the lease.
    Release { lease: LeaseId, from: u32 },
    /// Reserves host slots for blocks to store; `parents` is parallel to
    /// `keys`. Reserved slots are invisible to readers until committed.
    Reserve {
        group: u32,
        reservation: ReservationId,
        keys: KeyList,
        parents: KeyList,
        ttl_ms: u32,
    },
    /// Publishes a reservation's blocks: all of them if `ok`, minus the
    /// positions in `failed`; with `ok == false` every block is discarded.
    Commit {
        reservation: ReservationId,
        ok: bool,
        #[serde(default)]
        failed: Vec<u32>,
    },
    /// Keys were used (e.g. GPU prefix hits): refresh their recency.
    Touch { group: u32, keys: KeyList },
    /// Exempts held keys from eviction for `ttl_ms`.
    PinPrefix { group: u32, keys: KeyList, ttl_ms: u32 },
    /// Registers (or re-registers, bumping the generation) the replica this
    /// session schedules. At most one per session; ends with the session.
    RegisterReplica { spec: ReplicaSpec },
    ReportLoad { report: LoadReport },
    /// GPU prefix cache changes of the session's registered replica.
    GpuEvents { events: Vec<GpuEvent> },
    Ping,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum OpResult {
    Ok,
    Prefix(PrefixState),
    Lease(LeaseView),
    Reserved(ReservedView),
    Committed { published: u32 },
    Registered { generation: ReplicaGeneration },
    Pinned { count: u32 },
    Pong,
    Error(WireError),
}

/// Answer to `query`: `ready` leading keys are host-ready now; the next
/// `pending` keys have an admitted fill in flight; the rest are absent here
/// as far as this query could tell.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixState {
    pub ready: u32,
    pub pending: u32,
    /// Estimated time until the pending keys are ready; 0 when none.
    pub eta_ms: u32,
    /// Where `ready + pending` keys come from (`host` = ready, the others
    /// are the sources of pending fills).
    pub tiers: TierCounts,
    /// Non-zero when a prefetching query stopped at a key whose fill
    /// (promotion or remote pull) was refused because the fill budget was
    /// exhausted: the keys after `ready + pending` may become reachable,
    /// so the client backs off that many milliseconds before querying them
    /// again. `ready` and `pending` keep their meaning.
    #[serde(default)]
    pub busy_retry_ms: u32,
}

/// A lease: `slots` are the host slots of the `ready` leading keys; the next
/// `pending` keys are pinned but not readable yet.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeaseView {
    pub lease: LeaseId,
    pub epoch: PoolEpoch,
    pub ready: u32,
    pub pending: u32,
    pub slots: Vec<u32>,
    /// Remaining TTL when the view was taken.
    pub expires_in_ms: u32,
}

/// A reservation: `slots[i]` is the slot to fill for `keys[i]`, or `None`
/// when the block is already present (or being stored) or no slot was free.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReservedView {
    pub reservation: ReservationId,
    pub epoch: PoolEpoch,
    pub slots: Vec<Option<u32>>,
    /// Of the `None` entries: blocks already present here.
    pub present: u32,
    /// Of the `None` entries: blocks without space.
    pub full: u32,
}

/// Events a daemon sends to a session (frames with the `EVENT` flag),
/// wrapped in `DaemonResponse::Event`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum SessionEvent {
    /// A `notify` lease changed: more keys ready, or the lease was cut.
    LeaseUpdate(LeaseView),
    /// A `notify` lease ended without a release (expired, epoch change).
    LeaseLost { lease: LeaseId, error: WireError },
    /// The pending fills of a `query` with `notify` finished.
    QueryReady { notify: u64, prefix: PrefixState },
    /// A reservation expired before its commit; its slots were freed.
    ReservationLost { reservation: ReservationId, error: WireError },
    /// A router lost GPU events of this session's replica; answer with a
    /// `gpu_events` op carrying a `snapshot` per cacheable group.
    GpuResyncRequested,
}
