//! `CacheSession`: one engine process's session with its node daemon.
//!
//! # Call model
//!
//! - **Synchronous with a deadline** (`query`, `acquire`, `reserve`,
//!   `Batch::send`): one round trip that also carries every queued deferred
//!   op. The caller waits at most the deadline (default 5 ms); past it the
//!   call returns a miss with [`CallStatus::Timeout`] and the session stays
//!   up. Lease and reservation ids are chosen by the SDK, so a late grant is
//!   released automatically.
//! - **Deferred** (`release`, `commit`, `touch`, `pin_prefix`, `extend`,
//!   `report`): queued locally and sent with the next synchronous call or at
//!   `flush()`, whichever comes first; `flush()` never waits for the daemon.
//!   An engine that calls `flush()` once at the end of each scheduling step
//!   makes at most one round trip per step for these.
//! - **Events**: lease updates, query completions and state changes arrive
//!   asynchronously; each one makes `wakeup_fd()` readable until
//!   `drain_wakeups()` is called, so engines poll the fd instead of spinning.
//!
//! # Failure model
//!
//! No cache call raises for transient conditions. While the daemon is
//! unreachable the session is `Detached`: calls return misses with
//! [`CallStatus::Detached`] and a background thread reconnects with
//! exponential backoff (capped at `reconnect_backoff_max`, default 1 s),
//! re-sending hello and the replica registration. `Busy { retry_after }`
//! answers make the SDK treat further calls of that group as misses until
//! the delay passed. A query whose keys cannot reach `min_useful_hit_tokens`
//! is not sent ([`CallStatus::Skipped`]); a hit shorter than that is
//! reported as absent.
//!
//! # Epochs
//!
//! A reconnection may find a new pool epoch (daemon restart). Then every
//! lease and reservation of the old epoch is void: their local state turns
//! lost (`Wakeup::LeaseLost` / `ReservationLost` with `EpochChanged`), a
//! `Wakeup::StateChanged` is raised, and worker sessions get a new
//! [`PoolHandle`] from `pool()`. Transfer engines must `remap` to it before
//! using slots of the new epoch; slots carry their epoch everywhere.
//!
//! # Threads
//!
//! `CacheSession` is `Send + Sync` and cheap to clone; all clones share one
//! connection and one I/O thread. Calls may come from any thread.

use std::os::fd::RawFd;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use kvpool_core::{BlockKey, GpuEvent, LeaseId, LoadReport, PoolEpoch, ReplicaSpec, ReservationId, Schema, SessionId, TierCounts};
use kvpool_proto::hello::Role;
use kvpool_proto::WireError;

use crate::{PoolHandle, SdkError};

#[derive(Clone, Debug)]
pub struct SessionConfig {
    pub socket: PathBuf,
    pub schema: Schema,
    /// `Scheduler` or `Worker`.
    pub role: Role,
    pub client_name: String,
    pub numa: Option<u16>,
    /// Deadline of a synchronous call that does not name one.
    pub default_deadline: Duration,
    /// How long `connect` waits for the first hello before returning a
    /// detached session.
    pub connect_timeout: Duration,
    pub reconnect_backoff_max: Duration,
    pub lease_ttl: Duration,
    pub reservation_ttl: Duration,
    /// Registered after every (re)connection (schedulers only).
    pub replica: Option<ReplicaSpec>,
    /// Workers: receive and map the pool.
    pub want_pool: bool,
    pub populate: bool,
}

impl SessionConfig {
    pub fn new(socket: impl Into<PathBuf>, schema: Schema, role: Role, client_name: impl Into<String>) -> Self {
        SessionConfig {
            socket: socket.into(),
            schema,
            role,
            client_name: client_name.into(),
            numa: None,
            default_deadline: Duration::from_millis(5),
            connect_timeout: Duration::from_secs(1),
            reconnect_backoff_max: Duration::from_secs(1),
            lease_ttl: Duration::from_secs(30),
            reservation_ttl: Duration::from_secs(30),
            replica: None,
            want_pool: role == Role::Worker,
            populate: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SessionState {
    /// First connection attempt in progress.
    Connecting,
    Connected { session: SessionId, epoch: PoolEpoch },
    /// Reconnecting in the background; calls answer misses.
    Detached,
    Closed,
}

/// How a cache call was answered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CallStatus {
    Ok,
    /// Not sent: the keys cannot make a useful hit.
    Skipped,
    /// The daemon (or a local back-off after it) said busy.
    Busy { retry_after_ms: u32 },
    Overloaded { retry_after_ms: u32 },
    Timeout,
    Detached,
    Closed,
    /// Any other daemon error for this op.
    Error(WireError),
}

impl CallStatus {
    pub fn is_ok(&self) -> bool {
        matches!(self, CallStatus::Ok)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixKind {
    /// At least one useful block is ready and nothing is pending.
    Ready,
    /// Some blocks are pending; `eta_ms` estimates when they are ready.
    Pending,
    /// No useful hit.
    Absent,
}

/// Answer to `query`. On any non-`Ok` status the counts are zero.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Prefix {
    pub ready: u32,
    pub pending: u32,
    pub eta_ms: u32,
    pub tiers: TierCounts,
    pub status: CallStatus,
}

impl Prefix {
    pub fn kind(&self) -> PrefixKind {
        if self.pending > 0 {
            PrefixKind::Pending
        } else if self.ready > 0 {
            PrefixKind::Ready
        } else {
            PrefixKind::Absent
        }
    }
}

/// A read lease. `slots` are the slots of the `ready` leading keys in
/// `epoch`; `pending` keys after them are pinned and become ready later
/// (see `CacheSession::lease_state`). With a non-`Ok` status nothing is
/// pinned and `id` need not be released.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lease {
    pub id: LeaseId,
    pub group: u32,
    pub epoch: Option<PoolEpoch>,
    pub ready: u32,
    pub pending: u32,
    pub slots: Vec<u32>,
    pub status: CallStatus,
}

/// Latest known state of a lease, maintained from replies and events.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeaseSnapshot {
    pub id: LeaseId,
    pub epoch: PoolEpoch,
    pub ready: u32,
    pub pending: u32,
    pub slots: Vec<u32>,
    pub expires_in_ms: u32,
    /// Set once the lease ended without a release (expired, epoch change).
    pub lost: Option<WireError>,
}

/// A write reservation: `slots[i]` for `keys[i]`, `None` where nothing has to
/// be stored (present) or no slot was free. Commit (or abort) every
/// reservation with an `Ok` status.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reservation {
    pub id: ReservationId,
    pub group: u32,
    pub epoch: Option<PoolEpoch>,
    pub slots: Vec<Option<u32>>,
    pub status: CallStatus,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Wakeup {
    LeaseUpdated(LeaseId),
    LeaseLost(LeaseId, WireError),
    QueryReady(u64),
    ReservationLost(ReservationId, WireError),
    /// Connected, detached, or a new epoch.
    StateChanged,
    /// A router asked for a GPU snapshot of this session's replica; report
    /// `GpuEvent::Snapshot` for each cacheable group.
    GpuResyncRequested,
}

#[derive(Clone, Debug, PartialEq)]
pub struct QueryOptions {
    /// Start admitted fills for blocks beyond the host-ready prefix.
    pub prefetch: bool,
    /// Non-zero: raise `Wakeup::QueryReady(notify)` when pending fills end.
    pub notify: u64,
    pub deadline: Option<Duration>,
}

impl Default for QueryOptions {
    fn default() -> Self {
        QueryOptions { prefetch: true, notify: 0, deadline: None }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AcquireOptions {
    pub ttl: Option<Duration>,
    /// Raise `Wakeup::LeaseUpdated` as pending keys become ready.
    pub notify: bool,
    pub deadline: Option<Duration>,
}

impl Default for AcquireOptions {
    fn default() -> Self {
        AcquireOptions { ttl: None, notify: true, deadline: None }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SessionStats {
    pub round_trips: u64,
    pub timeouts: u64,
    pub busy: u64,
    pub skipped: u64,
    pub reconnects: u64,
    pub deferred_ops: u64,
    pub live_leases: u64,
    pub live_reservations: u64,
}

#[derive(Clone)]
pub struct CacheSession {
    _inner: Arc<()>,
}

impl CacheSession {
    /// Validates the config, starts the I/O thread and waits up to
    /// `connect_timeout` for the first hello. Fails only for configuration
    /// errors and for refusals that reconnecting cannot fix
    /// (`SchemaMismatch`, `VersionMismatch`); an unreachable daemon yields a
    /// `Detached` session.
    pub fn connect(cfg: SessionConfig) -> Result<Self, SdkError> {
        let _ = cfg;
        todo!("package E")
    }

    pub fn state(&self) -> SessionState {
        todo!("package E")
    }

    pub fn epoch(&self) -> Option<PoolEpoch> {
        todo!("package E")
    }

    pub fn schema(&self) -> &Schema {
        todo!("package E")
    }

    pub fn query(&self, group: u32, keys: &[BlockKey], opts: &QueryOptions) -> Prefix {
        let _ = (group, keys, opts);
        todo!("package E")
    }

    pub fn acquire(&self, group: u32, keys: &[BlockKey], opts: &AcquireOptions) -> Lease {
        let _ = (group, keys, opts);
        todo!("package E")
    }

    pub fn lease_state(&self, lease: LeaseId) -> Option<LeaseSnapshot> {
        let _ = lease;
        todo!("package E")
    }

    /// Deferred. Moves the lease deadline to now + `ttl`.
    pub fn extend(&self, lease: LeaseId, ttl: Duration) {
        let _ = (lease, ttl);
        todo!("package E")
    }

    /// Deferred. Unpins the lease's keys from `from` on; 0 ends it.
    pub fn release(&self, lease: LeaseId, from: u32) {
        let _ = (lease, from);
        todo!("package E")
    }

    /// `parents` is parallel to `keys`.
    pub fn reserve(&self, group: u32, keys: &[BlockKey], parents: &[BlockKey], ttl: Option<Duration>, deadline: Option<Duration>) -> Reservation {
        let _ = (group, keys, parents, ttl, deadline);
        todo!("package E")
    }

    /// Deferred. Publishes the reservation except positions in `failed`;
    /// `ok == false` discards all of it.
    pub fn commit(&self, reservation: ReservationId, ok: bool, failed: &[u32]) {
        let _ = (reservation, ok, failed);
        todo!("package E")
    }

    /// Deferred.
    pub fn touch(&self, group: u32, keys: &[BlockKey]) {
        let _ = (group, keys);
        todo!("package E")
    }

    /// Deferred.
    pub fn pin_prefix(&self, group: u32, keys: &[BlockKey], ttl: Duration) {
        let _ = (group, keys, ttl);
        todo!("package E")
    }

    /// Deferred. Load of this step and GPU cache events since the last report.
    pub fn report(&self, load: Option<LoadReport>, gpu_events: Vec<GpuEvent>) {
        let _ = (load, gpu_events);
        todo!("package E")
    }

    /// Hands the queued deferred ops to the I/O thread as one batch.
    /// Returns at once; fails only on a closed session.
    pub fn flush(&self) -> Result<(), SdkError> {
        todo!("package E")
    }

    /// Several synchronous ops in one round trip.
    pub fn batch(&self) -> Batch<'_> {
        Batch { session: self, items: Vec::new() }
    }

    /// Readable while undrained wakeups exist (an eventfd).
    pub fn wakeup_fd(&self) -> RawFd {
        todo!("package E")
    }

    pub fn drain_wakeups(&self) -> Vec<Wakeup> {
        todo!("package E")
    }

    /// Worker sessions: the pool of the current epoch.
    pub fn pool(&self) -> Option<PoolHandle> {
        todo!("package E")
    }

    pub fn stats(&self) -> SessionStats {
        todo!("package E")
    }

    /// Releases everything this session holds and stops the I/O thread.
    pub fn close(&self) {
        todo!("package E")
    }
}

pub enum BatchItem {
    Query { group: u32, keys: Vec<BlockKey>, opts: QueryOptions },
    Acquire { group: u32, keys: Vec<BlockKey>, opts: AcquireOptions },
    Reserve { group: u32, keys: Vec<BlockKey>, parents: Vec<BlockKey>, ttl: Option<Duration> },
}

pub enum BatchResult {
    Prefix(Prefix),
    Lease(Lease),
    Reservation(Reservation),
}

pub struct Batch<'a> {
    session: &'a CacheSession,
    items: Vec<BatchItem>,
}

impl Batch<'_> {
    pub fn push(&mut self, item: BatchItem) -> &mut Self {
        self.items.push(item);
        self
    }

    /// One result per item, in order; all share one deadline.
    pub fn send(self, deadline: Option<Duration>) -> Vec<BatchResult> {
        let _ = (self.session, self.items, deadline);
        todo!("package E")
    }
}
