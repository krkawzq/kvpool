//! `CacheSession`: one engine process's session with its node daemon.
//!
//! # Call model
//!
//! - **Synchronous with a deadline** (`query`, `acquire`, `reserve`,
//!   `Batch::send`): one round trip that also carries every queued deferred
//!   op. The caller waits at most the deadline: the call's own (default
//!   5 ms) plus `deadline_per_key` (default 5 µs) per key of the round trip,
//!   the extension capped so the wait stays within the larger of the call's
//!   deadline and `max_deadline` (default 50 ms). Past it the call returns
//!   a miss with [`CallStatus::Timeout`] and the session stays up. Lease and
//!   reservation ids are chosen by the SDK, so a late grant is released
//!   automatically.
//! - **Deferred** (`release`, `commit`, `touch`, `pin_prefix`, `extend`,
//!   `report`): queued locally and sent with the next synchronous call or at
//!   `flush()`, whichever comes first; `flush()` never waits for the daemon.
//!   An engine that calls `flush()` once at the end of each scheduling step
//!   makes at most one round trip per step for these.
//! - **Events**: lease updates, query completions and state changes arrive
//!   asynchronously; each one makes `wakeup_fd()` readable until
//!   `drain_wakeups()` is called, so engines poll the fd instead of spinning.
//!   Repeated wakeups coalesce while undrained and the queue is bounded
//!   (`SessionConfig::max_wakeups`, see `drain_wakeups`).
//!
//! # Failure model
//!
//! No cache call raises for transient conditions. While the daemon is
//! unreachable the session is `Detached`: calls return misses with
//! [`CallStatus::Detached`] and a background thread reconnects with
//! exponential backoff (capped at `reconnect_backoff_max`, default 1 s),
//! re-sending hello and the replica registration. A registration the daemon
//! does not take for a passing reason (busy, overloaded, no answer in time)
//! fails that attempt like an unreachable daemon, so the session reconnects
//! until the replica is registered; only a refusal of the spec (bad request,
//! schema mismatch) leaves a reconnected session unregistered (the first
//! connection fails instead). `Busy { retry_after }`
//! answers make the SDK treat further calls of that group as misses until
//! the delay passed. A prefetching query whose fills the daemon's budget
//! cut reports `Prefix::busy_retry_ms`: until then the group's queries are
//! cut before the refused key (only the part that can be ready or pending
//! is asked for), and the engine may wait or compute the rest. A query whose keys cannot reach `min_useful_hit_tokens`
//! is not sent ([`CallStatus::Skipped`]); a hit shorter than that is
//! reported as absent.
//!
//! The daemon releases everything a session holds when its connection
//! closes, so a disconnection voids every lease and reservation at once:
//! their local state turns lost (`Wakeup::LeaseLost` / `ReservationLost`
//! with `Gone`, and `lease_state` reports `lost: Some(Gone)`) together with
//! a `Wakeup::StateChanged`, as soon as the connection breaks and before any
//! reader could use a slot that is no longer pinned. They are not kept until
//! a reconnection reveals whether the epoch changed. Deferred ops queued for
//! the lost connection are dropped. After every replica (re-)registration the
//! session raises `Wakeup::GpuResyncRequested`, since the router starts the
//! new generation with an empty GPU view.
//!
//! # Epochs
//!
//! A reconnection may find a new pool epoch (daemon restart). Every lease
//! and reservation of the old epoch is already lost with `Gone` (see
//! above), so none is reported with `EpochChanged`; a
//! `Wakeup::StateChanged` is raised, and worker sessions get a new
//! [`PoolHandle`] from `pool()`. Transfer engines must `remap` to it before
//! using slots of the new epoch; slots carry their epoch everywhere. The old
//! handle stays mapped while anyone holds it or a view taken from it.
//!
//! # Pool mapping
//!
//! The first connection attempt of a worker session (the one `connect`
//! waits for) populates the pool mapping by default
//! (`SessionConfig::map_populate`): the page tables of this process exist
//! before the first transfer, so the engine's copy threads do not take a
//! page fault per page on first touch. Workers populate writable page
//! table entries in parallel, in spans of at most 64 MiB or one larger page. If the kernel
//! rejects the write advice, the SDK remaps the affected span with
//! `MAP_POPULATE`. Population also allocates pages that are not resident.
//! Once the hello reply names the pool, `connect` keeps
//! waiting for the mapping beyond `connect_timeout`, by an allowance of one
//! second per `MAP_POPULATE_RATE` bytes. Asking the daemon to `populate` the
//! pool likewise extends the wait up to the hello timeout of a populating
//! daemon (300 s). A daemon-side population failure is returned as a connection error.
//!
//! Reconnections (a daemon restart, while the engine serves) map lazily,
//! so the new epoch is usable as soon as the hello is answered.
//! The transfer engine's background write prefault builds the
//! page tables after `remap`. An old epoch's mapping is unmapped by a
//! background thread in spans of at most 64 MiB or one larger page once its last user lets go of it: one
//! `munmap` of a large populated mapping takes seconds and holds the mmap
//! lock against every other mapping change of the process.
//!
//! # Threads
//!
//! `CacheSession` is `Send + Sync` and cheap to clone; all clones share one
//! connection and one I/O thread. Calls may come from any thread. Callers
//! never touch the socket: they queue frames for the I/O thread and wait for
//! their reply with a deadline, so a stalled daemon cannot block them. The
//! session closes when `close` is called or the last clone is dropped.

use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crossbeam_channel::{bounded, RecvTimeoutError, Sender};
use parking_lot::{Condvar, Mutex};

use kvpool_core::{BlockKey, GpuEvent, LeaseId, LoadReport, PoolEpoch, ReplicaGeneration, ReplicaSpec, ReservationId, Schema, SessionId, TierCounts};
use kvpool_proto::frame::{encode_frame, recv_frame_with_fds, write_frame, Frame, FrameDecoder};
use kvpool_proto::hello::{Hello, HelloReply, Role};
use kvpool_proto::session::{Batch as WireBatch, BatchReply, Op, OpResult, SessionEvent};
use kvpool_proto::{DaemonRequest, DaemonResponse, Flags, WireError};

use crate::metrics::Registry;
use crate::sys::{poll, EventFd};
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
    /// Added to a synchronous call's deadline per key the round trip
    /// carries (its own ops and the deferred ones sent with it): the daemon
    /// answers a batch in time proportional to its keys, so a long prefix
    /// must not time out where a short one would not.
    pub deadline_per_key: Duration,
    /// Cap of the per-key extension: a call waits at most the larger of its
    /// own deadline and this.
    pub max_deadline: Duration,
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
    /// Workers: ask the daemon to touch every page of the pool before it
    /// replies to hello (allocates the whole pool on the daemon's NUMA
    /// policy).
    pub populate: bool,
    /// Workers: populate the pool mapping (default on; see the
    /// module docs for the cost).
    pub map_populate: bool,
    /// Undrained wakeups beyond which new `LeaseUpdated` and `QueryReady`
    /// are dropped (default 4096); see `CacheSession::drain_wakeups`.
    pub max_wakeups: usize,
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
            deadline_per_key: Duration::from_micros(5),
            max_deadline: Duration::from_millis(50),
            connect_timeout: Duration::from_secs(1),
            reconnect_backoff_max: Duration::from_secs(1),
            lease_ttl: Duration::from_secs(30),
            reservation_ttl: Duration::from_secs(30),
            replica: None,
            want_pool: role == Role::Worker,
            populate: false,
            map_populate: true,
            max_wakeups: 4096,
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
    /// Non-zero (with an `Ok` status): the fill of the key after
    /// `ready + pending` was refused because the daemon's fill budget is
    /// exhausted, and for this many milliseconds queries of this group do
    /// not ask for that key and the ones after it again (they are cut
    /// there). The engine may wait for the back-off or compute the rest.
    pub busy_retry_ms: u32,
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

    fn miss(status: CallStatus) -> Self {
        Prefix { ready: 0, pending: 0, eta_ms: 0, tiers: TierCounts::default(), busy_retry_ms: 0, status }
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

impl Lease {
    fn miss(id: LeaseId, group: u32, status: CallStatus) -> Self {
        Lease { id, group, epoch: None, ready: 0, pending: 0, slots: Vec::new(), status }
    }
}

/// Latest known state of a lease, maintained from replies and events.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeaseSnapshot {
    pub id: LeaseId,
    pub epoch: PoolEpoch,
    pub ready: u32,
    pub pending: u32,
    /// Slots of the `ready` leading keys. Shared, so taking a snapshot
    /// (`CacheSession::lease_state`) does not copy them.
    pub slots: Arc<[u32]>,
    pub expires_in_ms: u32,
    /// Set once the lease ended without a release: `Gone` when the
    /// connection broke (or the daemon dropped it), `Expired` past its TTL.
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
    /// Keys without a slot because they are already present (or being
    /// written by someone else): nothing to store for them.
    pub present: u32,
    /// Keys without a slot because the pool had no room.
    pub full: u32,
    pub status: CallStatus,
}

impl Reservation {
    fn miss(id: ReservationId, group: u32, status: CallStatus) -> Self {
        Reservation { id, group, epoch: None, slots: Vec::new(), present: 0, full: 0, status }
    }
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

// ---- internal state ---------------------------------------------------------

/// Delay after which ops the SDK queued on its own (releases of late or
/// useless grants) are flushed when the engine has not flushed meanwhile.
const AUTO_FLUSH_DELAY: Duration = Duration::from_millis(20);
/// How long `close` waits for the final flush to be answered.
const CLOSE_GRACE: Duration = Duration::from_millis(200);
const INITIAL_BACKOFF: Duration = Duration::from_millis(10);
/// Hello timeout when the daemon populates the pool first.
const POPULATE_HELLO_TIMEOUT: Duration = Duration::from_secs(300);
/// Slowest rate at which population is expected to map the pool, in
/// bytes per second: it sizes how long `connect` waits for the mapping.
pub const MAP_POPULATE_RATE: u64 = 1 << 30;

fn ms(d: Duration) -> u32 {
    d.as_millis().min(u32::MAX as u128) as u32
}

/// What a sent op was, so that its result can be applied.
#[derive(Clone, Debug)]
enum OpMeta {
    /// `keys` as sent (possibly cut at a busy key, see `Shared::busy_tail`);
    /// `nkeys` as asked; `cut_ms` the back-off left when the SDK cut them.
    Query { group: u32, nkeys: u32, keys: Vec<BlockKey>, cut_ms: u32 },
    Acquire { group: u32, lease: LeaseId, sent_at: Instant },
    Reserve { group: u32, reservation: ReservationId },
    Release,
    Commit,
    Extend { lease: LeaseId },
    Touch,
    PinPrefix,
    ReportLoad,
    GpuEvents,
}

impl OpMeta {
    fn label(&self) -> &'static str {
        match self {
            OpMeta::Query { .. } => "query",
            OpMeta::Acquire { .. } => "acquire",
            OpMeta::Reserve { .. } => "reserve",
            OpMeta::Release => "release",
            OpMeta::Commit => "commit",
            OpMeta::Extend { .. } => "extend",
            OpMeta::Touch => "touch",
            OpMeta::PinPrefix => "pin_prefix",
            OpMeta::ReportLoad => "report_load",
            OpMeta::GpuEvents => "gpu_events",
        }
    }
}

struct LeaseEntry {
    conn: u64,
    snap: LeaseSnapshot,
    expires_at: Instant,
}

struct ResEntry {
    conn: u64,
    lost: Option<WireError>,
}

/// One encoded batch request and what its ops were.
struct BatchFrame {
    req_id: u64,
    frame: Vec<u8>,
    metas: Vec<OpMeta>,
}

struct Pending {
    metas: Vec<OpMeta>,
    /// Index of the first op whose result goes back to the caller.
    first_sync: usize,
    reply: Option<Sender<Vec<BatchResult>>>,
    abandoned: bool,
}

struct Shared {
    state: SessionState,
    /// Connection counter: entries and queued ops of another connection are void.
    conn: u64,
    connected_once: bool,
    epoch: Option<PoolEpoch>,
    pool: Option<PoolHandle>,
    generation: Option<ReplicaGeneration>,
    deferred: Vec<(Op, OpMeta)>,
    auto_flush_at: Option<Instant>,
    outbound: VecDeque<Vec<u8>>,
    pending: HashMap<u64, Pending>,
    leases: HashMap<LeaseId, LeaseEntry>,
    reservations: HashMap<ReservationId, ResEntry>,
    backoff: HashMap<u32, Instant>,
    /// Per group, the key whose fill the daemon refused for budget
    /// (`PrefixState::busy_retry_ms`) and until when prefetching queries
    /// of the group are cut before it.
    busy_tail: HashMap<u32, (Instant, BlockKey)>,
    overloaded_until: Option<Instant>,
    wakeups: VecDeque<Wakeup>,
    queued: Queued,
    /// A refusal reconnecting cannot fix, seen by the first attempt.
    fatal: Option<WireError>,
    closing: bool,
    /// The socket of a handshake in progress, so `close` can interrupt it.
    handshaking: Option<UnixStream>,
    /// How long `connect` keeps waiting for the handshake in progress
    /// beyond `connect_timeout` (daemon populate, pool mapping).
    handshake_until: Option<Instant>,
}

/// The wakeups of `Shared::wakeups` that a second one of the same kind
/// adds nothing to: the engine reads the current state when it drains them.
#[derive(Default)]
struct Queued {
    leases: std::collections::HashSet<LeaseId>,
    queries: std::collections::HashSet<u64>,
    state: bool,
    gpu_resync: bool,
}

impl Queued {
    fn contains(&self, w: &Wakeup) -> bool {
        match w {
            Wakeup::LeaseUpdated(id) => self.leases.contains(id),
            Wakeup::QueryReady(tag) => self.queries.contains(tag),
            Wakeup::StateChanged => self.state,
            Wakeup::GpuResyncRequested => self.gpu_resync,
            Wakeup::LeaseLost(..) | Wakeup::ReservationLost(..) => false,
        }
    }

    fn set(&mut self, w: &Wakeup, on: bool) {
        match w {
            Wakeup::LeaseUpdated(id) => {
                if on {
                    self.leases.insert(*id);
                } else {
                    self.leases.remove(id);
                }
            }
            Wakeup::QueryReady(tag) => {
                if on {
                    self.queries.insert(*tag);
                } else {
                    self.queries.remove(tag);
                }
            }
            Wakeup::StateChanged => self.state = on,
            Wakeup::GpuResyncRequested => self.gpu_resync = on,
            Wakeup::LeaseLost(..) | Wakeup::ReservationLost(..) => {}
        }
    }
}

impl Shared {
    fn connected(&self) -> bool {
        matches!(self.state, SessionState::Connected { .. })
    }
}

struct Inner {
    cfg: SessionConfig,
    /// `min_useful_blocks` per group of the schema.
    min_useful: HashMap<u32, u32>,
    shared: Mutex<Shared>,
    state_cv: Condvar,
    wake: EventFd,
    /// Wakes the I/O thread (outbound frames, close).
    cmd: EventFd,
    next_req: AtomicU64,
    next_lease: AtomicU64,
    next_reservation: AtomicU64,
    metrics: Registry,
}

/// Owner of the I/O thread; dropping the last `CacheSession` clone closes.
struct Handle {
    inner: Arc<Inner>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl Drop for Handle {
    fn drop(&mut self) {
        close_handle(self);
    }
}

#[derive(Clone)]
pub struct CacheSession {
    handle: Arc<Handle>,
}

impl std::fmt::Debug for CacheSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CacheSession").field("client", &self.handle.inner.cfg.client_name).field("state", &self.state()).finish()
    }
}

enum Prepared {
    Done(BatchResult),
    Send(Op, OpMeta),
}

impl Inner {
    /// Queues `w` unless an undrained one says the same. `LeaseUpdated`
    /// and `QueryReady` beyond `max_wakeups` are dropped (and counted) and
    /// a `StateChanged` is queued in their place. Losses (`LeaseLost`,
    /// `ReservationLost`) are always queued; there is at most one per lease
    /// or reservation.
    fn push_wakeup(&self, sh: &mut Shared, w: Wakeup) {
        if sh.queued.contains(&w) {
            return;
        }
        let hint = matches!(w, Wakeup::LeaseUpdated(_) | Wakeup::QueryReady(_));
        if hint && sh.wakeups.len() >= self.cfg.max_wakeups {
            self.metrics.inc("kvpool_sdk_wakeups_dropped_total", &[]);
            if !sh.queued.state {
                sh.queued.state = true;
                sh.wakeups.push_back(Wakeup::StateChanged);
            }
        } else {
            sh.queued.set(&w, true);
            sh.wakeups.push_back(w);
        }
        self.wake.signal();
    }

    fn set_state(&self, sh: &mut Shared, state: SessionState) {
        sh.state = state;
        for s in ["connecting", "connected", "detached", "closed"] {
            let on = match (&sh.state, s) {
                (SessionState::Connecting, "connecting") | (SessionState::Detached, "detached") | (SessionState::Closed, "closed") => 1.0,
                (SessionState::Connected { .. }, "connected") => 1.0,
                _ => 0.0,
            };
            self.metrics.set("kvpool_sdk_session_state", &[("state", s)], on);
        }
        self.state_cv.notify_all();
    }

    fn live_leases(&self, sh: &Shared) -> usize {
        sh.leases.values().filter(|e| e.conn == sh.conn && e.snap.lost.is_none()).count()
    }

    fn update_gauges(&self, sh: &Shared) {
        self.metrics.set("kvpool_sdk_leases", &[], self.live_leases(sh) as f64);
        let res = sh.reservations.values().filter(|e| e.conn == sh.conn && e.lost.is_none()).count();
        self.metrics.set("kvpool_sdk_reservations", &[], res as f64);
    }

    /// Why a call of `op` on `group` with `nkeys` keys is answered locally.
    fn precheck(&self, sh: &Shared, group: u32, nkeys: usize, min_useful: bool, op: &'static str, now: Instant) -> Option<CallStatus> {
        if sh.closing || sh.state == SessionState::Closed {
            return Some(CallStatus::Closed);
        }
        let Some(&m) = self.min_useful.get(&group) else {
            return Some(CallStatus::Error(WireError::bad_request(format!("schema has no group {group}"))));
        };
        if min_useful && (nkeys == 0 || nkeys < m as usize) {
            self.metrics.inc("kvpool_sdk_skipped_queries_total", &[]);
            return Some(CallStatus::Skipped);
        }
        if !sh.connected() {
            return Some(CallStatus::Detached);
        }
        if let Some(until) = sh.overloaded_until.filter(|&t| t > now) {
            self.metrics.inc("kvpool_sdk_overloaded_total", &[("op", op)]);
            return Some(CallStatus::Overloaded { retry_after_ms: ms(until - now).max(1) });
        }
        if let Some(&until) = sh.backoff.get(&group).filter(|&&t| t > now) {
            self.metrics.inc("kvpool_sdk_busy_total", &[("op", op)]);
            return Some(CallStatus::Busy { retry_after_ms: ms(until - now).max(1) });
        }
        None
    }

    fn prepare(&self, sh: &Shared, item: BatchItem, now: Instant) -> Prepared {
        match item {
            BatchItem::Query { group, mut keys, opts } => {
                if let Some(st) = self.precheck(sh, group, keys.len(), true, "query", now) {
                    return Prepared::Done(BatchResult::Prefix(Prefix::miss(st)));
                }
                let nkeys = keys.len() as u32;
                // Within a busy back-off, the refused key and the ones after
                // it are not asked for again.
                let mut cut_ms = 0;
                if let Some(&(until, key)) = sh.busy_tail.get(&group).filter(|t| opts.prefetch && t.0 > now) {
                    if let Some(p) = keys.iter().position(|k| *k == key) {
                        cut_ms = ms(until - now).max(1);
                        self.metrics.inc("kvpool_sdk_query_cuts_total", &[]);
                        if p == 0 {
                            self.metrics.inc("kvpool_sdk_busy_total", &[("op", "query")]);
                            return Prepared::Done(BatchResult::Prefix(Prefix::miss(CallStatus::Busy { retry_after_ms: cut_ms })));
                        }
                        keys.truncate(p);
                    }
                }
                Prepared::Send(
                    Op::Query { group, keys: keys.clone().into(), prefetch: opts.prefetch, notify: opts.notify },
                    OpMeta::Query { group, nkeys, keys, cut_ms },
                )
            }
            BatchItem::Acquire { group, keys, opts } => {
                if let Some(st) = self.precheck(sh, group, keys.len(), true, "acquire", now) {
                    return Prepared::Done(BatchResult::Lease(Lease::miss(LeaseId(0), group, st)));
                }
                let lease = LeaseId(self.next_lease.fetch_add(1, Ordering::Relaxed));
                let ttl_ms = ms(opts.ttl.unwrap_or(self.cfg.lease_ttl));
                Prepared::Send(Op::Acquire { group, lease, keys: keys.into(), ttl_ms, notify: opts.notify }, OpMeta::Acquire { group, lease, sent_at: now })
            }
            BatchItem::Reserve { group, keys, parents, ttl } => {
                if parents.len() != keys.len() {
                    let e = WireError::bad_request(format!("{} parents for {} keys", parents.len(), keys.len()));
                    return Prepared::Done(BatchResult::Reservation(Reservation::miss(ReservationId(0), group, CallStatus::Error(e))));
                }
                if let Some(st) = self.precheck(sh, group, keys.len(), false, "reserve", now) {
                    return Prepared::Done(BatchResult::Reservation(Reservation::miss(ReservationId(0), group, st)));
                }
                if keys.is_empty() {
                    return Prepared::Done(BatchResult::Reservation(Reservation { id: ReservationId(0), group, epoch: sh.epoch, slots: Vec::new(), present: 0, full: 0, status: CallStatus::Ok }));
                }
                let reservation = ReservationId(self.next_reservation.fetch_add(1, Ordering::Relaxed));
                let ttl_ms = ms(ttl.unwrap_or(self.cfg.reservation_ttl));
                Prepared::Send(
                    Op::Reserve { group, reservation, keys: keys.into(), parents: parents.into(), ttl_ms },
                    OpMeta::Reserve { group, reservation },
                )
            }
        }
    }

    /// Queues an op of the SDK's own (release of a late or useless grant)
    /// and arms the automatic flush.
    fn defer_internal(&self, sh: &mut Shared, op: Op, meta: OpMeta) {
        self.metrics.inc("kvpool_sdk_deferred_ops_total", &[("op", meta.label())]);
        sh.deferred.push((op, meta));
        if sh.auto_flush_at.is_none() {
            sh.auto_flush_at = Some(Instant::now() + AUTO_FLUSH_DELAY);
        }
    }

    /// Hands the deferred queue to the I/O thread as fire-and-forget
    /// batches: one, unless it exceeds the frame limit.
    fn flush_locked(&self, sh: &mut Shared) {
        sh.auto_flush_at = None;
        if sh.deferred.is_empty() || !sh.connected() {
            return;
        }
        let (ops, metas): (Vec<Op>, Vec<OpMeta>) = std::mem::take(&mut sh.deferred).into_iter().unzip();
        let mut frames = Vec::new();
        self.encode_batches(sh.epoch, ops, metas, &mut frames);
        self.queue_unanswered(sh, frames);
        self.cmd.signal();
    }

    /// Encodes `ops` as batch frames in order, splitting them where one
    /// frame would exceed `MAX_FRAME`. The daemon executes a connection's
    /// batches one after another, so the split keeps the order of the ops.
    /// An op that alone exceeds the limit cannot be sent: it is logged and
    /// counted as a deferred error.
    fn encode_batches(&self, epoch: Option<PoolEpoch>, ops: Vec<Op>, mut metas: Vec<OpMeta>, out: &mut Vec<BatchFrame>) {
        if ops.is_empty() {
            return;
        }
        let req_id = self.next_req.fetch_add(1, Ordering::Relaxed);
        let req = DaemonRequest::Batch(WireBatch { epoch, ops });
        let err = match encode_frame(Flags::NONE, req_id, &req) {
            Ok(frame) => {
                out.push(BatchFrame { req_id, frame, metas });
                return;
            }
            Err(e) => e,
        };
        let DaemonRequest::Batch(WireBatch { ops: mut head, .. }) = req else { unreachable!("built as a batch") };
        if head.len() == 1 {
            let label = metas[0].label();
            self.metrics.inc("kvpool_sdk_deferred_errors_total", &[("op", label)]);
            tracing::warn!(op = label, error = %err, "kvpool: dropping a deferred op that does not fit in a frame");
            return;
        }
        let mid = head.len() / 2;
        let tail = head.split_off(mid);
        let tail_metas = metas.split_off(mid);
        self.encode_batches(epoch, head, metas, out);
        self.encode_batches(epoch, tail, tail_metas, out);
    }

    /// Queues frames of deferred ops, whose results go back to no caller.
    fn queue_unanswered(&self, sh: &mut Shared, frames: Vec<BatchFrame>) {
        for f in frames {
            let first_sync = f.metas.len();
            sh.pending.insert(f.req_id, Pending { metas: f.metas, first_sync, reply: None, abandoned: false });
            sh.outbound.push_back(f.frame);
            self.metrics.inc("kvpool_sdk_round_trips_total", &[]);
        }
    }

    /// Status of an error answer; Busy and Overloaded arm the back-offs.
    fn error_status(&self, sh: &mut Shared, group: Option<u32>, e: WireError, op: &'static str) -> CallStatus {
        let now = Instant::now();
        match e {
            WireError::Busy { retry_after_ms } => {
                if let Some(g) = group {
                    sh.backoff.insert(g, now + Duration::from_millis(retry_after_ms as u64));
                }
                self.metrics.inc("kvpool_sdk_busy_total", &[("op", op)]);
                CallStatus::Busy { retry_after_ms }
            }
            WireError::Overloaded { retry_after_ms } => {
                sh.overloaded_until = Some(now + Duration::from_millis(retry_after_ms as u64));
                self.metrics.inc("kvpool_sdk_overloaded_total", &[("op", op)]);
                CallStatus::Overloaded { retry_after_ms }
            }
            e => CallStatus::Error(e),
        }
    }

    fn lose_lease(&self, sh: &mut Shared, id: LeaseId, e: WireError) {
        if let Some(entry) = sh.leases.get_mut(&id) {
            if entry.snap.lost.is_none() {
                entry.snap.lost = Some(e.clone());
                self.metrics.inc("kvpool_sdk_leases_lost_total", &[("reason", reason_label(&e))]);
                self.push_wakeup(sh, Wakeup::LeaseLost(id, e));
            }
        }
    }

    /// Applies one op result to the local state; returns the caller's result
    /// for synchronous ops.
    fn apply(&self, sh: &mut Shared, meta: &OpMeta, result: OpResult, abandoned: bool) -> Option<BatchResult> {
        let unexpected = |r: &OpResult| WireError::internal(format!("unexpected answer {r:?}"));
        match meta {
            OpMeta::Query { group, nkeys, keys, cut_ms } => {
                let prefix = match result {
                    OpResult::Prefix(mut p) => {
                        let hit = p.ready + p.pending;
                        if p.busy_retry_ms > 0 {
                            self.metrics.inc("kvpool_sdk_busy_total", &[("op", "query")]);
                            if let Some(&k) = keys.get(hit as usize) {
                                sh.busy_tail.insert(*group, (Instant::now() + Duration::from_millis(p.busy_retry_ms as u64), k));
                            }
                        }
                        p.busy_retry_ms = p.busy_retry_ms.max(*cut_ms);
                        let m = self.min_useful.get(group).copied().unwrap_or(0);
                        if hit == 0 || hit < m {
                            self.metrics.add("kvpool_sdk_query_blocks_total", &[("result", "absent")], *nkeys as f64);
                            Prefix { busy_retry_ms: p.busy_retry_ms, ..Prefix::miss(CallStatus::Ok) }
                        } else {
                            self.metrics.add("kvpool_sdk_query_blocks_total", &[("result", "ready")], p.ready as f64);
                            self.metrics.add("kvpool_sdk_query_blocks_total", &[("result", "pending")], p.pending as f64);
                            self.metrics.add("kvpool_sdk_query_blocks_total", &[("result", "absent")], nkeys.saturating_sub(hit) as f64);
                            Prefix { ready: p.ready, pending: p.pending, eta_ms: p.eta_ms, tiers: p.tiers, busy_retry_ms: p.busy_retry_ms, status: CallStatus::Ok }
                        }
                    }
                    OpResult::Error(e) => Prefix::miss(self.error_status(sh, Some(*group), e, "query")),
                    r => Prefix::miss(CallStatus::Error(unexpected(&r))),
                };
                Some(BatchResult::Prefix(prefix))
            }
            OpMeta::Acquire { group, lease, sent_at } => {
                let out = match result {
                    OpResult::Lease(view) => {
                        let hit = view.ready + view.pending;
                        let m = self.min_useful.get(group).copied().unwrap_or(0);
                        if hit == 0 {
                            Lease { id: *lease, group: *group, epoch: Some(view.epoch), ready: 0, pending: 0, slots: Vec::new(), status: CallStatus::Ok }
                        } else if abandoned || hit < m {
                            if abandoned {
                                self.metrics.inc("kvpool_sdk_late_grants_total", &[("kind", "lease")]);
                            }
                            self.defer_internal(sh, Op::Release { lease: *lease, from: 0 }, OpMeta::Release);
                            Lease { id: *lease, group: *group, epoch: Some(view.epoch), ready: 0, pending: 0, slots: Vec::new(), status: CallStatus::Ok }
                        } else {
                            let snap = LeaseSnapshot {
                                id: *lease,
                                epoch: view.epoch,
                                ready: view.ready,
                                pending: view.pending,
                                slots: view.slots.as_slice().into(),
                                expires_in_ms: view.expires_in_ms,
                                lost: None,
                            };
                            let expires_at = *sent_at + Duration::from_millis(view.expires_in_ms as u64);
                            sh.leases.insert(*lease, LeaseEntry { conn: sh.conn, snap, expires_at });
                            Lease { id: *lease, group: *group, epoch: Some(view.epoch), ready: view.ready, pending: view.pending, slots: view.slots, status: CallStatus::Ok }
                        }
                    }
                    OpResult::Error(e) => Lease::miss(*lease, *group, self.error_status(sh, Some(*group), e, "acquire")),
                    r => Lease::miss(*lease, *group, CallStatus::Error(unexpected(&r))),
                };
                Some(BatchResult::Lease(out))
            }
            OpMeta::Reserve { group, reservation } => {
                let out = match result {
                    OpResult::Reserved(v) => {
                        if abandoned {
                            self.metrics.inc("kvpool_sdk_late_grants_total", &[("kind", "reservation")]);
                            self.defer_internal(sh, Op::Commit { reservation: *reservation, ok: false, failed: Vec::new() }, OpMeta::Commit);
                            Reservation::miss(*reservation, *group, CallStatus::Timeout)
                        } else {
                            sh.reservations.insert(*reservation, ResEntry { conn: sh.conn, lost: None });
                            Reservation { id: *reservation, group: *group, epoch: Some(v.epoch), slots: v.slots, present: v.present, full: v.full, status: CallStatus::Ok }
                        }
                    }
                    OpResult::Error(e) => Reservation::miss(*reservation, *group, self.error_status(sh, Some(*group), e, "reserve")),
                    r => Reservation::miss(*reservation, *group, CallStatus::Error(unexpected(&r))),
                };
                Some(BatchResult::Reservation(out))
            }
            OpMeta::Extend { lease } => {
                if let OpResult::Error(e) = result {
                    self.metrics.inc("kvpool_sdk_deferred_errors_total", &[("op", "extend")]);
                    if matches!(e, WireError::Gone | WireError::Expired) {
                        self.lose_lease(sh, *lease, e);
                    }
                }
                None
            }
            meta => {
                if let OpResult::Error(e) = result {
                    self.metrics.inc("kvpool_sdk_deferred_errors_total", &[("op", meta.label())]);
                    tracing::debug!(op = meta.label(), error = %e, "kvpool: deferred op failed");
                }
                None
            }
        }
    }

    /// The daemon answered `req_id` (or the batch as a whole failed).
    fn complete(&self, req_id: u64, outcome: Result<Vec<OpResult>, WireError>) {
        let mut sh = self.shared.lock();
        let Some(p) = sh.pending.remove(&req_id) else { return };
        let results: Vec<OpResult> = match outcome {
            Ok(r) if r.len() == p.metas.len() => r,
            Ok(r) => {
                let e = WireError::internal(format!("{} results for {} ops", r.len(), p.metas.len()));
                vec![OpResult::Error(e); p.metas.len()]
            }
            Err(e) => vec![OpResult::Error(e); p.metas.len()],
        };
        let mut out = Vec::with_capacity(p.metas.len() - p.first_sync);
        for (i, (meta, result)) in p.metas.iter().zip(results).enumerate() {
            let r = self.apply(&mut sh, meta, result, p.abandoned);
            if i >= p.first_sync {
                if let Some(r) = r {
                    out.push(r);
                }
            }
        }
        self.update_gauges(&sh);
        if let (Some(tx), false) = (p.reply, p.abandoned) {
            let _ = tx.try_send(out);
        }
    }

    fn on_event(&self, ev: SessionEvent) {
        let mut sh = self.shared.lock();
        match ev {
            SessionEvent::LeaseUpdate(view) => {
                let conn = sh.conn;
                let Some(e) = sh.leases.get_mut(&view.lease) else { return };
                if e.conn != conn || e.snap.lost.is_some() || e.snap.epoch != view.epoch {
                    return;
                }
                e.snap.ready = view.ready;
                e.snap.pending = view.pending;
                e.snap.slots = view.slots.into();
                e.snap.expires_in_ms = view.expires_in_ms;
                e.expires_at = Instant::now() + Duration::from_millis(view.expires_in_ms as u64);
                self.push_wakeup(&mut sh, Wakeup::LeaseUpdated(view.lease));
            }
            SessionEvent::LeaseLost { lease, error } => self.lose_lease(&mut sh, lease, error),
            SessionEvent::QueryReady { notify, .. } => self.push_wakeup(&mut sh, Wakeup::QueryReady(notify)),
            SessionEvent::ReservationLost { reservation, error } => {
                if let Some(e) = sh.reservations.get_mut(&reservation) {
                    if e.lost.is_none() {
                        e.lost = Some(error.clone());
                        self.push_wakeup(&mut sh, Wakeup::ReservationLost(reservation, error));
                    }
                }
            }
            SessionEvent::GpuResyncRequested => self.push_wakeup(&mut sh, Wakeup::GpuResyncRequested),
        }
        self.update_gauges(&sh);
    }

    /// The connection is gone: everything it held is void.
    fn teardown(&self) {
        let mut sh = self.shared.lock();
        sh.pending.clear();
        sh.outbound.clear();
        let dropped = sh.deferred.len();
        sh.deferred.clear();
        sh.auto_flush_at = None;
        if dropped > 0 {
            self.metrics.add("kvpool_sdk_dropped_ops_total", &[], dropped as f64);
        }
        sh.backoff.clear();
        sh.busy_tail.clear();
        sh.overloaded_until = None;
        let conn = sh.conn;
        let mut lost: Vec<LeaseId> = sh.leases.iter().filter(|(_, e)| e.conn == conn && e.snap.lost.is_none()).map(|(&id, _)| id).collect();
        lost.sort();
        for id in lost {
            self.lose_lease(&mut sh, id, WireError::Gone);
        }
        let mut lost_res: Vec<ReservationId> = sh.reservations.iter().filter(|(_, e)| e.conn == conn && e.lost.is_none()).map(|(&id, _)| id).collect();
        lost_res.sort();
        for id in lost_res {
            sh.reservations.get_mut(&id).unwrap().lost = Some(WireError::Gone);
            self.push_wakeup(&mut sh, Wakeup::ReservationLost(id, WireError::Gone));
        }
        if sh.closing {
            self.set_state(&mut sh, SessionState::Closed);
        } else {
            self.set_state(&mut sh, SessionState::Detached);
            self.push_wakeup(&mut sh, Wakeup::StateChanged);
        }
        self.update_gauges(&sh);
    }
}

fn reason_label(e: &WireError) -> &'static str {
    match e {
        WireError::Gone => "gone",
        WireError::Expired => "expired",
        WireError::EpochChanged { .. } => "epoch_changed",
        _ => "error",
    }
}

/// Keys an op asks the daemon to look at.
fn op_keys(op: &Op) -> usize {
    match op {
        Op::Query { keys, .. } | Op::Acquire { keys, .. } | Op::Reserve { keys, .. } | Op::Touch { keys, .. } | Op::PinPrefix { keys, .. } => keys.len(),
        _ => 0,
    }
}

/// `base` extended by `deadline_per_key` per key, up to the larger of
/// `base` and `max_deadline`.
fn scaled_deadline(base: Duration, keys: usize, cfg: &SessionConfig) -> Duration {
    let extra = cfg.deadline_per_key.saturating_mul(u32::try_from(keys).unwrap_or(u32::MAX));
    base.saturating_add(extra).min(base.max(cfg.max_deadline))
}

// ---- connection -------------------------------------------------------------

enum HandshakeError {
    /// A daemon refusal returned directly to the caller on the first attempt.
    Refused(WireError),
    Retry(String),
}

impl<E: std::fmt::Display> From<E> for HandshakeError {
    fn from(e: E) -> Self {
        HandshakeError::Retry(e.to_string())
    }
}

struct Connected {
    stream: UnixStream,
    reply: HelloReply,
    pool: Option<PoolHandle>,
    generation: Option<ReplicaGeneration>,
}

/// A `register_replica` refusal that registering again cannot change.
fn refuses_registration(e: &WireError) -> bool {
    matches!(e, WireError::BadRequest { .. } | WireError::SchemaMismatch { .. } | WireError::VersionMismatch { .. } | WireError::Unsupported { .. })
}

/// Waits for the reply to `req_id`, skipping events.
fn await_reply(stream: &UnixStream, req_id: u64) -> Result<(Frame, Vec<std::os::fd::OwnedFd>), HandshakeError> {
    loop {
        let Some((frame, fds)) = recv_frame_with_fds(stream)? else {
            return Err(HandshakeError::Retry("connection closed during hello".into()));
        };
        if !frame.flags.is_event() && frame.req_id == req_id {
            return Ok((frame, fds));
        }
    }
}

fn handshake(inner: &Inner, first: bool) -> Result<Connected, HandshakeError> {
    let cfg = &inner.cfg;
    let stream = UnixStream::connect(&cfg.socket)?;
    {
        let mut sh = inner.shared.lock();
        if sh.closing {
            return Err(HandshakeError::Retry("closing".into()));
        }
        sh.handshaking = Some(stream.try_clone()?);
    }
    let result = handshake_on(inner, stream, first);
    let mut sh = inner.shared.lock();
    sh.handshaking = None;
    sh.handshake_until = None;
    result
}

/// Lets `connect` wait for the handshake until `until`.
fn extend_handshake(inner: &Inner, until: Instant) {
    inner.shared.lock().handshake_until = Some(until);
    inner.state_cv.notify_all();
}

/// Time population may take for `bytes` of pool.
fn map_allowance(bytes: u64) -> Duration {
    Duration::from_secs_f64(bytes as f64 / MAP_POPULATE_RATE as f64)
}

fn handshake_on(inner: &Inner, stream: UnixStream, first: bool) -> Result<Connected, HandshakeError> {
    let cfg = &inner.cfg;
    // Pre-faulting a large pool takes time on the daemon side.
    let timeout = if cfg.populate { POPULATE_HELLO_TIMEOUT } else { cfg.connect_timeout.max(Duration::from_secs(2)) };
    if cfg.populate && cfg.role == Role::Worker {
        extend_handshake(inner, Instant::now() + timeout);
    }
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;
    let hello = Hello {
        numa: cfg.numa,
        schema: Some(cfg.schema.clone()),
        want_pool_fds: cfg.want_pool,
        populate: cfg.populate,
        ..Hello::new(cfg.role, cfg.client_name.clone())
    };
    write_frame(&mut &stream, Flags::NONE, 1, &DaemonRequest::Hello(hello))?;
    let (frame, fds) = await_reply(&stream, 1)?;
    let reply = match frame.decode::<DaemonResponse>()? {
        DaemonResponse::Hello(r) => r,
        DaemonResponse::Error(e @ (WireError::SchemaMismatch { .. } | WireError::VersionMismatch { .. } | WireError::Internal { .. })) => {
            return Err(HandshakeError::Refused(e));
        }
        DaemonResponse::Error(e) => return Err(HandshakeError::Retry(e.to_string())),
        other => return Err(HandshakeError::Retry(format!("unexpected hello answer {other:?}"))),
    };
    let pool = if cfg.want_pool {
        let info = reply.pool.as_ref().ok_or_else(|| HandshakeError::Retry("daemon sent no pool".into()))?;
        // During reconnect the engine is serving and needs the new view
        // immediately. Its background write prefault can populate it.
        let populate = cfg.map_populate && first;
        if populate {
            let bytes: u64 = info.classes.iter().map(|c| c.nslots as u64 * c.slot_bytes).sum();
            extend_handshake(inner, Instant::now() + cfg.connect_timeout + map_allowance(bytes));
        }
        let started = populate.then(Instant::now);
        let pool = PoolHandle::attach_with(info, fds, populate).map_err(|e| HandshakeError::Retry(e.to_string()))?;
        if let Some(started) = started {
            inner.metrics.set("kvpool_sdk_pool_populate_seconds", &[], started.elapsed().as_secs_f64());
        }
        Some(pool)
    } else {
        None
    };
    let mut generation = None;
    if let Some(spec) = &cfg.replica {
        let batch = WireBatch { epoch: reply.pool.as_ref().map(|p| p.epoch), ops: vec![Op::RegisterReplica { spec: spec.clone() }] };
        write_frame(&mut &stream, Flags::NONE, 2, &DaemonRequest::Batch(batch))?;
        let (frame, _) = await_reply(&stream, 2)?;
        let result = match frame.decode::<DaemonResponse>()? {
            DaemonResponse::Batch(BatchReply { results }) => results.into_iter().next(),
            DaemonResponse::Error(e) => Some(OpResult::Error(e)),
            _ => None,
        };
        // Only a refusal of the spec itself is final; anything else (busy,
        // overloaded, a lost or slow answer) fails this connection attempt,
        // which is retried with back-off like an unreachable daemon.
        match result {
            Some(OpResult::Registered { generation: g }) => generation = Some(g),
            Some(OpResult::Error(e)) if refuses_registration(&e) => {
                if first {
                    return Err(HandshakeError::Refused(e));
                }
                tracing::error!(replica = %spec.name, error = %e, "kvpool: the daemon refused the replica registration; the session runs unregistered");
            }
            other => return Err(HandshakeError::Retry(format!("replica registration failed: {other:?}"))),
        }
    }
    stream.set_read_timeout(None)?;
    stream.set_write_timeout(None)?;
    stream.set_nonblocking(true)?;
    Ok(Connected { stream, reply, pool, generation })
}

fn install(inner: &Inner, c: &Connected) {
    let mut sh = inner.shared.lock();
    let epoch = c.reply.pool.as_ref().map(|p| p.epoch);
    if sh.connected_once {
        inner.metrics.inc("kvpool_sdk_reconnects_total", &[]);
    }
    sh.connected_once = true;
    sh.conn += 1;
    sh.epoch = epoch;
    if let Some(p) = &c.pool {
        sh.pool = Some(p.clone());
    }
    sh.generation = c.generation;
    inner.metrics.set("kvpool_sdk_epoch", &[], epoch.map_or(0.0, |e| e.0 as f64));
    inner.set_state(&mut sh, SessionState::Connected { session: c.reply.session, epoch: epoch.unwrap_or_default() });
    inner.push_wakeup(&mut sh, Wakeup::StateChanged);
    if c.generation.is_some() {
        inner.push_wakeup(&mut sh, Wakeup::GpuResyncRequested);
    }
}

/// Serves one connection until it breaks or the session closes. Returns
/// true when the session closed.
fn run(inner: &Inner, mut stream: UnixStream) -> bool {
    let mut decoder = FrameDecoder::new();
    let mut wbuf: Vec<u8> = Vec::new();
    let mut rbuf = vec![0u8; 256 << 10];
    let mut close_deadline: Option<Instant> = None;
    loop {
        // Collect work from callers.
        let timeout = {
            let mut sh = inner.shared.lock();
            let now = Instant::now();
            if sh.auto_flush_at.is_some_and(|t| t <= now) {
                inner.flush_locked(&mut sh);
            }
            while let Some(f) = sh.outbound.pop_front() {
                wbuf.extend_from_slice(&f);
            }
            if sh.closing {
                let deadline = *close_deadline.get_or_insert(now + CLOSE_GRACE);
                if (wbuf.is_empty() && sh.pending.is_empty()) || now >= deadline {
                    let _ = stream.shutdown(std::net::Shutdown::Both);
                    return true;
                }
                Some(deadline - now)
            } else {
                sh.auto_flush_at.map(|t| t.saturating_duration_since(now))
            }
        };
        let mut events = libc::POLLIN;
        if !wbuf.is_empty() {
            events |= libc::POLLOUT;
        }
        let revents = match poll(&[(stream.as_raw_fd(), events), (inner.cmd.raw(), libc::POLLIN)], timeout) {
            Ok(r) => r,
            Err(e) => {
                tracing::warn!(error = %e, "kvpool: poll failed");
                return false;
            }
        };
        if revents[1] != 0 {
            inner.cmd.reset();
        }
        if !wbuf.is_empty() && revents[0] & (libc::POLLOUT | libc::POLLERR | libc::POLLHUP) != 0 {
            let mut written = 0;
            while written < wbuf.len() {
                match stream.write(&wbuf[written..]) {
                    Ok(0) => return false,
                    Ok(n) => written += n,
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => {
                        tracing::info!(error = %e, "kvpool: daemon connection lost");
                        return false;
                    }
                }
            }
            wbuf.drain(..written);
        }
        if revents[0] & (libc::POLLIN | libc::POLLERR | libc::POLLHUP) != 0 {
            loop {
                match stream.read(&mut rbuf) {
                    Ok(0) => {
                        tracing::info!("kvpool: daemon closed the connection");
                        return false;
                    }
                    Ok(n) => decoder.push(&rbuf[..n]),
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => {
                        tracing::info!(error = %e, "kvpool: daemon connection lost");
                        return false;
                    }
                }
            }
            loop {
                match decoder.next_frame() {
                    Ok(Some(frame)) => dispatch(inner, frame),
                    Ok(None) => break,
                    Err(e) => {
                        tracing::warn!(error = %e, "kvpool: protocol error from daemon");
                        return false;
                    }
                }
            }
        }
    }
}

fn dispatch(inner: &Inner, frame: Frame) {
    let msg = match frame.decode::<DaemonResponse>() {
        Ok(m) => m,
        Err(e) => {
            tracing::warn!(error = %e, "kvpool: undecodable frame from daemon");
            if frame.flags.is_reply() {
                inner.complete(frame.req_id, Err(WireError::internal(e.to_string())));
            }
            return;
        }
    };
    if frame.flags.is_event() {
        if let DaemonResponse::Event(ev) = msg {
            inner.on_event(ev);
        }
        return;
    }
    match msg {
        DaemonResponse::Batch(BatchReply { results }) => inner.complete(frame.req_id, Ok(results)),
        DaemonResponse::Error(e) => inner.complete(frame.req_id, Err(e)),
        _ => inner.complete(frame.req_id, Err(WireError::internal("unexpected reply kind"))),
    }
}

/// Waits `d` or until the session closes.
fn sleep_unless_closed(inner: &Inner, d: Duration) -> bool {
    let until = Instant::now() + d;
    loop {
        if inner.shared.lock().closing {
            return true;
        }
        let now = Instant::now();
        if now >= until {
            return false;
        }
        let _ = poll(&[(inner.cmd.raw(), libc::POLLIN)], Some(until - now));
        inner.cmd.reset();
    }
}

fn io_main(inner: Arc<Inner>) {
    let mut backoff = INITIAL_BACKOFF;
    let mut first = true;
    loop {
        if inner.shared.lock().closing {
            break;
        }
        match handshake(&inner, first) {
            Ok(c) => {
                backoff = INITIAL_BACKOFF;
                install(&inner, &c);
                let closed = run(&inner, c.stream);
                inner.teardown();
                if closed {
                    break;
                }
            }
            Err(HandshakeError::Refused(e)) => {
                tracing::error!(error = %e, socket = %inner.cfg.socket.display(), "kvpool: daemon refused the session");
                let mut sh = inner.shared.lock();
                if first {
                    sh.fatal = Some(e);
                    inner.state_cv.notify_all();
                    return;
                }
                if sh.state != SessionState::Detached {
                    inner.set_state(&mut sh, SessionState::Detached);
                }
                if !matches!(e, WireError::Internal { .. }) {
                    backoff = inner.cfg.reconnect_backoff_max;
                }
            }
            Err(HandshakeError::Retry(e)) => {
                tracing::debug!(error = %e, socket = %inner.cfg.socket.display(), "kvpool: daemon not reachable");
                let mut sh = inner.shared.lock();
                if sh.state == SessionState::Connecting {
                    inner.set_state(&mut sh, SessionState::Detached);
                }
            }
        }
        first = false;
        if sleep_unless_closed(&inner, backoff) {
            break;
        }
        backoff = (backoff * 2).min(inner.cfg.reconnect_backoff_max.max(INITIAL_BACKOFF));
    }
    let mut sh = inner.shared.lock();
    inner.set_state(&mut sh, SessionState::Closed);
}

fn close_handle(h: &Handle) {
    let inner = &h.inner;
    {
        let mut sh = inner.shared.lock();
        if !sh.closing {
            inner.flush_locked(&mut sh);
            sh.closing = true;
        }
        if let Some(s) = sh.handshaking.take() {
            let _ = s.shutdown(std::net::Shutdown::Both);
        }
    }
    inner.cmd.signal();
    let thread = h.thread.lock().take();
    if let Some(t) = thread {
        if t.thread().id() != std::thread::current().id() {
            let _ = t.join();
        }
    }
    let mut sh = inner.shared.lock();
    inner.set_state(&mut sh, SessionState::Closed);
}

// ---- public API -----------------------------------------------------------------

impl CacheSession {
    /// Validates the config, starts the I/O thread and waits up to
    /// `connect_timeout` for the first hello, longer while the daemon
    /// populates the pool or the pool is mapped (see the module docs on the
    /// pool mapping). Configuration errors and daemon refusals such as
    /// schema incompatibility or a pool population failure return an error.
    /// An unreachable daemon yields a `Detached` session.
    pub fn connect(cfg: SessionConfig) -> Result<Self, SdkError> {
        cfg.schema.validate().map_err(|e| SdkError::Config(e.to_string()))?;
        if !matches!(cfg.role, Role::Scheduler | Role::Worker) {
            return Err(SdkError::Config(format!("a cache session is a scheduler or worker, not {:?}", cfg.role)));
        }
        if cfg.socket.as_os_str().is_empty() {
            return Err(SdkError::Config("daemon socket path is empty".into()));
        }
        let mut min_useful = HashMap::new();
        for g in &cfg.schema.groups {
            min_useful.insert(g.id, cfg.schema.min_useful_blocks(g.id).map_err(|e| SdkError::Config(e.to_string()))?);
        }
        let inner = Arc::new(Inner {
            min_useful,
            shared: Mutex::new(Shared {
                state: SessionState::Connecting,
                conn: 0,
                connected_once: false,
                epoch: None,
                pool: None,
                generation: None,
                deferred: Vec::new(),
                auto_flush_at: None,
                outbound: VecDeque::new(),
                pending: HashMap::new(),
                leases: HashMap::new(),
                reservations: HashMap::new(),
                backoff: HashMap::new(),
                busy_tail: HashMap::new(),
                overloaded_until: None,
                wakeups: VecDeque::new(),
                queued: Queued::default(),
                fatal: None,
                closing: false,
                handshaking: None,
                handshake_until: None,
            }),
            state_cv: Condvar::new(),
            wake: EventFd::new()?,
            cmd: EventFd::new()?,
            next_req: AtomicU64::new(16),
            next_lease: AtomicU64::new(1),
            next_reservation: AtomicU64::new(1),
            metrics: Registry::default(),
            cfg,
        });
        {
            let mut sh = inner.shared.lock();
            inner.set_state(&mut sh, SessionState::Connecting);
        }
        let io = inner.clone();
        let name = format!("kvpool-session-{}", inner.cfg.client_name);
        let thread = std::thread::Builder::new().name(name.chars().take(15).collect()).spawn(move || io_main(io))?;
        let session = CacheSession { handle: Arc::new(Handle { inner: inner.clone(), thread: Mutex::new(Some(thread)) }) };
        let until = Instant::now() + inner.cfg.connect_timeout;
        let mut sh = inner.shared.lock();
        loop {
            if let Some(e) = sh.fatal.clone() {
                drop(sh);
                session.close();
                return Err(SdkError::Wire(e));
            }
            if sh.state != SessionState::Connecting {
                break;
            }
            let deadline = sh.handshake_until.map_or(until, |h| h.max(until));
            if Instant::now() >= deadline {
                break;
            }
            let _ = inner.state_cv.wait_until(&mut sh, deadline);
        }
        if let Some(e) = sh.fatal.clone() {
            drop(sh);
            session.close();
            return Err(SdkError::Wire(e));
        }
        drop(sh);
        Ok(session)
    }

    fn inner(&self) -> &Inner {
        &self.handle.inner
    }

    pub fn state(&self) -> SessionState {
        self.inner().shared.lock().state.clone()
    }

    pub fn epoch(&self) -> Option<PoolEpoch> {
        self.inner().shared.lock().epoch
    }

    pub fn schema(&self) -> &Schema {
        &self.inner().cfg.schema
    }

    pub fn config(&self) -> &SessionConfig {
        &self.inner().cfg
    }

    /// Generation of this session's replica registration, if registered.
    pub fn replica_generation(&self) -> Option<ReplicaGeneration> {
        self.inner().shared.lock().generation
    }

    pub fn query(&self, group: u32, keys: &[BlockKey], opts: &QueryOptions) -> Prefix {
        let item = BatchItem::Query { group, keys: keys.to_vec(), opts: opts.clone() };
        match self.call(vec![item], opts.deadline, "query").pop() {
            Some(BatchResult::Prefix(p)) => p,
            _ => unreachable!("one query yields one prefix"),
        }
    }

    pub fn acquire(&self, group: u32, keys: &[BlockKey], opts: &AcquireOptions) -> Lease {
        let item = BatchItem::Acquire { group, keys: keys.to_vec(), opts: opts.clone() };
        match self.call(vec![item], opts.deadline, "acquire").pop() {
            Some(BatchResult::Lease(l)) => l,
            _ => unreachable!("one acquire yields one lease"),
        }
    }

    pub fn lease_state(&self, lease: LeaseId) -> Option<LeaseSnapshot> {
        let sh = self.inner().shared.lock();
        let e = sh.leases.get(&lease)?;
        let mut snap = e.snap.clone();
        let now = Instant::now();
        snap.expires_in_ms = ms(e.expires_at.saturating_duration_since(now));
        if snap.lost.is_none() && now >= e.expires_at {
            snap.lost = Some(WireError::Expired);
        }
        Some(snap)
    }

    fn defer(&self, op: Op, meta: OpMeta) {
        let inner = self.inner();
        let mut sh = inner.shared.lock();
        if sh.closing || !sh.connected() {
            inner.metrics.inc("kvpool_sdk_dropped_ops_total", &[]);
            return;
        }
        inner.metrics.inc("kvpool_sdk_deferred_ops_total", &[("op", meta.label())]);
        sh.deferred.push((op, meta));
    }

    /// Deferred. Moves the lease deadline to now + `ttl`.
    pub fn extend(&self, lease: LeaseId, ttl: Duration) {
        {
            let mut sh = self.inner().shared.lock();
            let conn = sh.conn;
            match sh.leases.get_mut(&lease) {
                Some(e) if e.conn == conn && e.snap.lost.is_none() => e.expires_at = Instant::now() + ttl,
                _ => return,
            }
        }
        self.defer(Op::Extend { lease, ttl_ms: ms(ttl) }, OpMeta::Extend { lease });
    }

    /// Deferred. Unpins the lease's keys from `from` on; 0 ends it.
    pub fn release(&self, lease: LeaseId, from: u32) {
        {
            let mut sh = self.inner().shared.lock();
            let conn = sh.conn;
            let Some(e) = sh.leases.get_mut(&lease) else { return };
            let live = e.conn == conn;
            if from == 0 {
                sh.leases.remove(&lease);
                self.inner().update_gauges(&sh);
            } else {
                let s = &mut e.snap;
                if from < s.ready {
                    s.ready = from;
                    s.slots = s.slots[..(from as usize).min(s.slots.len())].into();
                    s.pending = 0;
                } else {
                    s.pending = s.pending.min(from - s.ready);
                }
            }
            if !live {
                return;
            }
        }
        self.defer(Op::Release { lease, from }, OpMeta::Release);
    }

    /// `parents` is parallel to `keys`.
    pub fn reserve(&self, group: u32, keys: &[BlockKey], parents: &[BlockKey], ttl: Option<Duration>, deadline: Option<Duration>) -> Reservation {
        let item = BatchItem::Reserve { group, keys: keys.to_vec(), parents: parents.to_vec(), ttl };
        match self.call(vec![item], deadline, "reserve").pop() {
            Some(BatchResult::Reservation(r)) => r,
            _ => unreachable!("one reserve yields one reservation"),
        }
    }

    /// Deferred. Publishes the reservation except positions in `failed`;
    /// `ok == false` discards all of it.
    pub fn commit(&self, reservation: ReservationId, ok: bool, failed: &[u32]) {
        {
            let mut sh = self.inner().shared.lock();
            let conn = sh.conn;
            let Some(e) = sh.reservations.remove(&reservation) else { return };
            self.inner().update_gauges(&sh);
            if e.conn != conn {
                return;
            }
        }
        self.defer(Op::Commit { reservation, ok, failed: failed.to_vec() }, OpMeta::Commit);
    }

    /// Deferred.
    pub fn touch(&self, group: u32, keys: &[BlockKey]) {
        if !keys.is_empty() {
            self.defer(Op::Touch { group, keys: keys.into() }, OpMeta::Touch);
        }
    }

    /// Deferred.
    pub fn pin_prefix(&self, group: u32, keys: &[BlockKey], ttl: Duration) {
        if !keys.is_empty() {
            self.defer(Op::PinPrefix { group, keys: keys.into(), ttl_ms: ms(ttl) }, OpMeta::PinPrefix);
        }
    }

    /// Deferred. Load of this step and GPU cache events since the last report.
    pub fn report(&self, load: Option<LoadReport>, gpu_events: Vec<GpuEvent>) {
        if let Some(report) = load {
            self.defer(Op::ReportLoad { report }, OpMeta::ReportLoad);
        }
        if !gpu_events.is_empty() {
            self.defer(Op::GpuEvents { events: gpu_events }, OpMeta::GpuEvents);
        }
    }

    /// Hands the queued deferred ops to the I/O thread as one batch.
    /// Returns at once; fails only on a closed session.
    pub fn flush(&self) -> Result<(), SdkError> {
        let inner = self.inner();
        let mut sh = inner.shared.lock();
        if sh.closing || sh.state == SessionState::Closed {
            return Err(SdkError::Closed);
        }
        inner.flush_locked(&mut sh);
        Ok(())
    }

    /// Several synchronous ops in one round trip.
    pub fn batch(&self) -> Batch<'_> {
        Batch { session: self, items: Vec::new() }
    }

    /// Readable while undrained wakeups exist (an eventfd).
    pub fn wakeup_fd(&self) -> RawFd {
        self.inner().wake.raw()
    }

    /// Every undrained wakeup, oldest first. A wakeup is not queued again
    /// while an undrained one says the same (`LeaseUpdated` of one lease,
    /// `QueryReady` of one tag, `StateChanged`, `GpuResyncRequested`): the
    /// state it points at is read when it is handled. Past
    /// `SessionConfig::max_wakeups` undrained wakeups, new `LeaseUpdated`
    /// and `QueryReady` are dropped (`kvpool_sdk_wakeups_dropped_total`)
    /// and a `StateChanged` stands for them: after it, check the leases
    /// (`lease_state`) and queries the engine waits on.
    pub fn drain_wakeups(&self) -> Vec<Wakeup> {
        self.drain_wakeups_upto(usize::MAX)
    }

    /// At most `max` wakeups, oldest first; the fd stays readable while
    /// some remain.
    pub fn drain_wakeups_upto(&self, max: usize) -> Vec<Wakeup> {
        let inner = self.inner();
        let mut sh = inner.shared.lock();
        let n = max.min(sh.wakeups.len());
        let out: Vec<Wakeup> = sh.wakeups.drain(..n).collect();
        for w in &out {
            sh.queued.set(w, false);
        }
        if sh.wakeups.is_empty() {
            inner.wake.reset();
        }
        out
    }

    /// Worker sessions: the pool of the current epoch.
    pub fn pool(&self) -> Option<PoolHandle> {
        self.inner().shared.lock().pool.clone()
    }

    pub fn stats(&self) -> SessionStats {
        let inner = self.inner();
        let m = &inner.metrics;
        let sh = inner.shared.lock();
        SessionStats {
            round_trips: m.get("kvpool_sdk_round_trips_total", &[]) as u64,
            timeouts: m.total("kvpool_sdk_timeouts_total") as u64,
            busy: m.total("kvpool_sdk_busy_total") as u64,
            skipped: m.get("kvpool_sdk_skipped_queries_total", &[]) as u64,
            reconnects: m.get("kvpool_sdk_reconnects_total", &[]) as u64,
            deferred_ops: m.total("kvpool_sdk_deferred_ops_total") as u64,
            live_leases: inner.live_leases(&sh) as u64,
            live_reservations: sh.reservations.values().filter(|e| e.conn == sh.conn && e.lost.is_none()).count() as u64,
        }
    }

    /// Every SDK metric of this session (`docs/metrics.md`), keyed by
    /// series name.
    pub fn metrics(&self) -> std::collections::BTreeMap<String, f64> {
        self.inner().metrics.export()
    }

    /// Releases everything this session holds and stops the I/O thread.
    pub fn close(&self) {
        close_handle(&self.handle);
    }

    /// One round trip: the queued deferred ops followed by `items`.
    fn call(&self, items: Vec<BatchItem>, deadline: Option<Duration>, label: &'static str) -> Vec<BatchResult> {
        let inner = self.inner();
        let start = Instant::now();
        let base = deadline.unwrap_or(inner.cfg.default_deadline);
        let n = items.len();
        let mut out: Vec<Option<BatchResult>> = (0..n).map(|_| None).collect();
        let mut sync_ops = Vec::new();
        let mut sync_metas = Vec::new();
        let mut positions = Vec::new();
        let (conn, epoch, deferred) = {
            let mut sh = inner.shared.lock();
            for (i, item) in items.into_iter().enumerate() {
                match inner.prepare(&sh, item, start) {
                    Prepared::Done(r) => out[i] = Some(r),
                    Prepared::Send(op, meta) => {
                        sync_ops.push(op);
                        sync_metas.push(meta);
                        positions.push(i);
                    }
                }
            }
            if sync_ops.is_empty() {
                return out.into_iter().map(Option::unwrap).collect();
            }
            sh.auto_flush_at = None;
            (sh.conn, sh.epoch, std::mem::take(&mut sh.deferred))
        };
        let (mut ops, mut metas): (Vec<Op>, Vec<OpMeta>) = deferred.into_iter().unzip();
        let keys: usize = ops.iter().chain(&sync_ops).map(op_keys).sum();
        let deadline = scaled_deadline(base, keys, &inner.cfg);
        let mut first_sync = ops.len();
        ops.extend(sync_ops);
        metas.extend(sync_metas.iter().cloned());
        let req_id = inner.next_req.fetch_add(1, Ordering::Relaxed);
        let req = DaemonRequest::Batch(WireBatch { epoch, ops });
        let mut frame = encode_frame(Flags::NONE, req_id, &req);
        // Too large with the deferred ops: those go ahead in batches of
        // their own, the synchronous ops in the answered one.
        let mut ahead = Vec::new();
        if frame.is_err() && first_sync > 0 {
            let DaemonRequest::Batch(WireBatch { ops: mut deferred_ops, .. }) = req else { unreachable!("built as a batch") };
            let own = deferred_ops.split_off(first_sync);
            let own_metas = metas.split_off(first_sync);
            inner.encode_batches(epoch, deferred_ops, metas, &mut ahead);
            frame = encode_frame(Flags::NONE, req_id, &DaemonRequest::Batch(WireBatch { epoch, ops: own }));
            metas = own_metas;
            first_sync = 0;
        }
        let miss_all = |out: &mut Vec<Option<BatchResult>>, status: CallStatus| {
            for (&i, meta) in positions.iter().zip(&sync_metas) {
                out[i] = Some(miss_for(meta, status.clone()));
            }
        };
        let (tx, rx) = bounded(1);
        {
            let mut sh = inner.shared.lock();
            if sh.closing || !sh.connected() || sh.conn != conn {
                let st = if sh.closing { CallStatus::Closed } else { CallStatus::Detached };
                let dropped = first_sync + ahead.iter().map(|f| f.metas.len()).sum::<usize>();
                if dropped > 0 {
                    inner.metrics.add("kvpool_sdk_dropped_ops_total", &[], dropped as f64);
                }
                drop(sh);
                miss_all(&mut out, st);
                return out.into_iter().map(Option::unwrap).collect();
            }
            inner.queue_unanswered(&mut sh, ahead);
            match frame {
                Ok(frame) => {
                    sh.pending.insert(req_id, Pending { metas, first_sync, reply: Some(tx), abandoned: false });
                    sh.outbound.push_back(frame);
                    inner.metrics.inc("kvpool_sdk_round_trips_total", &[]);
                }
                Err(e) => {
                    drop(sh);
                    inner.cmd.signal();
                    miss_all(&mut out, CallStatus::Error(WireError::bad_request(e.to_string())));
                    return out.into_iter().map(Option::unwrap).collect();
                }
            }
        }
        inner.cmd.signal();
        let results = match rx.recv_timeout(deadline.saturating_sub(start.elapsed())) {
            Ok(r) => Ok(r),
            Err(RecvTimeoutError::Timeout) => {
                let mut sh = inner.shared.lock();
                if let Some(p) = sh.pending.get_mut(&req_id) {
                    p.abandoned = true;
                    Err(CallStatus::Timeout)
                } else {
                    let closing = sh.closing;
                    drop(sh);
                    rx.try_recv().map_err(|_| if closing { CallStatus::Closed } else { CallStatus::Detached })
                }
            }
            Err(RecvTimeoutError::Disconnected) => Err(if inner.shared.lock().closing { CallStatus::Closed } else { CallStatus::Detached }),
        };
        inner.metrics.observe("kvpool_sdk_rpc_seconds", &[("op", label)], start.elapsed());
        match results {
            Ok(rs) => {
                for (&i, r) in positions.iter().zip(rs) {
                    out[i] = Some(r);
                }
            }
            Err(st) => {
                if st == CallStatus::Timeout {
                    for meta in &sync_metas {
                        inner.metrics.inc("kvpool_sdk_timeouts_total", &[("op", meta.label())]);
                    }
                }
                miss_all(&mut out, st);
            }
        }
        out.into_iter().map(Option::unwrap).collect()
    }
}

fn miss_for(meta: &OpMeta, status: CallStatus) -> BatchResult {
    match meta {
        OpMeta::Query { .. } => BatchResult::Prefix(Prefix::miss(status)),
        OpMeta::Acquire { group, lease, .. } => BatchResult::Lease(Lease::miss(*lease, *group, status)),
        OpMeta::Reserve { group, reservation } => BatchResult::Reservation(Reservation::miss(*reservation, *group, status)),
        _ => unreachable!("only queries, acquires and reserves are synchronous"),
    }
}

#[derive(Clone, Debug)]
pub enum BatchItem {
    Query { group: u32, keys: Vec<BlockKey>, opts: QueryOptions },
    Acquire { group: u32, keys: Vec<BlockKey>, opts: AcquireOptions },
    Reserve { group: u32, keys: Vec<BlockKey>, parents: Vec<BlockKey>, ttl: Option<Duration> },
}

#[derive(Clone, Debug, PartialEq)]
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
        if self.items.is_empty() {
            return Vec::new();
        }
        self.session.call(self.items, deadline, "batch")
    }
}
