//! The daemon's local plane (package C1): owns the index, the host pool and
//! the disks, executes session batches and gathers, implements
//! [`LocalPool`] for the network plane, and turns fill completions, TTL
//! expiry and session ends into session events.
//!
//! Locking: the node never calls the index, the network plane or a session
//! while holding one of its own locks; its locks (session table, waiter
//! shards, fill sources) only guard its own maps.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use kvpool_core::header::HEADER_BYTES;
use kvpool_core::index::{ClassConfig, DiskConfig, FillOutcome, IndexError, IndexStats, LeaseGrant, Presence, ReserveSlot, SlotRef};
use kvpool_core::{BlockIndex, BlockKey, ClassId, IndexConfig, LeaseId, NowMs, PoolEpoch, Schema, SessionId, Tier, TierCounts, SHARDS};
use kvpool_proto::hello::{HelloReply, Limits, PoolInfo, Role, ServerKind, PROTO_MAJOR, PROTO_MINOR};
use kvpool_proto::session::{Batch, BatchReply, LeaseView, Op, OpResult, PrefixState, ReservedView, SessionEvent};
use kvpool_proto::stream::{ClassUsage, Gather, Gathered, NodeStats};
use kvpool_proto::{StatsReply, WireError};
use parking_lot::{Mutex, RwLock};
use tracing::{info, warn};

use crate::admission;
use crate::config::{plan_classes, AdmissionMode, ClassPlan, NodeConfig, NumaPolicy};
use crate::disk::DiskSet;
use crate::hostpool::{HostLayout, HostPool};
use crate::iface::{FillPermit, HostSegment, LocalPool, PeerPromotion, PullOrigin, PullRequest, RemotePlane, TelemetrySource};
use crate::metrics::{MetricSet, Metrics, ROLES};
use crate::net::NetConfig;
use crate::promote::{Budget, PromoteAdmission};
use crate::session::{EvalGate, LeaseWatch, Out, Outbox, QueryWait, Reservation, Session, Transport, WaitId, Waiters};
use crate::slot::{seal, verify, Expect};
use crate::telemetry::{unix_ms, Telemetry, XferMeter};
use crate::writeback::{Wake, WritebackPolicy};

pub type IndexFactory = Box<dyn FnOnce(IndexConfig) -> Arc<dyn BlockIndex>>;
pub type RemoteFactory = Box<dyn FnOnce(Arc<dyn LocalPool>, NetConfig) -> Result<Remote>>;
/// Labelled network-plane metrics (`NetPlane::metrics`): registry names with
/// their labels, e.g. `kvpool_daemon_rail_up{index="0",rail="mlx5_0"}`.
pub type NetMetrics = Arc<dyn Fn() -> Vec<(String, f64)> + Send + Sync>;

/// The network plane as the node keeps it.
pub struct Remote {
    pub plane: Arc<dyn RemotePlane>,
    /// Per-peer and per-rail metrics, when the plane provides them.
    pub metrics: Option<NetMetrics>,
}

impl Remote {
    pub fn new(plane: Arc<dyn RemotePlane>) -> Self {
        Remote { plane, metrics: None }
    }
}

/// The index the daemon runs on: every component reaches it only through
/// `Arc<dyn BlockIndex>`, so this constructor is the one place that picks
/// the implementation.
pub fn default_index(cfg: IndexConfig) -> Arc<dyn BlockIndex> {
    Arc::new(kvpool_core::ShardedIndex::new(cfg))
}

/// Starts the real network plane ([`crate::net::start_plane`]) and exports
/// its metrics.
pub fn default_remote(local: Arc<dyn LocalPool>, cfg: NetConfig) -> Result<Remote> {
    let plane = crate::net::start_plane(local, cfg)?;
    let weak = Arc::downgrade(&plane);
    let metrics: NetMetrics = Arc::new(move || weak.upgrade().map(|p| p.metrics()).unwrap_or_default());
    Ok(Remote { plane, metrics: Some(metrics) })
}

pub struct OpenOptions {
    pub index: IndexFactory,
    pub remote: RemoteFactory,
}

impl Default for OpenOptions {
    fn default() -> Self {
        OpenOptions { index: Box::new(default_index), remote: Box::new(default_remote) }
    }
}

const TICK: Duration = Duration::from_millis(50);
const STATS_EVERY: u32 = 5;
/// Assumed promotion bandwidth per device before any was measured.
const DEFAULT_DISK_BYTES_PER_SEC: f64 = 2e9;

pub struct Node {
    pub(crate) cfg: NodeConfig,
    pub(crate) epoch: PoolEpoch,
    pub(crate) schema: Schema,
    pub(crate) plans: Vec<ClassPlan>,
    group_class: HashMap<u32, ClassId>,
    pub(crate) index: Arc<dyn BlockIndex>,
    pub(crate) host: Arc<HostPool>,
    admission_headroom: Vec<(String, i128)>,
    pub(crate) disks: DiskSet,
    remote: OnceLock<Arc<dyn RemotePlane>>,
    net_metrics: OnceLock<NetMetrics>,
    pub(crate) telemetry: Arc<Telemetry>,
    sessions: RwLock<HashMap<SessionId, Arc<Session>>>,
    next_session: AtomicU64,
    pub(crate) waiters: Waiters,
    /// Where each fill this node started comes from (for `tiers`).
    sources: Vec<Mutex<HashMap<BlockKey, Tier>>>,
    pub(crate) promote: PromoteAdmission,
    pub(crate) wb_policy: WritebackPolicy,
    pub(crate) wb_wake: Arc<Wake>,
    pub(crate) wb_inflight: AtomicUsize,
    /// Remote fill budget shared with the network plane.
    fills: Arc<Budget>,
    /// Devices the index still counts as online.
    dev_online: Vec<AtomicBool>,
    /// Set by [`Node::drain`]: no new write-backs start.
    pub(crate) draining: AtomicBool,
    /// One promotion in this many emits a `kvpool::trace` record (0: none).
    pub(crate) trace_every: u64,
    pub(crate) promotions_done: AtomicU64,
    pub(crate) metrics: Metrics,
    pub(crate) xfer_promote: XferMeter,
    pub(crate) xfer_writeback: XferMeter,
    /// Host usage per class (f32 bits), refreshed by the tick thread.
    usage: Vec<AtomicU32>,
    stats: Mutex<Arc<IndexStats>>,
    start: Instant,
    shutdown: AtomicBool,
    local: OnceLock<Arc<LocalView>>,
}

/// Rescans of a query's remaining keys after fills it could not start.
const MAX_QUERY_RESCANS: usize = 8;

/// Promotions [`Node::promote_run`] started.
struct Promoted {
    keys: Vec<BlockKey>,
    /// Non-zero when the in-flight budget refused some the policy admitted.
    busy_retry_ms: u32,
}

/// What [`Node::start_pull`] started.
#[derive(Clone, Copy, Debug, Default)]
struct Pulled {
    started: u32,
    eta_ms: u32,
    /// Non-zero when the fill budget cut or refused the run.
    busy_retry_ms: u32,
    /// The plane refused the whole run (admission, queue, no rails).
    refused: bool,
}

fn new_epoch() -> PoolEpoch {
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    PoolEpoch((nanos ^ ((std::process::id() as u64) << 40)) | 1)
}

fn op_name(op: &Op) -> &'static str {
    match op {
        Op::Query { .. } => "query",
        Op::Acquire { .. } => "acquire",
        Op::LeaseState { .. } => "lease_state",
        Op::Extend { .. } => "extend",
        Op::Release { .. } => "release",
        Op::Reserve { .. } => "reserve",
        Op::Commit { .. } => "commit",
        Op::Touch { .. } => "touch",
        Op::PinPrefix { .. } => "pin_prefix",
        Op::RegisterReplica { .. } => "register_replica",
        Op::ReportLoad { .. } => "report_load",
        Op::GpuEvents { .. } => "gpu_events",
        Op::Ping => "ping",
    }
}

pub fn error_code(e: &WireError) -> &'static str {
    match e {
        WireError::Busy { .. } => "busy",
        WireError::Overloaded { .. } => "overloaded",
        WireError::Gone => "gone",
        WireError::Expired => "expired",
        WireError::EpochChanged { .. } => "epoch_changed",
        WireError::SchemaMismatch { .. } => "schema_mismatch",
        WireError::VersionMismatch { .. } => "version_mismatch",
        WireError::BadRequest { .. } => "bad_request",
        WireError::Unsupported { .. } => "unsupported",
        WireError::Internal { .. } => "internal",
    }
}

fn event_name(e: &SessionEvent) -> &'static str {
    match e {
        SessionEvent::LeaseUpdate(_) => "lease_update",
        SessionEvent::LeaseLost { .. } => "lease_lost",
        SessionEvent::QueryReady { .. } => "query_ready",
        SessionEvent::ReservationLost { .. } => "reservation_lost",
        SessionEvent::GpuResyncRequested => "gpu_resync_requested",
    }
}

pub fn role_name(r: Role) -> &'static str {
    match r {
        Role::Scheduler => "scheduler",
        Role::Worker => "worker",
        Role::Frontend => "frontend",
        Role::Router => "router",
        Role::Peer => "peer",
        Role::Tool => "tool",
    }
}

impl Node {
    pub fn open(cfg: NodeConfig, opts: OpenOptions) -> Result<Arc<Node>> {
        cfg.validate()?;
        let plans = plan_classes(&cfg.schema, &cfg.host, &cfg.disks, 512)?;
        let layout = HostLayout::plan(&plans, &cfg.host).context("plan host pool")?;
        let rails = cfg.net.rails.iter().filter(|rail| !rail.starts_with("loopback")).count();
        let admission_headroom = admission::check(cfg.admission, &layout.mapped_bytes_by_numa()?, cfg.host.memory_policy() == Some(NumaPolicy::Bind), rails)?;
        let host = Arc::new(HostPool::create_from_layout(&plans, &cfg.host, layout).context("create host pool")?);
        let (disks, recoveries) = DiskSet::open(&cfg.disks, &plans, cfg.schema.fingerprint, &cfg.io).context("open slot files")?;
        let mut icfg = cfg.index.clone();
        icfg.max_ttl_ms = icfg.max_ttl_ms.min(cfg.limits.max_ttl_ms);
        icfg.classes = plans
            .iter()
            .map(|p| ClassConfig {
                id: p.id,
                slot_bytes: p.slot_bytes,
                data_bytes: p.data_bytes,
                host: p.host.clone(),
                disks: cfg.disks.iter().enumerate().map(|(d, spec)| DiskConfig { dev: d as u8, nslots: p.disk_slots[d], weight: spec.weight }).collect(),
            })
            .collect();
        let index = (opts.index)(icfg);
        for r in recoveries.into_iter().filter(|r| !r.rebuilt) {
            let n = r.blocks.len();
            index.recover(r.class, r.dev, r.blocks, r.generations).map_err(|e| anyhow::anyhow!("recover class {} device {}: {e}", r.class, r.dev))?;
            if n > 0 {
                info!(class = r.class.0, dev = r.dev, blocks = n, "disk blocks recovered");
            }
        }
        let epoch = new_epoch();
        let group_class = plans.iter().flat_map(|p| p.groups.iter().map(move |&g| (g, p.id))).collect();
        let telemetry = Arc::new(Telemetry::new(cfg.node_name.clone(), cfg.schema.fingerprint));
        let fills = Budget::new(cfg.fill_inflight_blocks);
        let dev_online = (0..disks.len()).map(|_| AtomicBool::new(true)).collect();
        let node = Arc::new(Node {
            epoch,
            schema: cfg.schema.clone(),
            group_class,
            index,
            host,
            admission_headroom,
            disks,
            remote: OnceLock::new(),
            net_metrics: OnceLock::new(),
            telemetry: telemetry.clone(),
            sessions: RwLock::new(HashMap::new()),
            next_session: AtomicU64::new(1),
            waiters: Waiters::default(),
            sources: (0..SHARDS).map(|_| Mutex::new(HashMap::new())).collect(),
            promote: PromoteAdmission::new(cfg.promote),
            wb_policy: WritebackPolicy { cfg: cfg.writeback },
            wb_wake: Arc::new(Wake::default()),
            wb_inflight: AtomicUsize::new(0),
            fills: fills.clone(),
            dev_online,
            draining: AtomicBool::new(false),
            trace_every: crate::config::sample_every(cfg.trace_sample),
            promotions_done: AtomicU64::new(0),
            metrics: Metrics::default(),
            xfer_promote: XferMeter::default(),
            xfer_writeback: XferMeter::default(),
            usage: plans.iter().map(|_| AtomicU32::new(0)).collect(),
            stats: Mutex::new(Arc::new(IndexStats::default())),
            start: Instant::now(),
            shutdown: AtomicBool::new(false),
            local: OnceLock::new(),
            plans,
            cfg,
        });
        if node.host.is_populated() {
            node.offer_fixed_buffers();
        }
        // Devices whose scan failed are offline from the start.
        node.sync_devices();
        node.refresh_stats();
        let local = Arc::new(LocalView {
            node: Arc::downgrade(&node),
            name: node.cfg.node_name.clone(),
            epoch,
            schema: node.schema.clone(),
            index: node.index.clone(),
            host: node.host.clone(),
            geometry: node.plans.iter().map(|p| (p.id, p.slot_bytes, p.data_bytes)).collect(),
            group_class: node.group_class.clone(),
            fills,
            telemetry: telemetry.clone(),
            start: node.start,
        });
        let _ = node.local.set(local.clone());
        let weak = Arc::downgrade(&node);
        telemetry.set_stats(Box::new(move || weak.upgrade().map(|n| n.local_node_stats()).unwrap_or_default()));
        let remote = (opts.remote)(local, node.cfg.net.clone()).context("start network plane")?;
        let _ = node.remote.set(remote.plane);
        if let Some(m) = remote.metrics {
            let _ = node.net_metrics.set(m);
        }
        let weak = Arc::downgrade(&node);
        std::thread::Builder::new().name("tick".into()).spawn(move || tick_loop(weak))?;
        let weak = Arc::downgrade(&node);
        std::thread::Builder::new().name("writeback".into()).spawn(move || crate::writeback::run(weak))?;
        info!(node = %node.cfg.node_name, epoch = epoch.0, classes = node.plans.len(), disks = node.disks.len(), "node ready");
        Ok(node)
    }

    pub fn name(&self) -> &str {
        &self.cfg.node_name
    }

    pub fn epoch(&self) -> PoolEpoch {
        self.epoch
    }

    pub fn config(&self) -> &NodeConfig {
        &self.cfg
    }

    pub fn index(&self) -> &Arc<dyn BlockIndex> {
        &self.index
    }

    pub fn host(&self) -> &Arc<HostPool> {
        &self.host
    }

    pub fn disks(&self) -> &DiskSet {
        &self.disks
    }

    pub fn telemetry(&self) -> &Arc<Telemetry> {
        &self.telemetry
    }

    pub fn remote(&self) -> Option<&Arc<dyn RemotePlane>> {
        self.remote.get()
    }

    pub fn local_pool(&self) -> Arc<dyn LocalPool> {
        self.local.get().expect("set at open").clone()
    }

    pub fn limits(&self) -> Limits {
        self.cfg.limits
    }

    pub fn now_ms(&self) -> NowMs {
        self.start.elapsed().as_millis() as u64 + 1
    }

    pub fn is_shut_down(&self) -> bool {
        self.shutdown.load(Ordering::Acquire)
    }

    pub(crate) fn begin_draining(&self) {
        self.draining.store(true, Ordering::Release);
        if let Some(remote) = self.remote() {
            remote.begin_draining();
        }
    }

    pub(crate) fn wait_peer_reads(&self) {
        if let Some(remote) = self.remote() {
            remote.wait_peer_reads();
        }
    }

    /// Stops starting write-backs and waits until the write-backs,
    /// promotions and remote fills in flight have finished, at most
    /// `timeout`. Returns whether everything finished.
    pub fn drain(&self, timeout: Duration) -> bool {
        self.begin_draining();
        let deadline = Instant::now() + timeout;
        loop {
            let busy = self.wb_inflight.load(Ordering::Acquire) > 0
                || self.promote.budget.available() < self.cfg.promote.inflight_blocks as i64
                || self.fills.available() < self.cfg.fill_inflight_blocks as i64;
            if !busy {
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// Stops background work and the network plane.
    pub fn shutdown(&self) {
        self.shutdown_with_status();
    }

    /// Shuts down and returns the number of rail workers still running at the deadline.
    pub fn shutdown_with_status(&self) -> usize {
        if !self.shutdown.swap(true, Ordering::AcqRel) {
            self.begin_draining();
            let remaining = self.remote().map_or(0, |r| r.shutdown_with_status());
            self.wb_wake.notify();
            return remaining;
        }
        0
    }

    pub fn class_of_group(&self, group: u32) -> Option<ClassId> {
        self.group_class.get(&group).copied()
    }

    fn class_for(&self, group: u32) -> Result<ClassId, WireError> {
        self.class_of_group(group).ok_or_else(|| WireError::bad_request(format!("group {group} is unknown or not cacheable")))
    }

    fn check_keys(&self, n: usize) -> Result<(), WireError> {
        if n > self.cfg.limits.max_keys_per_op as usize {
            return Err(WireError::bad_request(format!("{n} keys exceed the limit of {}", self.cfg.limits.max_keys_per_op)));
        }
        Ok(())
    }

    fn dev_up(&self, dev: u8) -> bool {
        self.disks.device(dev).is_some_and(|d| d.is_up())
    }

    /// Takes devices that went offline out of the index (once each): they
    /// get no new copies and their blocks stop being readable.
    pub(crate) fn sync_devices(&self) {
        for d in self.disks.devices() {
            let dev = d.dev();
            if d.is_up() || !self.dev_online[dev as usize].swap(false, Ordering::AcqRel) {
                continue;
            }
            let now = self.now_ms();
            let mut removed = 0;
            for p in &self.plans {
                match self.index.set_device_online(p.id, dev, false, now) {
                    Ok(n) => removed += n,
                    Err(e) => warn!(dev, class = p.id.0, error = %e, "cannot take the device out of the index"),
                }
            }
            warn!(dev, dir = %d.dir().display(), blocks_lost = removed, "disk device out of service");
        }
    }

    fn host_usage(&self, class: ClassId) -> f32 {
        self.usage.get(class.0 as usize).map_or(1.0, |u| f32::from_bits(u.load(Ordering::Relaxed)))
    }

    pub(crate) fn mark_source(&self, key: BlockKey, tier: Tier) {
        self.sources[key.shard() as usize].lock().insert(key, tier);
    }

    pub(crate) fn clear_source(&self, key: BlockKey) {
        self.sources[key.shard() as usize].lock().remove(&key);
    }

    fn source_of(&self, key: BlockKey) -> Option<Tier> {
        self.sources[key.shard() as usize].lock().get(&key).copied()
    }

    /// Allocates every host page and registers the pool for fixed-buffer I/O.
    pub fn populate(&self) {
        if let Err(err) = self.try_populate() {
            warn!(error = %format_args!("{err:#}"), "host pool population failed");
        }
    }

    pub(crate) fn try_populate(&self) -> Result<()> {
        self.host.try_populate()?;
        self.offer_fixed_buffers();
        Ok(())
    }

    fn offer_fixed_buffers(&self) {
        let io = &self.cfg.io;
        if io.fixed_buffers && self.host.bytes() as u64 <= io.fixed_buffer_max_bytes {
            self.disks.set_fixed_regions(self.host.fixed_regions());
        }
    }

    // ---- sessions ----------------------------------------------------------

    pub fn open_session(&self, role: Role, client_name: String, numa: Option<u16>, transport: Transport) -> (Arc<Session>, crossbeam_channel::Receiver<Out>) {
        let (out, rx) = Outbox::new();
        let id = SessionId(self.next_session.fetch_add(1, Ordering::Relaxed));
        let s = Arc::new(Session::new(id, role, client_name, numa, transport, out));
        self.sessions.write().insert(id, s.clone());
        (s, rx)
    }

    pub fn session(&self, id: SessionId) -> Option<Arc<Session>> {
        self.sessions.read().get(&id).cloned()
    }

    pub fn hello_reply(&self, s: &Session) -> HelloReply {
        let pool = matches!(s.role, Role::Scheduler | Role::Worker).then(|| PoolInfo {
            epoch: self.epoch,
            schema_fp: self.schema.fingerprint,
            header_bytes: HEADER_BYTES as u32,
            classes: self.host.slot_classes(),
        });
        HelloReply {
            proto_major: PROTO_MAJOR,
            proto_minor: PROTO_MINOR,
            server: ServerKind::Daemon,
            server_name: format!("kvpool-node {}", env!("CARGO_PKG_VERSION")),
            node: self.cfg.node_name.clone(),
            session: s.id,
            pool,
            limits: self.cfg.limits,
            active: false,
        }
    }

    /// Releases everything a closed connection held.
    pub fn close_session(&self, s: &Session) {
        s.out.close();
        self.telemetry.detach(s.id);
        let (leases, reservations, subs) = {
            let mut st = s.state.lock();
            st.notify_leases.clear();
            (std::mem::take(&mut st.leases), std::mem::take(&mut st.reservations), std::mem::take(&mut st.subscriptions))
        };
        for (l, w) in leases {
            self.waiters.remove(WaitId::Lease(s.id, l), &w.keys);
        }
        for q in self.waiters.queries_matching(|q| q.session == s.id) {
            if let Some(w) = self.waiters.remove_query(q) {
                self.waiters.remove(WaitId::Query(q), &w.keys);
            }
        }
        self.index.close_session(s.id, self.now_ms());
        if let Some(r) = self.remote() {
            for sub in subs {
                r.unsubscribe(sub);
            }
            r.close_session(s.id);
        }
        self.sessions.write().remove(&s.id);
        let freed: Vec<BlockKey> = reservations.into_values().flat_map(|r| r.keys).collect();
        self.resolve(&freed, &[]);
    }

    pub(crate) fn push_event(&self, session: SessionId, ev: SessionEvent) {
        let Some(s) = self.session(session) else { return };
        let name = event_name(&ev);
        if s.out.event(ev).is_ok() {
            self.metrics.events_sent.add(name, 1);
        }
    }

    // ---- batches -----------------------------------------------------------

    pub fn batch(self: &Arc<Self>, s: &Arc<Session>, b: Batch) -> Result<BatchReply, WireError> {
        let started = Instant::now();
        if b.ops.len() > self.cfg.limits.max_batch_ops as usize {
            return Err(WireError::bad_request(format!("{} ops exceed the limit of {}", b.ops.len(), self.cfg.limits.max_batch_ops)));
        }
        let stale = b.epoch.is_some_and(|e| e != self.epoch);
        let mut results = Vec::with_capacity(b.ops.len());
        for op in b.ops {
            let name = op_name(&op);
            self.metrics.requests.add(name, 1);
            let r = if stale { Err(WireError::EpochChanged { current: self.epoch }) } else { self.op(s, op) };
            results.push(match r {
                Ok(r) => r,
                Err(e) => {
                    self.metrics.op_errors.add(vec![("op", name.into()), ("code", error_code(&e).into())], 1);
                    OpResult::Error(e)
                }
            });
        }
        self.metrics.batch_seconds.observe_duration(started.elapsed());
        Ok(BatchReply { results })
    }

    fn op(self: &Arc<Self>, s: &Arc<Session>, op: Op) -> Result<OpResult, WireError> {
        let now = self.now_ms();
        match op {
            Op::Query { group, keys, prefetch, notify } => self.query(s, group, &keys, prefetch, notify),
            Op::Acquire { group, lease, keys, ttl_ms, notify } => {
                self.class_for(group)?;
                self.check_keys(keys.len())?;
                let grant = self.index.acquire(s.id, lease, &keys, ttl_ms, now)?;
                let view = self.lease_view(lease, &grant, now);
                if notify && grant.pinned() > 0 {
                    s.state.lock().notify_leases.insert(lease);
                    if grant.pending > 0 {
                        self.watch_lease(s, lease, keys[..grant.pinned() as usize].to_vec(), &grant);
                    }
                }
                Ok(OpResult::Lease(view))
            }
            Op::LeaseState { lease } => {
                let grant = self.index.lease(s.id, lease, now)?;
                Ok(OpResult::Lease(self.lease_view(lease, &grant, now)))
            }
            Op::Extend { lease, ttl_ms } => {
                self.index.extend_lease(s.id, lease, ttl_ms, now)?;
                Ok(OpResult::Ok)
            }
            Op::Release { lease, from } => {
                let r = self.index.release(s.id, lease, from, now);
                if from == 0 || r.is_err() {
                    self.unwatch_lease(s, lease);
                    s.state.lock().notify_leases.remove(&lease);
                }
                match r {
                    // Ending a lease is idempotent: one that expired (its
                    // `lease_lost{expired}` was pushed) or is already gone
                    // has nothing left to release. Clients end leases they
                    // gave up on (late grants, lost leases) this way.
                    Err(IndexError::Expired | IndexError::Gone) if from == 0 => Ok(OpResult::Ok),
                    r => r.map(|_| OpResult::Ok).map_err(Into::into),
                }
            }
            Op::Reserve { group, reservation, keys, parents, ttl_ms } => {
                let class = self.class_for(group)?;
                self.check_keys(keys.len())?;
                if parents.len() != keys.len() {
                    return Err(WireError::bad_request("parents must be parallel to keys"));
                }
                let blocks: Vec<(BlockKey, BlockKey)> = keys.iter().copied().zip(parents.iter().copied()).collect();
                let slots = self.index.reserve(s.id, reservation, class, &blocks, s.numa, ttl_ms, now)?;
                let mut view = ReservedView { reservation, epoch: self.epoch, slots: Vec::with_capacity(slots.len()), present: 0, full: 0 };
                for r in &slots {
                    view.slots.push(match r {
                        ReserveSlot::Reserved(slot) => Some(slot.slot),
                        ReserveSlot::Present => {
                            view.present += 1;
                            None
                        }
                        ReserveSlot::Full => {
                            view.full += 1;
                            None
                        }
                    });
                }
                s.state.lock().reservations.insert(reservation, Reservation { class, keys: keys.into_inner() });
                Ok(OpResult::Reserved(view))
            }
            Op::Commit { reservation, ok, failed } => self.commit(s, reservation, ok, &failed),
            Op::Touch { group, keys } => {
                self.class_for(group)?;
                self.check_keys(keys.len())?;
                self.index.touch(&keys, now);
                Ok(OpResult::Ok)
            }
            Op::PinPrefix { group, keys, ttl_ms } => {
                self.class_for(group)?;
                self.check_keys(keys.len())?;
                Ok(OpResult::Pinned { count: self.index.pin_prefix(&keys, ttl_ms, now) as u32 })
            }
            Op::RegisterReplica { spec } => {
                if s.role != Role::Scheduler {
                    return Err(WireError::bad_request("only scheduler sessions register replicas"));
                }
                let name = spec.name.clone();
                let generation = self.telemetry.register(s.id, spec)?;
                s.state.lock().replica = Some(name);
                Ok(OpResult::Registered { generation })
            }
            Op::ReportLoad { report } => {
                self.telemetry.report_load(s.id, report)?;
                Ok(OpResult::Ok)
            }
            Op::GpuEvents { events } => {
                let name = s.state.lock().replica.clone();
                self.telemetry.gpu_events(s.id, events, name)?;
                Ok(OpResult::Ok)
            }
            Op::Ping => Ok(OpResult::Pong),
        }
    }

    fn lease_view(&self, lease: LeaseId, g: &LeaseGrant, now: NowMs) -> LeaseView {
        LeaseView {
            lease,
            epoch: self.epoch,
            ready: g.ready.len() as u32,
            pending: g.pending,
            slots: g.ready.iter().map(|r| r.slot).collect(),
            expires_in_ms: g.expires_at.saturating_sub(now).min(u32::MAX as u64) as u32,
        }
    }

    fn query(self: &Arc<Self>, s: &Session, group: u32, keys: &[BlockKey], prefetch: bool, notify: u64) -> Result<OpResult, WireError> {
        let class = self.class_for(group)?;
        self.check_keys(keys.len())?;
        let now = self.now_ms();
        let mut pres = self.index.scan(keys);
        let ready = pres.iter().take_while(|p| matches!(p, Presence::HostReady(_))).count();
        let mut promoted = HashSet::new();
        let (mut eta_ms, mut busy_retry_ms) = (0, 0);
        if prefetch && ready < pres.len() {
            let (window, cands) = self.disk_window(keys, &pres, ready);
            if !cands.is_empty() {
                let p = self.promote_run(&keys[ready..window], &cands, self.host_usage(class), s.numa, now);
                eta_ms = self.promotion_eta(p.keys.len());
                busy_retry_ms = p.busy_retry_ms;
                promoted.extend(p.keys);
            }
        }
        let mut tiers = TierCounts { host: ready as u32, ..Default::default() };
        // `pres` describes `keys[base..]`. Other sessions, gathers and peers
        // start fills of the same keys concurrently: a key found absent (or
        // on disk) and then refused because someone else began filling it
        // in between is pending all the same, so the walk rescans from where
        // it stopped and goes on over fills it finds there.
        let (mut base, mut j) = (0, ready);
        let mut rescans = 0;
        loop {
            while j < base + pres.len() {
                let tier = match pres[j - base] {
                    Presence::HostReady(_) => Tier::Host,
                    Presence::HostFilling => self.source_of(keys[j]).unwrap_or(Tier::Host),
                    Presence::Disk { .. } if promoted.contains(&keys[j]) => Tier::Disk,
                    Presence::Disk { .. } => break,
                };
                match tier {
                    Tier::Disk => tiers.disk += 1,
                    Tier::Remote => tiers.remote += 1,
                    _ => tiers.host += 1,
                }
                j += 1;
            }
            if !prefetch || j == keys.len() || busy_retry_ms > 0 {
                break;
            }
            if j == base + pres.len() {
                if let Some(p) = self.pull_run(class, keys, None, j, s.numa, PullOrigin::Query) {
                    tiers.remote += p.started;
                    j += p.started as usize;
                    if p.started > 0 {
                        eta_ms = eta_ms.max(p.eta_ms);
                    }
                    busy_retry_ms = p.busy_retry_ms;
                    if busy_retry_ms > 0 || j == keys.len() {
                        break;
                    }
                }
            }
            if rescans == MAX_QUERY_RESCANS {
                break;
            }
            rescans += 1;
            let tail = self.index.scan(&keys[j..]);
            if !matches!(tail.first(), Some(Presence::HostReady(_) | Presence::HostFilling)) {
                break;
            }
            (base, pres) = (j, tail);
        }
        let pending = (j - ready) as u32;
        let prefix = PrefixState { ready: ready as u32, pending, eta_ms: if pending > 0 { eta_ms } else { 0 }, tiers, busy_retry_ms };
        if busy_retry_ms > 0 {
            self.metrics.query_busy.fetch_add(1, Ordering::Relaxed);
        }
        if notify != 0 && pending > 0 {
            self.watch_query(s.id, notify, keys[..j].to_vec(), now);
        }
        Ok(OpResult::Prefix(prefix))
    }

    /// From `from`, the end of the run promotions may cover (the first
    /// absent key or disk copy on an offline device) and its disk-only keys.
    fn disk_window(&self, keys: &[BlockKey], pres: &[Presence], from: usize) -> (usize, Vec<BlockKey>) {
        let mut cands = Vec::new();
        for (i, p) in pres.iter().enumerate().skip(from) {
            if let Presence::Disk { dev } = p {
                if !self.dev_up(*dev) {
                    return (i, cands);
                }
                cands.push(keys[i]);
            }
        }
        (pres.len(), cands)
    }

    /// Admits (at host pool usage `usage`) and starts promotions of the
    /// leading `cands` within `window`; returns the keys now promoting and,
    /// when the in-flight budget refused some the policy admitted, when to
    /// try again.
    fn promote_run(self: &Arc<Self>, window: &[BlockKey], cands: &[BlockKey], usage: f32, numa: Option<u16>, now: NowMs) -> Promoted {
        let adm = self.promote.admit(cands, usage);
        let granted = adm.granted;
        if granted < cands.len() {
            self.metrics.promotions.add("rejected", (cands.len() - granted) as u64);
        }
        let busy_retry_ms = if adm.over_budget > 0 { self.promotion_eta(self.promote.in_flight()).clamp(5, 1_000) } else { 0 };
        if granted == 0 {
            return Promoted { keys: Vec::new(), busy_retry_ms };
        }
        let promos = self.index.begin_promotions(window, numa, granted, now);
        if promos.len() < granted {
            self.promote.budget.give(granted - promos.len());
        }
        let keys = promos.iter().map(|p| p.key).collect();
        self.start_promotions(promos);
        Promoted { keys, busy_retry_ms }
    }

    /// See [`LocalPool::promote_for_peer`]. A peer's keys carry no group,
    /// so admission uses the fullest class's host usage.
    pub(crate) fn promote_for_peer(self: &Arc<Self>, keys: &[BlockKey]) -> PeerPromotion {
        if keys.is_empty() || self.is_shut_down() {
            return PeerPromotion::default();
        }
        let now = self.now_ms();
        let pres = self.index.scan(keys);
        let (window, cands) = self.disk_window(keys, &pres, 0);
        let mut promoted = HashSet::new();
        if !cands.is_empty() {
            let usage = self.plans.iter().map(|p| self.host_usage(p.id)).fold(0.0, f32::max);
            promoted.extend(self.promote_run(&keys[..window], &cands, usage, None, now).keys);
        }
        let filling = pres
            .iter()
            .zip(keys)
            .take(window)
            .take_while(|(p, k)| match p {
                Presence::HostReady(_) | Presence::HostFilling => true,
                Presence::Disk { .. } => promoted.contains(*k),
            })
            .count();
        PeerPromotion { filling: filling as u32, eta_ms: self.promotion_eta(filling) }
    }

    fn promotion_eta(&self, blocks: usize) -> u32 {
        if blocks == 0 {
            return 0;
        }
        let x = self.xfer_promote.snapshot();
        let bw = if x.busy_us > 10_000 { x.bytes as f64 / (x.busy_us as f64 / 1e6) } else { DEFAULT_DISK_BYTES_PER_SEC * self.disks.devices_up().max(1) as f64 };
        let bytes = blocks as f64 * self.plans.first().map_or(0, |p| p.slot_bytes) as f64;
        (bytes / bw.max(1.0) * 1e3).ceil() as u32 + 1
    }

    /// Pulls the run a peer holds from `keys[from..]`; `None` when no peer
    /// holds `keys[from]`. `parents` defaults to the chain order.
    fn pull_run(&self, class: ClassId, keys: &[BlockKey], parents: Option<&[BlockKey]>, from: usize, numa: Option<u16>, origin: PullOrigin) -> Option<Pulled> {
        let remote = self.remote()?;
        let run = remote.locate(keys, from)?;
        if run.from != from || run.to <= run.from || run.to > keys.len() {
            return None;
        }
        let parent = |i: usize| parents.map_or(if i == 0 { BlockKey::NONE } else { keys[i - 1] }, |p| p[i]);
        let blocks: Vec<(BlockKey, BlockKey)> = (run.from..run.to).map(|i| (keys[i], parent(i))).collect();
        Some(self.start_pull(remote, class, run.addr, blocks, numa, origin))
    }

    fn start_pull(&self, remote: &Arc<dyn RemotePlane>, class: ClassId, addr: String, blocks: Vec<(BlockKey, BlockKey)>, numa: Option<u16>, origin: PullOrigin) -> Pulled {
        for b in &blocks {
            self.mark_source(b.0, Tier::Remote);
        }
        let keys: Vec<BlockKey> = blocks.iter().map(|b| b.0).collect();
        let (out, n) = match remote.start_pull(PullRequest { class, addr, blocks, numa, origin }) {
            Ok(st) => {
                let n = (st.started as usize).min(keys.len());
                (Pulled { started: n as u32, eta_ms: st.eta_ms, busy_retry_ms: st.busy_retry_ms, refused: false }, n)
            }
            Err(WireError::Busy { retry_after_ms }) => (Pulled { busy_retry_ms: retry_after_ms.max(1), refused: true, ..Default::default() }, 0),
            Err(_) => (Pulled { refused: true, ..Default::default() }, 0),
        };
        // Keys not started here may be filling for someone else (a fill this
        // pull lost to); their mark belongs to that fill, which clears it.
        let rest = self.index.scan(&keys[n..]);
        for (i, &k) in keys[n..].iter().enumerate() {
            if !matches!(rest.get(i), Some(Presence::HostFilling)) {
                self.clear_source(k);
            }
        }
        out
    }

    fn commit(&self, s: &Session, reservation: kvpool_core::ReservationId, ok: bool, failed: &[u32]) -> Result<OpResult, WireError> {
        let now = self.now_ms();
        let info = s.state.lock().reservations.remove(&reservation);
        if !ok {
            let r = self.index.abort_reservation(s.id, reservation);
            if let Some(info) = &info {
                self.resolve(&info.keys, &[]);
            }
            r?;
            return Ok(OpResult::Committed { published: 0 });
        }
        let ticket = match self.index.take_reservation(s.id, reservation, now) {
            Ok(t) => t,
            Err(e) => {
                if let Some(info) = &info {
                    self.resolve(&info.keys, &[]);
                }
                return Err(e.into());
            }
        };
        let positions: HashMap<BlockKey, u32> = info.as_ref().map(|i| i.keys.iter().enumerate().map(|(p, k)| (*k, p as u32)).collect()).unwrap_or_default();
        let failed: HashSet<u32> = failed.iter().copied().collect();
        let mut oks = Vec::with_capacity(ticket.items.len());
        for item in &ticket.items {
            let good = positions.get(&item.key).is_none_or(|p| !failed.contains(p)) && self.seal_slot(item.slot, item.key, item.parent);
            oks.push(good);
        }
        let keys: Vec<BlockKey> = ticket.items.iter().map(|i| i.key).collect();
        let out = self.index.publish(ticket, &oks, now);
        self.resolve(&keys, &out.waiters);
        if !out.published.is_empty() {
            self.wb_wake.notify();
        }
        Ok(OpResult::Committed { published: out.published.len() as u32 })
    }

    /// Checksums a reserved slot the session filled and writes its header.
    fn seal_slot(&self, slot: SlotRef, key: BlockKey, parent: BlockKey) -> bool {
        let Some(c) = self.host.class(slot.class) else { return false };
        // SAFETY: the commit ticket owns the slot exclusively until publish.
        let Some(buf) = (unsafe { self.host.slot_mut(slot.class, slot.slot) }) else { return false };
        seal(buf, self.schema.fingerprint, key, parent, slot.generation, c.data_bytes as usize);
        true
    }

    // ---- waiters and events -------------------------------------------------

    fn watch_lease(&self, s: &Session, lease: LeaseId, keys: Vec<BlockKey>, g: &LeaseGrant) {
        let ready = g.ready.len();
        let w = Arc::new(LeaseWatch { keys, last: Mutex::new((ready as u32, g.pending)), gate: EvalGate::default() });
        self.waiters.add(WaitId::Lease(s.id, lease), &w.keys[ready..]);
        s.state.lock().leases.insert(lease, w);
        // A fill may have finished between the grant and the registration.
        self.eval_lease(s.id, lease);
    }

    fn unwatch_lease(&self, s: &Session, lease: LeaseId) {
        let w = s.state.lock().leases.remove(&lease);
        if let Some(w) = w {
            self.waiters.remove(WaitId::Lease(s.id, lease), &w.keys);
        }
    }

    fn eval_lease(&self, sid: SessionId, lease: LeaseId) {
        let Some(s) = self.session(sid) else { return };
        let Some(w) = s.lease_watch(lease) else { return };
        w.gate.run(|| {
            let now = self.now_ms();
            match self.index.lease(sid, lease, now) {
                Ok(g) => {
                    let cur = (g.ready.len() as u32, g.pending);
                    let changed = {
                        let mut last = w.last.lock();
                        std::mem::replace(&mut *last, cur) != cur
                    };
                    if changed {
                        self.push_event(sid, SessionEvent::LeaseUpdate(self.lease_view(lease, &g, now)));
                    }
                    if g.pending == 0 {
                        self.unwatch_lease(&s, lease);
                        return false;
                    }
                    true
                }
                Err(e) => {
                    let notify = s.state.lock().notify_leases.remove(&lease);
                    if e == IndexError::Expired && notify {
                        self.push_event(sid, SessionEvent::LeaseLost { lease, error: WireError::Expired });
                    }
                    self.unwatch_lease(&s, lease);
                    false
                }
            }
        });
    }

    fn watch_query(&self, session: SessionId, notify: u64, keys: Vec<BlockKey>, now: NowMs) {
        let q = QueryWait { session, notify, keys, deadline: now + self.cfg.query_notify_timeout_ms as u64, gate: EvalGate::default(), fired: AtomicBool::new(false) };
        let (id, q) = self.waiters.add_query(q);
        self.waiters.add(WaitId::Query(id), &q.keys);
        self.eval_query(id);
    }

    fn eval_query(&self, id: u64) {
        let Some(q) = self.waiters.query(id) else { return };
        q.gate.run(|| {
            let pres = self.index.scan(&q.keys);
            let filling = pres.iter().any(|p| matches!(p, Presence::HostFilling));
            if filling && self.now_ms() < q.deadline {
                return true;
            }
            if !q.fired.swap(true, Ordering::AcqRel) {
                let ready = pres.iter().take_while(|p| matches!(p, Presence::HostReady(_))).count();
                let held = pres.iter().skip(ready).take_while(|p| matches!(p, Presence::HostReady(_) | Presence::HostFilling)).count();
                let tiers = TierCounts { host: (ready + held) as u32, ..Default::default() };
                let prefix = PrefixState { ready: ready as u32, pending: held as u32, eta_ms: 0, tiers, busy_retry_ms: 0 };
                self.push_event(q.session, SessionEvent::QueryReady { notify: q.notify, prefix });
            }
            if self.waiters.remove_query(id).is_some() {
                self.waiters.remove(WaitId::Query(id), &q.keys);
            }
            false
        });
    }

    /// Re-evaluates the watchers of `keys` (fills finished, reservations
    /// published or freed) and the given leases.
    pub(crate) fn resolve(&self, keys: &[BlockKey], leases: &[(SessionId, LeaseId)]) {
        let mut ids = self.waiters.on(keys);
        ids.extend(leases.iter().map(|&(s, l)| WaitId::Lease(s, l)));
        for id in ids {
            match id {
                WaitId::Lease(s, l) => self.eval_lease(s, l),
                WaitId::Query(q) => self.eval_query(q),
            }
        }
    }

    pub(crate) fn fills_done(&self, outcomes: Vec<(BlockKey, FillOutcome)>) {
        let keys: Vec<BlockKey> = outcomes.iter().map(|o| o.0).collect();
        for &k in &keys {
            self.clear_source(k);
        }
        let leases: Vec<(SessionId, LeaseId)> = outcomes.into_iter().flat_map(|o| o.1.waiters).collect();
        if !keys.is_empty() {
            self.wb_wake.notify();
        }
        self.resolve(&keys, &leases);
    }

    fn tick(&self) {
        self.sync_devices();
        let now = self.now_ms();
        let rep = self.index.tick(now);
        self.metrics.lease_expired.fetch_add(rep.expired_leases.len() as u64, Ordering::Relaxed);
        self.metrics.reservation_expired.fetch_add(rep.expired_reservations.len() as u64, Ordering::Relaxed);
        for (sid, lease) in rep.expired_leases {
            if let Some(s) = self.session(sid) {
                if s.lease_watch(lease).is_some() {
                    self.unwatch_lease(&s, lease);
                }
                if s.state.lock().notify_leases.remove(&lease) {
                    self.push_event(sid, SessionEvent::LeaseLost { lease, error: WireError::Expired });
                }
            }
        }
        for (sid, rid) in rep.expired_reservations {
            if let Some(s) = self.session(sid) {
                let info = s.state.lock().reservations.remove(&rid);
                self.push_event(sid, SessionEvent::ReservationLost { reservation: rid, error: WireError::Expired });
                if let Some(info) = info {
                    self.resolve(&info.keys, &[]);
                }
            }
        }
        for id in self.waiters.queries_matching(|q| q.deadline <= now) {
            self.eval_query(id);
        }
    }

    pub(crate) fn refresh_stats(&self) {
        let st = self.index.stats();
        for c in &st.classes {
            if let Some(u) = self.usage.get(c.class.0 as usize) {
                let v = c.host_used as f32 / c.host_capacity.max(1) as f32;
                u.store(v.to_bits(), Ordering::Relaxed);
            }
        }
        *self.stats.lock() = Arc::new(st);
    }

    // ---- router requests ----------------------------------------------------

    pub fn gather(self: &Arc<Self>, g: Gather) -> Result<Gathered, WireError> {
        let class = self.class_for(g.group)?;
        self.check_keys(g.keys.len())?;
        if g.parents.len() != g.keys.len() {
            return Err(WireError::bad_request("parents must be parallel to keys"));
        }
        let now = self.now_ms();
        let mut out = Gathered::default();
        if g.promote {
            let pres = self.index.scan(&g.keys);
            let (window, cands) = self.disk_window(&g.keys, &pres, 0);
            if !cands.is_empty() {
                let started = self.promote_run(&g.keys[..window], &cands, self.host_usage(class), None, now).keys;
                out.promoting = started.len() as u32;
                out.rejected += (cands.len() - started.len()) as u32;
            }
        }
        for src in &g.sources {
            let (from, to) = (src.from as usize, src.to as usize);
            if from >= to || to > g.keys.len() {
                return Err(WireError::bad_request(format!("source range {from}..{to} is outside the keys")));
            }
            let n = (to - from) as u32;
            let Some(remote) = self.remote() else {
                out.rejected += n;
                continue;
            };
            let blocks = (from..to).map(|i| (g.keys[i], g.parents[i])).collect();
            let p = self.start_pull(remote, class, src.addr.clone(), blocks, None, PullOrigin::Gather);
            out.pulling += p.started;
            if p.refused || p.busy_retry_ms > 0 {
                out.rejected += n - p.started;
            }
        }
        Ok(out)
    }

    /// Asks the session that registered `replica` for a GPU snapshot.
    pub fn gpu_resync(&self, replica: &kvpool_core::ReplicaName) -> Result<(), WireError> {
        let sid = self.telemetry.session_of(replica).ok_or(WireError::Gone)?;
        let s = self.session(sid).ok_or(WireError::Gone)?;
        s.out.event(SessionEvent::GpuResyncRequested).map_err(|_| WireError::Gone)?;
        self.metrics.events_sent.add("gpu_resync_requested", 1);
        Ok(())
    }

    // ---- statistics -----------------------------------------------------------

    fn local_node_stats(&self) -> NodeStats {
        let st = self.stats.lock().clone();
        NodeStats {
            node: self.cfg.node_name.clone(),
            epoch: self.epoch,
            at_ms: unix_ms(),
            classes: st
                .classes
                .iter()
                .map(|c| ClassUsage {
                    class: c.class,
                    host_slots: c.host_capacity,
                    host_free: c.host_capacity.saturating_sub(c.host_used),
                    disk_slots: c.disk_capacity,
                    disk_free: c.disk_capacity.saturating_sub(c.disk_used),
                })
                .collect(),
            promote: self.xfer_promote.snapshot(),
            writeback: self.xfer_writeback.snapshot(),
            devices_up: self.disks.devices_up(),
            devices_total: self.disks.len() as u32,
            ..Default::default()
        }
    }

    pub fn metric_set(&self) -> MetricSet {
        let st = self.index.stats();
        let m = &self.metrics;
        let mut s = MetricSet::default();
        let l = |k: &'static str, v: String| (k, v);
        s.gauge(
            "kvpool_daemon_info",
            "Daemon build and pool identity",
            &[l("version", env!("CARGO_PKG_VERSION").into()), l("epoch", self.epoch.0.to_string()), l("schema", self.schema.name.clone())],
            1.0,
        );
        s.gauge("kvpool_daemon_host_populate_seconds", "Elapsed time to populate the host pool", &[], self.host.populate_seconds());
        for (numa, bytes) in admission::numa_free_bytes() {
            s.gauge("kvpool_daemon_numa_free_bytes", "Free memory on the NUMA node from sysfs", &[l("numa", numa.to_string())], bytes as f64);
        }
        let headroom = "kvpool_daemon_admission_headroom_bytes";
        let headroom_help = "Available memory minus startup admission requirement";
        if self.cfg.admission.mode == AdmissionMode::Off {
            s.gauge(headroom, headroom_help, &[], 0.0);
        }
        for (scope, bytes) in &self.admission_headroom {
            s.gauge(headroom, headroom_help, &[l("scope", scope.clone())], *bytes as f64);
        }
        for p in &self.plans {
            for part in &p.host {
                s.gauge("kvpool_daemon_host_slots", "Host slot capacity", &[l("class", p.id.to_string()), l("numa", part.numa.to_string())], part.nslots as f64);
            }
        }
        for c in &st.classes {
            let class = c.class.to_string();
            for &(numa, used, _) in &c.host_numa {
                s.gauge("kvpool_daemon_host_used_slots", "Host slots in use", &[l("class", class.clone()), l("numa", numa.to_string())], used as f64);
            }
            s.gauge("kvpool_daemon_host_filling_slots", "Host slots being filled", &[l("class", class.clone())], c.host_filling as f64);
            s.gauge("kvpool_daemon_host_pinned_slots", "Host slots pinned by leases", &[l("class", class.clone())], c.host_pinned as f64);
            s.gauge("kvpool_daemon_host_protected_slots", "Host slots in the protected LRU segment", &[l("class", class.clone())], c.host_protected as f64);
            s.gauge("kvpool_daemon_retired_slots", "Host slots retired after a failed RDMA release", &[l("class", class.clone())], c.retired_slots as f64);
            s.gauge("kvpool_daemon_quarantined_slots", "Host slots of abandoned reservations in quarantine", &[l("class", class.clone())], c.quarantined_slots as f64);
            for d in &c.disks {
                s.gauge("kvpool_daemon_disk_used_slots", "Disk slots in use", &[l("class", class.clone()), l("dev", d.dev.to_string())], d.used as f64);
            }
            let ev = "Copies evicted";
            for (tier, e) in [("host", c.evicted_host), ("disk", c.evicted_disk)] {
                s.counter("kvpool_daemon_evictions_total", ev, &[l("class", class.clone()), l("tier", tier.into()), l("kind", "copy".into())], e.copies as f64);
                s.counter("kvpool_daemon_evictions_total", ev, &[l("class", class.clone()), l("tier", tier.into()), l("kind", "last_copy".into())], e.last_copies as f64);
            }
        }
        for d in self.disks.devices() {
            let dev = d.dev().to_string();
            for p in &self.plans {
                s.gauge("kvpool_daemon_disk_slots", "Disk slot capacity", &[l("class", p.id.to_string()), l("dev", dev.clone())], d.nslots(p.id) as f64);
            }
            s.gauge("kvpool_daemon_disk_device_up", "Disk device online", &[l("dev", dev.clone())], if d.is_up() { 1.0 } else { 0.0 });
            let (r, w) = d.errors();
            s.counter("kvpool_daemon_disk_io_errors_total", "Disk I/O errors", &[l("dev", dev.clone()), l("op", "read".into())], r as f64);
            s.counter("kvpool_daemon_disk_io_errors_total", "Disk I/O errors", &[l("dev", dev), l("op", "write".into())], w as f64);
        }
        s.gauge("kvpool_daemon_blocks_held", "Blocks held", &[], st.held as f64);
        s.counter("kvpool_daemon_subtree_reclaimed_total", "Descendants reclaimed with a damaged or lost block", &[], st.subtree_reclaimed as f64);
        s.counter("kvpool_daemon_writeback_candidates_total", "Write-back candidates offered to admission", &[], m.writeback_candidates.load(Ordering::Relaxed) as f64);
        s.counters("kvpool_daemon_writeback_admitted_total", "Write-back admissions", &m.writeback_admitted);
        s.counters("kvpool_daemon_writeback_blocks_total", "Write-backs finished", &m.writeback_blocks);
        s.counter("kvpool_daemon_writeback_bytes_total", "Write-back bytes", &[], m.writeback_bytes.load(Ordering::Relaxed) as f64);
        s.gauge("kvpool_daemon_writeback_backlog", "Host-ready blocks without a disk copy", &[], st.writeback_backlog as f64);
        s.counters("kvpool_daemon_promotions_total", "Promotions", &m.promotions);
        s.histogram("kvpool_daemon_promotion_seconds", "Promotion latency", &[], &m.promotion_seconds);
        s.counter("kvpool_daemon_promote_bytes_total", "Promoted bytes", &[], m.promote_bytes.load(Ordering::Relaxed) as f64);
        s.counter("kvpool_daemon_shard_lock_wait_seconds_total", "Index shard lock wait", &[], st.lock_wait_ns as f64 / 1e9);
        s.gauge("kvpool_daemon_leases", "Live leases", &[], st.leases as f64);
        s.counter("kvpool_daemon_lease_expired_total", "Leases reaped at TTL", &[], m.lease_expired.load(Ordering::Relaxed) as f64);
        s.counter("kvpool_daemon_query_busy_total", "Prefetching queries whose fills the budget cut (busy_retry_ms)", &[], m.query_busy.load(Ordering::Relaxed) as f64);
        s.gauge("kvpool_daemon_reservations", "Live reservations", &[], st.reservations as f64);
        s.counter("kvpool_daemon_reservation_expired_total", "Reservations expired", &[], m.reservation_expired.load(Ordering::Relaxed) as f64);
        s.gauge("kvpool_daemon_soft_pins", "Soft-pinned blocks", &[], st.soft_pins as f64);
        let mut roles = [0u64; 6];
        for sess in self.sessions.read().values() {
            roles[ROLES.iter().position(|r| *r == role_name(sess.role)).unwrap_or(0)] += 1;
        }
        for (r, n) in ROLES.iter().zip(roles) {
            s.gauge("kvpool_daemon_sessions", "Connections", &[l("role", r.to_string())], n as f64);
        }
        s.counters("kvpool_daemon_requests_total", "Requests and batch ops", &m.requests);
        for (labels, v) in m.op_errors.snapshot() {
            let labels: Vec<(&str, String)> = labels.into_iter().collect();
            s.counter("kvpool_daemon_op_errors_total", "Op errors", &labels, v as f64);
        }
        s.histogram("kvpool_daemon_batch_seconds", "Batch processing time", &[], &m.batch_seconds);
        s.counters("kvpool_daemon_events_sent_total", "Session events", &m.events_sent);
        let (attached, detached) = self.telemetry.counts();
        s.gauge("kvpool_daemon_replicas", "Registered replicas", &[l("state", "attached".into())], attached as f64);
        s.gauge("kvpool_daemon_replicas", "Registered replicas", &[l("state", "detached".into())], detached as f64);
        if let Some(r) = self.remote() {
            let n = r.net_stats();
            s.gauge("kvpool_daemon_rails_up", "RDMA rails online", &[], n.rails_up as f64);
            s.gauge("kvpool_daemon_peers_up", "Peers reachable", &[], n.peers_up as f64);
            match self.net_metrics.get() {
                Some(m) => {
                    for (name, v) in m() {
                        s.raw(&name, v);
                    }
                }
                None => {
                    s.counter("kvpool_daemon_rdma_granted_bytes_total", "Bytes granted to peer reads", &[], n.granted_bytes as f64);
                    s.counter("kvpool_daemon_rdma_read_bytes_total", "Bytes peers reported read", &[], n.read_bytes as f64);
                    s.gauge("kvpool_daemon_directory_entries", "Peer directory entries", &[], n.directory_entries as f64);
                }
            }
        }
        s
    }

    pub fn stats_reply(&self) -> StatsReply {
        let mut info = std::collections::BTreeMap::new();
        info.insert("version".into(), env!("CARGO_PKG_VERSION").into());
        info.insert("node".into(), self.cfg.node_name.clone());
        info.insert("epoch".into(), self.epoch.0.to_string());
        info.insert("schema".into(), self.schema.name.clone());
        info.insert("schema_fingerprint".into(), format!("{:#x}", self.schema.fingerprint));
        info.insert("huge_page".into(), self.host.huge_page().unwrap_or(kvpool_core::PAGE).to_string());
        StatsReply { counters: self.metric_set().stats_map(), info }
    }

    pub fn render_metrics(&self) -> String {
        self.metric_set().render(&[("node", self.cfg.node_name.clone())])
    }
}

fn tick_loop(weak: Weak<Node>) {
    let mut n = 0u32;
    loop {
        std::thread::sleep(TICK);
        let Some(node) = weak.upgrade() else { return };
        if node.is_shut_down() {
            return;
        }
        node.tick();
        n += 1;
        if n % STATS_EVERY == 0 {
            node.refresh_stats();
        }
    }
}

/// [`LocalPool`] for the network plane. It holds the shared parts directly
/// and the node only weakly, so the network plane never keeps the node
/// alive.
pub struct LocalView {
    node: Weak<Node>,
    name: String,
    epoch: PoolEpoch,
    schema: Schema,
    index: Arc<dyn BlockIndex>,
    host: Arc<HostPool>,
    geometry: Vec<(ClassId, u64, u64)>,
    group_class: HashMap<u32, ClassId>,
    fills: Arc<Budget>,
    telemetry: Arc<Telemetry>,
    start: Instant,
}

struct FillGrant {
    budget: Arc<Budget>,
    blocks: usize,
}

impl FillPermit for FillGrant {
    fn blocks(&self) -> usize {
        self.blocks
    }

    fn shrink(&mut self, n: usize) {
        let n = n.min(self.blocks);
        self.blocks -= n;
        self.budget.give(n);
    }
}

impl Drop for FillGrant {
    fn drop(&mut self) {
        self.budget.give(self.blocks);
    }
}

impl LocalPool for LocalView {
    fn node_name(&self) -> &str {
        &self.name
    }

    fn epoch(&self) -> PoolEpoch {
        self.epoch
    }

    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn index(&self) -> &Arc<dyn BlockIndex> {
        &self.index
    }

    fn class_of_group(&self, group: u32) -> Option<ClassId> {
        self.group_class.get(&group).copied()
    }

    fn class_geometry(&self, class: ClassId) -> Option<(u64, u64)> {
        self.geometry.iter().find(|g| g.0 == class).map(|g| (g.1, g.2))
    }

    fn host_segments(&self) -> Vec<HostSegment> {
        self.host.host_segments()
    }

    /// Null for a slot outside the pool.
    fn slot_ptr(&self, slot: SlotRef) -> *mut u8 {
        self.host.slot_ptr(slot).unwrap_or(std::ptr::null_mut())
    }

    fn verify_slot(&self, slot: SlotRef, key: BlockKey) -> Option<BlockKey> {
        let (_, data_bytes) = self.class_geometry(slot.class)?;
        // SAFETY: the caller owns the slot's fill; nobody else writes it.
        let buf = unsafe { self.host.slot(slot.class, slot.slot)? };
        let h = verify(buf, &Expect { fingerprint: self.schema.fingerprint, key, data_bytes: data_bytes as usize, generation: None, check_data: true })?;
        Some(h.parent)
    }

    fn admit_fill(&self, blocks: usize) -> Option<Box<dyn FillPermit>> {
        let blocks = self.fills.take_up_to(blocks);
        (blocks > 0).then(|| Box::new(FillGrant { budget: self.fills.clone(), blocks }) as Box<dyn FillPermit>)
    }

    fn fills_done(&self, outcomes: Vec<(BlockKey, FillOutcome)>) {
        if let Some(n) = self.node.upgrade() {
            n.fills_done(outcomes);
        }
    }

    fn promote_for_peer(&self, keys: &[BlockKey]) -> PeerPromotion {
        self.node.upgrade().map_or_else(PeerPromotion::default, |n| n.promote_for_peer(keys))
    }

    fn telemetry(&self) -> Arc<dyn TelemetrySource> {
        self.telemetry.clone()
    }

    fn now_ms(&self) -> NowMs {
        self.start.elapsed().as_millis() as u64 + 1
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
    }
}
