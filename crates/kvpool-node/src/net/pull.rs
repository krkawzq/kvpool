//! Pull jobs (package C2): `peer_acquire`, striped RDMA reads, `peer_release`
//! with read bytes, header verification, `finish_fill`, `fills_done`.
//!
//! `start_pull` admits the run (`admit_fill`), allocates the destination
//! fills (`begin_fills`) and queues a job; a pool of workers executes jobs.
//! Every peer has a link with a few control connections (each one a peer
//! session on the source, which holds that connection's read leases), the
//! peer's `net_hello` (epoch, slot class geometry, one loaded remote agent
//! per paired rail) and per-rail health for that peer.
//!
//! Failure scopes (B2): a key the source no longer grants, a run the source
//! refuses or whose lease expired (`intact = false`), and a slot whose
//! header does not verify fail only those keys; a rail error disables that
//! rail for this peer (with back-off) and the blocks are re-read on the
//! remaining rails; only a transport failure of the control connection
//! backs the whole peer off.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use anyhow::Context;
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, TrySendError};
use parking_lot::{Condvar, Mutex};
use tracing::{debug, info, warn};

use kvpool_core::index::{FillOutcome, SlotRef};
use kvpool_core::{BlockKey, ClassId, KeyList, LeaseId, PoolEpoch};
use kvpool_proto::peer::{NetHello, PeerAcquire, PeerClass, PeerRelease, PeerSlot};
use kvpool_proto::{DaemonRequest, DaemonResponse, WireError};

use super::conn::{kind, Conn};
use super::rails::{RailJob, RailResult, RailSet, ReadOp, RemoteId};
use super::stats::{FillResult, Histogram, NetCounters, Scope};
use crate::dir::PeerHealth;
use crate::iface::{FillPermit, LocalPool, PullOrigin, PullRequest, PullStarted};

/// Bandwidth assumed for ETAs before the first pull completes (10 GB/s).
const DEFAULT_BYTES_PER_MS: u64 = 10_000_000;
/// Threads a round's data CRC checks are spread over at most, and the
/// fewest blocks worth a thread of their own.
const VERIFY_THREADS: usize = 16;
const VERIFY_MIN_BLOCKS: usize = 16;

pub(crate) struct PullSettings {
    pub node: String,
    pub conns_per_peer: usize,
    pub lease_ttl_ms: u32,
    pub workers: usize,
    pub queue_jobs: usize,
    pub rail_backoff_ms: (u32, u32),
    /// How long a job keeps acquiring keys its source is promoting.
    pub fill_deadline_ms: u32,
    /// One pull in this many emits a `kvpool::trace` record (0: none).
    pub trace_every: u64,
}

struct Fill {
    key: BlockKey,
    parent: BlockKey,
    slot: SlotRef,
}

struct PullJob {
    addr: String,
    origin: PullOrigin,
    fills: Vec<Fill>,
    permit: Box<dyn FillPermit>,
    bytes: u64,
    slot_bytes: u64,
}

/// What happened to one block of a job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Block {
    Done(BlockKey),
    Failed(Scope),
    /// Its destination may still be written by a request whose release
    /// failed; the fill is retired (`BlockIndex::retire_fill`): waiters are
    /// told at once and the slot is never reused.
    Quarantined,
}

/// How far a job got: the next fill to acquire, every fill's fate so far,
/// and the acquire, RDMA and release durations in ms (summed over rounds).
struct Progress {
    started: Instant,
    deadline: Instant,
    from: usize,
    blocks: Vec<Block>,
    trace: (f64, f64, f64),
}

/// Longest an idle worker waits before looking at the delayed jobs again.
const IDLE_POLL: Duration = Duration::from_millis(50);

/// What the source said about the keys after a round's grant.
struct NextRound {
    granted: usize,
    promoting: u32,
    retry_after_ms: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReadState {
    Ok,
    Failed,
    Poisoned,
}

/// What a link learned from `net_hello`.
pub(crate) struct PeerInfo {
    epoch: PoolEpoch,
    classes: HashMap<ClassId, PeerClass>,
    /// Loaded remote agent per local rail (`None`: unpaired or failed).
    remote: Vec<Option<RemoteId>>,
    rails: Arc<RailSet>,
}

impl Drop for PeerInfo {
    fn drop(&mut self) {
        for (r, id) in self.remote.iter().enumerate() {
            if let (Some(id), Some(rail)) = (id, self.rails.get(r)) {
                rail.disconnect(id);
            }
        }
    }
}

impl PeerInfo {
    /// Registered address of a granted slot in the peer, if the grant is
    /// consistent with the peer's geometry and ours.
    fn remote_addr(&self, s: &PeerSlot, slot_bytes: u64) -> Option<u64> {
        let c = self.classes.get(&s.class)?;
        if c.slot_bytes != slot_bytes || s.slot >= c.nslots {
            return None;
        }
        let seg = c.segments.iter().find(|g| s.slot >= g.first_slot && s.slot - g.first_slot < g.nslots)?;
        let off = (s.slot - seg.first_slot) as u64 * slot_bytes;
        (off + slot_bytes <= seg.len).then_some(seg.addr + off)
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct RailHealth {
    failures: u32,
    backoff_ms: u32,
    until: Option<Instant>,
    /// A read to this peer succeeded on the rail: its connection is set
    /// up, so its requests get deadlines from their expected time. Until
    /// then (the transport may still be wiring up) only the lease bounds
    /// them.
    warm: bool,
}

struct Conns {
    idle: Vec<Conn>,
    open: usize,
}

pub(crate) struct PeerLink {
    pub addr: String,
    conns: Mutex<Conns>,
    returned: Condvar,
    info: Mutex<Option<Arc<PeerInfo>>>,
    rails: Mutex<Vec<RailHealth>>,
    pub bytes: AtomicU64,
    pub pull_seconds: Histogram,
}

impl PeerLink {
    fn new(addr: &str, rails: usize) -> PeerLink {
        PeerLink {
            addr: addr.to_string(),
            conns: Mutex::new(Conns { idle: Vec::new(), open: 0 }),
            returned: Condvar::new(),
            info: Mutex::new(None),
            rails: Mutex::new(vec![RailHealth::default(); rails]),
            bytes: AtomicU64::new(0),
            pull_seconds: Histogram::latency(),
        }
    }

    pub fn info(&self) -> Option<Arc<PeerInfo>> {
        self.info.lock().clone()
    }

    fn checkin(&self, c: Conn) {
        self.conns.lock().idle.push(c);
        self.returned.notify_one();
    }

    fn discard(&self) {
        let mut g = self.conns.lock();
        g.open = g.open.saturating_sub(1);
        self.returned.notify_one();
    }

    /// Forgets every idle connection and the peer's hello (after a
    /// transport failure or a restart of the peer).
    fn reset(&self) {
        {
            let mut g = self.conns.lock();
            let n = g.idle.len();
            g.idle.clear();
            g.open = g.open.saturating_sub(n);
        }
        self.returned.notify_all();
        self.info.lock().take();
    }

    /// Paired rails usable for this peer now.
    fn usable_rails(&self, info: &PeerInfo, rails: &RailSet) -> Vec<usize> {
        let now = Instant::now();
        let health = self.rails.lock();
        (0..info.remote.len())
            .filter(|&r| info.remote[r].is_some() && rails.get(r).is_some_and(|x| x.up()) && health.get(r).is_none_or(|h| h.until.is_none_or(|t| t <= now)))
            .collect()
    }

    /// Whether rail `r` is unusable for this peer right now.
    pub fn rail_disabled(&self, r: usize) -> bool {
        let now = Instant::now();
        let paired = self.info().is_some_and(|i| i.remote.get(r).is_some_and(|x| x.is_some()));
        !paired || self.rails.lock().get(r).is_some_and(|h| h.until.is_some_and(|t| t > now))
    }

    fn rail_ok(&self, r: usize) {
        if let Some(h) = self.rails.lock().get_mut(r) {
            *h = RailHealth { warm: true, ..RailHealth::default() };
        }
    }

    fn rail_warm(&self, r: usize) -> bool {
        self.rails.lock().get(r).is_some_and(|h| h.warm)
    }

    /// A new `net_hello` (new remote agents): no rail is set up yet.
    fn cool(&self) {
        for h in self.rails.lock().iter_mut() {
            h.warm = false;
        }
    }

    fn rail_failed(&self, r: usize, device: &str, backoff: (u32, u32), error: &str) {
        let mut rails = self.rails.lock();
        let Some(h) = rails.get_mut(r) else { return };
        h.backoff_ms = if h.failures == 0 { backoff.0.max(1) } else { h.backoff_ms.saturating_mul(2).min(backoff.1.max(backoff.0)) };
        h.failures += 1;
        h.until = Some(Instant::now() + Duration::from_millis(h.backoff_ms as u64));
        if h.failures == 1 {
            warn!(peer = self.addr, rail = device, error, backoff_ms = h.backoff_ms, "rail disabled for this peer; striping over the others");
        }
    }
}

pub(crate) struct Puller {
    local: Arc<dyn LocalPool>,
    rails: Arc<RailSet>,
    health: Arc<PeerHealth>,
    counters: Arc<NetCounters>,
    cfg: PullSettings,
    links: Mutex<HashMap<String, Arc<PeerLink>>>,
    tx: Mutex<Option<Sender<PullJob>>>,
    queued: AtomicUsize,
    queued_bytes: AtomicU64,
    bytes_per_ms: AtomicU64,
    next_lease: AtomicU64,
    jobs_done: AtomicU64,
    stop: AtomicBool,
    workers: Mutex<Vec<std::thread::JoinHandle<()>>>,
    /// Jobs waiting for keys their source is promoting, with the time their
    /// next round starts; any idle worker resumes them.
    delayed: Mutex<Vec<(Instant, PullJob, Progress)>>,
}

impl Puller {
    pub fn start(local: Arc<dyn LocalPool>, rails: Arc<RailSet>, health: Arc<PeerHealth>, counters: Arc<NetCounters>, cfg: PullSettings) -> anyhow::Result<Arc<Puller>> {
        let (tx, rx) = crossbeam_channel::bounded(cfg.queue_jobs.max(1));
        let workers = cfg.workers.max(1);
        let p = Arc::new(Puller {
            local,
            rails,
            health,
            counters,
            cfg,
            links: Mutex::new(HashMap::new()),
            tx: Mutex::new(Some(tx)),
            queued: AtomicUsize::new(0),
            queued_bytes: AtomicU64::new(0),
            bytes_per_ms: AtomicU64::new(DEFAULT_BYTES_PER_MS),
            next_lease: AtomicU64::new(1),
            jobs_done: AtomicU64::new(0),
            stop: AtomicBool::new(false),
            workers: Mutex::new(Vec::new()),
            delayed: Mutex::new(Vec::new()),
        });
        for i in 0..workers {
            let (me, rx): (Arc<Puller>, Receiver<PullJob>) = (p.clone(), rx.clone());
            let spawn = || std::thread::Builder::new().name(format!("kvpool-pull-{i}")).spawn(move || me.work(rx));
            #[cfg(test)]
            let spawn = || {
                if super::tests::fail_pull_spawn(p.local.node_name(), i) {
                    return Err(std::io::Error::other("injected pull worker spawn failure"));
                }
                spawn()
            };
            match spawn() {
                Ok(h) => p.workers.lock().push(h),
                Err(e) => {
                    p.shutdown();
                    return Err(e).with_context(|| format!("start pull worker {i}"));
                }
            }
        }
        Ok(p)
    }

    /// A worker: runs new jobs and resumes delayed ones when they are due
    /// (all of them at once when shutting down); exits once the queue is
    /// closed and nothing is delayed.
    fn work(&self, rx: Receiver<PullJob>) {
        loop {
            let stopping = self.stop.load(Ordering::Acquire);
            if let Some((job, progress)) = self.take_delayed(stopping) {
                self.counters.reacquires.fetch_add(1, Ordering::Relaxed);
                self.run(job, Some(progress));
                continue;
            }
            let wait = self.delayed.lock().iter().map(|d| d.0).min().map_or(IDLE_POLL, |w| w.saturating_duration_since(Instant::now()).min(IDLE_POLL));
            match rx.recv_timeout(wait) {
                Ok(job) => {
                    self.queued.fetch_sub(1, Ordering::AcqRel);
                    self.queued_bytes.fetch_sub(job.bytes, Ordering::AcqRel);
                    if self.stop.load(Ordering::Acquire) {
                        let n = job.fills.len();
                        self.finish(job, vec![Block::Failed(Scope::Run); n]);
                    } else {
                        self.run(job, None);
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    if self.delayed.lock().is_empty() {
                        return;
                    }
                    if !self.stop.load(Ordering::Acquire) {
                        std::thread::sleep(wait);
                    }
                }
            }
        }
    }

    /// A delayed job whose time has come (or any, with `all`).
    fn take_delayed(&self, all: bool) -> Option<(PullJob, Progress)> {
        let mut d = self.delayed.lock();
        let now = Instant::now();
        let i = d.iter().position(|x| all || x.0 <= now)?;
        let (_, job, progress) = d.swap_remove(i);
        Some((job, progress))
    }

    pub fn shutdown(&self) {
        self.stop.store(true, Ordering::Release);
        self.tx.lock().take();
        let workers = std::mem::take(&mut *self.workers.lock());
        for w in workers {
            let _ = w.join();
        }
        self.links.lock().clear();
    }

    pub fn links(&self) -> Vec<Arc<PeerLink>> {
        let mut v: Vec<_> = self.links.lock().values().cloned().collect();
        v.sort_by(|a, b| a.addr.cmp(&b.addr));
        v
    }

    fn link(&self, addr: &str) -> Arc<PeerLink> {
        self.links.lock().entry(addr.to_string()).or_insert_with(|| Arc::new(PeerLink::new(addr, self.rails.len()))).clone()
    }

    /// See `RemotePlane::start_pull`.
    pub fn start_pull(&self, req: PullRequest) -> Result<PullStarted, WireError> {
        if self.rails.up_count() == 0 {
            return Err(WireError::Unsupported { what: "RDMA rails".into() });
        }
        let n = req.blocks.len();
        if n == 0 {
            return Ok(PullStarted::default());
        }
        let Some((slot_bytes, _)) = self.local.class_geometry(req.class) else {
            return Err(WireError::bad_request(format!("unknown slot class {}", req.class)));
        };
        if !self.health.usable(&req.addr) || self.stop.load(Ordering::Acquire) {
            self.counters.fill(req.origin, FillResult::Rejected, n);
            return Ok(PullStarted::default());
        }
        if self.queued.load(Ordering::Acquire) >= self.cfg.queue_jobs {
            self.counters.fill(req.origin, FillResult::Rejected, n);
            return Err(WireError::Overloaded { retry_after_ms: 10 });
        }
        let Some(mut permit) = self.local.admit_fill(n) else {
            self.counters.fill(req.origin, FillResult::Rejected, n);
            return Err(WireError::Busy { retry_after_ms: self.busy_retry_ms() });
        };
        // The budget may cover only a leading part of the run; the rest is
        // refused now and left to a later query or gather.
        let admitted = permit.blocks().clamp(1, n);
        let index = self.local.index();
        let now = self.local.now_ms();
        let slots = index.begin_fills(req.class, &req.blocks[..admitted], req.numa, now)?;
        let lead = slots.iter().take_while(|s| s.is_some()).count();
        // Fills after a gap (a key another pull or promotion is filling)
        // are pulled too: giving them back would fail the fill another
        // query may already count as pending.
        let fills: Vec<Fill> = slots.iter().enumerate().filter_map(|(i, s)| s.map(|slot| Fill { key: req.blocks[i].0, parent: req.blocks[i].1, slot })).collect();
        self.counters.fill(req.origin, FillResult::Rejected, n - fills.len());
        let busy_retry_ms = if lead == admitted && admitted < n { self.busy_retry_ms() } else { 0 };
        if fills.is_empty() {
            return Ok(PullStarted { busy_retry_ms, ..Default::default() });
        }
        permit.shrink(permit.blocks() - fills.len());
        let bytes = fills.len() as u64 * slot_bytes;
        let job = PullJob { addr: req.addr, origin: req.origin, fills, permit, bytes, slot_bytes };
        let ahead = self.queued_bytes.fetch_add(bytes, Ordering::AcqRel);
        self.queued.fetch_add(1, Ordering::AcqRel);
        let sent = match self.tx.lock().as_ref() {
            Some(tx) => tx.try_send(job),
            None => Err(TrySendError::Disconnected(job)),
        };
        if let Err(e) = sent {
            self.queued.fetch_sub(1, Ordering::AcqRel);
            self.queued_bytes.fetch_sub(bytes, Ordering::AcqRel);
            let job = e.into_inner();
            self.finish_rejected(job);
            return Err(WireError::Overloaded { retry_after_ms: 10 });
        }
        let bw = self.bytes_per_ms.load(Ordering::Relaxed).max(1);
        let eta_ms = (1 + (ahead + bytes) / bw).min(u32::MAX as u64) as u32;
        Ok(PullStarted { started: lead as u32, eta_ms, busy_retry_ms })
    }

    /// When fill budget is likely to be free again: the time the queued
    /// pulls (which hold it) need at the measured bandwidth, within
    /// [5 ms, 1 s].
    fn busy_retry_ms(&self) -> u32 {
        let bw = self.bytes_per_ms.load(Ordering::Relaxed).max(1);
        (1 + self.queued_bytes.load(Ordering::Acquire) / bw).clamp(5, 1_000) as u32
    }

    /// Undoes a job that was never queued.
    fn finish_rejected(&self, job: PullJob) {
        let now = self.local.now_ms();
        let index = self.local.index();
        let outcomes: Vec<(BlockKey, FillOutcome)> = job.fills.iter().map(|f| (f.key, index.finish_fill(f.key, f.slot, f.parent, false, now))).collect();
        self.counters.fill(job.origin, FillResult::Rejected, outcomes.len());
        self.local.fills_done(outcomes);
    }

    /// Runs rounds of `job` (from `progress` when resumed) until it is done
    /// or has to wait for its source's promotions, in which case it is
    /// delayed instead of holding the worker.
    fn run(&self, job: PullJob, progress: Option<Progress>) {
        let n = job.fills.len();
        let mut p = progress.unwrap_or_else(|| {
            let now = Instant::now();
            Progress { started: now, deadline: now + Duration::from_millis(self.cfg.fill_deadline_ms as u64), from: 0, blocks: vec![Block::Failed(Scope::Run); n], trace: (0.0, 0.0, 0.0) }
        });
        let link = self.link(&job.addr);
        if !self.stop.load(Ordering::Acquire) {
            self.counters.pull_busy.enter();
            let wake = self.execute(&link, &job, &mut p);
            self.counters.pull_busy.exit();
            if let Some(wake) = wake {
                self.delayed.lock().push((wake, job, p));
                return;
            }
        }
        link.pull_seconds.observe(p.started.elapsed());
        let done = self.jobs_done.fetch_add(1, Ordering::Relaxed);
        if self.cfg.trace_every > 0 && done % self.cfg.trace_every == 0 {
            self.counters.pulls_sampled.fetch_add(1, Ordering::Relaxed);
            let rec = serde_json::json!({
                "event": "pull",
                "node": self.cfg.node,
                "peer": job.addr,
                "origin": match job.origin { PullOrigin::Query => "query", PullOrigin::Gather => "gather" },
                "blocks": job.fills.len(),
                "ok": p.blocks.iter().filter(|b| matches!(b, Block::Done(_))).count(),
                "rdma_bytes": job.bytes,
                "acquire_ms": p.trace.0,
                "rdma_ms": p.trace.1,
                "release_ms": p.trace.2,
            });
            info!(target: "kvpool::trace", "{rec}");
        }
        self.finish(job, p.blocks);
    }

    /// Finishes every fill of the job and tells C1.
    fn finish(&self, job: PullJob, blocks: Vec<Block>) {
        let index = self.local.index();
        let now = self.local.now_ms();
        let (mut ok, mut failed, mut keys, mut run) = (0usize, 0usize, 0u64, false);
        let mut outcomes = Vec::with_capacity(job.fills.len());
        for (f, b) in job.fills.iter().zip(&blocks) {
            match *b {
                Block::Done(parent) => {
                    let o = index.finish_fill(f.key, f.slot, parent, true, now);
                    if o.published {
                        ok += 1;
                    } else {
                        failed += 1;
                    }
                    outcomes.push((f.key, o));
                }
                Block::Failed(scope) => {
                    failed += 1;
                    match scope {
                        Scope::Key => keys += 1,
                        Scope::Run => run = true,
                        Scope::Rail | Scope::Peer => {}
                    }
                    outcomes.push((f.key, index.finish_fill(f.key, f.slot, f.parent, false, now)));
                }
                Block::Quarantined => {
                    failed += 1;
                    outcomes.push((f.key, index.retire_fill(f.key, f.slot, now)));
                }
            }
        }
        self.counters.fill(job.origin, FillResult::Ok, ok);
        self.counters.fill(job.origin, FillResult::Failed, failed);
        self.counters.failure(Scope::Key, keys);
        self.counters.failure(Scope::Run, run as u64);
        self.counters.pull_ops.fetch_add(1, Ordering::Relaxed);
        if failed > 0 {
            self.counters.pull_failed_ops.fetch_add(1, Ordering::Relaxed);
        }
        if !outcomes.is_empty() {
            self.local.fills_done(outcomes);
        }
        drop(job.permit);
    }

    fn peer_failed(&self, link: &PeerLink, what: &str, e: &anyhow::Error) {
        let first = self.health.usable(&link.addr);
        let d = self.health.failure(&link.addr);
        link.reset();
        self.counters.failure(Scope::Peer, 1);
        if first {
            warn!(peer = link.addr, error = %format!("{e:#}"), during = what, backoff_ms = d.as_millis() as u64, "peer unreachable; backing off");
        }
    }

    /// A control connection with the peer's hello.
    fn checkout(&self, link: &PeerLink) -> anyhow::Result<(Conn, Arc<PeerInfo>)> {
        let mut conn = {
            let mut g = link.conns.lock();
            loop {
                if let Some(c) = g.idle.pop() {
                    break Some(c);
                }
                if g.open < self.cfg.conns_per_peer.max(1) {
                    g.open += 1;
                    break None;
                }
                if self.stop.load(Ordering::Acquire) {
                    anyhow::bail!("shutting down");
                }
                link.returned.wait_for(&mut g, Duration::from_millis(100));
            }
        };
        if conn.is_none() {
            match Conn::open(&link.addr, &self.cfg.node, &format!("{}/pull", self.cfg.node), Duration::from_secs(2), Duration::from_secs(5)) {
                Ok(c) => conn = Some(c),
                Err(e) => {
                    link.discard();
                    return Err(e);
                }
            }
        }
        let mut conn = conn.unwrap();
        if let Some(info) = link.info() {
            return Ok((conn, info));
        }
        match self.hello(&mut conn) {
            Ok(info) => {
                let info = Arc::new(info);
                let info = link.info.lock().get_or_insert(info).clone();
                link.cool();
                Ok((conn, info))
            }
            Err(e) => {
                link.discard();
                Err(e)
            }
        }
    }

    fn hello(&self, conn: &mut Conn) -> anyhow::Result<PeerInfo> {
        let reply = match conn.call(&DaemonRequest::NetHello(NetHello { node: self.cfg.node.clone(), rails: self.rails.len() as u32 }))? {
            DaemonResponse::NetHello(r) => r,
            DaemonResponse::Error(e) => anyhow::bail!("net_hello refused: {e}"),
            r => anyhow::bail!("net_hello answered with {}", kind(&r)),
        };
        let mut remote = vec![None; self.rails.len()];
        for (r, md) in reply.rails.iter().enumerate().take(self.rails.len()) {
            let rail = self.rails.get(r).unwrap();
            let Some(backend) = rail.backend() else { continue };
            match backend.connect(&md.metadata) {
                Ok(id) => remote[r] = Some(id),
                Err(e) => warn!(peer = reply.node, rail = rail.device(), remote = md.device, error = %format!("{e:#}"), "cannot load the peer's rail metadata; rail unused for this peer"),
            }
        }
        info!(peer = reply.node, rails = remote.iter().filter(|r| r.is_some()).count(), epoch = %reply.epoch, "connected to peer");
        Ok(PeerInfo { epoch: reply.epoch, classes: reply.classes.into_iter().map(|c| (c.class, c)).collect(), remote, rails: self.rails.clone() })
    }

    /// Runs one round of the job's transfer, recording each block's fate and
    /// the durations in `p`. A round acquires the fills from the first one
    /// not yet granted, reads and releases what was granted. When the source
    /// reports the keys after its grant as promoting (disk-only blocks it is
    /// bringing to its host pool), returns when the next round may start
    /// (after `retry_after_ms`), as long as the job's fill deadline allows;
    /// `None` when the job is over (keys never granted fail on their own).
    fn execute(&self, link: &PeerLink, job: &PullJob, p: &mut Progress) -> Option<Instant> {
        let n = job.fills.len();
        let from = p.from;
        if !self.health.usable(&link.addr) {
            p.blocks[from..].fill(Block::Failed(Scope::Peer));
            return None;
        }
        let (conn, info) = match self.checkout(link) {
            Ok(x) => x,
            Err(e) => {
                self.peer_failed(link, "connect", &e);
                p.blocks[from..].fill(Block::Failed(Scope::Peer));
                return None;
            }
        };
        let rails = link.usable_rails(&info, &self.rails);
        if rails.is_empty() {
            link.checkin(conn);
            p.blocks[from..].fill(Block::Failed(Scope::Rail));
            return None;
        }
        let next = self.round(link, conn, &info, rails, job, from, &mut p.blocks, &mut p.trace)?;
        p.from += next.granted;
        if p.from >= n || next.promoting == 0 {
            return None;
        }
        let wake = Instant::now() + Duration::from_millis(next.retry_after_ms.max(1) as u64);
        (wake < p.deadline && !self.stop.load(Ordering::Acquire)).then_some(wake)
    }

    /// One acquire, read and release of `job.fills[from..]` on `conn`
    /// (checked in or discarded here). Sets the fate of the granted fills;
    /// `None` when the job cannot continue (refusal, transport failure,
    /// stale geometry, lease lost).
    #[allow(clippy::too_many_arguments)]
    fn round(&self, link: &PeerLink, mut conn: Conn, info: &PeerInfo, rails: Vec<usize>, job: &PullJob, from: usize, blocks: &mut [Block], trace: &mut (f64, f64, f64)) -> Option<NextRound> {
        let fills = &job.fills[from..];
        let n = fills.len();
        let lease = LeaseId(self.next_lease.fetch_add(1, Ordering::Relaxed));
        let keys = KeyList::new(fills.iter().map(|f| f.key).collect());
        let t0 = Instant::now();
        let grant = match conn.call(&DaemonRequest::PeerAcquire(PeerAcquire { lease, keys, ttl_ms: self.cfg.lease_ttl_ms })) {
            Ok(DaemonResponse::PeerGrant(g)) if g.lease == lease => g,
            Ok(DaemonResponse::Error(e)) => {
                debug!(peer = link.addr, error = %e, "peer refused a read lease");
                link.checkin(conn);
                return None;
            }
            Ok(other) => {
                link.discard();
                self.peer_failed(link, "acquire", &anyhow::anyhow!("unexpected {} reply", kind(&other)));
                blocks[from..].fill(Block::Failed(Scope::Peer));
                return None;
            }
            Err(e) => {
                link.discard();
                self.peer_failed(link, "acquire", &e);
                blocks[from..].fill(Block::Failed(Scope::Peer));
                return None;
            }
        };
        let t1 = Instant::now();
        trace.0 += ms(t0, t1);
        let mut ops = Vec::new();
        let stale = grant.epoch != info.epoch;
        if !stale {
            for (i, s) in grant.slots.iter().take(n).enumerate() {
                let Some(remote) = info.remote_addr(s, job.slot_bytes) else { break };
                ops.push(ReadOp { remote, local: self.local.slot_ptr(fills[i].slot) as u64, len: job.slot_bytes });
            }
        } else {
            // The peer restarted since its hello: its geometry is stale.
            link.info.lock().take();
        }
        // Reads must end well inside the lease, leaving time to re-read a
        // failed rail's blocks and to release; each rail's request has its
        // own, much shorter deadline from its expected transfer time.
        let ttl = Duration::from_millis(grant.ttl_ms.min(self.cfg.lease_ttl_ms).into());
        let deadlines = [t0 + ttl / 2, t0 + ttl * 3 / 4];
        // The data CRC of every block a rail read is checked on worker
        // threads as soon as that rail finishes, in parallel with the other
        // rails and with each other, while the lease still pins the source.
        let parents: Vec<OnceLock<Option<BlockKey>>> = (0..ops.len()).map(|_| OnceLock::new()).collect();
        let reads = if ops.is_empty() {
            Vec::new()
        } else {
            let chunk = ops.len().div_ceil(VERIFY_THREADS).max(VERIFY_MIN_BLOCKS);
            std::thread::scope(|scope| {
                let (local, parents) = (&self.local, &parents);
                let mut verify = |ids: &[usize]| {
                    for part in ids.chunks(chunk) {
                        let part = part.to_vec();
                        scope.spawn(move || {
                            for i in part {
                                let _ = parents[i].set(local.verify_slot(fills[i].slot, fills[i].key));
                            }
                        });
                    }
                };
                self.read_striped(link, info, rails, &ops, deadlines, &mut verify)
            })
        };
        let t2 = Instant::now();
        trace.1 += ms(t1, t2);
        let read_ok = reads.iter().filter(|r| **r == ReadState::Ok).count() as u64;
        let read_bytes = read_ok * job.slot_bytes;
        self.counters.pull_bytes.fetch_add(read_bytes, Ordering::Relaxed);
        link.bytes.fetch_add(read_bytes, Ordering::Relaxed);
        let rdma_ms = ms(t1, t2).max(0.001);
        if read_bytes > 0 {
            let sample = (read_bytes as f64 / rdma_ms) as u64;
            let old = self.bytes_per_ms.load(Ordering::Relaxed);
            self.bytes_per_ms.store((old / 5 * 4 + sample / 5).max(1), Ordering::Relaxed);
        }
        let intact = if grant.slots.is_empty() {
            link.checkin(conn);
            false
        } else {
            match conn.call(&DaemonRequest::PeerRelease(PeerRelease { lease, read_bytes })) {
                Ok(DaemonResponse::PeerReleased(r)) => {
                    link.checkin(conn);
                    self.health.success(&link.addr);
                    r.intact
                }
                Ok(DaemonResponse::Error(e)) => {
                    debug!(peer = link.addr, error = %e, "peer release refused");
                    link.checkin(conn);
                    false
                }
                Ok(other) => {
                    link.discard();
                    self.peer_failed(link, "release", &anyhow::anyhow!("unexpected {} reply", kind(&other)));
                    false
                }
                Err(e) => {
                    link.discard();
                    self.peer_failed(link, "release", &e);
                    false
                }
            }
        };
        trace.2 += ms(t2, Instant::now());
        for (i, r) in reads.iter().enumerate() {
            blocks[from + i] = match r {
                ReadState::Poisoned => Block::Quarantined,
                ReadState::Failed => Block::Failed(Scope::Rail),
                ReadState::Ok if !intact => Block::Failed(Scope::Run),
                ReadState::Ok => match parents[i].get() {
                    Some(Some(parent)) => Block::Done(*parent),
                    _ => Block::Failed(Scope::Key),
                },
            };
        }
        let all_done = reads.len() == grant.slots.len().min(n) && reads.iter().all(|r| *r == ReadState::Ok);
        if stale || (!grant.slots.is_empty() && !intact) || !all_done {
            return None;
        }
        Some(NextRound { granted: reads.len(), promoting: grant.promoting, retry_after_ms: grant.retry_after_ms })
    }

    /// Reads `ops` over `rails`, each rail a contiguous range of them (so a
    /// rail that fails cuts the run at its range, not every few blocks), by
    /// `deadlines[0]`; blocks of a rail that fails are read again once over
    /// the rails still working, by `deadlines[1]`. Each rail request has a
    /// deadline from its size and the rail's bandwidth (see
    /// `Rail::deadline`), capped by those. `verify` gets the blocks of each
    /// rail request that succeeded, as it finishes.
    fn read_striped(&self, link: &PeerLink, info: &PeerInfo, mut rails: Vec<usize>, ops: &[ReadOp], deadlines: [Instant; 2], verify: &mut dyn FnMut(&[usize])) -> Vec<ReadState> {
        let mut state = vec![ReadState::Failed; ops.len()];
        let mut pending: Vec<usize> = (0..ops.len()).collect();
        for deadline in deadlines {
            if pending.is_empty() || rails.is_empty() || Instant::now() >= deadline {
                break;
            }
            let per: Vec<Vec<usize>> = contiguous(&pending, rails.len());
            let (tx, rx) = crossbeam_channel::unbounded();
            let mut submitted = 0;
            for (slot, ids) in per.iter().enumerate() {
                if ids.is_empty() {
                    continue;
                }
                let r = rails[slot];
                let remote = info.remote[r].clone().expect("usable rails are paired");
                let job_ops: Vec<ReadOp> = ids.iter().map(|&i| ops[i]).collect();
                let bytes = job_ops.iter().map(|o| o.len).sum();
                let due = match self.rails.get(r) {
                    Some(rail) if link.rail_warm(r) => rail.deadline(bytes, deadline),
                    _ => deadline,
                };
                self.rails.submit(r, RailJob { remote, ops: job_ops, deadline: due, done: tx.clone(), tag: slot });
                submitted += 1;
            }
            drop(tx);
            let mut failed = Vec::new();
            let mut retry = Vec::new();
            for _ in 0..submitted {
                let Ok((slot, result)) = rx.recv() else { break };
                let r = rails[slot];
                match result {
                    RailResult::Done => {
                        link.rail_ok(r);
                        for &i in &per[slot] {
                            state[i] = ReadState::Ok;
                        }
                        verify(&per[slot]);
                    }
                    RailResult::Failed(e) => {
                        link.rail_failed(r, self.rails.get(r).map_or("?", |x| x.device()), self.cfg.rail_backoff_ms, &e);
                        self.counters.failure(Scope::Rail, 1);
                        failed.push(r);
                        retry.extend_from_slice(&per[slot]);
                    }
                    RailResult::Poisoned(e) => {
                        link.rail_failed(r, self.rails.get(r).map_or("?", |x| x.device()), self.cfg.rail_backoff_ms, &e);
                        self.counters.failure(Scope::Rail, 1);
                        failed.push(r);
                        for &i in &per[slot] {
                            state[i] = ReadState::Poisoned;
                        }
                    }
                }
            }
            rails.retain(|r| !failed.contains(r));
            retry.sort_unstable();
            pending = retry;
        }
        state
    }
}

/// `ids` split into `n` contiguous ranges of nearly equal length (the
/// first ones one longer), in order.
pub(crate) fn contiguous(ids: &[usize], n: usize) -> Vec<Vec<usize>> {
    let n = n.max(1);
    let (base, extra) = (ids.len() / n, ids.len() % n);
    let mut out = Vec::with_capacity(n);
    let mut at = 0;
    for k in 0..n {
        let len = base + usize::from(k < extra);
        out.push(ids[at..at + len].to_vec());
        at += len;
    }
    out
}

fn ms(a: Instant, b: Instant) -> f64 {
    b.saturating_duration_since(a).as_secs_f64() * 1e3
}
