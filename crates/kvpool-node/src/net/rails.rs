//! Rail workers: one per RDMA device. Each rail registers the whole host
//! pool once at start-up, loads a peer's metadata once per connection, and
//! runs one submit/completion thread, so concurrent pulls share the rail
//! without multiplying polling threads.
//!
//! A transfer error, a timeout or a submit failure fails only the job it
//! belongs to; the puller then stops using that rail for that peer and
//! stripes over the others. A request without proof that DMA has stopped
//! is leaked, and the job reports
//! [`RailResult::Poisoned`] so its destination slots are never reused, and
//! the rail is taken out of service for good. Nothing aborts the daemon: a
//! rail whose device cannot be opened or registered at start-up is a
//! [`DeadRail`], out of service from the start, while the others run.
//!
//! Each rail keeps an estimate of its bandwidth and the bytes queued on it,
//! from which pullers size the deadline of a request: a stuck rail is
//! detected in a few times the expected transfer time, not at a fixed
//! fraction of the read lease.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Context;
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, TryRecvError};
use parking_lot::{MappedRwLockReadGuard, Mutex, RwLock, RwLockReadGuard};
use tracing::{debug, error, info, warn};

use super::stats::with_labels;
use crate::iface::{HostSegment, LocalPool};

/// A peer agent as known to one rail backend (for NIXL the remote agent
/// name returned by loading its metadata).
pub type RemoteId = Arc<str>;

/// One read of `len` bytes at `remote` (an address registered by the peer)
/// into `local` (an address registered by this rail).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadOp {
    pub remote: u64,
    pub local: u64,
    pub len: u64,
}

/// A transport bound to one device.
pub trait RailBackend: Send + Sync {
    fn device(&self) -> &str;

    /// Registers host memory for remote reads and as a read destination.
    ///
    /// # Safety
    /// The region must stay mapped until it is deregistered or the backend
    /// has been dropped.
    unsafe fn register(&self, base: *mut u8, len: usize) -> anyhow::Result<()>;

    /// Deregisters a previously registered host region.
    ///
    /// # Safety
    /// The region must match one registration, stay mapped during the call,
    /// and no local transfer may still use it.
    unsafe fn deregister(&self, _base: *mut u8, _len: usize) -> anyhow::Result<()> {
        anyhow::bail!("rail {} does not support explicit deregistration", self.device())
    }

    /// Metadata a peer loads to read this rail's registered memory.
    fn metadata(&self) -> anyhow::Result<Vec<u8>>;

    /// Loads a peer rail's metadata. Loading the same agent again is
    /// reference counted; each `connect` is paired with one `disconnect`.
    fn connect(&self, metadata: &[u8]) -> anyhow::Result<RemoteId>;

    fn disconnect(&self, remote: &RemoteId);

    /// Posts the reads as one request.
    ///
    /// # Safety
    /// Local destinations must be registered memory owned exclusively by the
    /// caller, and the remote sources must stay registered on the peer,
    /// until the returned request has been released.
    /// Return [`UnprovenDma`] if an error can leave any operation in flight.
    unsafe fn post(&self, remote: &RemoteId, ops: &[ReadOp]) -> anyhow::Result<Box<dyn Xfer>>;
}

/// An in-flight request.
pub trait Xfer: Send {
    /// `Ok(true)` once complete, `Ok(false)` while in flight.
    /// An error with uncertain DMA state must be reported as [`UnprovenDma`].
    fn poll(&mut self) -> anyhow::Result<bool>;
    /// Releases the request, cancelling it if still active. An error means
    /// the backend cannot guarantee the DMA has stopped; the implementation
    /// must then leak whatever the DMA may still touch.
    fn release(self: Box<Self>) -> anyhow::Result<()>;
}

/// The backend cannot prove that every operation in the request is quiescent.
#[derive(Debug, thiserror::Error)]
#[error("DMA may still be active: {0}")]
pub struct UnprovenDma(pub String);

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RailResult {
    Done,
    /// The request failed or timed out and was released cleanly.
    Failed(String),
    /// The destinations may still be written by the transport.
    Poisoned(String),
}

pub(crate) struct RailJob {
    pub remote: RemoteId,
    pub ops: Vec<ReadOp>,
    pub deadline: Instant,
    /// Receives `(tag, result)` once the request has been released.
    pub done: Sender<(usize, RailResult)>,
    pub tag: usize,
}

#[derive(Default)]
pub(crate) struct RailCounters {
    pub bytes: AtomicU64,
    pub ops: AtomicU64,
    pub failures: AtomicU64,
    /// Bytes of jobs submitted and not finished yet.
    pub queued_bytes: AtomicU64,
    /// Measured bandwidth (EWMA over finished requests, bytes per ms; 0
    /// until the first one).
    pub bytes_per_ms: AtomicU64,
}

/// Bandwidth assumed for a rail before its first request finished.
const PRIOR_BYTES_PER_MS: u64 = 1_000_000;
/// A request may take this many times its expected time...
const TIMEOUT_FACTOR: u64 = 4;
/// ...plus this much, and never less than the floor.
const TIMEOUT_SLACK_MS: u64 = 10;
const TIMEOUT_FLOOR_MS: u64 = 50;

/// A rail that failed to come up; every job on it fails at once.
pub(crate) struct DeadRail {
    pub device: String,
}

impl RailBackend for DeadRail {
    fn device(&self) -> &str {
        &self.device
    }

    unsafe fn register(&self, _base: *mut u8, _len: usize) -> anyhow::Result<()> {
        Ok(())
    }

    fn metadata(&self) -> anyhow::Result<Vec<u8>> {
        Ok(Vec::new())
    }

    fn connect(&self, _metadata: &[u8]) -> anyhow::Result<RemoteId> {
        anyhow::bail!("rail {} did not come up", self.device)
    }

    fn disconnect(&self, _remote: &RemoteId) {}

    unsafe fn post(&self, _remote: &RemoteId, _ops: &[ReadOp]) -> anyhow::Result<Box<dyn Xfer>> {
        anyhow::bail!("rail {} did not come up", self.device)
    }
}

pub(crate) struct Rail {
    pub index: usize,
    device: String,
    backend: RwLock<Option<Box<dyn RailBackend>>>,
    local: Arc<dyn LocalPool>,
    jobs: Mutex<Option<Sender<RailJob>>>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    poisoned: AtomicBool,
    pub counters: RailCounters,
    segments: Vec<HostSegment>,
    registration_time: Duration,
    registration: Mutex<RegistrationProgress>,
    shutdown: Mutex<Option<RailShutdown>>,
}

struct RegistrationProgress {
    registered_bytes: u64,
    deregistered_segments: usize,
    deregistration_time: Option<Duration>,
}

struct RailShutdown {
    deadline: Option<Instant>,
    _done: Sender<()>,
}

pub(crate) struct RailRegistration {
    pub backend: Box<dyn RailBackend>,
    local: Arc<dyn LocalPool>,
    pub dead: bool,
    segments: Vec<HostSegment>,
    time: Duration,
}

impl RailRegistration {
    pub fn new(backend: Box<dyn RailBackend>, local: Arc<dyn LocalPool>, dead: bool) -> Self {
        Self { backend, local, dead, segments: Vec::new(), time: Duration::ZERO }
    }

    pub fn register(&mut self, segments: &[HostSegment]) -> anyhow::Result<()> {
        let start = Instant::now();
        let result = segments.iter().try_for_each(|seg| {
            // SAFETY: this registration owns the pool through backend drop.
            unsafe { self.backend.register(seg.base, seg.len) }
                .with_context(|| format!("register class {} segment at slot {} on {}", seg.class, seg.first_slot, self.backend.device()))?;
            self.segments.push(*seg);
            Ok(())
        });
        self.time = start.elapsed();
        result
    }

}

impl Rail {
    fn spawn(self: &Arc<Self>, jobs: Receiver<RailJob>) -> std::io::Result<std::thread::JoinHandle<()>> {
        #[cfg(test)]
        if self.device.starts_with("loopback") && super::loopback::faults(self.local.node_name(), self.index).fail_worker_start.load(Ordering::Relaxed) {
            return Err(std::io::Error::other("injected rail worker spawn failure"));
        }
        let worker = self.clone();
        std::thread::Builder::new().name(format!("kvpool-rail-{}", self.index)).spawn(move || serve(worker, jobs))
    }

    pub fn up(&self) -> bool {
        !self.poisoned.load(Ordering::Acquire) && self.jobs.lock().is_some()
    }

    /// When a request of `bytes` submitted now should have finished: the
    /// bytes queued ahead of it plus its own at the rail's bandwidth,
    /// times a margin, within [floor, `cap`].
    pub fn deadline(&self, bytes: u64, cap: Instant) -> Instant {
        let bw = match self.counters.bytes_per_ms.load(Ordering::Relaxed) {
            0 => PRIOR_BYTES_PER_MS,
            b => b,
        };
        let ahead = self.counters.queued_bytes.load(Ordering::Relaxed);
        let ms = ((ahead + bytes) / bw.max(1)).saturating_mul(TIMEOUT_FACTOR).saturating_add(TIMEOUT_SLACK_MS).max(TIMEOUT_FLOOR_MS);
        (Instant::now() + Duration::from_millis(ms)).min(cap)
    }

    pub fn device(&self) -> &str {
        &self.device
    }

    pub fn backend(&self) -> Option<MappedRwLockReadGuard<'_, dyn RailBackend>> {
        RwLockReadGuard::try_map(self.backend.read(), |b| b.as_deref()).ok()
    }

    pub fn disconnect(&self, id: &RemoteId) {
        if let Some(backend) = self.backend().filter(|_| !self.poisoned.load(Ordering::Acquire)) {
            backend.disconnect(id);
        }
    }

    pub fn export_registration_metrics(&self, labels: &str, out: &mut Vec<(String, f64)>) {
        let p = self.registration.lock();
        out.push((with_labels("kvpool_daemon_rail_registered_bytes", labels), p.registered_bytes as f64));
        out.push((with_labels("kvpool_daemon_rail_registration_seconds", labels), self.registration_time.as_secs_f64()));
        out.push((with_labels("kvpool_daemon_rail_deregistration_seconds", labels), p.deregistration_time.unwrap_or_default().as_secs_f64()));
    }

    fn log_deregistration_progress(&self) {
        let p = self.registration.lock();
        if !self.segments.is_empty() && !self.poisoned.load(Ordering::Acquire) && p.deregistration_time.is_none() {
            let total_bytes: u64 = self.segments.iter().map(|s| s.len as u64).sum();
            let deregistered = p.deregistered_segments;
            let gib = (total_bytes - p.registered_bytes) as f64 / (1u64 << 30) as f64;
            drop(p);
            info!(index = self.index, rail = self.device(), deregistered, segments = self.segments.len(), gib, "deregistering host pool");
        }
    }

    fn teardown(&self, deadline: Option<Instant>) {
        let Some(backend) = self.backend.write().take() else { return };
        if self.poisoned.load(Ordering::Acquire) {
            warn!(index = self.index, rail = self.device(), "skipping host pool deregistration on poisoned rail");
            // The transport can still access the registrations and pool.
            std::mem::forget(backend);
            std::mem::forget(self.local.clone());
            return;
        }
        if !self.segments.is_empty() {
            let start = Instant::now();
            let mut failed = 0;
            self.log_deregistration_progress();
            for (i, seg) in self.segments.iter().enumerate() {
                if deadline.is_some_and(|t| Instant::now() >= t) {
                    break;
                }
                // SAFETY: serve drained all requests, and local owns these
                // exact registered segments through backend teardown.
                match unsafe { backend.deregister(seg.base, seg.len) } {
                    Ok(()) => {
                        let mut p = self.registration.lock();
                        p.registered_bytes -= seg.len as u64;
                        p.deregistered_segments += 1;
                    }
                    Err(e) => {
                        failed += 1;
                        error!(index = self.index, rail = self.device(), segment = i, error = %format!("{e:#}"), "host pool segment deregistration failed");
                    }
                }
            }
            let time = start.elapsed();
            let deregistered = {
                let mut p = self.registration.lock();
                p.deregistration_time = Some(time);
                p.deregistered_segments
            };
            info!(index = self.index, rail = self.device(), deregistered, failed, segments = self.segments.len(), secs = time.as_secs_f64(), "host pool deregistration finished");
        }
        // Include agent teardown in the wait budget: the backend can still
        // have registrations to release after an error or deadline.
        drop(backend);
    }
}

/// Every rail of this node, in configuration order. Rail `i` pairs with the
/// peer's rail `i`.
pub(crate) struct RailSet {
    rails: Vec<Arc<Rail>>,
}

impl RailSet {
    /// Starts a worker per backend; rails marked `dead` are out of service
    /// from the start.
    pub fn start(backends: Vec<RailRegistration>, queue_depth: usize) -> anyhow::Result<RailSet> {
        let mut receivers = Vec::new();
        let mut set = RailSet { rails: Vec::with_capacity(backends.len()) };
        for (index, RailRegistration { backend, local, dead, segments, time }) in backends.into_iter().enumerate() {
            let jobs = if dead {
                None
            } else {
                let (tx, rx) = crossbeam_channel::bounded(queue_depth.max(1));
                receivers.push((index, rx));
                Some(tx)
            };
            let registered_bytes = segments.iter().map(|s| s.len as u64).sum();
            set.rails.push(Arc::new(Rail {
                index,
                device: backend.device().to_string(),
                backend: RwLock::new(Some(backend)),
                local,
                jobs: Mutex::new(jobs),
                thread: Mutex::new(None),
                poisoned: AtomicBool::new(false),
                counters: RailCounters::default(),
                segments,
                registration_time: time,
                registration: Mutex::new(RegistrationProgress { registered_bytes, deregistered_segments: 0, deregistration_time: None }),
                shutdown: Mutex::new(None),
            }));
        }
        for (index, rx) in receivers {
            let rail = &set.rails[index];
            match rail.spawn(rx) {
                Ok(handle) => *rail.thread.lock() = Some(handle),
                Err(e) => {
                    set.shutdown(None);
                    return Err(e).with_context(|| format!("start rail worker {index}"));
                }
            }
        }
        for rail in &set.rails {
            if !rail.up() {
                rail.teardown(None);
            }
        }
        Ok(set)
    }

    pub fn len(&self) -> usize {
        self.rails.len()
    }

    pub fn get(&self, i: usize) -> Option<&Arc<Rail>> {
        self.rails.get(i)
    }

    pub fn iter(&self) -> impl Iterator<Item = &Arc<Rail>> {
        self.rails.iter()
    }

    pub fn up_count(&self) -> usize {
        self.rails.iter().filter(|r| r.up()).count()
    }

    /// Queues a job on rail `i`, waiting while its queue is full. A rail out
    /// of service answers the job at once with `Failed`.
    pub fn submit(&self, i: usize, job: RailJob) {
        let rail = &self.rails[i];
        let tx = rail.jobs.lock().clone();
        match tx {
            Some(tx) if !rail.poisoned.load(Ordering::Acquire) => {
                let bytes: u64 = job.ops.iter().map(|o| o.len).sum();
                rail.counters.queued_bytes.fetch_add(bytes, Ordering::Relaxed);
                if let Err(e) = tx.send(job) {
                    rail.counters.queued_bytes.fetch_sub(bytes, Ordering::Relaxed);
                    let job = e.into_inner();
                    let _ = job.done.send((job.tag, RailResult::Failed(format!("rail {} stopped", rail.device()))));
                }
            }
            _ => {
                let _ = job.done.send((job.tag, RailResult::Failed(format!("rail {} is out of service", rail.device()))));
            }
        }
    }

    /// Closes the job queues. Each worker drains its rail before deregistering
    /// its segments. Returns the number of workers still running at the deadline.
    pub fn shutdown(&self, timeout: Option<Duration>) -> usize {
        const PROGRESS_INTERVAL: Duration = Duration::from_secs(5);
        let start = Instant::now();
        let deadline = timeout.map(|t| start + t);
        let (done, finished) = crossbeam_channel::bounded(0);
        for r in &self.rails {
            if r.thread.lock().is_some() {
                *r.shutdown.lock() = Some(RailShutdown { deadline, _done: done.clone() });
            }
        }
        drop(done);
        for r in &self.rails {
            r.jobs.lock().take();
        }
        for r in &self.rails {
            if r.thread.lock().is_none() {
                r.teardown(deadline);
            }
        }
        let mut next_progress = start + PROGRESS_INTERVAL;
        let timed_out = loop {
            match finished.recv_deadline(deadline.map_or(next_progress, |t| t.min(next_progress))) {
                Ok(()) | Err(RecvTimeoutError::Disconnected) => break false,
                Err(RecvTimeoutError::Timeout) if deadline.is_some_and(|t| Instant::now() >= t) => break true,
                Err(RecvTimeoutError::Timeout) => {
                    for r in &self.rails {
                        r.log_deregistration_progress();
                    }
                    next_progress = Instant::now() + PROGRESS_INTERVAL;
                }
            }
        };
        let mut remaining = 0;
        for r in &self.rails {
            if let Some(h) = r.thread.lock().take() {
                if timed_out && !h.is_finished() {
                    remaining += 1;
                } else {
                    let _ = h.join();
                }
            }
        }
        if remaining > 0 {
            warn!(timeout_ms = timeout.unwrap_or_default().as_millis() as u64, remaining, "host pool deregistration timed out; proceeding with shutdown");
        }
        remaining
    }
}

struct Active {
    xfer: Box<dyn Xfer>,
    deadline: Instant,
    started: Instant,
    bytes: u64,
    done: Sender<(usize, RailResult)>,
    tag: usize,
}

fn serve(rail: Arc<Rail>, jobs: Receiver<RailJob>) {
    let mut active: Vec<Active> = Vec::new();
    let mut open = true;
    while open || !active.is_empty() {
        let first = if active.is_empty() {
            jobs.recv().map_err(|_| RecvTimeoutError::Disconnected)
        } else if open {
            jobs.recv_timeout(Duration::from_micros(50))
        } else {
            std::thread::sleep(Duration::from_micros(50));
            Err(RecvTimeoutError::Timeout)
        };
        let mut next = match first {
            Ok(job) => Some(job),
            Err(RecvTimeoutError::Disconnected) => {
                open = false;
                None
            }
            Err(RecvTimeoutError::Timeout) => None,
        };
        loop {
            if let Some(job) = next.take() {
                start(&rail, job, &mut active);
            }
            match jobs.try_recv() {
                Ok(job) => next = Some(job),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    open = false;
                    break;
                }
            }
        }
        let mut i = 0;
        while i < active.len() {
            let result = match active[i].xfer.poll() {
                Ok(false) if Instant::now() < active[i].deadline => {
                    i += 1;
                    continue;
                }
                Ok(false) => Err(anyhow::anyhow!("RDMA read on {} timed out", rail.device())),
                Ok(true) => Ok(()),
                Err(e) => Err(e.context(format!("RDMA read on {} failed", rail.device()))),
            };
            let a = active.swap_remove(i);
            finish(&rail, a, result);
        }
    }
    let shutdown = rail.shutdown.lock().take();
    if let Some(shutdown) = shutdown {
        rail.teardown(shutdown.deadline);
    }
}

fn start(rail: &Rail, job: RailJob, active: &mut Vec<Active>) {
    let bytes = job.ops.iter().map(|o| o.len).sum();
    if rail.poisoned.load(Ordering::Acquire) {
        rail.counters.queued_bytes.fetch_sub(bytes, Ordering::Relaxed);
        let _ = job.done.send((job.tag, RailResult::Failed(format!("rail {} is out of service", rail.device()))));
        return;
    }
    if Instant::now() >= job.deadline {
        rail.counters.queued_bytes.fetch_sub(bytes, Ordering::Relaxed);
        let _ = job.done.send((job.tag, RailResult::Failed(format!("RDMA read on {} expired in the queue", rail.device()))));
        return;
    }
    // SAFETY: the puller keeps the destination fills and the source read
    // lease until the completion for this job is sent, which happens only
    // after the request has been released.
    let backend = rail.backend().expect("worker owns its backend until teardown");
    match unsafe { backend.post(&job.remote, &job.ops) } {
        Ok(xfer) => active.push(Active { xfer, deadline: job.deadline, started: Instant::now(), bytes, done: job.done, tag: job.tag }),
        Err(e) => {
            rail.counters.queued_bytes.fetch_sub(bytes, Ordering::Relaxed);
            let error = format!("post on {}: {e:#}", rail.device());
            let result = if e.is::<UnprovenDma>() { poison(rail, error) } else {
                rail.counters.failures.fetch_add(1, Ordering::Relaxed);
                RailResult::Failed(error)
            };
            let _ = job.done.send((job.tag, result));
        }
    }
}

fn poison(rail: &Rail, error: String) -> RailResult {
    rail.poisoned.store(true, Ordering::Release);
    rail.counters.failures.fetch_add(1, Ordering::Relaxed);
    error!(rail = rail.device(), error, "RDMA completion unproven; rail taken out of service and its destination slots retired");
    RailResult::Poisoned(error)
}

fn finish(rail: &Rail, a: Active, result: anyhow::Result<()>) {
    rail.counters.queued_bytes.fetch_sub(a.bytes, Ordering::Relaxed);
    let took_ms = a.started.elapsed().as_secs_f64() * 1e3;
    let released = a.xfer.release();
    let outcome = match (result, released) {
        (_, Err(e)) => poison(rail, format!("release on {}: {e:#}", rail.device())),
        (Err(e), Ok(())) if e.is::<UnprovenDma>() => poison(rail, format!("read on {}: {e:#}", rail.device())),
        (Ok(()), Ok(())) => {
            rail.counters.bytes.fetch_add(a.bytes, Ordering::Relaxed);
            rail.counters.ops.fetch_add(1, Ordering::Relaxed);
            // Small requests say little about bandwidth (fixed costs).
            if a.bytes >= 1 << 20 {
                let sample = (a.bytes as f64 / took_ms.max(0.001)) as u64;
                let _ = rail.counters.bytes_per_ms.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |old| Some(if old == 0 { sample } else { old / 4 * 3 + sample / 4 }.max(1)));
            }
            RailResult::Done
        }
        (Err(e), Ok(())) => {
            rail.counters.failures.fetch_add(1, Ordering::Relaxed);
            debug!(rail = rail.device(), error = %format!("{e:#}"), "RDMA read failed");
            RailResult::Failed(format!("{e:#}"))
        }
    };
    let _ = a.done.send((a.tag, outcome));
}
