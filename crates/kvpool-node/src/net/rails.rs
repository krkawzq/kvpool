//! Rail workers: one per RDMA device. Each rail registers the whole host
//! pool once at start-up, loads a peer's metadata once per connection, and
//! runs one submit/completion thread, so concurrent pulls share the rail
//! without multiplying polling threads.
//!
//! A transfer error, a timeout or a submit failure fails only the job it
//! belongs to; the puller then stops using that rail for that peer and
//! stripes over the others. A release failure leaves the DMA state of the
//! request unknown: the request is leaked, the job reports
//! [`RailResult::Poisoned`] so its destination slots are never reused, and
//! the rail is taken out of service for good. Nothing aborts the daemon.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, TryRecvError};
use parking_lot::Mutex;
use tracing::{debug, error};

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
    /// The region must stay mapped until the backend has been dropped.
    unsafe fn register(&self, base: *mut u8, len: usize) -> anyhow::Result<()>;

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
    unsafe fn post(&self, remote: &RemoteId, ops: &[ReadOp]) -> anyhow::Result<Box<dyn Xfer>>;
}

/// An in-flight request.
pub trait Xfer: Send {
    /// `Ok(true)` once complete, `Ok(false)` while in flight.
    fn poll(&mut self) -> anyhow::Result<bool>;
    /// Releases the request, cancelling it if still active. An error means
    /// the backend cannot guarantee the DMA has stopped; the implementation
    /// must then leak whatever the DMA may still touch.
    fn release(self: Box<Self>) -> anyhow::Result<()>;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RailResult {
    Done,
    /// The request failed or timed out and was released cleanly.
    Failed(String),
    /// Release failed: the destinations may still be written.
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
}

pub(crate) struct Rail {
    pub index: usize,
    pub backend: Arc<dyn RailBackend>,
    jobs: Mutex<Option<Sender<RailJob>>>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    poisoned: AtomicBool,
    pub counters: RailCounters,
}

impl Rail {
    pub fn up(&self) -> bool {
        !self.poisoned.load(Ordering::Acquire) && self.jobs.lock().is_some()
    }

    pub fn device(&self) -> &str {
        self.backend.device()
    }
}

/// Every rail of this node, in configuration order. Rail `i` pairs with the
/// peer's rail `i`.
pub(crate) struct RailSet {
    rails: Vec<Arc<Rail>>,
}

impl RailSet {
    pub fn start(backends: Vec<Arc<dyn RailBackend>>, queue_depth: usize) -> anyhow::Result<RailSet> {
        let mut rails = Vec::with_capacity(backends.len());
        for (index, backend) in backends.into_iter().enumerate() {
            let (tx, rx) = crossbeam_channel::bounded(queue_depth.max(1));
            let rail = Arc::new(Rail {
                index,
                backend,
                jobs: Mutex::new(Some(tx)),
                thread: Mutex::new(None),
                poisoned: AtomicBool::new(false),
                counters: RailCounters::default(),
            });
            let worker = rail.clone();
            let handle = std::thread::Builder::new().name(format!("kvpool-rail-{index}")).spawn(move || serve(worker, rx))?;
            *rail.thread.lock() = Some(handle);
            rails.push(rail);
        }
        Ok(RailSet { rails })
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
                if let Err(e) = tx.send(job) {
                    let job = e.into_inner();
                    let _ = job.done.send((job.tag, RailResult::Failed(format!("rail {} stopped", rail.device()))));
                }
            }
            _ => {
                let _ = job.done.send((job.tag, RailResult::Failed(format!("rail {} is out of service", rail.device()))));
            }
        }
    }

    /// Stops accepting jobs, drains the ones in flight and joins the
    /// workers.
    pub fn shutdown(&self) {
        for r in &self.rails {
            r.jobs.lock().take();
        }
        for r in &self.rails {
            if let Some(h) = r.thread.lock().take() {
                let _ = h.join();
            }
        }
    }
}

struct Active {
    xfer: Box<dyn Xfer>,
    deadline: Instant,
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
                Ok(false) => Err(format!("RDMA read on {} timed out", rail.device())),
                Ok(true) => Ok(()),
                Err(e) => Err(format!("RDMA read on {} failed: {e:#}", rail.device())),
            };
            let a = active.swap_remove(i);
            finish(&rail, a, result);
        }
    }
}

fn start(rail: &Rail, job: RailJob, active: &mut Vec<Active>) {
    if rail.poisoned.load(Ordering::Acquire) {
        let _ = job.done.send((job.tag, RailResult::Failed(format!("rail {} is out of service", rail.device()))));
        return;
    }
    let bytes = job.ops.iter().map(|o| o.len).sum();
    // SAFETY: the puller keeps the destination fills and the source read
    // lease until the completion for this job is sent, which happens only
    // after the request has been released.
    match unsafe { rail.backend.post(&job.remote, &job.ops) } {
        Ok(xfer) => active.push(Active { xfer, deadline: job.deadline, bytes, done: job.done, tag: job.tag }),
        Err(e) => {
            rail.counters.failures.fetch_add(1, Ordering::Relaxed);
            let _ = job.done.send((job.tag, RailResult::Failed(format!("post on {}: {e:#}", rail.device()))));
        }
    }
}

fn finish(rail: &Rail, a: Active, result: Result<(), String>) {
    let released = a.xfer.release();
    let outcome = match (result, released) {
        (_, Err(e)) => {
            rail.poisoned.store(true, Ordering::Release);
            error!(rail = rail.device(), error = %format!("{e:#}"), "RDMA request release failed; rail taken out of service and its destination slots quarantined");
            RailResult::Poisoned(format!("release on {}: {e:#}", rail.device()))
        }
        (Ok(()), Ok(())) => {
            rail.counters.bytes.fetch_add(a.bytes, Ordering::Relaxed);
            rail.counters.ops.fetch_add(1, Ordering::Relaxed);
            RailResult::Done
        }
        (Err(e), Ok(())) => {
            rail.counters.failures.fetch_add(1, Ordering::Relaxed);
            debug!(rail = rail.device(), error = %e, "RDMA read failed");
            RailResult::Failed(e)
        }
    };
    let _ = a.done.send((a.tag, outcome));
}
