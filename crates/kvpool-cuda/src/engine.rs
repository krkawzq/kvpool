//! The transfer engine: submission checks in the caller's thread, one driver
//! thread that owns staging and the CUDA streams, and the copy threads.
//!
//! Resources:
//! - pinned staging: `npinned` chunks, each `chunk_bytes` of data followed by
//!   a descriptor area that the copy kernel reads through the device mapping;
//! - device staging: `ndev` data chunks, then the arena for gather areas.
//!
//! Chunk life cycles (P = pinned chunk, D = device chunk):
//! - load:    P, CPU copy -> (D) H2D, wait for `after`, scatter kernel -> free P, D
//! - stage:   P, CPU copy -> H2D into the gather area -> free P
//! - scatter: P (descriptors only), wait for `after`, scatter kernel -> free P
//! - store:   P + D, wait for `after`, gather kernel, D2H -> free D, CPU copy -> free P
//!
//! Streams: per priority one H2D stream and one load-kernel stream (H2D of
//! the next chunk overlaps the scatter of the previous one), plus one gather
//! stream and one D2H stream for stores, so loads and stores use both PCIe
//! directions at once. Expedited jobs (loads, and the stages and scatters of
//! sharded loads) use the high-priority streams, take chunks first, have
//! chunks reserved for them and their CPU copies go to the copy threads'
//! expedited queue, so they never queue behind normal jobs.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, RecvTimeoutError, Sender};
use kvpool_core::{HostPoolView, PoolEpoch, Replication};

use crate::arena::Arena;
use crate::copy::{CopyPool, CopyTask};
use crate::gpu::{Event, Gpu, PinnedStaging, Stream};
use crate::memcpy::CopyKind;
use crate::numa::HostBuffer;
use crate::plan::{split_pieces, ChunkPlan, Desc, GatherGeom, PlanKind, Planner, DESC_BYTES};
use crate::prefault::{self, Prefault};
use crate::{
    shard_range, CudaError, EngineConfig, EngineStats, FailReason, GroupLayout, Histogram, JobId, JobKind, JobResult, KvLayout, LoadRequest, Priority, ScatterRequest, StageRequest, Staged,
    StagingId, StoreRequest, ZeroCopy, BANDWIDTH_BUCKETS, D2H, H2D, JOB_SECONDS_BUCKETS,
};

/// In-flight (submitted, not yet finished) jobs beyond which submissions
/// fail with `StagingExhausted`.
const MAX_INFLIGHT_JOBS: u64 = 1 << 14;
/// Smallest CPU copy task; smaller chunks are copied by one thread.
const MIN_TASK_BYTES: u64 = 256 << 10;
/// Event polling interval while device work is outstanding.
const POLL: Duration = Duration::from_micros(20);
const MIN_CHUNK: u64 = 64 << 10;
const MAX_DEV_CHUNKS: usize = 8;

/// Resolved sizes of the staging resources.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub chunk_bytes: u64,
    pub desc_bytes: u64,
    pub npinned: usize,
    pub ndev: usize,
    pub arena_bytes: u64,
    /// Pinned chunks only expedited loads may take.
    pub reserved: usize,
}

impl Geometry {
    pub fn new(cfg: &EngineConfig) -> Result<Geometry, CudaError> {
        let bad = |m: String| Err(CudaError::InvalidArgument(m));
        let chunk_bytes = cfg.chunk_bytes.max(MIN_CHUNK).next_multiple_of(4096);
        let npinned = (cfg.staging_bytes / chunk_bytes) as usize;
        if npinned < 2 {
            return bad(format!("staging_bytes {} holds fewer than two {chunk_bytes}-byte chunks", cfg.staging_bytes));
        }
        let ndev = npinned.min(MAX_DEV_CHUNKS).min((cfg.gpu_staging_bytes / chunk_bytes) as usize);
        if ndev < 2 {
            return bad(format!("gpu_staging_bytes {} holds fewer than two {chunk_bytes}-byte chunks", cfg.gpu_staging_bytes));
        }
        let desc_bytes = (chunk_bytes / 32).max(64 << 10).next_multiple_of(4096);
        let reserved = if npinned >= 4 { npinned / 4 } else { 0 };
        Ok(Geometry { chunk_bytes, desc_bytes, npinned, ndev, arena_bytes: cfg.gpu_staging_bytes - ndev as u64 * chunk_bytes, reserved })
    }

    pub fn desc_cap(&self) -> usize {
        (self.desc_bytes / DESC_BYTES) as usize
    }

    fn pinned_stride(&self) -> u64 {
        self.chunk_bytes + self.desc_bytes
    }

    /// Chunks normal jobs of one direction may hold, so the other direction
    /// always finds chunks too.
    fn direction_cap(&self) -> usize {
        ((self.npinned - self.reserved) * 3 / 4).max(1)
    }
}

pub(crate) fn validate(layout: &KvLayout, pool: &HostPoolView, tp: crate::TpRank) -> Result<(), CudaError> {
    let bad = |m: String| Err(CudaError::InvalidArgument(m));
    if tp.ranks == 0 || tp.rank >= tp.ranks {
        return bad(format!("tp rank {} out of {}", tp.rank, tp.ranks));
    }
    let mut seen = HashSet::new();
    for g in &layout.groups {
        if !seen.insert(g.group_id) {
            return bad(format!("group {} appears twice", g.group_id));
        }
        let Some(class) = pool.class_of_group(g.group_id) else {
            return bad(format!("group {}: no slot class in the pool", g.group_id));
        };
        if g.tensors.is_empty() {
            return bad(format!("group {}: no tensors", g.group_id));
        }
        if g.blocks_per_slot == 0 {
            return bad(format!("group {}: blocks_per_slot is 0", g.group_id));
        }
        for (i, t) in g.tensors.iter().enumerate() {
            if t.page_bytes == 0 || t.num_blocks == 0 || t.base_ptr == 0 {
                return bad(format!("group {} tensor {i}: empty (base {:#x}, {} blocks, {} page bytes)", g.group_id, t.base_ptr, t.num_blocks, t.page_bytes));
            }
            if t.num_blocks > 1 && t.page_offset + t.page_bytes > t.block_stride_bytes {
                return bad(format!("group {} tensor {i}: page [{}, +{}) exceeds the block stride {}", g.group_id, t.page_offset, t.page_bytes, t.block_stride_bytes));
            }
        }
        let ranks = g.replication.ranks();
        if ranks == 0 || tp.rank >= ranks {
            return bad(format!("group {}: rank {} out of the group's {ranks} ranks", g.group_id, tp.rank));
        }
        let want = match g.replication {
            Replication::Replicated { .. } => class.data_bytes,
            Replication::PerRank { ranks } => {
                if class.data_bytes % ranks as u64 != 0 {
                    return bad(format!("group {}: data bytes {} do not split into {ranks} sections", g.group_id, class.data_bytes));
                }
                class.data_bytes / ranks as u64
            }
        };
        if g.section_bytes() != want {
            return bad(format!("group {}: section is {} bytes, the slot class needs {want}", g.group_id, g.section_bytes()));
        }
        if class.data_bytes > class.slot_bytes {
            return bad(format!("group {}: data bytes {} exceed the slot size {}", g.group_id, class.data_bytes, class.slot_bytes));
        }
    }
    Ok(())
}

struct Job {
    id: JobId,
    planner: Planner,
    expedited: bool,
    after: Option<Event>,
    after_waited: bool,
    /// Pool epoch of the slots (`None` for scatter).
    epoch: Option<PoolEpoch>,
    _view: Option<Arc<HostPoolView>>,
    submitted: Instant,
    /// First device work (see `Driver::activate`).
    started: Option<Instant>,
    bytes: u64,
    error: Option<CudaError>,
    inflight: usize,
    active: bool,
    /// Stage: gather area address of this shard. Scatter: gathered buffer.
    base: u64,
    /// Stage: zero padding after the shard.
    pad: Option<(u64, u64)>,
    /// Stage: the area written. Scatter: the area to release.
    staging: Option<StagingId>,
    tail: Option<Event>,
}

impl Job {
    fn kind(&self) -> PlanKind {
        self.planner.kind()
    }

    fn loads(&self) -> bool {
        self.kind() != PlanKind::Store
    }

    /// Stream set of the job's priority: 1 expedited, 0 normal.
    fn q(&self) -> usize {
        self.expedited as usize
    }

    fn more_chunks(&self) -> bool {
        self.error.is_none() && !self.planner.done()
    }
}

/// A failed chunk issue. `queued`: device work on the chunk's staging may
/// already be queued.
struct IssueError {
    err: CudaError,
    queued: bool,
}

impl IssueError {
    fn before(err: CudaError) -> IssueError {
        IssueError { err, queued: false }
    }

    fn queued(err: CudaError) -> IssueError {
        IssueError { err, queued: true }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CState {
    Copying,
    WaitDev,
    Gpu,
    CopyBack,
}

struct Chunk {
    job: JobId,
    plan: ChunkPlan,
    dev: Option<usize>,
    state: CState,
    event: Option<Event>,
}

enum Msg {
    Submit(Box<Job>),
    CopyDone(usize),
    Remap(PoolEpoch),
    Shutdown,
}

struct Area {
    off: u64,
    len: u64,
    users: u32,
    released: bool,
}

#[derive(Default)]
struct Results {
    done: HashMap<JobId, JobResult>,
    live: HashSet<JobId>,
}

#[derive(Default)]
struct Busy {
    active: u32,
    since: Option<Instant>,
    total_us: u64,
}

impl Busy {
    fn start(&mut self, now: Instant) {
        if self.active == 0 {
            self.since = Some(now);
        }
        self.active += 1;
    }

    fn stop(&mut self, now: Instant) {
        self.active -= 1;
        if self.active == 0 {
            if let Some(s) = self.since.take() {
                self.total_us += now.duration_since(s).as_micros() as u64;
            }
        }
    }

    fn us(&self, now: Instant) -> u64 {
        self.total_us + self.since.map_or(0, |s| now.duration_since(s).as_micros() as u64)
    }
}

#[derive(Default)]
struct Counters {
    h2d_bytes: u64,
    h2d_jobs: u64,
    h2d: Busy,
    d2h_bytes: u64,
    d2h_jobs: u64,
    d2h: Busy,
    failed_jobs: u64,
    jobs_failed: [[u64; 4]; 4],
    job_seconds: [Histogram<14>; 4],
    bandwidth: [Histogram<10>; 2],
    staging_exhausted: u64,
    pinned_in_use: usize,
    dev_in_use: usize,
}

struct Shared {
    gpu: Arc<dyn Gpu>,
    layout: KvLayout,
    tp: crate::TpRank,
    geo: Geometry,
    pinned: Weak<PinnedStaging>,
    view: Mutex<Arc<HostPoolView>>,
    /// Set (under the write lock) once shutdown starts; submissions send
    /// under the read lock, so nothing is sent after the driver's last
    /// message.
    closed: RwLock<bool>,
    broken: Mutex<Option<CudaError>>,
    next_job: AtomicU64,
    next_staging: AtomicU64,
    /// Shared with the prefault thread, which backs off while it is non-zero.
    inflight: Arc<AtomicU64>,
    results: Mutex<Results>,
    cv: Condvar,
    arena: Mutex<(Arena, HashMap<StagingId, Area>)>,
    arena_base: u64,
    counters: Mutex<Counters>,
    events: Mutex<Vec<Event>>,
    tx: Sender<Msg>,
}

impl Shared {
    fn take_event(&self) -> Result<Event, CudaError> {
        if let Some(e) = self.events.lock().unwrap().pop() {
            return Ok(e);
        }
        self.gpu.event()
    }

    fn put_event(&self, e: Event) {
        self.events.lock().unwrap().push(e);
    }

    /// Records an event on the caller's stream now, so "work submitted so
    /// far" means work submitted before this call. Stream 0 is the legacy
    /// default stream, a dependency like any other.
    fn record_after(&self, stream: Option<u64>) -> Result<Option<Event>, CudaError> {
        let Some(stream) = stream else { return Ok(None) };
        let e = self.take_event()?;
        if let Err(err) = self.gpu.record(e, stream) {
            self.put_event(e);
            return Err(err);
        }
        Ok(Some(e))
    }

    fn check_open(&self) -> Result<(), CudaError> {
        if *self.closed.read().unwrap() {
            return Err(CudaError::ShutDown);
        }
        if let Some(e) = self.broken.lock().unwrap().clone() {
            return Err(e);
        }
        Ok(())
    }

    fn group(&self, id: u32) -> Result<&GroupLayout, CudaError> {
        self.layout.group(id).ok_or_else(|| CudaError::InvalidArgument(format!("unknown group {id}")))
    }

    fn check_blocks(g: &GroupLayout, blocks: &[u32], nslots: usize) -> Result<(), CudaError> {
        if blocks.len() != nslots * g.blocks_per_slot as usize {
            return Err(CudaError::InvalidArgument(format!("{} GPU blocks for {nslots} slots of {} blocks each", blocks.len(), g.blocks_per_slot)));
        }
        let limit = g.tensors.iter().map(|t| t.num_blocks).min().unwrap_or(0);
        if let Some(b) = blocks.iter().find(|&&b| b >= limit) {
            return Err(CudaError::InvalidArgument(format!("GPU block {b} out of {limit}")));
        }
        Ok(())
    }

    /// The current view, after checking the request's epoch against it.
    fn view_for(&self, epoch: PoolEpoch) -> Result<Arc<HostPoolView>, CudaError> {
        let view = self.view.lock().unwrap().clone();
        if view.epoch != epoch {
            return Err(CudaError::EpochChanged { engine: view.epoch, request: epoch });
        }
        Ok(view)
    }

    /// Host addresses of this rank's section of each slot.
    fn hosts(&self, view: &HostPoolView, g: &GroupLayout, slots: &[u32]) -> Result<Vec<u64>, CudaError> {
        let class = view.class_of_group(g.group_id).ok_or_else(|| CudaError::InvalidArgument(format!("group {}: no slot class", g.group_id)))?;
        let (off, _) = g.replication.section(class.data_bytes, self.tp.rank);
        slots.iter().map(|&s| class.slot_addr(s).map(|a| a + off).ok_or_else(|| CudaError::InvalidArgument(format!("slot {s} out of {}", class.nslots)))).collect()
    }

    fn admit(&self) -> Result<(), CudaError> {
        if self.inflight.fetch_add(1, Ordering::AcqRel) >= MAX_INFLIGHT_JOBS {
            self.inflight.fetch_sub(1, Ordering::AcqRel);
            return Err(CudaError::StagingExhausted);
        }
        Ok(())
    }

    fn submit(&self, job: Job) -> Result<JobId, CudaError> {
        let id = job.id;
        let closed = self.closed.read().unwrap();
        if *closed {
            drop(closed);
            self.drop_job(job);
            return Err(CudaError::ShutDown);
        }
        self.results.lock().unwrap().live.insert(id);
        if self.tx.send(Msg::Submit(Box::new(job))).is_err() {
            self.results.lock().unwrap().live.remove(&id);
            self.inflight.fetch_sub(1, Ordering::AcqRel);
            return Err(CudaError::ShutDown);
        }
        Ok(id)
    }

    /// Undoes the admission of a job that was never sent.
    fn drop_job(&self, job: Job) {
        self.inflight.fetch_sub(1, Ordering::AcqRel);
        if let Some(e) = job.after {
            self.put_event(e);
        }
    }

    fn new_job(&self, planner: Planner, expedited: bool, after: Option<Event>, epoch: Option<PoolEpoch>, view: Option<Arc<HostPoolView>>, bytes: u64) -> Job {
        Job {
            id: JobId(self.next_job.fetch_add(1, Ordering::Relaxed)),
            planner,
            expedited,
            after,
            after_waited: false,
            epoch,
            _view: view,
            submitted: Instant::now(),
            started: None,
            bytes,
            error: None,
            inflight: 0,
            active: false,
            base: 0,
            pad: None,
            staging: None,
            tail: None,
        }
    }

    /// Counts a refused submission.
    fn refused<T>(&self, kind: JobKind, r: Result<T, CudaError>) -> Result<T, CudaError> {
        if let Err(e) = &r {
            let mut c = self.counters.lock().unwrap();
            match FailReason::of(e) {
                Some(reason) => c.jobs_failed[kind as usize][reason as usize] += 1,
                None => c.staging_exhausted += 1,
            }
        }
        r
    }

    fn finish(&self, r: JobResult) {
        self.inflight.fetch_sub(1, Ordering::AcqRel);
        let mut res = self.results.lock().unwrap();
        res.done.insert(r.job, r);
        self.cv.notify_all();
    }

    /// Drops one user of a gather area, freeing it once released and unused.
    fn unuse_area(&self, id: StagingId, release: bool) {
        let mut a = self.arena.lock().unwrap();
        let (arena, areas) = &mut *a;
        let Some(area) = areas.get_mut(&id) else { return };
        area.users = area.users.saturating_sub(1);
        area.released |= release;
        if area.released && area.users == 0 {
            let area = areas.remove(&id).unwrap();
            arena.free(area.off, area.len);
        }
    }
}

/// The engine behind `TransferEngine`.
pub struct Engine {
    shared: Arc<Shared>,
    driver: Mutex<Option<JoinHandle<()>>>,
    prefault: Prefault,
}

impl Engine {
    pub fn new(gpu: Arc<dyn Gpu>, pool: HostPoolView, layout: KvLayout, cfg: EngineConfig, kind: CopyKind) -> Result<Engine, CudaError> {
        if layout.device != cfg.device {
            return Err(CudaError::InvalidArgument(format!("layout is for device {}, config for device {}", layout.device, cfg.device)));
        }
        if cfg.copy_threads == 0 {
            return Err(CudaError::InvalidArgument("copy_threads must be positive".into()));
        }
        if cfg.zero_copy == ZeroCopy::Force {
            return Err(CudaError::Unsupported("zero-copy host reads are not available; the engine stages through pinned memory".into()));
        }
        validate(&layout, &pool, cfg.tp)?;
        let geo = Geometry::new(&cfg)?;
        let numa = cfg.numa.or_else(|| gpu.numa_node());

        let pinned_len = (geo.npinned as u64)
            .checked_mul(geo.pinned_stride())
            .and_then(|bytes| usize::try_from(bytes).ok())
            .and_then(HostBuffer::allocation_len)
            .ok_or_else(|| CudaError::InvalidArgument("pinned staging size overflow".into()))?;
        let pinned = Arc::new(gpu.clone().allocate_staging(pinned_len, numa)?);
        if pinned.registered_bytes() != pinned_len as u64 {
            return Err(CudaError::InvalidArgument(format!("host registration covers {} bytes, expected {pinned_len} staging bytes", pinned.registered_bytes())));
        }
        let dev = gpu.alloc(cfg.gpu_staging_bytes)?;
        let mut streams = Vec::new();
        let made = (|| {
            for high in [false, true, false, true, false, false] {
                streams.push(gpu.stream(high)?);
            }
            Ok::<_, CudaError>(())
        })();
        if let Err(e) = made {
            for s in streams {
                gpu.destroy_stream(s);
            }
            gpu.free(dev);
            return Err(e);
        }

        let (tx, rx) = crossbeam_channel::unbounded();
        let shared = Arc::new(Shared {
            gpu: gpu.clone(),
            layout,
            tp: cfg.tp,
            geo,
            pinned: Arc::downgrade(&pinned),
            view: Mutex::new(Arc::new(pool)),
            closed: RwLock::new(false),
            broken: Mutex::new(None),
            next_job: AtomicU64::new(1),
            next_staging: AtomicU64::new(1),
            inflight: Arc::new(AtomicU64::new(0)),
            results: Mutex::default(),
            cv: Condvar::new(),
            arena: Mutex::new((Arena::new(geo.arena_bytes), HashMap::new())),
            arena_base: dev + geo.ndev as u64 * geo.chunk_bytes,
            counters: Mutex::default(),
            events: Mutex::default(),
            tx: tx.clone(),
        });

        let notify_tx = tx;
        let cpus = crate::numa::copy_thread_cpus(cfg.copy_threads as usize, &cfg.cpus, numa);
        let copy = match CopyPool::new(cpus, kind, Arc::new(move |c| drop(notify_tx.send(Msg::CopyDone(c))))) {
            Ok(c) => c,
            Err(e) => {
                for s in streams {
                    gpu.destroy_stream(s);
                }
                gpu.free(dev);
                return Err(CudaError::InvalidArgument(format!("copy threads: {e}")));
            }
        };

        let driver = Driver {
            sh: shared.clone(),
            rx,
            copy: Some(copy),
            pinned,
            dev,
            s_h2d: [streams[0], streams[1]],
            s_kload: [streams[2], streams[3]],
            s_gather: streams[4],
            s_d2h: streams[5],
            free_pinned: (0..geo.npinned).rev().collect(),
            free_dev: (0..geo.ndev).rev().collect(),
            chunks: (0..geo.npinned).map(|_| None).collect(),
            jobs: HashMap::new(),
            queue: [VecDeque::new(), VecDeque::new()],
            wait_dev: [VecDeque::new(), VecDeque::new()],
            gpu_pending: Vec::new(),
            tails: Vec::new(),
            held: [0, 0],
            epoch: shared.view.lock().unwrap().epoch,
            shutting_down: false,
        };
        let handle = std::thread::Builder::new().name("kvpool-transfer".into()).spawn(move || driver.run()).map_err(|e| CudaError::InvalidArgument(format!("driver thread: {e}")))?;
        let pacing = cfg.prefault_write.then(|| {
            let inflight = shared.inflight.clone();
            prefault::Pacing { bytes_per_sec: cfg.prefault_bytes_per_sec, mode: prefault::Mode::Auto, busy: Arc::new(move || inflight.load(Ordering::Relaxed) > 0) }
        });
        let prefault = Prefault::new(pacing);
        prefault.restart(|| shared.view.lock().unwrap().clone());
        Ok(Engine { shared, driver: Mutex::new(Some(handle)), prefault })
    }

    pub fn epoch(&self) -> PoolEpoch {
        self.shared.view.lock().unwrap().epoch
    }

    pub fn remap(&self, pool: HostPoolView) -> Result<(), CudaError> {
        self.shared.check_open()?;
        validate(&self.shared.layout, &pool, self.shared.tp)?;
        let epoch = pool.epoch;
        {
            // The driver learns the epoch from `Msg::Remap`, so it must be
            // queued before any submission that saw the new view: those
            // check the view under this lock and send afterwards.
            let mut view = self.shared.view.lock().unwrap();
            *view = Arc::new(pool);
            let _ = self.shared.tx.send(Msg::Remap(epoch));
        }
        let closed = self.shared.closed.read().unwrap();
        if !*closed {
            self.prefault.restart(|| self.shared.view.lock().unwrap().clone());
        }
        Ok(())
    }

    pub fn load(&self, req: &LoadRequest<'_>) -> Result<JobId, CudaError> {
        self.shared.refused(JobKind::Load, self.submit_load(req))
    }

    pub fn store(&self, req: &StoreRequest<'_>) -> Result<JobId, CudaError> {
        self.shared.refused(JobKind::Store, self.submit_store(req))
    }

    pub fn stage(&self, req: &StageRequest<'_>) -> Result<Staged, CudaError> {
        self.shared.refused(JobKind::Stage, self.submit_stage(req))
    }

    pub fn scatter(&self, req: &ScatterRequest<'_>) -> Result<JobId, CudaError> {
        self.shared.refused(JobKind::Scatter, self.submit_scatter(req))
    }

    fn submit_load(&self, req: &LoadRequest<'_>) -> Result<JobId, CudaError> {
        let sh = &self.shared;
        sh.check_open()?;
        let view = sh.view_for(req.epoch)?;
        let g = sh.group(req.group)?;
        Shared::check_blocks(g, req.gpu_blocks, req.slots.len())?;
        let hosts = sh.hosts(&view, g, req.slots)?;
        sh.admit()?;
        let after = sh.record_after(req.after_stream).inspect_err(|_| {
            sh.inflight.fetch_sub(1, Ordering::AcqRel);
        })?;
        let bytes = req.slots.len() as u64 * g.section_bytes();
        let planner = Planner::new(PlanKind::Load, &g.tensors, g.blocks_per_slot, hosts, req.gpu_blocks.to_vec(), None);
        sh.submit(sh.new_job(planner, req.priority == Priority::Expedited, after, Some(req.epoch), Some(view), bytes))
    }

    fn submit_store(&self, req: &StoreRequest<'_>) -> Result<JobId, CudaError> {
        let sh = &self.shared;
        sh.check_open()?;
        let view = sh.view_for(req.epoch)?;
        let g = sh.group(req.group)?;
        Shared::check_blocks(g, req.gpu_blocks, req.slots.len())?;
        let hosts = sh.hosts(&view, g, req.slots)?;
        sh.admit()?;
        let after = sh.record_after(req.after_stream).inspect_err(|_| {
            sh.inflight.fetch_sub(1, Ordering::AcqRel);
        })?;
        let bytes = req.slots.len() as u64 * g.section_bytes();
        let planner = Planner::new(PlanKind::Store, &g.tensors, g.blocks_per_slot, hosts, req.gpu_blocks.to_vec(), None);
        sh.submit(sh.new_job(planner, false, after, Some(req.epoch), Some(view), bytes))
    }

    fn gather_geom(&self, g: &GroupLayout, total: u32) -> Result<GatherGeom, CudaError> {
        match g.replication {
            Replication::Replicated { ranks } => Ok(GatherGeom { total, ranks, section: g.section_bytes() }),
            Replication::PerRank { .. } => Err(CudaError::InvalidArgument(format!("group {} is per-rank; sharded loads need a replicated group", g.group_id))),
        }
    }

    fn submit_stage(&self, req: &StageRequest<'_>) -> Result<Staged, CudaError> {
        let sh = &self.shared;
        sh.check_open()?;
        let view = sh.view_for(req.epoch)?;
        let g = sh.group(req.group)?;
        let geom = self.gather_geom(g, req.total_slots)?;
        let shard = shard_range(req.total_slots, geom.ranks, sh.tp.rank);
        if req.slots.len() != shard.len() {
            return Err(CudaError::InvalidArgument(format!("rank {} stages slots {shard:?} of {}, got {} slots", sh.tp.rank, req.total_slots, req.slots.len())));
        }
        let hosts = sh.hosts(&view, g, req.slots)?;
        let gather_bytes = geom.bytes();
        let (id, off) = {
            let mut a = sh.arena.lock().unwrap();
            let (arena, areas) = &mut *a;
            let Some(off) = arena.alloc(gather_bytes) else {
                return Err(if Arena::rounded(gather_bytes) > arena.size() {
                    CudaError::InvalidArgument(format!("gather area of {gather_bytes} bytes exceeds the {} bytes of device staging for gather areas", arena.size()))
                } else {
                    CudaError::StagingExhausted
                });
            };
            let id = StagingId(sh.next_staging.fetch_add(1, Ordering::Relaxed));
            areas.insert(id, Area { off, len: gather_bytes, users: 1, released: false });
            (id, off)
        };
        let undo = |e: CudaError| {
            sh.unuse_area(id, true);
            e
        };
        sh.admit().map_err(undo)?;
        let after = sh.record_after(req.after_stream).map_err(|e| {
            sh.inflight.fetch_sub(1, Ordering::AcqRel);
            undo(e)
        })?;
        let gather_ptr = sh.arena_base + off;
        let shard_bytes = geom.shard_bytes();
        let shard_offset = sh.tp.rank as u64 * shard_bytes;
        let bytes = req.slots.len() as u64 * geom.section;
        let planner = Planner::new(PlanKind::Stage, &g.tensors, g.blocks_per_slot, hosts, Vec::new(), None);
        let mut job = sh.new_job(planner, req.priority == Priority::Expedited, after, Some(req.epoch), Some(view), bytes);
        job.base = gather_ptr + shard_offset;
        job.pad = (shard_bytes > bytes).then_some((gather_ptr + shard_offset + bytes, shard_bytes - bytes));
        job.staging = Some(id);
        let jid = job.id;
        sh.submit(job).map_err(undo)?;
        Ok(Staged { id, job: jid, gather_ptr, gather_bytes, shard_offset, shard_bytes, shard_slots: geom.shard_slots() })
    }

    fn submit_scatter(&self, req: &ScatterRequest<'_>) -> Result<JobId, CudaError> {
        let sh = &self.shared;
        sh.check_open()?;
        let g = sh.group(req.group)?;
        let geom = self.gather_geom(g, req.total_slots)?;
        Shared::check_blocks(g, req.gpu_blocks, req.total_slots as usize)?;
        if req.gathered_ptr == 0 || req.gathered_bytes < geom.bytes() {
            return Err(CudaError::InvalidArgument(format!("gathered buffer {:#x} of {} bytes, need {}", req.gathered_ptr, req.gathered_bytes, geom.bytes())));
        }
        if let Some(id) = req.release {
            let mut a = sh.arena.lock().unwrap();
            match a.1.get_mut(&id) {
                Some(area) if !area.released => area.users += 1,
                _ => return Err(CudaError::InvalidArgument(format!("staging area {} is not held", id.0))),
            }
        }
        let undo = |e: CudaError| {
            if let Some(id) = req.release {
                sh.unuse_area(id, false);
            }
            e
        };
        sh.admit().map_err(undo)?;
        let after = sh.record_after(req.after_stream).map_err(|e| {
            sh.inflight.fetch_sub(1, Ordering::AcqRel);
            undo(e)
        })?;
        let bytes = req.total_slots as u64 * geom.section;
        let planner = Planner::new(PlanKind::Scatter, &g.tensors, g.blocks_per_slot, Vec::new(), req.gpu_blocks.to_vec(), Some(geom));
        let mut job = sh.new_job(planner, req.priority == Priority::Expedited, after, None, None, bytes);
        job.base = req.gathered_ptr;
        job.staging = req.release;
        sh.submit(job).map_err(undo)
    }

    pub fn release_staging(&self, id: StagingId) {
        let sh = &self.shared;
        let mut a = sh.arena.lock().unwrap();
        let (arena, areas) = &mut *a;
        if let Some(area) = areas.get_mut(&id) {
            area.released = true;
            if area.users == 0 {
                let area = areas.remove(&id).unwrap();
                arena.free(area.off, area.len);
            }
        }
    }

    pub fn poll(&self) -> Vec<JobResult> {
        let mut res = self.shared.results.lock().unwrap();
        let mut out: Vec<JobResult> = res.done.drain().map(|(_, r)| r).collect();
        for r in &out {
            res.live.remove(&r.job);
        }
        out.sort_by_key(|r| r.job);
        out
    }

    pub fn wait(&self, jobs: &[JobId], timeout: Option<Duration>) -> Vec<JobResult> {
        let deadline = timeout.map(|t| Instant::now() + t);
        let mut out = Vec::new();
        let mut pending: Vec<JobId> = jobs.to_vec();
        let mut res = self.shared.results.lock().unwrap();
        loop {
            pending.retain(|id| {
                if let Some(r) = res.done.remove(id) {
                    res.live.remove(id);
                    out.push(r);
                    false
                } else {
                    // Unknown or already reported elsewhere: nothing to wait for.
                    res.live.contains(id)
                }
            });
            if pending.is_empty() {
                break;
            }
            match deadline {
                None => res = self.shared.cv.wait(res).unwrap(),
                Some(d) => {
                    let now = Instant::now();
                    if now >= d {
                        break;
                    }
                    res = self.shared.cv.wait_timeout(res, d - now).unwrap().0;
                }
            }
        }
        out
    }

    pub fn stats(&self) -> EngineStats {
        let sh = &self.shared;
        let now = Instant::now();
        let c = sh.counters.lock().unwrap();
        let gather_used = {
            let a = sh.arena.lock().unwrap();
            a.0.size() - a.0.free_bytes()
        };
        EngineStats {
            h2d_bytes: c.h2d_bytes,
            h2d_busy_us: c.h2d.us(now),
            h2d_jobs: c.h2d_jobs,
            d2h_bytes: c.d2h_bytes,
            d2h_busy_us: c.d2h.us(now),
            d2h_jobs: c.d2h_jobs,
            failed_jobs: c.failed_jobs,
            jobs_failed: c.jobs_failed,
            job_seconds: c.job_seconds.clone(),
            bandwidth: c.bandwidth.clone(),
            staging_exhausted: c.staging_exhausted,
            staging_bytes: sh.geo.npinned as u64 * sh.geo.chunk_bytes,
            registered_host_bytes: sh.pinned.upgrade().map_or(0, |pinned| pinned.registered_bytes()),
            staging_in_use: c.pinned_in_use as u64 * sh.geo.chunk_bytes,
            gpu_staging_in_use: c.dev_in_use as u64 * sh.geo.chunk_bytes + gather_used,
            inflight_jobs: sh.inflight.load(Ordering::Acquire),
            zero_copy: false,
            prefault: self.prefault.stats(),
        }
    }

    pub fn shutdown(&self) {
        let handle = self.driver.lock().unwrap().take();
        if let Some(h) = handle {
            *self.shared.closed.write().unwrap() = true;
            // After `closed`: a concurrent remap restarts the prefault only
            // under the read lock, before this point.
            self.prefault.stop();
            let _ = self.shared.tx.send(Msg::Shutdown);
            let _ = h.join();
            let mut ev = self.shared.events.lock().unwrap();
            for e in ev.drain(..) {
                self.shared.gpu.destroy_event(e);
            }
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct Driver {
    sh: Arc<Shared>,
    rx: Receiver<Msg>,
    copy: Option<CopyPool>,
    pinned: Arc<PinnedStaging>,
    dev: u64,
    /// Indexed by expedited (1) or not (0).
    s_h2d: [Stream; 2],
    s_kload: [Stream; 2],
    s_gather: Stream,
    s_d2h: Stream,
    free_pinned: Vec<usize>,
    free_dev: Vec<usize>,
    chunks: Vec<Option<Chunk>>,
    jobs: HashMap<JobId, Job>,
    /// Jobs with chunks left to plan: [normal, expedited].
    queue: [VecDeque<JobId>; 2],
    /// Copied load chunks waiting for a device chunk: [normal, expedited].
    wait_dev: [VecDeque<usize>; 2],
    /// Chunks with device work outstanding.
    gpu_pending: Vec<usize>,
    /// Jobs whose only device work is a tail event.
    tails: Vec<JobId>,
    /// Pinned chunks held by normal jobs: [load direction, store direction].
    held: [usize; 2],
    epoch: PoolEpoch,
    shutting_down: bool,
}

impl Driver {
    fn run(mut self) {
        loop {
            let outstanding = !self.gpu_pending.is_empty() || !self.tails.is_empty();
            let first = if outstanding {
                match self.rx.recv_timeout(POLL) {
                    Ok(m) => Some(m),
                    Err(RecvTimeoutError::Timeout) => None,
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            } else {
                match self.rx.recv() {
                    Ok(m) => Some(m),
                    Err(_) => break,
                }
            };
            if let Some(m) = first {
                self.handle(m);
                while let Ok(m) = self.rx.try_recv() {
                    self.handle(m);
                }
            }
            self.poll_gpu();
            self.schedule();
            if self.shutting_down && self.jobs.is_empty() {
                break;
            }
        }
    }

    fn handle(&mut self, m: Msg) {
        match m {
            Msg::Submit(job) => self.accept(*job),
            Msg::CopyDone(p) => self.copy_done(p),
            Msg::Remap(epoch) => {
                self.epoch = epoch;
                self.fail_jobs(|job| match job.epoch {
                    Some(request) if request != epoch => Some(CudaError::EpochChanged { engine: epoch, request }),
                    _ => None,
                });
            }
            Msg::Shutdown => self.shutting_down = true,
        }
    }

    /// Fails every job `why` returns an error for (keeping an earlier
    /// error) and finishes those with no device or copy work outstanding;
    /// the rest finish as their outstanding chunks come back.
    fn fail_jobs(&mut self, why: impl Fn(&Job) -> Option<CudaError>) {
        for job in self.jobs.values_mut() {
            if job.error.is_none() {
                job.error = why(job);
            }
        }
        let ids: Vec<JobId> = self.jobs.keys().copied().collect();
        for id in ids {
            self.maybe_finish(id);
        }
    }

    /// A device error after which the engine cannot tell what its streams
    /// still do: new submissions are refused with `err` and every job
    /// fails, so no chunk or gather area returned from here on is handed to
    /// new work while earlier device work may still use it.
    fn break_engine(&mut self, err: CudaError) {
        self.sh.broken.lock().unwrap().get_or_insert_with(|| err.clone());
        self.fail_jobs(|_| Some(err.clone()));
    }

    fn accept(&mut self, mut job: Job) {
        if let Some(e) = job.epoch {
            if e != self.epoch {
                job.error = Some(CudaError::EpochChanged { engine: self.epoch, request: e });
            }
        }
        if job.error.is_none() {
            // Submitted before the engine broke, received after.
            job.error = self.sh.broken.lock().unwrap().clone();
        }
        let id = job.id;
        let q = job.expedited as usize;
        let has_chunks = job.more_chunks();
        let needs_tail = job.error.is_none() && job.pad.is_some() && !has_chunks;
        self.jobs.insert(id, job);
        if has_chunks {
            self.queue[q].push_back(id);
        } else if needs_tail {
            // A stage of zero slots still zero-fills its shard.
            self.activate(id);
            let job = self.jobs.get_mut(&id).unwrap();
            let s = self.s_h2d[job.q()];
            let tail = self.sh.take_event().and_then(|e| self.sh.gpu.record(e, s).map(|_| e).inspect_err(|_| self.sh.put_event(e)));
            match tail {
                Ok(e) => {
                    job.tail = Some(e);
                    self.tails.push(id);
                }
                // The padding memset may be queued on the gather area.
                Err(err) => self.break_engine(err),
            }
        }
        self.maybe_finish(id);
    }

    /// First device work of a job: statistics, the stage's padding.
    fn activate(&mut self, id: JobId) {
        let job = self.jobs.get_mut(&id).unwrap();
        if job.active {
            return;
        }
        job.active = true;
        job.started = Some(Instant::now());
        match job.kind() {
            PlanKind::Load | PlanKind::Stage => self.sh.counters.lock().unwrap().h2d.start(Instant::now()),
            PlanKind::Store => self.sh.counters.lock().unwrap().d2h.start(Instant::now()),
            // Device-to-device only; not PCIe time.
            PlanKind::Scatter => {}
        }
        if job.kind() == PlanKind::Stage {
            let s = self.s_h2d[job.q()];
            let r = Self::wait_after(&self.sh, job, s).and_then(|_| match job.pad {
                Some((ptr, len)) => self.sh.gpu.memset(ptr, len, s),
                None => Ok(()),
            });
            if let Err(e) = r {
                job.error = Some(e);
            }
        }
    }

    fn wait_after(sh: &Shared, job: &mut Job, s: Stream) -> Result<(), CudaError> {
        if let (Some(e), false) = (job.after, job.after_waited) {
            sh.gpu.wait(s, e)?;
            job.after_waited = true;
        }
        Ok(())
    }

    fn data(&self, p: usize) -> u64 {
        self.pinned.host_ptr() as u64 + p as u64 * self.sh.geo.pinned_stride()
    }

    fn descs_dev(&self, p: usize) -> u64 {
        self.pinned.device_ptr() + p as u64 * self.sh.geo.pinned_stride() + self.sh.geo.chunk_bytes
    }

    fn descs(&self, p: usize) -> &'static mut [Desc] {
        let addr = self.data(p) + self.sh.geo.chunk_bytes;
        // SAFETY: the descriptor area of chunk `p` is owned by whoever holds
        // `p`; the driver writes it only while planning a chunk into it.
        unsafe { std::slice::from_raw_parts_mut(addr as *mut Desc, self.sh.geo.desc_cap()) }
    }

    fn dev_chunk(&self, d: usize) -> u64 {
        self.dev + d as u64 * self.sh.geo.chunk_bytes
    }

    fn schedule(&mut self) {
        for q in [1, 0] {
            let ids: Vec<JobId> = self.queue[q].iter().copied().collect();
            for id in ids {
                loop {
                    // A failed chunk issue may have finished the job.
                    let Some(job) = self.jobs.get(&id) else {
                        self.queue[q].retain(|&j| j != id);
                        break;
                    };
                    if !job.more_chunks() {
                        self.queue[q].retain(|&j| j != id);
                        self.maybe_finish(id);
                        break;
                    }
                    let dir = (!job.loads()) as usize;
                    let normal_ok = q == 1 || (self.sh.geo.npinned - self.free_pinned.len() < self.sh.geo.npinned - self.sh.geo.reserved && self.held[dir] < self.sh.geo.direction_cap());
                    let dev_ok = job.kind() != PlanKind::Store || !self.free_dev.is_empty();
                    if self.free_pinned.is_empty() || !normal_ok || !dev_ok {
                        break;
                    }
                    self.start_chunk(id, q == 0);
                }
            }
        }
        self.pump_dev();
    }

    fn take_pinned(&mut self, normal_dir: Option<usize>) -> usize {
        if let Some(d) = normal_dir {
            self.held[d] += 1;
        }
        self.sh.counters.lock().unwrap().pinned_in_use += 1;
        self.free_pinned.pop().unwrap()
    }

    fn take_dev(&mut self) -> usize {
        self.sh.counters.lock().unwrap().dev_in_use += 1;
        self.free_dev.pop().unwrap()
    }

    fn put_pinned(&mut self, p: usize, job: &Job) {
        if !job.expedited {
            self.held[(!job.loads()) as usize] -= 1;
        }
        self.sh.counters.lock().unwrap().pinned_in_use -= 1;
        self.free_pinned.push(p);
    }

    fn put_dev(&mut self, d: usize) {
        self.sh.counters.lock().unwrap().dev_in_use -= 1;
        self.free_dev.push(d);
    }

    fn start_chunk(&mut self, id: JobId, normal: bool) {
        self.activate(id);
        let dir = (!self.jobs[&id].loads()) as usize;
        let p = self.take_pinned(normal.then_some(dir));
        let descs = self.descs(p);
        let chunk_bytes = self.sh.geo.chunk_bytes;
        let job = self.jobs.get_mut(&id).unwrap();
        let Some(plan) = job.planner.next_chunk(chunk_bytes, descs) else {
            let job = self.jobs.remove(&id).unwrap();
            self.put_pinned(p, &job);
            self.jobs.insert(id, job);
            return;
        };
        job.inflight += 1;
        let kind = job.kind();
        let expedited = job.expedited;
        self.chunks[p] = Some(Chunk { job: id, plan, dev: None, state: CState::Copying, event: None });
        match kind {
            PlanKind::Load | PlanKind::Stage => self.dispatch_copy(p, true, expedited),
            PlanKind::Scatter => {
                let r = self.issue_scatter(p);
                self.after_issue(p, r);
            }
            PlanKind::Store => {
                let d = self.take_dev();
                self.chunks[p].as_mut().unwrap().dev = Some(d);
                let r = self.issue_store(p, d);
                self.after_issue(p, r);
            }
        }
    }

    fn dispatch_copy(&mut self, p: usize, to_staging: bool, expedited: bool) {
        let nthreads = self.copy.as_ref().unwrap().nthreads;
        let parts = split_pieces(&self.chunks[p].as_ref().unwrap().plan.pieces, nthreads, MIN_TASK_BYTES);
        if parts.is_empty() {
            self.copy_done(p);
            return;
        }
        let remaining = Arc::new(AtomicUsize::new(parts.len()));
        let staging = self.data(p);
        let copy = self.copy.as_ref().unwrap();
        for pieces in parts {
            copy.submit(CopyTask { pieces, staging, to_staging, chunk: p, remaining: remaining.clone() }, expedited);
        }
    }

    fn copy_done(&mut self, p: usize) {
        let Some(c) = self.chunks[p].as_mut() else { return };
        let id = c.job;
        match c.state {
            CState::Copying => {
                let job = &self.jobs[&id];
                if job.error.is_some() {
                    self.chunk_done(p);
                    return;
                }
                match job.kind() {
                    PlanKind::Load => {
                        c.state = CState::WaitDev;
                        self.wait_dev[job.expedited as usize].push_back(p);
                        self.pump_dev();
                    }
                    PlanKind::Stage => {
                        let r = self.issue_stage(p);
                        self.after_issue(p, r);
                    }
                    _ => unreachable!("only loads and stages copy into staging"),
                }
            }
            CState::CopyBack => self.chunk_done(p),
            s => unreachable!("copy finished in state {s:?}"),
        }
    }

    fn pump_dev(&mut self) {
        // One device chunk stays free for expedited loads when there are
        // enough of them.
        let keep = usize::from(self.sh.geo.ndev >= 3);
        for q in [1, 0] {
            while let Some(&p) = self.wait_dev[q].front() {
                if self.free_dev.is_empty() || (q == 0 && self.free_dev.len() <= keep) {
                    break;
                }
                self.wait_dev[q].pop_front();
                let id = self.chunks[p].as_ref().unwrap().job;
                if self.jobs[&id].error.is_some() {
                    self.chunk_done(p);
                    continue;
                }
                let d = self.take_dev();
                self.chunks[p].as_mut().unwrap().dev = Some(d);
                let r = self.issue_load(p, d, q);
                self.after_issue(p, r);
            }
        }
    }

    fn issue_load(&mut self, p: usize, d: usize, q: usize) -> Result<Event, IssueError> {
        let (data, descs, dev) = (self.data(p), self.descs_dev(p), self.dev_chunk(d));
        let c = self.chunks[p].as_ref().unwrap();
        let (len, n) = (c.plan.len, c.plan.ndesc);
        let job = self.jobs.get_mut(&c.job).unwrap();
        let (s_copy, s_k) = (self.s_h2d[q], self.s_kload[q]);
        let gpu = &self.sh.gpu;
        gpu.h2d(dev, data, len, s_copy).map_err(IssueError::before)?;
        let queued = IssueError::queued;
        let e1 = self.sh.take_event().map_err(queued)?;
        let r = gpu.record(e1, s_copy).and_then(|_| gpu.wait(s_k, e1));
        self.sh.put_event(e1);
        r.map_err(queued)?;
        Self::wait_after(&self.sh, job, s_k).map_err(queued)?;
        gpu.copy_descs(descs, n, dev, 0, s_k).map_err(queued)?;
        let e2 = self.sh.take_event().map_err(queued)?;
        gpu.record(e2, s_k).inspect_err(|_| self.sh.put_event(e2)).map_err(queued)?;
        Ok(e2)
    }

    fn issue_stage(&mut self, p: usize) -> Result<Event, IssueError> {
        let data = self.data(p);
        let c = self.chunks[p].as_ref().unwrap();
        let job = &self.jobs[&c.job];
        let s = self.s_h2d[job.q()];
        self.sh.gpu.h2d(job.base + c.plan.start, data, c.plan.len, s).map_err(IssueError::before)?;
        let e = self.sh.take_event().map_err(IssueError::queued)?;
        self.sh.gpu.record(e, s).inspect_err(|_| self.sh.put_event(e)).map_err(IssueError::queued)?;
        Ok(e)
    }

    fn issue_scatter(&mut self, p: usize) -> Result<Event, IssueError> {
        let descs = self.descs_dev(p);
        let c = self.chunks[p].as_ref().unwrap();
        let n = c.plan.ndesc;
        let job = self.jobs.get_mut(&c.job).unwrap();
        let s = self.s_kload[job.q()];
        Self::wait_after(&self.sh, job, s).map_err(IssueError::before)?;
        self.sh.gpu.copy_descs(descs, n, job.base, 0, s).map_err(IssueError::before)?;
        let e = self.sh.take_event().map_err(IssueError::queued)?;
        self.sh.gpu.record(e, s).inspect_err(|_| self.sh.put_event(e)).map_err(IssueError::queued)?;
        Ok(e)
    }

    fn issue_store(&mut self, p: usize, d: usize) -> Result<Event, IssueError> {
        let (data, descs, dev) = (self.data(p), self.descs_dev(p), self.dev_chunk(d));
        let c = self.chunks[p].as_ref().unwrap();
        let (len, n) = (c.plan.len, c.plan.ndesc);
        let job = self.jobs.get_mut(&c.job).unwrap();
        let gpu = &self.sh.gpu;
        Self::wait_after(&self.sh, job, self.s_gather).map_err(IssueError::before)?;
        gpu.copy_descs(descs, n, 0, dev, self.s_gather).map_err(IssueError::before)?;
        let queued = IssueError::queued;
        let e1 = self.sh.take_event().map_err(queued)?;
        let r = gpu.record(e1, self.s_gather).and_then(|_| gpu.wait(self.s_d2h, e1));
        self.sh.put_event(e1);
        r.map_err(queued)?;
        gpu.d2h(data, dev, len, self.s_d2h).map_err(queued)?;
        let e2 = self.sh.take_event().map_err(queued)?;
        gpu.record(e2, self.s_d2h).inspect_err(|_| self.sh.put_event(e2)).map_err(queued)?;
        Ok(e2)
    }

    fn after_issue(&mut self, p: usize, r: Result<Event, IssueError>) {
        match r {
            Ok(e) => {
                let c = self.chunks[p].as_mut().unwrap();
                c.state = CState::Gpu;
                c.event = Some(e);
                self.gpu_pending.push(p);
            }
            Err(IssueError { err, queued }) => {
                let id = self.chunks[p].as_ref().unwrap().job;
                self.jobs.get_mut(&id).unwrap().error.get_or_insert(err.clone());
                if queued {
                    // No event covers the queued work, so the chunk's
                    // staging may still be in use when it is freed below.
                    self.break_engine(err);
                }
                self.chunk_done(p);
            }
        }
    }

    fn poll_gpu(&mut self) {
        let mut i = 0;
        while i < self.gpu_pending.len() {
            let p = self.gpu_pending[i];
            let e = self.chunks[p].as_ref().unwrap().event.unwrap();
            let r = self.sh.gpu.query(e);
            if let Ok(false) = r {
                i += 1;
                continue;
            }
            self.gpu_pending.swap_remove(i);
            self.sh.put_event(e);
            let id = {
                let c = self.chunks[p].as_mut().unwrap();
                c.event = None;
                c.job
            };
            if let Err(err) = r {
                self.jobs.get_mut(&id).unwrap().error.get_or_insert(err.clone());
                self.break_engine(err);
            }
            if self.jobs[&id].kind() == PlanKind::Store && self.jobs[&id].error.is_none() {
                let c = self.chunks[p].as_mut().unwrap();
                let d = c.dev.take().unwrap();
                c.state = CState::CopyBack;
                self.put_dev(d);
                self.dispatch_copy(p, false, false);
            } else {
                self.chunk_done(p);
            }
        }
        let mut i = 0;
        while i < self.tails.len() {
            let id = self.tails[i];
            let e = self.jobs[&id].tail.unwrap();
            let r = self.sh.gpu.query(e);
            if let Ok(false) = r {
                i += 1;
                continue;
            }
            self.tails.swap_remove(i);
            self.sh.put_event(e);
            let job = self.jobs.get_mut(&id).unwrap();
            job.tail = None;
            if let Err(err) = r {
                job.error.get_or_insert(err.clone());
                self.break_engine(err);
            }
            self.maybe_finish(id);
        }
    }

    fn chunk_done(&mut self, p: usize) {
        let c = self.chunks[p].take().unwrap();
        if let Some(d) = c.dev {
            self.put_dev(d);
        }
        let mut job = self.jobs.remove(&c.job).unwrap();
        self.put_pinned(p, &job);
        job.inflight -= 1;
        let id = job.id;
        self.jobs.insert(id, job);
        self.maybe_finish(id);
    }

    fn maybe_finish(&mut self, id: JobId) {
        let Some(job) = self.jobs.get(&id) else { return };
        if job.more_chunks() || job.inflight > 0 || job.tail.is_some() {
            return;
        }
        let job = self.jobs.remove(&id).unwrap();
        for q in &mut self.queue {
            q.retain(|&j| j != id);
        }
        let now = Instant::now();
        let ok = job.error.is_none();
        let kind = match job.kind() {
            PlanKind::Load => JobKind::Load,
            PlanKind::Store => JobKind::Store,
            PlanKind::Stage => JobKind::Stage,
            PlanKind::Scatter => JobKind::Scatter,
        };
        {
            let mut c = self.sh.counters.lock().unwrap();
            match &job.error {
                None => {
                    c.job_seconds[kind as usize].observe(&JOB_SECONDS_BUCKETS, now.duration_since(job.submitted).as_secs_f64());
                    let dir = match kind {
                        JobKind::Load | JobKind::Stage => Some(H2D),
                        JobKind::Store => Some(D2H),
                        JobKind::Scatter => None,
                    };
                    if let (Some(d), Some(t), true) = (dir, job.started, job.bytes > 0) {
                        let secs = now.duration_since(t).as_secs_f64().max(1e-9);
                        c.bandwidth[d].observe(&BANDWIDTH_BUCKETS, job.bytes as f64 / secs);
                    }
                }
                Some(e) => {
                    if let Some(reason) = FailReason::of(e) {
                        c.jobs_failed[kind as usize][reason as usize] += 1;
                    }
                }
            }
            match job.kind() {
                PlanKind::Load | PlanKind::Stage => {
                    if job.active {
                        c.h2d.stop(now);
                    }
                    if ok {
                        c.h2d_bytes += job.bytes;
                        c.h2d_jobs += 1;
                    }
                }
                PlanKind::Store => {
                    if job.active {
                        c.d2h.stop(now);
                    }
                    if ok {
                        c.d2h_bytes += job.bytes;
                        c.d2h_jobs += 1;
                    }
                }
                PlanKind::Scatter => {}
            }
            if !ok {
                c.failed_jobs += 1;
            }
        }
        if let Some(e) = job.after {
            self.sh.put_event(e);
        }
        if let Some(sid) = job.staging {
            // A stage holds its area until released; a scatter releases it.
            self.sh.unuse_area(sid, job.kind() == PlanKind::Scatter);
        }
        self.sh.finish(JobResult {
            job: id,
            status: job.error.map_or(Ok(()), Err),
            bytes: if ok { job.bytes } else { 0 },
            elapsed_us: now.duration_since(job.submitted).as_micros() as u64,
        });
    }
}

impl Drop for Driver {
    fn drop(&mut self) {
        // Drain copy workers and device work before releasing staging.
        self.copy = None;
        let gpu = &self.sh.gpu;
        let _ = gpu.synchronize();
        for s in [self.s_h2d[0], self.s_h2d[1], self.s_kload[0], self.s_kload[1], self.s_gather, self.s_d2h] {
            gpu.destroy_stream(s);
        }
        gpu.free(self.dev);
    }
}
