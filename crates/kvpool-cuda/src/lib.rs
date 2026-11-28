//! GPU <-> host-pool transfer engine.
//!
//! One `TransferEngine` per GPU process replaces the engine's own offload
//! copy path. It never registers the host pool with CUDA; it owns a fixed
//! pinned staging ring (registered once) and device staging memory.
//!
//! Load (host -> GPU) is a three-stage pipeline per 4–16 MiB chunk: CPU copy
//! threads pinned to the pool's NUMA node copy slot data into pinned staging,
//! one large `cudaMemcpyAsync` moves it to device staging, and a scatter
//! kernel writes each slot's pages to their paged-KV addresses. Store (GPU ->
//! host) runs the reverse: gather kernel, D2H, CPU copy into the slots. All
//! of it runs on the engine's threads and its own CUDA stream; no call blocks
//! the caller except `wait`.
//!
//! The core is backend-neutral: pointers and streams are integers, the KV
//! layout is plain numbers, and nothing here depends on torch.
//!
//! # Slot data layout
//!
//! A slot of group `g` holds, for a `Replicated` group, one section; for a
//! `PerRank { ranks }` group, `ranks` sections in rank order. A section is
//! tensor-major: for each tensor of the group in `GroupLayout::tensors`
//! order, for each of the slot's `blocks_per_slot` GPU blocks in order,
//! `page_bytes` bytes taken from `base_ptr + block * block_stride_bytes +
//! page_offset`. The section size must equal the class's `data_bytes`
//! (replicated) or `data_bytes / ranks` (per rank).
//!
//! # Tensor-parallel sharded loads
//!
//! For a `Replicated` group, the `ranks` ranks of a replica can split a load:
//! rank `r` calls [`TransferEngine::stage`] with the slots of
//! [`shard_range`]`(n, ranks, r)`; the adapter all-gathers the staged device
//! buffers over NVLink (in place, every rank's shard at its `shard_offset`);
//! then every rank calls [`TransferEngine::scatter`] with the gathered
//! buffer and all `n` slots' GPU blocks. Without a collective, every rank
//! simply calls `load` with all slots. Sharded stores need no collective:
//! rank `r` stores the slots of its `shard_range`. A sharded load that the
//! current step waits for submits both halves with `Priority::Expedited`,
//! the same as a direct `load` would.
//!
//! # Epochs
//!
//! Every request names the pool epoch its slots belong to. After a daemon
//! restart the owner calls [`TransferEngine::remap`] with the new pool view;
//! jobs of the old epoch still in flight finish with
//! [`CudaError::EpochChanged`] and their data must be discarded; new
//! requests with the old epoch are refused. Pinned staging is unaffected.

use std::ops::Range;

use kvpool_core::{HostPoolView, PoolEpoch, Replication};

mod arena;
mod copy;
mod engine;
mod gpu;
mod memcpy;
mod numa;
mod plan;
mod prefault;
mod stats;
mod sys;
#[cfg(test)]
mod tests_engine;
#[cfg(test)]
mod tests_gpu;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorLayout {
    /// Device address of GPU block 0 of this tensor.
    pub base_ptr: u64,
    pub num_blocks: u32,
    /// Distance between consecutive GPU blocks.
    pub block_stride_bytes: u64,
    /// Bytes of one GPU block of this tensor that belong to the group.
    pub page_bytes: u64,
    /// Offset of those bytes within the block.
    pub page_offset: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupLayout {
    pub group_id: u32,
    /// GPU blocks per pool slot (pool block tokens / engine block tokens).
    pub blocks_per_slot: u32,
    pub replication: Replication,
    pub tensors: Vec<TensorLayout>,
}

impl GroupLayout {
    /// Bytes of one slot section (see the crate docs).
    pub fn section_bytes(&self) -> u64 {
        self.blocks_per_slot as u64 * self.tensors.iter().map(|t| t.page_bytes).sum::<u64>()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvLayout {
    /// CUDA device ordinal.
    pub device: i32,
    pub groups: Vec<GroupLayout>,
}

impl KvLayout {
    pub fn group(&self, id: u32) -> Option<&GroupLayout> {
        self.groups.iter().find(|g| g.group_id == id)
    }

    /// Checks the layout against the pool: every group has a slot class,
    /// sections fit the class's data bytes, tensors are non-empty and
    /// `rank < ranks` of every group's replication.
    pub fn validate(&self, pool: &HostPoolView, tp: TpRank) -> Result<(), CudaError> {
        engine::validate(self, pool, tp)
    }
}

/// This process's position in its replica's tensor-parallel group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TpRank {
    pub rank: u32,
    pub ranks: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ZeroCopy {
    /// Equivalent to `Off`. The engine uses pinned staging and never
    /// registers the pool with CUDA.
    #[default]
    Auto,
    Off,
    /// Fail construction if the zero-copy path is unavailable.
    Force,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineConfig {
    pub device: i32,
    pub tp: TpRank,
    /// Pinned host staging, split into a ring of `chunk_bytes` chunks.
    pub staging_bytes: u64,
    pub chunk_bytes: u64,
    /// CPU copy threads, pinned to `cpus` (or to the CPUs of `numa`).
    pub copy_threads: u32,
    pub numa: Option<u16>,
    pub cpus: Vec<usize>,
    /// Device staging for chunks and for `stage` gather areas.
    pub gpu_staging_bytes: u64,
    pub zero_copy: ZeroCopy,
    /// Make the page-table entries of the mapped pool writable in a
    /// background thread, without changing the pool's contents, so first
    /// stores into a freshly mapped pool do not take a write fault per page
    /// (shared `MAP_POPULATE` mappings start read-only). Restarted for the
    /// new view on `remap`.
    pub prefault_write: bool,
    /// Pace of that prefault while no job is in flight, in bytes per second
    /// (0: unlimited); while jobs are in flight it drops to a sixteenth.
    pub prefault_bytes_per_sec: u64,
}

/// Default `EngineConfig::prefault_bytes_per_sec`: about a million page-table
/// upgrades per second, at most one low-priority core of kernel time, which
/// covers a 640 GiB pool in under three minutes.
pub const DEFAULT_PREFAULT_BYTES_PER_SEC: u64 = 4 << 30;

impl Default for EngineConfig {
    fn default() -> Self {
        EngineConfig {
            device: 0,
            tp: TpRank { rank: 0, ranks: 1 },
            staging_bytes: 128 << 20,
            chunk_bytes: 8 << 20,
            copy_threads: 3,
            numa: None,
            cpus: Vec::new(),
            gpu_staging_bytes: 256 << 20,
            zero_copy: ZeroCopy::Auto,
            prefault_write: true,
            prefault_bytes_per_sec: DEFAULT_PREFAULT_BYTES_PER_SEC,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct JobId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StagingId(pub u64);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Priority {
    #[default]
    Normal,
    /// Waited on within the current step: never queued behind normal jobs.
    Expedited,
}

/// Host slots to GPU blocks. `gpu_blocks` holds `blocks_per_slot` entries
/// per slot, in slot order.
#[derive(Clone, Copy, Debug)]
pub struct LoadRequest<'a> {
    pub group: u32,
    pub epoch: PoolEpoch,
    pub slots: &'a [u32],
    pub gpu_blocks: &'a [u32],
    /// CUDA stream (`cudaStream_t` as an integer) whose work submitted so far
    /// must finish before the engine writes the GPU blocks; `None` for no
    /// dependency. `Some(0)` is the legacy default stream: the engine's
    /// streams are non-blocking, so it is ordered like any other stream.
    pub after_stream: Option<u64>,
    pub priority: Priority,
}

/// GPU blocks to host slots; same shapes as `LoadRequest`.
#[derive(Clone, Copy, Debug)]
pub struct StoreRequest<'a> {
    pub group: u32,
    pub epoch: PoolEpoch,
    pub gpu_blocks: &'a [u32],
    pub slots: &'a [u32],
    /// Stream that produced the blocks; the engine reads them only after it
    /// (as for `LoadRequest::after_stream`).
    pub after_stream: Option<u64>,
}

/// First half of a sharded load: this rank's shard of `total_slots` slots,
/// exactly `shard_range(total_slots, ranks, rank)` of the full slot list.
#[derive(Clone, Copy, Debug)]
pub struct StageRequest<'a> {
    pub group: u32,
    pub epoch: PoolEpoch,
    pub slots: &'a [u32],
    pub total_slots: u32,
    /// The engine writes the gather area only after this stream's work
    /// submitted so far (as for `LoadRequest::after_stream`).
    pub after_stream: Option<u64>,
    /// Scheduled as for `LoadRequest::priority`.
    pub priority: Priority,
}

/// A device gather area of `ranks * shard_slots * section_bytes` bytes,
/// engine-owned until released. This rank's shard is written at
/// `shard_offset` when `job` completes; the other ranks' regions are for the
/// all-gather to fill. Shards shorter than `shard_slots` are zero-padded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Staged {
    pub id: StagingId,
    pub job: JobId,
    pub gather_ptr: u64,
    pub gather_bytes: u64,
    pub shard_offset: u64,
    pub shard_bytes: u64,
    /// Padded slots per shard: `padded_shard_slots(total_slots, ranks)`.
    pub shard_slots: u32,
}

/// Second half of a sharded load: write every slot of a gathered buffer
/// (layout of [`Staged`], any device buffer of that layout) to its GPU
/// blocks. `gpu_blocks` covers all `total_slots` slots in original order.
#[derive(Clone, Copy, Debug)]
pub struct ScatterRequest<'a> {
    pub group: u32,
    pub gathered_ptr: u64,
    pub gathered_bytes: u64,
    pub total_slots: u32,
    pub gpu_blocks: &'a [u32],
    /// Stream on which the all-gather was issued (as for
    /// `LoadRequest::after_stream`).
    pub after_stream: Option<u64>,
    /// Release this staging area when the scatter completes.
    pub release: Option<StagingId>,
    /// Scheduled as for `LoadRequest::priority`.
    pub priority: Priority,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JobResult {
    pub job: JobId,
    pub status: Result<(), CudaError>,
    /// Payload bytes moved.
    pub bytes: u64,
    /// Submission to completion.
    pub elapsed_us: u64,
}

/// What a job does; indexes the per-kind statistics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum JobKind {
    Load = 0,
    Store = 1,
    Stage = 2,
    Scatter = 3,
}

impl JobKind {
    pub const ALL: [JobKind; 4] = [JobKind::Load, JobKind::Store, JobKind::Stage, JobKind::Scatter];

    /// The `kind` label of the metrics.
    pub fn label(self) -> &'static str {
        match self {
            JobKind::Load => "load",
            JobKind::Store => "store",
            JobKind::Stage => "stage",
            JobKind::Scatter => "scatter",
        }
    }
}

/// Why a job failed; indexes `EngineStats::jobs_failed`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FailReason {
    /// `EpochChanged`.
    Epoch = 0,
    /// `Cuda`.
    Cuda = 1,
    /// `InvalidArgument` and `Unsupported`.
    Invalid = 2,
    /// `ShutDown`.
    Shutdown = 3,
}

impl FailReason {
    pub const ALL: [FailReason; 4] = [FailReason::Epoch, FailReason::Cuda, FailReason::Invalid, FailReason::Shutdown];

    /// The `reason` label of the metrics.
    pub fn label(self) -> &'static str {
        match self {
            FailReason::Epoch => "epoch",
            FailReason::Cuda => "cuda",
            FailReason::Invalid => "invalid",
            FailReason::Shutdown => "shutdown",
        }
    }

    /// `None` for `StagingExhausted`, which is a back-pressure signal
    /// counted on its own (`EngineStats::staging_exhausted`).
    pub fn of(e: &CudaError) -> Option<FailReason> {
        match e {
            CudaError::EpochChanged { .. } => Some(FailReason::Epoch),
            CudaError::Cuda { .. } => Some(FailReason::Cuda),
            CudaError::InvalidArgument(_) | CudaError::Unsupported(_) => Some(FailReason::Invalid),
            CudaError::ShutDown => Some(FailReason::Shutdown),
            CudaError::StagingExhausted => None,
        }
    }
}

/// Upper bounds (seconds) of `EngineStats::job_seconds`.
pub const JOB_SECONDS_BUCKETS: [f64; 14] = [50e-6, 100e-6, 250e-6, 500e-6, 1e-3, 2.5e-3, 5e-3, 10e-3, 25e-3, 50e-3, 100e-3, 250e-3, 1.0, 5.0];
/// Upper bounds (bytes per second) of `EngineStats::bandwidth`.
pub const BANDWIDTH_BUCKETS: [f64; 10] = [0.5e9, 1e9, 2e9, 5e9, 10e9, 20e9, 40e9, 60e9, 80e9, 120e9];

/// A histogram over fixed upper bounds. `buckets[i]` counts observations in
/// `(bound[i-1], bound[i]]` (not cumulative); `count` also includes those
/// above the last bound.
#[derive(Clone, Debug, PartialEq)]
pub struct Histogram<const N: usize> {
    pub buckets: [u64; N],
    pub sum: f64,
    pub count: u64,
}

impl<const N: usize> Default for Histogram<N> {
    fn default() -> Self {
        Histogram { buckets: [0; N], sum: 0.0, count: 0 }
    }
}

impl<const N: usize> Histogram<N> {
    pub fn observe(&mut self, bounds: &[f64; N], v: f64) {
        if let Some(i) = bounds.iter().position(|&b| v <= b) {
            self.buckets[i] += 1;
        }
        self.sum += v;
        self.count += 1;
    }
}

/// Transfer directions, indexing `EngineStats::bandwidth`.
pub const H2D: usize = 0;
pub const D2H: usize = 1;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct EngineStats {
    /// Payload bytes of successful loads and stages.
    pub h2d_bytes: u64,
    pub h2d_busy_us: u64,
    pub h2d_jobs: u64,
    pub d2h_bytes: u64,
    pub d2h_busy_us: u64,
    pub d2h_jobs: u64,
    /// Jobs that were accepted and finished with an error.
    pub failed_jobs: u64,
    /// Failed jobs by `[JobKind][FailReason]`: accepted jobs that finished
    /// with an error, and submissions refused with an error other than
    /// `StagingExhausted`.
    pub jobs_failed: [[u64; 4]; 4],
    /// Submission-to-completion time of successful jobs, by `JobKind`.
    pub job_seconds: [Histogram<14>; 4],
    /// Payload bytes over the time from a job's first device work to its
    /// completion, for successful non-empty jobs, by direction (`H2D`:
    /// loads and stages, `D2H`: stores). Scatters are device-to-device and
    /// not counted.
    pub bandwidth: [Histogram<10>; 2],
    /// Submissions refused with `StagingExhausted`.
    pub staging_exhausted: u64,
    pub staging_bytes: u64,
    /// Registered host staging, including descriptors and alignment padding.
    pub registered_host_bytes: u64,
    pub staging_in_use: u64,
    pub gpu_staging_in_use: u64,
    pub inflight_jobs: u64,
    pub zero_copy: bool,
    pub prefault: PrefaultStats,
}

/// How the pool's page-table entries are made writable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PrefaultMethod {
    /// Disabled (`EngineConfig::prefault_write` false).
    #[default]
    Off,
    /// Started; the first chunk is not done yet.
    Pending,
    /// `madvise(MADV_POPULATE_WRITE)` (Linux 5.14+).
    Madvise,
    /// One value-preserving atomic read-modify-write per page.
    Touch,
    /// Gave up (an unexpected `madvise` error, or no touch on this
    /// architecture); first stores fault as without the prefault.
    Failed,
}

impl PrefaultMethod {
    pub const ALL: [PrefaultMethod; 5] = [PrefaultMethod::Off, PrefaultMethod::Pending, PrefaultMethod::Madvise, PrefaultMethod::Touch, PrefaultMethod::Failed];

    /// The `method` label of the metrics.
    pub fn label(self) -> &'static str {
        match self {
            PrefaultMethod::Off => "off",
            PrefaultMethod::Pending => "pending",
            PrefaultMethod::Madvise => "madvise",
            PrefaultMethod::Touch => "touch",
            PrefaultMethod::Failed => "failed",
        }
    }
}

/// Progress of the background write prefault.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PrefaultStats {
    pub method: PrefaultMethod,
    /// Bytes prefaulted over every view the engine has had.
    pub bytes_total: u64,
    /// Mapped bytes of the current view.
    pub view_bytes: u64,
    /// Bytes of the current view prefaulted so far.
    pub done_bytes: u64,
    /// The current view is fully prefaulted.
    pub complete: bool,
}

impl PrefaultStats {
    /// Bytes of the current view still to prefault; 0 when disabled or
    /// given up.
    pub fn pending_bytes(&self) -> u64 {
        match self.method {
            PrefaultMethod::Off | PrefaultMethod::Failed => 0,
            _ => self.view_bytes.saturating_sub(self.done_bytes),
        }
    }
}

impl EngineStats {
    pub fn failed(&self, kind: JobKind, reason: FailReason) -> u64 {
        self.jobs_failed[kind as usize][reason as usize]
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CudaError {
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    /// The request's (or job's) slots belong to another pool epoch.
    #[error("pool epoch changed: engine {engine}, request {request}")]
    EpochChanged { engine: PoolEpoch, request: PoolEpoch },
    /// Staging is fully used by in-flight jobs; retry after polling.
    #[error("staging exhausted")]
    StagingExhausted,
    #[error("CUDA error {code}: {message}")]
    Cuda { code: i32, message: String },
    #[error("unsupported: {0}")]
    Unsupported(String),
    #[error("engine shut down")]
    ShutDown,
}

/// Contiguous shard of `total` slots for `rank` of `ranks`: the first
/// `total % ranks` shards get one extra slot.
pub fn shard_range(total: u32, ranks: u32, rank: u32) -> Range<u32> {
    assert!(ranks > 0 && rank < ranks, "rank {rank} out of {ranks}");
    let base = total / ranks;
    let extra = total % ranks;
    let start = rank * base + rank.min(extra);
    start..start + base + u32::from(rank < extra)
}

/// Slots per shard in a gather area, padded so all shards are equal.
pub fn padded_shard_slots(total: u32, ranks: u32) -> u32 {
    total.div_ceil(ranks)
}

/// Thread model: every method takes `&self`; the engine is `Send + Sync`.
/// Submissions return at once (they may fail with `StagingExhausted`).
/// Completions are collected by `poll` (non-blocking) or `wait`; each job
/// is reported exactly once, by whichever call sees it first.
pub struct TransferEngine {
    inner: engine::Engine,
}

impl TransferEngine {
    /// Creates the CUDA stream, registers pinned staging, allocates device
    /// staging and starts the copy threads (and, with
    /// `EngineConfig::prefault_write`, the pool's write prefault). `pool`
    /// stays mapped while the engine holds the view.
    pub fn new(pool: HostPoolView, layout: KvLayout, cfg: EngineConfig) -> Result<Self, CudaError> {
        let gpu = gpu::CudaGpu::new(cfg.device)?;
        Ok(TransferEngine { inner: engine::Engine::new(std::sync::Arc::new(gpu), pool, layout, cfg, memcpy::CopyKind::Nt)? })
    }

    pub fn epoch(&self) -> PoolEpoch {
        self.inner.epoch()
    }

    /// Switches to a new pool view (daemon restart). Once this returns,
    /// requests of the new epoch are accepted and jobs of any other epoch,
    /// queued or in flight, finish with `EpochChanged`; the old view is
    /// dropped once they have.
    /// The write prefault of the old view stops before this returns and
    /// starts over on the new one.
    pub fn remap(&self, pool: HostPoolView) -> Result<(), CudaError> {
        self.inner.remap(pool)
    }

    pub fn load(&self, req: &LoadRequest<'_>) -> Result<JobId, CudaError> {
        self.inner.load(req)
    }

    pub fn store(&self, req: &StoreRequest<'_>) -> Result<JobId, CudaError> {
        self.inner.store(req)
    }

    pub fn stage(&self, req: &StageRequest<'_>) -> Result<Staged, CudaError> {
        self.inner.stage(req)
    }

    pub fn scatter(&self, req: &ScatterRequest<'_>) -> Result<JobId, CudaError> {
        self.inner.scatter(req)
    }

    /// Releases a staging area not passed to a scatter's `release`.
    pub fn release_staging(&self, id: StagingId) {
        self.inner.release_staging(id)
    }

    /// Finished jobs since the last call.
    pub fn poll(&self) -> Vec<JobResult> {
        self.inner.poll()
    }

    /// Blocks until every job in `jobs` finished (or `timeout` passed) and
    /// returns their results; results of other jobs stay for `poll`.
    pub fn wait(&self, jobs: &[JobId], timeout: Option<std::time::Duration>) -> Vec<JobResult> {
        self.inner.wait(jobs, timeout)
    }

    pub fn stats(&self) -> EngineStats {
        self.inner.stats()
    }

    /// Drains in-flight jobs and stops the threads; later calls fail with
    /// `ShutDown`.
    pub fn shutdown(&self) {
        self.inner.shutdown()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shards_partition_the_slots() {
        for total in 0..40 {
            for ranks in 1..6 {
                let mut next = 0;
                for r in 0..ranks {
                    let s = shard_range(total, ranks, r);
                    assert_eq!(s.start, next);
                    assert!(s.len() as u32 <= padded_shard_slots(total, ranks));
                    next = s.end;
                }
                assert_eq!(next, total);
            }
        }
        assert_eq!(shard_range(10, 4, 0), 0..3);
        assert_eq!(shard_range(10, 4, 3), 8..10);
    }
}
