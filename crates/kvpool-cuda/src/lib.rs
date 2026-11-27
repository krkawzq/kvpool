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
//! rank `r` stores the slots of its `shard_range`.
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
    /// Use the direct host-read kernel when the pool is huge-page backed
    /// and registration succeeds; otherwise stage.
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
}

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
    /// must finish before the engine writes the GPU blocks; 0 for none.
    pub after_stream: u64,
    pub priority: Priority,
}

/// GPU blocks to host slots; same shapes as `LoadRequest`.
#[derive(Clone, Copy, Debug)]
pub struct StoreRequest<'a> {
    pub group: u32,
    pub epoch: PoolEpoch,
    pub gpu_blocks: &'a [u32],
    pub slots: &'a [u32],
    /// Stream that produced the blocks; the engine reads them only after it.
    pub after_stream: u64,
}

/// First half of a sharded load: this rank's shard of `total_slots` slots,
/// exactly `shard_range(total_slots, ranks, rank)` of the full slot list.
#[derive(Clone, Copy, Debug)]
pub struct StageRequest<'a> {
    pub group: u32,
    pub epoch: PoolEpoch,
    pub slots: &'a [u32],
    pub total_slots: u32,
    pub after_stream: u64,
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
    /// Stream on which the all-gather was issued.
    pub after_stream: u64,
    /// Release this staging area when the scatter completes.
    pub release: Option<StagingId>,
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

#[derive(Clone, Debug, Default, PartialEq)]
pub struct EngineStats {
    pub h2d_bytes: u64,
    pub h2d_busy_us: u64,
    pub h2d_jobs: u64,
    pub d2h_bytes: u64,
    pub d2h_busy_us: u64,
    pub d2h_jobs: u64,
    pub failed_jobs: u64,
    pub staging_bytes: u64,
    pub staging_in_use: u64,
    pub gpu_staging_in_use: u64,
    pub inflight_jobs: u64,
    pub zero_copy: bool,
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
    /// staging and starts the copy threads. `pool` stays mapped while the
    /// engine holds the view.
    pub fn new(pool: HostPoolView, layout: KvLayout, cfg: EngineConfig) -> Result<Self, CudaError> {
        let gpu = gpu::CudaGpu::new(cfg.device)?;
        Ok(TransferEngine { inner: engine::Engine::new(std::sync::Arc::new(gpu), pool, layout, cfg, memcpy::CopyKind::Nt)? })
    }

    pub fn epoch(&self) -> PoolEpoch {
        self.inner.epoch()
    }

    /// Switches to a new pool view (daemon restart). Jobs of the old epoch
    /// finish with `EpochChanged`; the old view is dropped once they have.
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
