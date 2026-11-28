//! The engine scenarios on a real GPU (device 0). Run on a GPU host with
//! `cargo test -p kvpool-cuda -- --ignored`.

use std::sync::{Arc, Mutex};

use crate::gpu::{CudaGpu, Gpu, PinnedStaging, Stream};
use crate::tests_engine::{self as sc, DevMem};

struct Cuda {
    gpu: Arc<CudaGpu>,
    delayed_writes: Mutex<Vec<PinnedStaging>>,
}

impl Drop for Cuda {
    fn drop(&mut self) {
        let _ = self.gpu.synchronize();
    }
}

impl DevMem for Cuda {
    fn gpu(&self) -> Arc<dyn Gpu> {
        self.gpu.clone()
    }

    fn write(&self, dst: u64, data: &[u8]) {
        self.gpu.write_sync(dst, data)
    }

    fn read(&self, src: u64, len: usize) -> Vec<u8> {
        self.gpu.read_sync(src, len)
    }

    fn delayed_write(&self, s: Stream, dst: u64, data: Vec<u8>) {
        // About 50 ms of dependent FMAs on H100/H200-class parts, then the
        // write. Retain the staging until the fixture synchronizes.
        let staging = self.gpu.clone().allocate_staging(data.len(), None).unwrap();
        let ptr = staging.host_ptr();
        // SAFETY: the newly allocated staging can hold the source data.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len()) };
        self.delayed_writes.lock().unwrap().push(staging);
        self.gpu.spin(s, 2_000_000);
        self.gpu.h2d(dst, ptr as u64, data.len() as u64, s).unwrap();
    }
}

fn cuda() -> Cuda {
    Cuda { gpu: Arc::new(CudaGpu::new(0).expect("a CUDA device")), delayed_writes: Mutex::default() }
}

#[test]
#[ignore = "needs a GPU"]
fn gpu_round_trip() {
    sc::round_trip(&cuda(), 0, 11, 30);
}

#[test]
#[ignore = "needs a GPU"]
fn gpu_stage_scatter() {
    let c = cuda();
    for (seed, total, ranks) in [(1, 10, 4), (2, 3, 4), (3, 31, 2), (4, 1, 1), (5, 17, 3), (6, 40, 2)] {
        sc::stage_scatter(&c, 0, seed, total, ranks);
    }
}

#[test]
#[ignore = "needs a GPU"]
fn gpu_after_stream() {
    sc::after_stream_orders(&cuda(), 0, false);
}

/// `after_stream: Some(0)` orders after the legacy default stream even
/// though the engine's streams do not synchronize with it implicitly.
#[test]
#[ignore = "needs a GPU"]
fn gpu_after_legacy_stream() {
    sc::after_stream_orders(&cuda(), 0, true);
}

#[test]
#[ignore = "needs a GPU"]
fn gpu_remap_race() {
    sc::remap_race(&cuda(), 0, 300);
}

#[test]
#[ignore = "needs a GPU"]
fn gpu_epoch_remap() {
    sc::epoch_remap(&cuda(), 0);
}

#[test]
#[ignore = "needs a GPU"]
fn gpu_errors() {
    sc::errors(&cuda(), 0);
}

#[test]
#[ignore = "needs a GPU"]
fn gpu_concurrency() {
    sc::concurrency(&cuda(), 0);
}

#[test]
#[ignore = "needs a GPU"]
fn gpu_expedited_shard() {
    sc::expedited_shard_overtakes(&cuda(), 0, 64);
}

/// The public constructor on the real device with the default config.
#[test]
#[ignore = "needs a GPU"]
fn gpu_public_engine() {
    use crate::*;
    let c = cuda();
    let mut rng = sc::Rng::new(5);
    let kv = sc::Kv::random(&c, &mut rng, kvpool_core::Replication::Replicated { ranks: 1 }, 64);
    let pool = sc::Pool::new(kv.group.section_bytes(), 32);
    let layout = KvLayout { device: 0, groups: vec![kv.group.clone()] };
    let e = TransferEngine::new(pool.view(1), layout, EngineConfig::default()).unwrap();
    let bps = kv.group.blocks_per_slot as usize;
    let blocks: Vec<u32> = (0..bps as u32).collect();
    let j = e.store(&StoreRequest { group: sc::GROUP, epoch: kvpool_core::PoolEpoch(1), gpu_blocks: &blocks, slots: &[4], after_stream: None }).unwrap();
    let r = e.wait(&[j], Some(std::time::Duration::from_secs(10)));
    assert_eq!(r[0].status, Ok(()));
    let snap = kv.snapshot(&c);
    assert_eq!(&pool.slot(4)[..kv.group.section_bytes() as usize], &kv.section(&snap, &blocks)[..]);
    assert!(!e.stats().zero_copy);
    e.shutdown();
    kv.free(&c);
}
