//! Engine scenarios shared by the fake-device tests (here) and the GPU tests
//! (`tests_gpu`): random layouts round-tripped through load/store and
//! stage/scatter, epochs, ordering after foreign streams, error paths.

use std::sync::Arc;
use std::time::{Duration, Instant};

use kvpool_core::pool::{MappedClass, MappedSegment};
use kvpool_core::{ClassId, HostPoolView, PoolEpoch, Replication};

use crate::engine::Engine;
use crate::gpu::{fake::FakeGpu, Gpu, Stream};
use crate::memcpy::CopyKind;
use crate::numa::HostBuffer;
use crate::*;

/// Device memory access for checking results.
pub trait DevMem: Send + Sync {
    fn gpu(&self) -> Arc<dyn Gpu>;
    fn write(&self, dst: u64, data: &[u8]);
    fn read(&self, src: u64, len: usize) -> Vec<u8>;
    /// Enqueues on `s`: a delay of tens of milliseconds, then `data` written
    /// to `dst`.
    fn delayed_write(&self, s: Stream, dst: u64, data: Vec<u8>);
}

pub struct Fake(pub Arc<FakeGpu>);

impl DevMem for Fake {
    fn gpu(&self) -> Arc<dyn Gpu> {
        self.0.clone()
    }

    fn write(&self, dst: u64, data: &[u8]) {
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), dst as *mut u8, data.len()) }
    }

    fn read(&self, src: u64, len: usize) -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(src as *const u8, len).to_vec() }
    }

    fn delayed_write(&self, s: Stream, dst: u64, data: Vec<u8>) {
        self.0.run_on(s, move || {
            std::thread::sleep(Duration::from_millis(40));
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), dst as *mut u8, data.len()) }
        });
    }
}

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    pub fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
}

pub const GROUP: u32 = 8;
const HEADER: u64 = 512;

/// Host pool with one class in two segments (NUMA 0 and 1).
pub struct Pool {
    pub buf: HostBuffer,
    pub data_bytes: u64,
    pub slot_bytes: u64,
    pub nslots: u32,
}

impl Pool {
    pub fn new(data_bytes: u64, nslots: u32) -> Pool {
        let slot_bytes = (data_bytes + HEADER).next_multiple_of(4096);
        let buf = HostBuffer::new((slot_bytes * nslots as u64) as usize, None).unwrap();
        Pool { buf, data_bytes, slot_bytes, nslots }
    }

    pub fn view(&self, epoch: u64) -> HostPoolView {
        let half = self.nslots / 2;
        let base = self.buf.ptr as u64;
        let seg = |first: u32, n: u32, numa| MappedSegment { numa, first_slot: first, nslots: n, base_ptr: base + first as u64 * self.slot_bytes, len: n as u64 * self.slot_bytes };
        HostPoolView {
            epoch: PoolEpoch(epoch),
            classes: vec![MappedClass {
                id: ClassId(1),
                slot_bytes: self.slot_bytes,
                data_bytes: self.data_bytes,
                nslots: self.nslots,
                groups: vec![GROUP],
                segments: vec![seg(0, half, 0), seg(half, self.nslots - half, 1)],
            }],
            owner: None,
        }
    }

    /// The pool is shared memory written by the engine as well; tests
    /// only touch slots no job is using.
    #[allow(clippy::mut_from_ref)]
    pub fn slot(&self, s: u32) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.buf.ptr.add((s as u64 * self.slot_bytes) as usize), self.slot_bytes as usize) }
    }
}

/// KV tensors on the device plus the group layout describing them.
pub struct Kv {
    pub group: GroupLayout,
    pub bytes: Vec<u64>,
}

impl Kv {
    pub fn random(dm: &dyn DevMem, rng: &mut Rng, replication: Replication, num_blocks: u32) -> Kv {
        let ntensors = 1 + rng.below(4) as usize;
        let bps = 1 + rng.below(3) as u32;
        let pages = [16u64, 48, 100, 512, 4032, 4096, 7, 1000];
        let mut tensors = Vec::new();
        let mut bytes = Vec::new();
        for _ in 0..ntensors {
            let page = pages[rng.below(pages.len() as u64) as usize];
            let offset = rng.below(3) * 16 + if rng.below(4) == 0 { 3 } else { 0 };
            let stride = page + offset + rng.below(3) * 64;
            let total = stride * num_blocks as u64;
            let base = dm.gpu().alloc(total).unwrap();
            dm.write(base, &rng.bytes(total as usize));
            tensors.push(TensorLayout { base_ptr: base, num_blocks, block_stride_bytes: stride, page_bytes: page, page_offset: offset });
            bytes.push(total);
        }
        Kv { group: GroupLayout { group_id: GROUP, blocks_per_slot: bps, replication, tensors }, bytes }
    }

    pub fn snapshot(&self, dm: &dyn DevMem) -> Vec<Vec<u8>> {
        self.group.tensors.iter().zip(&self.bytes).map(|(t, &n)| dm.read(t.base_ptr, n as usize)).collect()
    }

    pub fn scramble(&self, dm: &dyn DevMem, rng: &mut Rng) {
        for (t, &n) in self.group.tensors.iter().zip(&self.bytes) {
            dm.write(t.base_ptr, &rng.bytes(n as usize));
        }
    }

    /// The frozen section layout of `blocks` (one slot) from a snapshot.
    pub fn section(&self, snap: &[Vec<u8>], blocks: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for (t, b) in self.group.tensors.iter().zip(snap) {
            for &blk in blocks {
                let a = (blk as u64 * t.block_stride_bytes + t.page_offset) as usize;
                out.extend_from_slice(&b[a..a + t.page_bytes as usize]);
            }
        }
        out
    }

    /// `snap` with `blocks` overwritten by `section`.
    pub fn apply(&self, snap: &mut [Vec<u8>], blocks: &[u32], section: &[u8]) {
        let mut off = 0;
        for (t, b) in self.group.tensors.iter().zip(snap.iter_mut()) {
            for &blk in blocks {
                let a = (blk as u64 * t.block_stride_bytes + t.page_offset) as usize;
                let n = t.page_bytes as usize;
                b[a..a + n].copy_from_slice(&section[off..off + n]);
                off += n;
            }
        }
    }

    pub fn free(&self, dm: &dyn DevMem) {
        for t in &self.group.tensors {
            dm.gpu().free(t.base_ptr);
        }
    }
}

pub fn data_bytes(g: &GroupLayout) -> u64 {
    g.section_bytes() * if let Replication::PerRank { ranks } = g.replication { ranks as u64 } else { 1 }
}

pub fn small_cfg(device: i32, rank: u32, ranks: u32) -> EngineConfig {
    EngineConfig {
        device,
        tp: TpRank { rank, ranks },
        staging_bytes: 8 * (64 << 10),
        chunk_bytes: 64 << 10,
        copy_threads: 3,
        numa: None,
        cpus: Vec::new(),
        gpu_staging_bytes: 4 << 20,
        zero_copy: ZeroCopy::Auto,
        prefault_write: true,
        prefault_bytes_per_sec: DEFAULT_PREFAULT_BYTES_PER_SEC,
    }
}

fn engine(dm: &dyn DevMem, pool: &Pool, epoch: u64, group: &GroupLayout, cfg: EngineConfig) -> Engine {
    let layout = KvLayout { device: cfg.device, groups: vec![group.clone()] };
    Engine::new(dm.gpu(), pool.view(epoch), layout, cfg, CopyKind::Nt).unwrap()
}

fn ok(results: Vec<JobResult>, jobs: &[JobId]) {
    assert_eq!(results.len(), jobs.len(), "{results:?}");
    for r in results {
        assert!(jobs.contains(&r.job));
        assert_eq!(r.status, Ok(()), "{r:?}");
    }
}

/// Random layouts: store random KV into slots, check the slot bytes against
/// the frozen layout (and that headers and other ranks' sections are left
/// alone), scramble the KV, load back, check every byte of the tensors.
pub fn round_trip(dm: &dyn DevMem, device: i32, seed: u64, iterations: usize) {
    let mut rng = Rng::new(seed);
    for it in 0..iterations {
        let ranks = 1 + rng.below(3) as u32;
        let rank = rng.below(ranks as u64) as u32;
        let replication = if rng.below(2) == 0 { Replication::Replicated { ranks } } else { Replication::PerRank { ranks } };
        let kv = Kv::random(dm, &mut rng, replication, 96);
        let g = &kv.group;
        let pool = Pool::new(data_bytes(g), 64);
        for s in 0..pool.nslots {
            let b = rng.bytes(pool.slot_bytes as usize);
            pool.slot(s).copy_from_slice(&b);
        }
        let before: Vec<Vec<u8>> = (0..pool.nslots).map(|s| pool.slot(s).to_vec()).collect();
        let mut cfg = small_cfg(device, rank, ranks);
        cfg.chunk_bytes = [64 << 10, 128 << 10][rng.below(2) as usize];
        cfg.staging_bytes = cfg.chunk_bytes * (2 + rng.below(6));
        let e = engine(dm, &pool, 1, g, cfg);
        let bps = g.blocks_per_slot as usize;
        let n = 1 + rng.below((96 / bps as u64).min(40)) as usize;
        let mut slots: Vec<u32> = (0..pool.nslots).collect();
        for i in 0..slots.len() {
            let k = rng.below(slots.len() as u64) as usize;
            slots.swap(i, k);
        }
        slots.truncate(n);
        let mut blocks: Vec<u32> = (0..96).collect();
        for i in 0..blocks.len() {
            let k = rng.below(blocks.len() as u64) as usize;
            blocks.swap(i, k);
        }
        blocks.truncate(n * bps);
        let snap = kv.snapshot(dm);
        let section = g.section_bytes() as usize;
        let (sec_off, _) = g.replication.section(pool.data_bytes, rank);
        let sec_off = sec_off as usize;

        // Store in two jobs to exercise concurrency.
        let half = n / 2;
        let j1 = e.store(&StoreRequest { group: GROUP, epoch: PoolEpoch(1), gpu_blocks: &blocks[..half * bps], slots: &slots[..half], after_stream: None }).unwrap();
        let j2 = e.store(&StoreRequest { group: GROUP, epoch: PoolEpoch(1), gpu_blocks: &blocks[half * bps..], slots: &slots[half..], after_stream: None }).unwrap();
        ok(e.wait(&[j1, j2], Some(Duration::from_secs(30))), &[j1, j2]);
        for s in 0..pool.nslots {
            let got = pool.slot(s);
            match slots.iter().position(|&x| x == s) {
                Some(i) => {
                    let want = kv.section(&snap, &blocks[i * bps..(i + 1) * bps]);
                    assert_eq!(&got[sec_off..sec_off + section], &want[..], "iteration {it} slot {s}");
                    assert_eq!(&got[..sec_off], &before[s as usize][..sec_off]);
                    assert_eq!(&got[sec_off + section..], &before[s as usize][sec_off + section..]);
                }
                None => assert_eq!(got, &before[s as usize][..]),
            }
        }

        kv.scramble(dm, &mut rng);
        let scrambled = kv.snapshot(dm);
        let mut want = scrambled.clone();
        for (i, &s) in slots.iter().enumerate() {
            let sec = pool.slot(s)[sec_off..sec_off + section].to_vec();
            kv.apply(&mut want, &blocks[i * bps..(i + 1) * bps], &sec);
        }
        let prio = if rng.below(2) == 0 { Priority::Normal } else { Priority::Expedited };
        let j = e.load(&LoadRequest { group: GROUP, epoch: PoolEpoch(1), slots: &slots, gpu_blocks: &blocks, after_stream: None, priority: prio }).unwrap();
        let r = e.wait(&[j], Some(Duration::from_secs(30)));
        ok(r.clone(), &[j]);
        assert_eq!(r[0].bytes, (n * section) as u64);
        assert_eq!(kv.snapshot(dm), want, "iteration {it}: load");
        let st = e.stats();
        assert_eq!(st.h2d_jobs, 1);
        assert_eq!(st.d2h_jobs, 2);
        assert_eq!(st.h2d_bytes, (n * section) as u64);
        assert_eq!(st.inflight_jobs, 0);
        assert_eq!(st.staging_in_use, 0);
        assert_eq!(st.job_seconds[JobKind::Load as usize].count, 1);
        assert_eq!(st.job_seconds[JobKind::Store as usize].count, 2);
        assert_eq!(st.bandwidth[H2D].count, 1);
        assert_eq!(st.bandwidth[D2H].count, 1 + u64::from(half > 0), "empty jobs have no bandwidth");
        assert!(st.bandwidth[H2D].sum > 0.0);
        e.shutdown();
        kv.free(dm);
    }
}

/// Sharded load over `ranks` engines: each stages its shard, the test
/// all-gathers by copying shards between the areas, every rank scatters.
pub fn stage_scatter(dm: &dyn DevMem, device: i32, seed: u64, total: u32, ranks: u32) {
    let mut rng = Rng::new(seed);
    let kvs: Vec<Kv> = {
        let first = Kv::random(dm, &mut rng, Replication::Replicated { ranks }, 128);
        let mut v = vec![first];
        for _ in 1..ranks {
            // Same shape per rank, separate memory.
            let g = &v[0].group;
            let tensors = g
                .tensors
                .iter()
                .map(|t| {
                    let base = dm.gpu().alloc(t.block_stride_bytes * t.num_blocks as u64).unwrap();
                    TensorLayout { base_ptr: base, ..*t }
                })
                .collect();
            let bytes = v[0].bytes.clone();
            v.push(Kv { group: GroupLayout { tensors, ..g.clone() }, bytes });
        }
        v
    };
    let g0 = &kvs[0].group;
    let bps = g0.blocks_per_slot as usize;
    let priority = if seed % 2 == 0 { Priority::Expedited } else { Priority::Normal };
    let pool = Pool::new(g0.section_bytes(), 300);
    for s in 0..pool.nslots {
        let b = rng.bytes(pool.slot_bytes as usize);
        pool.slot(s).copy_from_slice(&b);
    }
    let engines: Vec<Engine> = kvs.iter().enumerate().map(|(r, kv)| engine(dm, &pool, 5, &kv.group, small_cfg(device, r as u32, ranks))).collect();
    let slots: Vec<u32> = (0..total).map(|i| (i * 7 + 3) % pool.nslots).collect();
    let blocks: Vec<u32> = (0..total as usize * bps).map(|i| ((i * 13 + 5) % 128) as u32).collect();
    // Distinct slots, distinct blocks.
    assert!(total as usize <= 128 / bps);

    let mut staged = Vec::new();
    for (r, e) in engines.iter().enumerate() {
        let sh = shard_range(total, ranks, r as u32);
        let st = e.stage(&StageRequest { group: GROUP, epoch: PoolEpoch(5), slots: &slots[sh.start as usize..sh.end as usize], total_slots: total, after_stream: None, priority }).unwrap();
        assert_eq!(st.shard_slots, padded_shard_slots(total, ranks));
        assert_eq!(st.shard_bytes, st.shard_slots as u64 * g0.section_bytes());
        assert_eq!(st.shard_offset, r as u64 * st.shard_bytes);
        assert_eq!(st.gather_bytes, ranks as u64 * st.shard_bytes);
        staged.push(st);
    }
    for (e, st) in engines.iter().zip(&staged) {
        ok(e.wait(&[st.job], Some(Duration::from_secs(30))), &[st.job]);
    }
    // Shard contents: sections back to back, zero padded.
    let section = g0.section_bytes() as usize;
    for (r, st) in staged.iter().enumerate() {
        let got = dm.read(st.gather_ptr + st.shard_offset, st.shard_bytes as usize);
        let sh = shard_range(total, ranks, r as u32);
        for (k, j) in sh.clone().enumerate() {
            assert_eq!(&got[k * section..(k + 1) * section], &pool.slot(slots[j as usize])[..section], "rank {r} slot {j}");
        }
        assert!(got[sh.len() * section..].iter().all(|&b| b == 0), "padding of rank {r}");
    }
    // All-gather.
    let shards: Vec<Vec<u8>> = staged.iter().map(|st| dm.read(st.gather_ptr + st.shard_offset, st.shard_bytes as usize)).collect();
    for st in &staged {
        for (r, sh) in shards.iter().enumerate() {
            dm.write(st.gather_ptr + r as u64 * st.shard_bytes, sh);
        }
    }
    let mut jobs = Vec::new();
    for (e, st) in engines.iter().zip(&staged) {
        let j = e.scatter(&ScatterRequest { group: GROUP, gathered_ptr: st.gather_ptr, gathered_bytes: st.gather_bytes, total_slots: total, gpu_blocks: &blocks, after_stream: None, release: Some(st.id), priority }).unwrap();
        jobs.push(j);
    }
    for (e, (j, kv)) in engines.iter().zip(jobs.iter().zip(&kvs)) {
        ok(e.wait(&[*j], Some(Duration::from_secs(30))), &[*j]);
        let snap = kv.snapshot(dm);
        for (i, &s) in slots.iter().enumerate() {
            assert_eq!(kv.section(&snap, &blocks[i * bps..(i + 1) * bps]), &pool.slot(s)[..section], "scatter slot {i}");
        }
        let st = e.stats();
        assert_eq!(st.gpu_staging_in_use, 0, "area released by the scatter");
        assert_eq!((st.job_seconds[JobKind::Stage as usize].count, st.job_seconds[JobKind::Scatter as usize].count), (1, 1));
        assert_eq!(st.h2d_jobs, 1, "a stage is an h2d job, a scatter is not");
    }
    for e in &engines {
        e.shutdown();
    }
    for kv in &kvs {
        kv.free(dm);
    }
}

/// The engine touches GPU blocks only after `after_stream`'s earlier work,
/// on a stream of the test's own or (`legacy`) the legacy default stream 0.
pub fn after_stream_orders(dm: &dyn DevMem, device: i32, legacy: bool) {
    let mut rng = Rng::new(77);
    let kv = Kv::random(dm, &mut rng, Replication::Replicated { ranks: 1 }, 32);
    let g = &kv.group;
    let bps = g.blocks_per_slot as usize;
    let pool = Pool::new(g.section_bytes(), 8);
    let e = engine(dm, &pool, 1, g, small_cfg(device, 0, 1));
    let gpu = dm.gpu();
    let s = if legacy { 0 } else { gpu.stream(false).unwrap() };
    let blocks: Vec<u32> = (0..bps as u32).collect();
    let t = g.tensors[0];
    let page_addr = t.base_ptr + t.page_offset;

    // Load after a late write: the load wins.
    for b in pool.slot(0).iter_mut() {
        *b = 0x5A;
    }
    dm.delayed_write(s, page_addr, vec![0xEE; t.page_bytes as usize]);
    let j = e.load(&LoadRequest { group: GROUP, epoch: PoolEpoch(1), slots: &[0], gpu_blocks: &blocks, after_stream: Some(s), priority: Priority::Expedited }).unwrap();
    ok(e.wait(&[j], Some(Duration::from_secs(30))), &[j]);
    assert!(dm.read(page_addr, t.page_bytes as usize).iter().all(|&b| b == 0x5A));

    // Store after a late write: the store sees it.
    dm.delayed_write(s, page_addr, vec![0x33; t.page_bytes as usize]);
    let j = e.store(&StoreRequest { group: GROUP, epoch: PoolEpoch(1), gpu_blocks: &blocks, slots: &[1], after_stream: Some(s) }).unwrap();
    ok(e.wait(&[j], Some(Duration::from_secs(30))), &[j]);
    assert!(pool.slot(1)[..t.page_bytes as usize].iter().all(|&b| b == 0x33));
    e.shutdown();
    gpu.synchronize().unwrap();
    if !legacy {
        gpu.destroy_stream(s);
    }
    kv.free(dm);
}

/// Submissions racing `remap`: a request of the epoch read from the engine
/// is refused, or ends with `EpochChanged`, only for a later epoch; one of
/// the epoch `remap` has just set is accepted and completes.
pub fn remap_race(dm: &dyn DevMem, device: i32, remaps: u64) {
    use std::sync::atomic::{AtomicBool, Ordering};
    let mut rng = Rng::new(31);
    let kv = Kv::random(dm, &mut rng, Replication::Replicated { ranks: 1 }, 16);
    let g = &kv.group;
    let blocks: Vec<u32> = (0..g.blocks_per_slot).collect();
    let pool = Pool::new(g.section_bytes(), 8);
    let cfg = EngineConfig { prefault_write: false, ..small_cfg(device, 0, 1) };
    let e = engine(dm, &pool, 1, g, cfg);
    let later = |r: &Result<(), CudaError>| match r {
        Ok(()) => true,
        Err(CudaError::EpochChanged { engine, request }) => engine.0 > request.0,
        Err(_) => false,
    };
    let stop = AtomicBool::new(false);
    let submitted = std::thread::scope(|scope| {
        let racer = scope.spawn(|| {
            let mut n = 0;
            while !stop.load(Ordering::Acquire) {
                let mut batch = Vec::new();
                for _ in 0..256 {
                    let epoch = e.epoch();
                    let r = e.store(&StoreRequest { group: GROUP, epoch, gpu_blocks: &blocks, slots: &[0], after_stream: None });
                    match r {
                        Ok(j) => batch.push(j),
                        Err(err) => assert!(later(&Err(err.clone())), "epoch {epoch:?} refused: {err:?}"),
                    }
                }
                let r = e.wait(&batch, Some(Duration::from_secs(30)));
                assert_eq!(r.len(), batch.len());
                for r in r {
                    assert!(later(&r.status), "{r:?}");
                }
                n += batch.len();
            }
            n
        });
        // Stops the racer however this thread leaves the scope.
        struct Stop<'a>(&'a AtomicBool);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let guard = Stop(&stop);
        for k in 2..2 + remaps {
            e.remap(pool.view(k)).unwrap();
            let j = e.store(&StoreRequest { group: GROUP, epoch: PoolEpoch(k), gpu_blocks: &blocks, slots: &[1], after_stream: None }).unwrap();
            ok(e.wait(&[j], Some(Duration::from_secs(30))), &[j]);
        }
        drop(guard);
        racer.join().unwrap()
    });
    assert!(submitted > 0);
    e.shutdown();
    kv.free(dm);
}

/// Old-epoch jobs end with `EpochChanged` or completed before the remap;
/// old-epoch submissions are refused; the new epoch works.
pub fn epoch_remap(dm: &dyn DevMem, device: i32) {
    let mut rng = Rng::new(9);
    let kv = Kv::random(dm, &mut rng, Replication::Replicated { ranks: 1 }, 128);
    let g = &kv.group;
    let bps = g.blocks_per_slot as usize;
    let pool = Pool::new(g.section_bytes(), 128);
    let pool2 = Pool::new(g.section_bytes(), 128);
    let e = engine(dm, &pool, 1, g, small_cfg(device, 0, 1));
    let slots: Vec<u32> = (0..128 / bps as u32).collect();
    let blocks: Vec<u32> = (0..slots.len() * bps).map(|b| b as u32).collect();
    let mut jobs = Vec::new();
    for _ in 0..20 {
        jobs.push(e.load(&LoadRequest { group: GROUP, epoch: PoolEpoch(1), slots: &slots, gpu_blocks: &blocks, after_stream: None, priority: Priority::Normal }).unwrap());
        jobs.push(e.store(&StoreRequest { group: GROUP, epoch: PoolEpoch(1), gpu_blocks: &blocks, slots: &slots, after_stream: None }).unwrap());
    }
    e.remap(pool2.view(2)).unwrap();
    assert_eq!(e.epoch(), PoolEpoch(2));
    let r = e.wait(&jobs, Some(Duration::from_secs(60)));
    assert_eq!(r.len(), jobs.len());
    let changed = r.iter().filter(|r| r.status == Err(CudaError::EpochChanged { engine: PoolEpoch(2), request: PoolEpoch(1) })).count();
    assert!(r.iter().all(|r| r.status.is_ok() || r.status == Err(CudaError::EpochChanged { engine: PoolEpoch(2), request: PoolEpoch(1) })));
    assert!(changed > 0, "some of 40 queued jobs were still in flight");
    let err = e.load(&LoadRequest { group: GROUP, epoch: PoolEpoch(1), slots: &slots, gpu_blocks: &blocks, after_stream: None, priority: Priority::Normal });
    assert_eq!(err, Err(CudaError::EpochChanged { engine: PoolEpoch(2), request: PoolEpoch(1) }));
    let err = e.stage(&StageRequest { group: GROUP, epoch: PoolEpoch(1), slots: &slots, total_slots: slots.len() as u32, after_stream: None, priority: Priority::Normal });
    assert!(matches!(err, Err(CudaError::EpochChanged { .. })));
    let j = e.store(&StoreRequest { group: GROUP, epoch: PoolEpoch(2), gpu_blocks: &blocks[..bps], slots: &[3], after_stream: None }).unwrap();
    ok(e.wait(&[j], Some(Duration::from_secs(30))), &[j]);
    let st = e.stats();
    assert_eq!(st.failed_jobs, changed as u64);
    assert_eq!(st.failed(JobKind::Load, FailReason::Epoch) + st.failed(JobKind::Store, FailReason::Epoch), changed as u64 + 1, "aborted jobs and the refused load");
    assert_eq!(st.failed(JobKind::Stage, FailReason::Epoch), 1);
    let snap = kv.snapshot(dm);
    assert_eq!(&pool2.slot(3)[..g.section_bytes() as usize], &kv.section(&snap, &blocks[..bps])[..]);
    e.shutdown();
    kv.free(dm);
}

/// Argument errors, staging exhaustion and shutdown.
pub fn errors(dm: &dyn DevMem, device: i32) {
    let mut rng = Rng::new(3);
    let kv = Kv::random(dm, &mut rng, Replication::Replicated { ranks: 2 }, 16);
    let g = &kv.group;
    let bps = g.blocks_per_slot as usize;
    let pool = Pool::new(g.section_bytes(), 16);
    let e = engine(dm, &pool, 1, g, small_cfg(device, 1, 2));
    let blocks: Vec<u32> = vec![0; bps];
    let load = |group, slots: &[u32], gpu_blocks: &[u32]| e.load(&LoadRequest { group, epoch: PoolEpoch(1), slots, gpu_blocks, after_stream: None, priority: Priority::Normal });
    let inval = |r: Result<JobId, CudaError>| assert!(matches!(r, Err(CudaError::InvalidArgument(_))), "{r:?}");
    inval(load(99, &[0], &blocks));
    inval(load(GROUP, &[0], &blocks[1..]));
    inval(load(GROUP, &[16], &blocks));
    inval(load(GROUP, &[0], &vec![16; bps]));
    // Rank 1 of 2 stages exactly shard 1.
    let stage = |slots: &[u32], total| e.stage(&StageRequest { group: GROUP, epoch: PoolEpoch(1), slots, total_slots: total, after_stream: None, priority: Priority::Normal });
    assert!(matches!(stage(&[0, 1], 3), Err(CudaError::InvalidArgument(_))));
    let st = stage(&[2], 3).unwrap();
    inval(e.scatter(&ScatterRequest { group: GROUP, gathered_ptr: st.gather_ptr, gathered_bytes: st.gather_bytes - 1, total_slots: 3, gpu_blocks: &vec![0; 3 * bps], after_stream: None, release: None, priority: Priority::Normal }));
    inval(e.scatter(&ScatterRequest { group: GROUP, gathered_ptr: st.gather_ptr, gathered_bytes: st.gather_bytes, total_slots: 3, gpu_blocks: &vec![0; 3 * bps], after_stream: None, release: Some(StagingId(12345)), priority: Priority::Normal }));
    e.release_staging(st.id);
    // A gather area larger than all of device staging can never fit.
    let arena = 4 << 20; // gpu_staging_bytes of small_cfg
    let huge = (arena / g.section_bytes() + 2) as u32 * 2;
    let shard = shard_range(huge, 2, 1);
    let many: Vec<u32> = (shard.start..shard.end).map(|i| i % 16).collect();
    assert!(matches!(stage(&many, huge), Err(CudaError::InvalidArgument(_))));
    // Areas that fit one at a time run out.
    let per = (512 << 10) / g.section_bytes().max(1);
    let total = (per.max(1) as u32) * 2;
    let shard = shard_range(total, 2, 1);
    let some: Vec<u32> = (shard.start..shard.end).map(|i| i % 16).collect();
    let mut held = Vec::new();
    let exhausted = loop {
        match stage(&some, total) {
            Ok(st) => held.push(st),
            Err(err) => break err,
        }
        assert!(held.len() < 100);
    };
    assert_eq!(exhausted, CudaError::StagingExhausted);
    for st in &held {
        e.wait(&[st.job], Some(Duration::from_secs(30)));
        e.release_staging(st.id);
    }
    assert!(stage(&some, total).is_ok());
    // Per-rank groups cannot be sharded.
    let mut pr = kv.group.clone();
    pr.replication = Replication::PerRank { ranks: 2 };
    let pool2 = Pool::new(2 * pr.section_bytes(), 4);
    let e2 = engine(dm, &pool2, 1, &pr, small_cfg(device, 1, 2));
    assert!(matches!(e2.stage(&StageRequest { group: GROUP, epoch: PoolEpoch(1), slots: &[1], total_slots: 2, after_stream: None, priority: Priority::Normal }), Err(CudaError::InvalidArgument(_))));
    // Zero copy cannot be forced; mismatched devices are refused.
    let layout = KvLayout { device, groups: vec![kv.group.clone()] };
    let mut cfg = small_cfg(device, 1, 2);
    cfg.zero_copy = ZeroCopy::Force;
    assert!(matches!(Engine::new(dm.gpu(), pool.view(1), layout.clone(), cfg, CopyKind::Nt), Err(CudaError::Unsupported(_))));
    let cfg = small_cfg(device + 1, 1, 2);
    assert!(matches!(Engine::new(dm.gpu(), pool.view(1), layout, cfg, CopyKind::Nt), Err(CudaError::InvalidArgument(_))));
    // Empty requests complete at once.
    let j = load(GROUP, &[], &[]).unwrap();
    ok(e.wait(&[j], Some(Duration::from_secs(5))), &[j]);
    e.shutdown();
    e.shutdown();
    assert_eq!(load(GROUP, &[0], &blocks), Err(CudaError::ShutDown));
    assert_eq!(e.remap(pool.view(3)), Err(CudaError::ShutDown));
    let st = e.stats();
    assert_eq!(st.failed(JobKind::Load, FailReason::Invalid), 4);
    assert_eq!(st.failed(JobKind::Load, FailReason::Shutdown), 1);
    assert_eq!(st.failed(JobKind::Stage, FailReason::Invalid), 2);
    assert_eq!(st.failed(JobKind::Scatter, FailReason::Invalid), 2);
    assert_eq!(st.staging_exhausted, 1);
    assert_eq!(st.failed_jobs, 0, "refusals are not accepted jobs");
    e2.shutdown();
    kv.free(dm);
}

/// Many concurrent jobs of every kind: each is reported exactly once, by
/// `poll` or `wait`, and the data of the last writer is right.
pub fn concurrency(dm: &dyn DevMem, device: i32) {
    let mut rng = Rng::new(21);
    let kv = Kv::random(dm, &mut rng, Replication::Replicated { ranks: 1 }, 256);
    let g = &kv.group;
    let bps = g.blocks_per_slot as usize;
    let pool = Pool::new(g.section_bytes(), 256);
    let e = Arc::new(engine(dm, &pool, 1, g, small_cfg(device, 0, 1)));
    let nslots = 256 / bps as u32;
    let mut handles = Vec::new();
    for t in 0..4u32 {
        let e = e.clone();
        handles.push(std::thread::spawn(move || {
            let mut ids = Vec::new();
            for k in 0..40u32 {
                let slot = (t * 40 + k) % nslots;
                let slots = [slot];
                let blocks: Vec<u32> = (0..bps as u32).map(|b| slot * bps as u32 + b).collect();
                let id = if k % 3 == 0 {
                    e.store(&StoreRequest { group: GROUP, epoch: PoolEpoch(1), gpu_blocks: &blocks, slots: &slots, after_stream: None })
                } else {
                    let priority = if k % 3 == 1 { Priority::Expedited } else { Priority::Normal };
                    e.load(&LoadRequest { group: GROUP, epoch: PoolEpoch(1), slots: &slots, gpu_blocks: &blocks, after_stream: None, priority })
                };
                ids.push(id.unwrap());
            }
            ids
        }));
    }
    let ids: Vec<JobId> = handles.into_iter().flat_map(|h| h.join().unwrap()).collect();
    let mut seen = std::collections::HashSet::new();
    let deadline = std::time::Instant::now() + Duration::from_secs(60);
    while seen.len() < ids.len() {
        assert!(std::time::Instant::now() < deadline);
        let (a, b) = ids.split_at(ids.len() / 2);
        let mut got = e.poll();
        got.extend(e.wait(a, Some(Duration::from_millis(5))));
        got.extend(e.wait(b, Some(Duration::from_millis(5))));
        for r in got {
            assert_eq!(r.status, Ok(()));
            assert!(seen.insert(r.job), "job {:?} reported twice", r.job);
        }
    }
    assert!(e.poll().is_empty());
    assert!(e.wait(&ids, Some(Duration::from_millis(1))).is_empty(), "reported jobs are not waited for");
    let st = e.stats();
    assert_eq!(st.inflight_jobs, 0);
    assert_eq!(st.h2d_jobs + st.d2h_jobs, ids.len() as u64);
    assert!(st.h2d_busy_us > 0 && st.d2h_busy_us > 0);
    e.shutdown();
    kv.free(dm);
}

/// A sharded load submitted `Expedited` (stage and scatter) completes while
/// a large batch of normal loads submitted before it is still running.
pub fn expedited_shard_overtakes(dm: &dyn DevMem, device: i32, normal_jobs: usize) {
    let page = 64u64 << 10;
    let nblocks = 256u32;
    let base = dm.gpu().alloc(page * nblocks as u64).unwrap();
    let tensor = TensorLayout { base_ptr: base, num_blocks: nblocks, block_stride_bytes: page, page_bytes: page, page_offset: 0 };
    let group = GroupLayout { group_id: GROUP, blocks_per_slot: 1, replication: Replication::Replicated { ranks: 2 }, tensors: vec![tensor] };
    let pool = Pool::new(page, 256);
    let mut rng = Rng::new(31);
    for s in 0..pool.nslots {
        let b = rng.bytes(pool.slot_bytes as usize);
        pool.slot(s).copy_from_slice(&b);
    }
    let cfg = EngineConfig { chunk_bytes: 256 << 10, staging_bytes: 16 * (256 << 10), gpu_staging_bytes: 8 << 20, ..small_cfg(device, 0, 2) };
    let e = engine(dm, &pool, 1, &group, cfg);
    let slots: Vec<u32> = (0..128).collect();
    let t0 = Instant::now();
    let normals: Vec<JobId> = (0..normal_jobs)
        .map(|_| e.load(&LoadRequest { group: GROUP, epoch: PoolEpoch(1), slots: &slots, gpu_blocks: &slots, after_stream: None, priority: Priority::Normal }).unwrap())
        .collect();
    // Slots 200..216 into blocks 200..216; this rank stages the first half.
    let total = 16u32;
    let xslots: Vec<u32> = (200..200 + total).collect();
    let sh = shard_range(total, 2, 0);
    let st = e
        .stage(&StageRequest { group: GROUP, epoch: PoolEpoch(1), slots: &xslots[sh.start as usize..sh.end as usize], total_slots: total, after_stream: None, priority: Priority::Expedited })
        .unwrap();
    ok(e.wait(&[st.job], Some(Duration::from_secs(30))), &[st.job]);
    // The peer's shard, as the all-gather delivers it.
    let peer: Vec<u8> = (sh.end..total).flat_map(|i| pool.slot(xslots[i as usize])[..page as usize].to_vec()).collect();
    dm.write(st.gather_ptr + st.shard_bytes, &peer);
    let j = e
        .scatter(&ScatterRequest {
            group: GROUP,
            gathered_ptr: st.gather_ptr,
            gathered_bytes: st.gather_bytes,
            total_slots: total,
            gpu_blocks: &xslots,
            after_stream: None,
            release: Some(st.id),
            priority: Priority::Expedited,
        })
        .unwrap();
    ok(e.wait(&[j], Some(Duration::from_secs(30))), &[j]);
    let expedited = t0.elapsed();
    let mut finished = e.poll();
    let early = finished.len();
    finished.extend(e.wait(&normals, Some(Duration::from_secs(120))));
    let all = t0.elapsed();
    assert_eq!(finished.len(), normal_jobs);
    assert!(finished.iter().all(|r| r.status.is_ok()));
    assert!(early < normal_jobs, "the sharded load finished before the normal batch");
    assert!(expedited * 2 < all, "sharded load took {expedited:?}, the normal batch {all:?}");
    for (k, &s) in xslots.iter().enumerate() {
        assert_eq!(dm.read(base + s as u64 * page, page as usize), &pool.slot(xslots[k])[..page as usize], "slot {s}");
    }
    let stats = e.stats();
    assert_eq!(stats.job_seconds[JobKind::Load as usize].count, normal_jobs as u64);
    assert_eq!((stats.job_seconds[JobKind::Stage as usize].count, stats.job_seconds[JobKind::Scatter as usize].count), (1, 1));
    assert_eq!(stats.bandwidth[H2D].count, normal_jobs as u64 + 1);
    e.shutdown();
    dm.gpu().free(base);
}

fn fake(delay_us: u64) -> Fake {
    Fake(Arc::new(FakeGpu::new(delay_us)))
}

#[test]
fn fake_round_trip() {
    round_trip(&fake(0), 0, 1, 25);
    round_trip(&fake(300), 0, 2, 8);
}

#[test]
fn fake_stage_scatter() {
    for (seed, total, ranks) in [(1, 10, 4), (2, 3, 4), (3, 31, 2), (4, 1, 1), (5, 17, 3)] {
        stage_scatter(&fake(200), 0, seed, total, ranks);
    }
}

#[test]
fn fake_after_stream() {
    after_stream_orders(&fake(0), 0, false);
    after_stream_orders(&fake(0), 0, true);
}

#[test]
fn fake_remap_race() {
    remap_race(&fake(20), 0, 300);
}

/// A device error after a chunk's copy was queued breaks the engine: that
/// job and the queued ones fail, later submissions are refused with the
/// error, and every chunk comes back.
#[test]
fn fake_queued_issue_error_breaks_the_engine() {
    let f = fake(200);
    let mut rng = Rng::new(21);
    let kv = Kv::random(&f, &mut rng, Replication::Replicated { ranks: 1 }, 64);
    let g = &kv.group;
    let bps = g.blocks_per_slot as usize;
    let pool = Pool::new(g.section_bytes(), 64);
    let e = engine(&f, &pool, 1, g, small_cfg(0, 0, 1));
    let slots: Vec<u32> = (0..(64 / bps) as u32).collect();
    let blocks: Vec<u32> = (0..(slots.len() * bps) as u32).collect();
    f.0.fail_records.store(1, std::sync::atomic::Ordering::Release);
    let injected = CudaError::Cuda { code: 999, message: "injected record failure".into() };
    let mut jobs = Vec::new();
    for _ in 0..8 {
        match e.load(&LoadRequest { group: GROUP, epoch: PoolEpoch(1), slots: &slots, gpu_blocks: &blocks, after_stream: None, priority: Priority::Normal }) {
            Ok(j) => jobs.push(j),
            Err(err) => assert_eq!(err, injected),
        }
    }
    assert!(!jobs.is_empty());
    let r = e.wait(&jobs, Some(Duration::from_secs(30)));
    assert_eq!(r.len(), jobs.len(), "{r:?}");
    assert!(r.iter().all(|r| r.status == Err(injected.clone())), "{r:?}");
    let err = e.store(&StoreRequest { group: GROUP, epoch: PoolEpoch(1), gpu_blocks: &blocks[..bps], slots: &[0], after_stream: None });
    assert_eq!(err, Err(injected));
    let st = e.stats();
    assert_eq!((st.staging_in_use, st.inflight_jobs), (0, 0));
    e.shutdown();
    kv.free(&f);
}

#[test]
fn fake_epoch_remap() {
    epoch_remap(&fake(300), 0);
}

#[test]
fn fake_errors() {
    errors(&fake(0), 0);
}

#[test]
fn fake_concurrency() {
    concurrency(&fake(100), 0);
}

#[test]
fn fake_expedited_shard() {
    expedited_shard_overtakes(&fake(100), 0, 32);
}

#[test]
fn layouts_validate() {
    let pool = Pool::new(3 * 4096, 4);
    let view = pool.view(1);
    let t = TensorLayout { base_ptr: 1 << 30, num_blocks: 4, block_stride_bytes: 8192, page_bytes: 2048, page_offset: 0 };
    let g = GroupLayout { group_id: GROUP, blocks_per_slot: 2, replication: Replication::Replicated { ranks: 2 }, tensors: vec![t, t, t] };
    let tp = TpRank { rank: 1, ranks: 2 };
    let layout = |g: GroupLayout| KvLayout { device: 0, groups: vec![g] };
    assert_eq!(layout(g.clone()).validate(&view, tp), Ok(()));
    let bad = |l: KvLayout, tp: TpRank| assert!(matches!(l.validate(&view, tp), Err(CudaError::InvalidArgument(_))));
    bad(layout(GroupLayout { group_id: 9, ..g.clone() }), tp);
    bad(layout(GroupLayout { tensors: vec![], ..g.clone() }), tp);
    bad(layout(GroupLayout { tensors: vec![t, t], ..g.clone() }), tp);
    bad(layout(GroupLayout { blocks_per_slot: 0, ..g.clone() }), tp);
    bad(layout(g.clone()), TpRank { rank: 2, ranks: 3 });
    bad(layout(GroupLayout { replication: Replication::Replicated { ranks: 1 }, ..g.clone() }), tp);
    let wide = TensorLayout { page_offset: 7000, ..t };
    bad(layout(GroupLayout { tensors: vec![t, t, wide], ..g.clone() }), tp);
    bad(KvLayout { device: 0, groups: vec![g.clone(), g.clone()] }, tp);
    // Per rank: each rank's section is a third of the data here.
    let pr = GroupLayout { blocks_per_slot: 1, replication: Replication::PerRank { ranks: 2 }, tensors: vec![TensorLayout { page_bytes: 3 * 2048, block_stride_bytes: 3 * 2048, ..t }], ..g.clone() };
    assert_eq!(layout(pr.clone()).validate(&view, tp), Ok(()));
    bad(layout(GroupLayout { replication: Replication::PerRank { ranks: 3 }, ..pr }), tp);
}

#[test]
fn geometry_follows_the_config() {
    let g = engine::Geometry::new(&EngineConfig::default()).unwrap();
    assert_eq!(g.chunk_bytes, 8 << 20);
    assert_eq!(g.npinned, 16);
    assert_eq!(g.ndev, 8);
    assert_eq!(g.reserved, 4);
    assert_eq!(g.arena_bytes, (256 << 20) - 8 * (8 << 20));
    assert!(g.desc_cap() >= (8 << 20) / 4032 + 64);
    let small = EngineConfig { staging_bytes: 1 << 20, chunk_bytes: 1 << 20, ..EngineConfig::default() };
    assert!(matches!(engine::Geometry::new(&small), Err(CudaError::InvalidArgument(_))));
    let tiny_dev = EngineConfig { gpu_staging_bytes: 8 << 20, ..EngineConfig::default() };
    assert!(matches!(engine::Geometry::new(&tiny_dev), Err(CudaError::InvalidArgument(_))));
}

fn prefault_settled(e: &Engine, limit: Duration) -> PrefaultStats {
    let t0 = Instant::now();
    loop {
        let p = e.stats().prefault;
        if p.complete || t0.elapsed() > limit {
            return p;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// The engine prefaults its whole view by default, counts it, restarts on
/// `remap` (releasing the old view at once) and exports the progress.
#[test]
fn engine_prefaults_each_view() {
    let dm = fake(0);
    let page = 64u64 << 10;
    let base = dm.gpu().alloc(page * 16).unwrap();
    let tensor = TensorLayout { base_ptr: base, num_blocks: 16, block_stride_bytes: page, page_bytes: page, page_offset: 0 };
    let group = GroupLayout { group_id: GROUP, blocks_per_slot: 1, replication: Replication::Replicated { ranks: 1 }, tensors: vec![tensor] };
    let layout = KvLayout { device: 0, groups: vec![group.clone()] };
    let (pool, pool2) = (Pool::new(page, 64), Pool::new(page, 512));
    let owned = |pool: &Pool, epoch| {
        let owner: Arc<dyn std::any::Any + Send + Sync> = Arc::new(());
        let weak = Arc::downgrade(&owner);
        (HostPoolView { owner: Some(owner), ..pool.view(epoch) }, weak)
    };
    let (v1, w1) = owned(&pool, 1);
    let e = Engine::new(dm.gpu(), v1, layout.clone(), small_cfg(0, 0, 1), CopyKind::Nt).unwrap();
    let p = prefault_settled(&e, Duration::from_secs(30));
    let size1 = pool.slot_bytes * pool.nslots as u64;
    assert!(p.complete && matches!(p.method, PrefaultMethod::Madvise | PrefaultMethod::Touch), "{p:?}");
    assert_eq!((p.view_bytes, p.done_bytes, p.bytes_total, p.pending_bytes()), (size1, size1, size1, 0));
    let m = e.stats().metrics();
    assert_eq!(m["kvpool_transfer_prefault_complete"], 1.0);
    assert_eq!(m["kvpool_transfer_prefault_bytes_total"], size1 as f64);
    // Stores still land while the prefault of the new view runs.
    let (v2, _w2) = owned(&pool2, 2);
    e.remap(v2).unwrap();
    assert!(w1.upgrade().is_none(), "the old view is released once remap returns");
    let snap = Kv { group: group.clone(), bytes: vec![page * 16] }.snapshot(&dm);
    let j = e.store(&StoreRequest { group: GROUP, epoch: PoolEpoch(2), gpu_blocks: &[5], slots: &[300], after_stream: None }).unwrap();
    ok(e.wait(&[j], Some(Duration::from_secs(30))), &[j]);
    assert_eq!(&pool2.slot(300)[..page as usize], &snap[0][5 * page as usize..6 * page as usize]);
    let p = prefault_settled(&e, Duration::from_secs(30));
    let size2 = pool2.slot_bytes * pool2.nslots as u64;
    assert!(p.complete, "{p:?}");
    assert_eq!((p.view_bytes, p.done_bytes, p.bytes_total), (size2, size2, size1 + size2));
    e.shutdown();
    dm.gpu().free(base);
}

/// A slow prefault in progress stops on `remap`, so the old mapping is not
/// held until it would have finished; `shutdown` stops it too.
#[test]
fn remap_stops_a_running_prefault() {
    let dm = fake(0);
    let page = 64u64 << 10;
    let base = dm.gpu().alloc(page * 16).unwrap();
    let tensor = TensorLayout { base_ptr: base, num_blocks: 16, block_stride_bytes: page, page_bytes: page, page_offset: 0 };
    let group = GroupLayout { group_id: GROUP, blocks_per_slot: 1, replication: Replication::Replicated { ranks: 1 }, tensors: vec![tensor] };
    let layout = KvLayout { device: 0, groups: vec![group] };
    let pool = Pool::new(page, 512);
    let owner: Arc<dyn std::any::Any + Send + Sync> = Arc::new(());
    let weak = Arc::downgrade(&owner);
    let cfg = EngineConfig { prefault_bytes_per_sec: 1 << 20, ..small_cfg(0, 0, 1) };
    let e = Engine::new(dm.gpu(), HostPoolView { owner: Some(owner), ..pool.view(1) }, layout, cfg, CopyKind::Nt).unwrap();
    std::thread::sleep(Duration::from_millis(50));
    let p = e.stats().prefault;
    assert!(!p.complete && p.done_bytes > 0 && p.pending_bytes() > 0, "{p:?}");
    let t0 = Instant::now();
    e.remap(pool.view(2)).unwrap();
    assert!(t0.elapsed() < Duration::from_secs(1), "remap took {:?}", t0.elapsed());
    assert!(weak.upgrade().is_none());
    let p = e.stats().prefault;
    assert!(!p.complete && p.done_bytes <= 2 * crate::prefault::CHUNK, "{p:?}");
    let t0 = Instant::now();
    e.shutdown();
    assert!(t0.elapsed() < Duration::from_secs(1), "shutdown took {:?}", t0.elapsed());
    dm.gpu().free(base);
}

/// With `prefault_write` off nothing is prefaulted and the method reads off.
#[test]
fn prefault_can_be_disabled() {
    let dm = fake(0);
    let mut rng = Rng::new(43);
    let kv = Kv::random(&dm, &mut rng, Replication::Replicated { ranks: 1 }, 16);
    let pool = Pool::new(kv.group.section_bytes(), 64);
    let cfg = EngineConfig { prefault_write: false, ..small_cfg(0, 0, 1) };
    let e = engine(&dm, &pool, 1, &kv.group, cfg);
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(e.stats().prefault, PrefaultStats::default());
    e.remap(pool.view(2)).unwrap();
    std::thread::sleep(Duration::from_millis(20));
    let st = e.stats();
    assert_eq!(st.prefault.method, PrefaultMethod::Off);
    assert_eq!(st.prefault.bytes_total, 0);
    assert_eq!(st.metrics()["kvpool_transfer_prefault_method{method=\"off\"}"], 1.0);
    e.shutdown();
    kv.free(&dm);
}

/// The exported `kvpool_transfer_*` names (labels and histogram suffixes
/// stripped) are exactly those of the transfer-engine table of the metrics
/// registry.
#[test]
fn metrics_match_the_registry() {
    let doc = include_str!("../../../docs/metrics.md");
    let section = doc.split("\n## ").find(|s| s.starts_with("Transfer engine")).expect("transfer engine section");
    let documented: std::collections::BTreeSet<String> = section
        .lines()
        .filter_map(|l| l.strip_prefix("| `"))
        .filter_map(|l| l.split_once('`'))
        .map(|(name, _)| name.to_string())
        .collect();
    let dm = fake(0);
    let mut rng = Rng::new(47);
    let kv = Kv::random(&dm, &mut rng, Replication::Replicated { ranks: 1 }, 16);
    let g = &kv.group;
    let pool = Pool::new(g.section_bytes(), 16);
    let cfg = small_cfg(0, 0, 1);
    let geo = engine::Geometry::new(&cfg).unwrap();
    let registered = (geo.npinned as u64 * (geo.chunk_bytes + geo.desc_bytes)).next_multiple_of(2 << 20);
    let e = engine(&dm, &pool, 1, g, cfg);
    assert_eq!(e.stats().registered_host_bytes, registered);
    assert_eq!(e.stats().metrics()["kvpool_transfer_registered_host_bytes"], registered as f64);
    let blocks: Vec<u32> = (0..g.blocks_per_slot).collect();
    let s = e.store(&StoreRequest { group: GROUP, epoch: PoolEpoch(1), gpu_blocks: &blocks, slots: &[2], after_stream: None }).unwrap();
    ok(e.wait(&[s], Some(Duration::from_secs(30))), &[s]);
    let l = e.load(&LoadRequest { group: GROUP, epoch: PoolEpoch(1), slots: &[2], gpu_blocks: &blocks, after_stream: None, priority: Priority::Normal }).unwrap();
    ok(e.wait(&[l], Some(Duration::from_secs(30))), &[l]);
    let exported: std::collections::BTreeSet<String> = e
        .stats()
        .metrics()
        .keys()
        .map(|k| {
            let base = k.split('{').next().unwrap();
            let histogram = ["_bucket", "_sum", "_count"].iter().find_map(|suf| base.strip_suffix(suf)).filter(|b| documented.contains(*b));
            histogram.unwrap_or(base).to_string()
        })
        .collect();
    assert_eq!(exported, documented, "exported only: {:?}; documented only: {:?}", exported.difference(&documented).collect::<Vec<_>>(), documented.difference(&exported).collect::<Vec<_>>());
    e.shutdown();
    assert_eq!(e.stats().registered_host_bytes, 0);
    kv.free(&dm);
}
