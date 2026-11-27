//! Transfer benchmarks for the kvpool GPU engine.
//!
//! `memcpy`: CPU copy throughput from a 4 KiB-paged memfd pool into a
//! staging buffer (and back) per thread count and copy strategy — the first
//! stage of the load pipeline, used to choose the copy thread default.
//! `h2d` / `d2h`: loads / stores through `TransferEngine` between a memfd pool
//! and paged KV tensors, reported as effective bandwidth; `--tp 2` runs a
//! sharded load over two GPUs (stage, peer all-gather, scatter);
//! `--mode v1` instead issues one pageable `cuMemcpyAsync` per block and
//! tensor, as the vLLM offloading worker does, for the baseline.
//! `cold-store`: the first stores into a pool mapped as a worker maps it
//! (`MAP_SHARED | MAP_POPULATE`), at attach and after a remap, to compare
//! the engine's write prefault on (default) and off (`--no-prefault`).
//! Every result is one JSON line.

#[allow(dead_code, clippy::all)]
#[path = "../memcpy.rs"]
mod memcpy;
#[allow(dead_code, clippy::all)]
#[path = "../numa.rs"]
mod numa;
#[allow(dead_code, clippy::all)]
#[path = "../sys.rs"]
mod sys;

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};
use clap::{Args, Parser, Subcommand};
use kvpool_core::pool::{MappedClass, MappedSegment};
use kvpool_core::{ClassId, HostPoolView, PoolEpoch, Replication};
use kvpool_cuda::{shard_range, EngineConfig, GroupLayout, JobId, KvLayout, LoadRequest, Priority, ScatterRequest, StageRequest, StoreRequest, TensorLayout, TpRank, TransferEngine, ZeroCopy};

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    Memcpy(MemcpyArgs),
    H2d(XferArgs),
    D2h(XferArgs),
    Interfere(InterfereArgs),
    Priority(PriorityArgs),
    ColdStore(ColdStoreArgs),
}

/// First stores into a freshly mapped pool: a memfd written through a
/// "daemon" mapping, mapped again `MAP_SHARED | MAP_POPULATE` as the SDK
/// maps it for a worker; then the same after `remap` onto another such
/// mapping. Each phase waits up to `settle_s` for the write prefault (when
/// on), then stores `stores` batches of `blocks` distinct cold slots and
/// one warm batch (the first batch's slots again).
#[derive(Args)]
struct ColdStoreArgs {
    #[command(flatten)]
    x: XferArgs,
    #[arg(long, default_value_t = 120.0)]
    settle_s: f64,
    #[arg(long, default_value_t = 3)]
    stores: usize,
}

/// Latency of small loads, normal and expedited, while large normal loads
/// keep the engine busy.
#[derive(Args)]
struct PriorityArgs {
    #[command(flatten)]
    x: XferArgs,
    /// Slots of each probe load.
    #[arg(long, default_value_t = 16)]
    probe: usize,
    #[arg(long, default_value_t = 50)]
    probes: usize,
}

/// Model-step time on a compute stream with and without background
/// transfers, in the same process and CUDA context as the engine.
#[derive(Args)]
struct InterfereArgs {
    #[command(flatten)]
    x: XferArgs,
    /// hbm (memory-bound copy kernel) | spin (SM-bound FMA kernel)
    #[arg(long, default_value = "hbm")]
    workload: String,
    #[arg(long, default_value_t = 400)]
    steps: usize,
    /// h2d | d2h | both
    #[arg(long, default_value = "h2d")]
    direction: String,
    #[arg(long, default_value_t = 400_000)]
    spin_iters: u32,
    #[arg(long, default_value_t = 1024)]
    hbm_mib: u64,
}

#[derive(Args)]
struct MemcpyArgs {
    /// Comma-separated thread counts.
    #[arg(long, default_value = "1,2,3,4,6,8")]
    threads: String,
    /// Comma-separated strategies: std, nt, nt-nopf.
    #[arg(long, default_value = "std,nt,nt-nopf")]
    kinds: String,
    #[arg(long, default_value_t = 116_928)]
    data_bytes: u64,
    /// Pool size in GiB.
    #[arg(long, default_value_t = 4.0)]
    pool_gib: f64,
    /// NUMA node holding the pool (default: first touch).
    #[arg(long)]
    pool_numa: Option<u16>,
    /// NUMA node whose CPUs run the copies (default: all allowed CPUs).
    #[arg(long)]
    cpu_numa: Option<u16>,
    /// Bytes copied per measurement, in GiB.
    #[arg(long, default_value_t = 4.0)]
    copy_gib: f64,
    /// Measure staging -> pool (the store direction) instead.
    #[arg(long)]
    reverse: bool,
}

#[derive(Args, Clone)]
struct XferArgs {
    /// Slots per job (comma-separated list to sweep).
    #[arg(long, default_value = "16,128,512,1563")]
    blocks: String,
    /// Concurrent jobs per iteration.
    #[arg(long, default_value_t = 1)]
    jobs: usize,
    #[arg(long, default_value_t = 20)]
    iters: usize,
    /// Tensors of the group (e.g. layers).
    #[arg(long, default_value_t = 29)]
    tensors: u32,
    /// Bytes of one block of one tensor; tensors * page = slot data bytes.
    #[arg(long, default_value_t = 4032)]
    page_bytes: u64,
    /// Distance between consecutive GPU blocks (default: page bytes).
    #[arg(long)]
    stride: Option<u64>,
    /// Engine engine copy threads (comma-separated list to sweep).
    #[arg(long, default_value = "3")]
    threads: String,
    #[arg(long, default_value_t = 8)]
    chunk_mib: u64,
    #[arg(long, default_value_t = 128)]
    staging_mib: u64,
    #[arg(long, default_value_t = 512)]
    gpu_staging_mib: u64,
    /// Slots in the pool.
    #[arg(long, default_value_t = 20_000)]
    pool_slots: u32,
    #[arg(long)]
    pool_numa: Option<u16>,
    /// NUMA node of the copy threads and staging (default: the GPU's).
    #[arg(long)]
    numa: Option<u16>,
    #[arg(long, default_value_t = 0)]
    device: i32,
    /// 1: one GPU; 2: sharded load over devices `device` and `device + 1`;
    /// with `--replicated-tp` both GPUs load everything instead.
    #[arg(long, default_value_t = 1)]
    tp: u32,
    #[arg(long)]
    replicated_tp: bool,
    #[arg(long, default_value_t = false)]
    expedited: bool,
    /// engine | v1
    #[arg(long, default_value = "engine")]
    mode: String,
    /// Keep running for this many seconds (for interference measurements).
    #[arg(long)]
    duration_s: Option<f64>,
    /// Check the transferred bytes once after the timed runs.
    #[arg(long)]
    verify: bool,
    /// Idle time after creating the CUDA contexts, so that a GPU keep-alive
    /// process sharing the device notices them and yields first.
    #[arg(long, default_value_t = 4.0)]
    warmup_s: f64,
    /// Also print every iteration's latency.
    #[arg(long)]
    dump: bool,
    /// Turn off the engine's background write prefault of the pool.
    #[arg(long)]
    no_prefault: bool,
    /// Idle pace of the write prefault, MiB/s (0: unlimited).
    #[arg(long, default_value_t = 4096)]
    prefault_mib_s: u64,
}

fn list<T: std::str::FromStr>(s: &str) -> Result<Vec<T>> {
    s.split(',').filter(|x| !x.is_empty()).map(|x| x.trim().parse::<T>().map_err(|_| anyhow::anyhow!("bad list item {x}"))).collect()
}

/// A memfd pool mapped shared, as the daemon's pool is: 4 KiB pages.
struct MemfdPool {
    fd: i32,
    ptr: *mut u8,
    len: usize,
    slot_bytes: u64,
    data_bytes: u64,
    nslots: u32,
}

/// Another mapping of a `MemfdPool`'s memfd, unmapped on drop.
struct WorkerMap {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for WorkerMap {}
unsafe impl Sync for WorkerMap {}

impl Drop for WorkerMap {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.ptr as *mut _, self.len) };
    }
}

unsafe impl Send for MemfdPool {}
unsafe impl Sync for MemfdPool {}

impl MemfdPool {
    fn new(data_bytes: u64, nslots: u32, numa: Option<u16>) -> Result<MemfdPool> {
        let slot_bytes = (data_bytes + 512).next_multiple_of(4096);
        let len = (slot_bytes * nslots as u64) as usize;
        unsafe {
            let fd = libc::memfd_create(c"kvpool-bench".as_ptr(), libc::MFD_CLOEXEC);
            ensure!(fd >= 0, "memfd_create: {}", std::io::Error::last_os_error());
            ensure!(libc::ftruncate(fd, len as i64) == 0, "ftruncate: {}", std::io::Error::last_os_error());
            let p = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0);
            if p == libc::MAP_FAILED {
                let err = std::io::Error::last_os_error();
                libc::close(fd);
                bail!("mmap: {err}");
            }
            let ptr = p as *mut u8;
            if let Some(n) = numa {
                numa::bind_memory(ptr, len, n, true).context("mbind pool")?;
            }
            // Touch every page with a recognisable pattern.
            let words = std::slice::from_raw_parts_mut(ptr as *mut u64, len / 8);
            for (i, w) in words.iter_mut().enumerate() {
                *w = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            }
            Ok(MemfdPool { fd, ptr, len, slot_bytes, data_bytes, nslots })
        }
    }

    /// The pool mapped as the SDK maps it for a worker.
    fn map_worker(&self) -> Result<Arc<WorkerMap>> {
        let p = unsafe { libc::mmap(std::ptr::null_mut(), self.len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED | libc::MAP_POPULATE, self.fd, 0) };
        ensure!(p != libc::MAP_FAILED, "mmap: {}", std::io::Error::last_os_error());
        Ok(Arc::new(WorkerMap { ptr: p as *mut u8, len: self.len }))
    }

    /// A view over a worker mapping, which the view keeps alive.
    fn worker_view(&self, m: &Arc<WorkerMap>, epoch: u64, group: u32) -> HostPoolView {
        let mut v = self.view(epoch, group);
        v.classes[0].segments[0].base_ptr = m.ptr as u64;
        v.owner = Some(m.clone());
        v
    }

    fn view(&self, epoch: u64, group: u32) -> HostPoolView {
        HostPoolView {
            epoch: PoolEpoch(epoch),
            classes: vec![MappedClass {
                id: ClassId(0),
                slot_bytes: self.slot_bytes,
                data_bytes: self.data_bytes,
                nslots: self.nslots,
                groups: vec![group],
                segments: vec![MappedSegment { numa: 0, first_slot: 0, nslots: self.nslots, base_ptr: self.ptr as u64, len: self.len as u64 }],
            }],
            owner: None,
        }
    }

    fn slot(&self, s: u32) -> *mut u8 {
        unsafe { self.ptr.add((s as u64 * self.slot_bytes) as usize) }
    }
}

impl Drop for MemfdPool {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr as *mut _, self.len);
            libc::close(self.fd);
        }
    }
}

fn gbps(bytes: u64, d: Duration) -> f64 {
    bytes as f64 / d.as_secs_f64() / 1e9
}

fn percentile(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * p).round() as usize]
}

fn memcpy_bench(a: &MemcpyArgs) -> Result<()> {
    let nslots = ((a.pool_gib * (1u64 << 30) as f64) as u64 / (a.data_bytes + 512).next_multiple_of(4096)) as u32;
    let pool = Arc::new(MemfdPool::new(a.data_bytes, nslots, a.pool_numa)?);
    let cpus = numa::copy_thread_cpus(1, &[], a.cpu_numa).remove(0);
    let staging_numa = a.cpu_numa;
    for kind in a.kinds.split(',') {
        let k = memcpy::CopyKind::parse(kind).context("unknown copy kind")?;
        for &threads in &list::<usize>(&a.threads)? {
            let per_thread = (a.copy_gib * (1u64 << 30) as f64) as u64 / threads as u64;
            let slots_per_thread = (per_thread / a.data_bytes).max(1);
            let barrier = Arc::new(std::sync::Barrier::new(threads + 1));
            let mut hs = Vec::new();
            for t in 0..threads {
                let (pool, barrier, cpus) = (pool.clone(), barrier.clone(), cpus.clone());
                let reverse = a.reverse;
                hs.push(std::thread::spawn(move || {
                    numa::pin_thread(&cpus).unwrap();
                    let ring = 64usize << 20;
                    let stage = numa::HostBuffer::new(ring, staging_numa).unwrap();
                    let mut rng = (t as u64 + 1).wrapping_mul(0x2545_F491_4F6C_DD1D);
                    barrier.wait();
                    let mut off = 0usize;
                    for _ in 0..slots_per_thread {
                        rng ^= rng << 13;
                        rng ^= rng >> 7;
                        rng ^= rng << 17;
                        let s = (rng % pool.nslots as u64) as u32;
                        let n = pool.data_bytes as usize;
                        if off + n > ring {
                            off = 0;
                        }
                        unsafe {
                            if reverse {
                                memcpy::copy(k, pool.slot(s), stage.ptr.add(off), n)
                            } else {
                                memcpy::copy(k, stage.ptr.add(off), pool.slot(s), n)
                            }
                        }
                        off += n;
                    }
                    memcpy::fence();
                    barrier.wait();
                }));
            }
            barrier.wait();
            let t0 = Instant::now();
            barrier.wait();
            let el = t0.elapsed();
            for h in hs {
                h.join().unwrap();
            }
            let bytes = slots_per_thread * threads as u64 * a.data_bytes;
            println!(
                "{{\"bench\":\"memcpy\",\"kind\":\"{kind}\",\"threads\":{threads},\"reverse\":{},\"pool_numa\":{},\"cpu_numa\":{},\"gb_s\":{:.2}}}",
                a.reverse,
                a.pool_numa.map_or("null".into(), |n| n.to_string()),
                a.cpu_numa.map_or("null".into(), |n| n.to_string()),
                gbps(bytes, el)
            );
        }
    }
    Ok(())
}

/// The primary context of a device, current on this thread while held.
struct Dev {
    api: &'static sys::Api,
    ctx: sys::CUcontext,
}

impl Dev {
    fn new(ordinal: i32) -> Result<Dev> {
        let api = sys::api().map_err(anyhow::Error::msg)?;
        let mut dev = 0;
        let mut ctx = std::ptr::null_mut();
        unsafe {
            ck((api.device_get)(&mut dev, ordinal))?;
            ck((api.primary_ctx_retain)(&mut ctx, dev))?;
        }
        Ok(Dev { api, ctx })
    }

    fn cur(&self) -> Result<()> {
        ck(unsafe { (self.api.ctx_set_current)(self.ctx) })
    }

    fn alloc(&self, n: u64) -> Result<u64> {
        self.cur()?;
        let mut p = 0;
        ck(unsafe { (self.api.mem_alloc)(&mut p, n as usize) })?;
        Ok(p)
    }

    fn stream(&self) -> Result<sys::CUstream> {
        self.cur()?;
        let mut s = std::ptr::null_mut();
        ck(unsafe { (self.api.stream_create_with_priority)(&mut s, sys::CU_STREAM_NON_BLOCKING, 0) })?;
        Ok(s)
    }

    fn sync(&self, s: sys::CUstream) -> Result<()> {
        self.cur()?;
        ck(unsafe { (self.api.stream_synchronize)(s) })
    }
}

fn ck(r: sys::CUresult) -> Result<()> {
    sys::check(r).map_err(|(c, m)| anyhow::anyhow!("CUDA error {c}: {m}"))
}

/// Paged KV tensors of one group on one device.
struct Kv {
    layout: GroupLayout,
}

fn make_kv(dev: &Dev, a: &XferArgs, num_blocks: u32, ranks: u32) -> Result<Kv> {
    let stride = a.stride.unwrap_or(a.page_bytes);
    ensure!(stride >= a.page_bytes, "stride below page bytes");
    let mut tensors = Vec::new();
    for _ in 0..a.tensors {
        let base = dev.alloc(stride * num_blocks as u64)?;
        tensors.push(TensorLayout { base_ptr: base, num_blocks, block_stride_bytes: stride, page_bytes: a.page_bytes, page_offset: 0 });
    }
    Ok(Kv { layout: GroupLayout { group_id: 8, blocks_per_slot: 1, replication: Replication::Replicated { ranks }, tensors } })
}

/// An engine over `view`, or over the pool's own mapping.
#[allow(clippy::too_many_arguments)]
fn engine_for(pool: &MemfdPool, view: Option<HostPoolView>, kv: &Kv, a: &XferArgs, device: i32, threads: u32, rank: u32, ranks: u32) -> Result<TransferEngine> {
    let cfg = EngineConfig {
        device,
        tp: TpRank { rank, ranks },
        staging_bytes: a.staging_mib << 20,
        chunk_bytes: a.chunk_mib << 20,
        copy_threads: threads,
        numa: a.numa,
        cpus: Vec::new(),
        gpu_staging_bytes: a.gpu_staging_mib << 20,
        zero_copy: ZeroCopy::Off,
        prefault_write: !a.no_prefault,
        prefault_bytes_per_sec: a.prefault_mib_s << 20,
    };
    TransferEngine::new(view.unwrap_or_else(|| pool.view(1, 8)), KvLayout { device, groups: vec![kv.layout.clone()] }, cfg).map_err(|e| anyhow::anyhow!("engine: {e}"))
}

fn wait_ok(e: &TransferEngine, jobs: &[JobId]) -> Result<()> {
    let r = e.wait(jobs, Some(Duration::from_secs(120)));
    ensure!(r.len() == jobs.len(), "timed out: {} of {} jobs finished", r.len(), jobs.len());
    for x in r {
        if let Err(err) = x.status {
            bail!("job {:?} failed: {err}", x.job);
        }
    }
    Ok(())
}

fn pick_slots(n: usize, nslots: u32, seed: u64) -> Vec<u32> {
    // Distinct pseudo-random slots (a multiplicative walk over the pool).
    let step = 7919u64;
    (0..n as u64).map(|i| ((seed * 104_729 + i * step) % nslots as u64) as u32).collect()
}

fn xfer_bench(a: &XferArgs, load: bool) -> Result<()> {
    let data_bytes = a.tensors as u64 * a.page_bytes;
    let pool = MemfdPool::new(data_bytes, a.pool_slots, a.pool_numa)?;
    let sizes: Vec<usize> = list(&a.blocks)?;
    let maxb = *sizes.iter().max().context("no sizes")? as u32;
    ensure!(maxb as usize * a.jobs <= a.pool_slots as usize, "pool too small");
    let num_blocks = maxb * a.jobs as u32;
    let devs: Vec<Dev> = (0..a.tp).map(|r| Dev::new(a.device + r as i32)).collect::<Result<_>>()?;
    let ranks = a.tp;
    let kvs: Vec<Kv> = devs.iter().map(|d| make_kv(d, a, num_blocks, ranks)).collect::<Result<_>>()?;
    if a.tp > 1 {
        // Peer access for the all-gather copies.
        for (i, d) in devs.iter().enumerate() {
            for (j, o) in devs.iter().enumerate() {
                if i != j {
                    d.cur()?;
                    let r = unsafe { (d.api.ctx_enable_peer_access)(o.ctx, 0) };
                    // 704: already enabled.
                    ensure!(r == 0 || r == 704, "peer access {i}->{j}: {}", sys::describe(r));
                }
            }
        }
    }
    let streams: Vec<sys::CUstream> = devs.iter().map(|d| d.stream()).collect::<Result<_>>()?;
    std::thread::sleep(Duration::from_secs_f64(a.warmup_s));
    for &threads in &list::<u32>(&a.threads)? {
        if a.mode == "v1" {
            for &n in &sizes {
                v1_bench(a, &pool, &devs[0], &kvs[0], streams[0], n, load)?;
            }
            continue;
        }
        let engines: Vec<TransferEngine> = (0..a.tp).map(|r| engine_for(&pool, None, &kvs[r as usize], a, a.device + r as i32, threads, r, ranks)).collect::<Result<_>>()?;
        for &n in &sizes {
            let mut samples = Vec::new();
            let mut lat = Vec::new();
            let deadline = a.duration_s.map(|s| Instant::now() + Duration::from_secs_f64(s));
            let mut it = 0usize;
            loop {
                if deadline.map_or(it > a.iters, |d| Instant::now() >= d) {
                    break;
                }
                let t0 = Instant::now();
                let bytes = if !load {
                    let mut ids = Vec::new();
                    for j in 0..a.jobs {
                        let slots = pick_slots(n, pool.nslots, (it * a.jobs + j) as u64);
                        let blocks: Vec<u32> = (0..n as u32).map(|b| j as u32 * maxb + b).collect();
                        // Sharded store: each rank stores its shard.
                        for (r, e) in engines.iter().enumerate() {
                            let sh = shard_range(n as u32, ranks, r as u32);
                            let (s, b) = (&slots[sh.start as usize..sh.end as usize], &blocks[sh.start as usize..sh.end as usize]);
                            ids.push((r, e.store(&StoreRequest { group: 8, epoch: PoolEpoch(1), gpu_blocks: b, slots: s, after_stream: None }).map_err(|e| anyhow::anyhow!("{e}"))?));
                        }
                    }
                    for (r, e) in engines.iter().enumerate() {
                        let mine: Vec<JobId> = ids.iter().filter(|x| x.0 == r).map(|x| x.1).collect();
                        wait_ok(e, &mine)?;
                    }
                    (n * a.jobs) as u64 * data_bytes
                } else if a.tp == 1 || a.replicated_tp {
                    let mut ids = Vec::new();
                    for j in 0..a.jobs {
                        let slots = pick_slots(n, pool.nslots, (it * a.jobs + j) as u64);
                        let blocks: Vec<u32> = (0..n as u32).map(|b| j as u32 * maxb + b).collect();
                        for (r, e) in engines.iter().enumerate() {
                            let priority = if a.expedited { Priority::Expedited } else { Priority::Normal };
                            ids.push((r, e.load(&LoadRequest { group: 8, epoch: PoolEpoch(1), slots: &slots, gpu_blocks: &blocks, after_stream: None, priority }).map_err(|e| anyhow::anyhow!("{e}"))?));
                        }
                    }
                    for (r, e) in engines.iter().enumerate() {
                        let mine: Vec<JobId> = ids.iter().filter(|x| x.0 == r).map(|x| x.1).collect();
                        wait_ok(e, &mine)?;
                    }
                    // Bytes landed per replica (each GPU's KV is complete).
                    (n * a.jobs) as u64 * data_bytes
                } else {
                    sharded_load(a, &pool, &devs, &engines, &streams, n, it, maxb)?
                };
                let el = t0.elapsed();
                if it > 0 {
                    samples.push(gbps(bytes, el));
                    lat.push(el.as_secs_f64() * 1e3);
                }
                it += 1;
            }
            if samples.is_empty() {
                continue;
            }
            if a.dump {
                let v: Vec<String> = lat.iter().map(|x| format!("{x:.3}")).collect();
                println!("{{\"bench\":\"samples\",\"blocks\":{n},\"ms\":[{}]}}", v.join(","));
            }
            let st = engines[0].stats();
            println!(
                "{{\"bench\":\"{}\",\"mode\":\"{}\",\"tp\":{},\"threads\":{threads},\"blocks\":{n},\"jobs\":{},\"tensors\":{},\"page_bytes\":{},\"chunk_mib\":{},\"pool_numa\":{},\"mb\":{:.1},\"gb_s_p50\":{:.2},\"gb_s_p10\":{:.2},\"gb_s_p90\":{:.2},\"ms_p50\":{:.2},\"iters\":{},\"engine_busy_gb_s\":{:.2}}}",
                if load { "h2d" } else { "d2h" },
                if a.tp > 1 && load { if a.replicated_tp { "replicated" } else { "sharded" } } else { "engine" },
                a.tp,
                a.jobs,
                a.tensors,
                a.page_bytes,
                a.chunk_mib,
                a.pool_numa.map_or("null".into(), |n| n.to_string()),
                (n * a.jobs) as f64 * data_bytes as f64 / 1e6,
                percentile(&mut samples.clone(), 0.5),
                percentile(&mut samples.clone(), 0.1),
                percentile(&mut samples.clone(), 0.9),
                percentile(&mut lat, 0.5),
                samples.len(),
                if load { st.h2d_bytes as f64 / st.h2d_busy_us.max(1) as f64 / 1e3 } else { st.d2h_bytes as f64 / st.d2h_busy_us.max(1) as f64 / 1e3 },
            );
        }
        if a.verify {
            verify(a, &pool, &devs, &engines, &kvs, maxb)?;
        }
        for e in &engines {
            e.shutdown();
        }
    }
    Ok(())
}

/// Rank r stages its shard, both ranks pull the peer's shard into their own
/// gather area over NVLink, both scatter everything.
#[allow(clippy::too_many_arguments)]
fn sharded_load(a: &XferArgs, pool: &MemfdPool, devs: &[Dev], engines: &[TransferEngine], streams: &[sys::CUstream], n: usize, it: usize, maxb: u32) -> Result<u64> {
    let ranks = engines.len() as u32;
    let priority = if a.expedited { Priority::Expedited } else { Priority::Normal };
    let mut staged = Vec::new();
    let mut all_blocks = Vec::new();
    for j in 0..a.jobs {
        let slots = pick_slots(n, pool.nslots, (it * a.jobs + j) as u64);
        all_blocks.push((0..n as u32).map(|b| j as u32 * maxb + b).collect::<Vec<u32>>());
        let mut per = Vec::new();
        for (r, e) in engines.iter().enumerate() {
            let sh = shard_range(n as u32, ranks, r as u32);
            per.push(e.stage(&StageRequest { group: 8, epoch: PoolEpoch(1), slots: &slots[sh.start as usize..sh.end as usize], total_slots: n as u32, after_stream: None, priority }).map_err(|e| anyhow::anyhow!("stage: {e}"))?);
        }
        staged.push(per);
    }
    let mut scatters = vec![Vec::new(); engines.len()];
    for (j, per) in staged.iter().enumerate() {
        for (r, e) in engines.iter().enumerate() {
            wait_ok(e, &[per[r].job])?;
        }
        for (r, d) in devs.iter().enumerate() {
            d.cur()?;
            for (q, other) in per.iter().enumerate() {
                if q != r {
                    let off = q as u64 * other.shard_bytes;
                    ck(unsafe { (d.api.memcpy_peer_async)(per[r].gather_ptr + off, d.ctx, other.gather_ptr + off, devs[q].ctx, other.shard_bytes as usize, streams[r]) })?;
                }
            }
        }
        for (r, e) in engines.iter().enumerate() {
            let st = &per[r];
            scatters[r].push(
                e.scatter(&ScatterRequest { group: 8, gathered_ptr: st.gather_ptr, gathered_bytes: st.gather_bytes, total_slots: n as u32, gpu_blocks: &all_blocks[j], after_stream: Some(streams[r] as u64), release: Some(st.id), priority })
                    .map_err(|e| anyhow::anyhow!("scatter: {e}"))?,
            );
        }
    }
    for (r, e) in engines.iter().enumerate() {
        wait_ok(e, &scatters[r])?;
    }
    Ok((n * a.jobs) as u64 * pool.data_bytes)
}

/// The vLLM-style baseline: one pageable async copy per block per tensor.
fn v1_bench(a: &XferArgs, pool: &MemfdPool, dev: &Dev, kv: &Kv, s: sys::CUstream, n: usize, load: bool) -> Result<()> {
    let mut samples = Vec::new();
    for it in 0..=a.iters {
        let slots = pick_slots(n, pool.nslots, it as u64);
        dev.cur()?;
        let t0 = Instant::now();
        for (b, &slot) in slots.iter().enumerate() {
            let mut off = 0;
            for t in &kv.layout.tensors {
                let gpu = t.base_ptr + b as u64 * t.block_stride_bytes + t.page_offset;
                let host = unsafe { pool.slot(slot).add(off) };
                unsafe {
                    if load {
                        ck((dev.api.memcpy_htod_async)(gpu, host as *const _, t.page_bytes as usize, s))?;
                    } else {
                        ck((dev.api.memcpy_dtoh_async)(host as *mut _, gpu, t.page_bytes as usize, s))?;
                    }
                }
                off += t.page_bytes as usize;
            }
        }
        dev.sync(s)?;
        let el = t0.elapsed();
        if it > 0 {
            samples.push(gbps(n as u64 * pool.data_bytes, el));
        }
    }
    println!(
        "{{\"bench\":\"{}\",\"mode\":\"v1\",\"blocks\":{n},\"tensors\":{},\"page_bytes\":{},\"mb\":{:.1},\"gb_s_p50\":{:.2},\"gb_s_p10\":{:.2},\"gb_s_p90\":{:.2}}}",
        if load { "h2d" } else { "d2h" },
        a.tensors,
        a.page_bytes,
        n as f64 * pool.data_bytes as f64 / 1e6,
        percentile(&mut samples.clone(), 0.5),
        percentile(&mut samples.clone(), 0.1),
        percentile(&mut samples, 0.9)
    );
    Ok(())
}

/// Store a pattern from GPU blocks, load it into other blocks, compare.
fn verify(a: &XferArgs, pool: &MemfdPool, devs: &[Dev], engines: &[TransferEngine], kvs: &[Kv], maxb: u32) -> Result<()> {
    let n = (maxb / 2).max(1) as usize;
    let dev = &devs[0];
    let kv = &kvs[0];
    dev.cur()?;
    let mut rng = 0x1234_5678_9abc_def1u64;
    let mut src = Vec::new();
    for t in &kv.layout.tensors {
        let bytes: Vec<u8> = (0..t.block_stride_bytes * n as u64)
            .map(|_| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng as u8
            })
            .collect();
        ck(unsafe { (dev.api.memcpy_htod)(t.base_ptr, bytes.as_ptr() as *const _, bytes.len()) })?;
        src.push(bytes);
    }
    let slots = pick_slots(n, pool.nslots, 999);
    let blocks: Vec<u32> = (0..n as u32).collect();
    let e = &engines[0];
    let j = e.store(&StoreRequest { group: 8, epoch: PoolEpoch(1), gpu_blocks: &blocks, slots: &slots, after_stream: None }).map_err(|e| anyhow::anyhow!("{e}"))?;
    wait_ok(e, &[j])?;
    let dst: Vec<u32> = (n as u32..2 * n as u32).collect();
    let j = e.load(&LoadRequest { group: 8, epoch: PoolEpoch(1), slots: &slots, gpu_blocks: &dst, after_stream: None, priority: Priority::Normal }).map_err(|e| anyhow::anyhow!("{e}"))?;
    wait_ok(e, &[j])?;
    dev.cur()?;
    for (t, want) in kv.layout.tensors.iter().zip(&src) {
        let mut got = vec![0u8; want.len()];
        ck(unsafe { (dev.api.memcpy_dtoh)(got.as_mut_ptr() as *mut _, t.base_ptr + n as u64 * t.block_stride_bytes, got.len()) })?;
        for b in 0..n {
            let r = (b as u64 * t.block_stride_bytes) as usize..(b as u64 * t.block_stride_bytes + t.page_bytes) as usize;
            ensure!(got[r.clone()] == want[r], "verify: block {b} differs");
        }
    }
    let _ = a;
    println!("{{\"bench\":\"verify\",\"ok\":true,\"blocks\":{n}}}");
    Ok(())
}

static FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kernels.fatbin"));

fn interfere(a: &InterfereArgs) -> Result<()> {
    let x = &a.x;
    let n = *list::<usize>(&x.blocks)?.first().context("no block count")?;
    let threads = *list::<u32>(&x.threads)?.first().context("no thread count")?;
    let data_bytes = x.tensors as u64 * x.page_bytes;
    let pool = MemfdPool::new(data_bytes, x.pool_slots, x.pool_numa)?;
    let dev = Dev::new(x.device)?;
    let kv = make_kv(&dev, x, 2 * n as u32, 1)?;
    let engine = engine_for(&pool, None, &kv, x, x.device, threads, 0, 1)?;
    ensure!(!FATBIN.is_empty(), "built without kernels");
    dev.cur()?;
    let api = dev.api;
    let mut module = std::ptr::null_mut();
    ck(unsafe { (api.module_load_data)(&mut module, FATBIN.as_ptr() as *const _) })?;
    let func = |name: &std::ffi::CStr| -> Result<sys::CUfunction> {
        let mut f = std::ptr::null_mut();
        ck(unsafe { (api.module_get_function)(&mut f, module, name.as_ptr()) })?;
        Ok(f)
    };
    let (copy_fn, spin_fn) = (func(c"kvpool_copy")?, func(c"kvpool_spin")?);
    let s = dev.stream()?;
    // HBM workload: copy hbm_mib between two buffers in 256 KiB runs.
    let hbm = a.hbm_mib << 20;
    let (src, dst) = (dev.alloc(hbm)?, dev.alloc(hbm)?);
    let run = 256u64 << 10;
    let descs: Vec<[u64; 3]> = (0..hbm / run).map(|i| [i * run, i * run, run]).collect();
    let descs_dev = dev.alloc((descs.len() * 24) as u64)?;
    ck(unsafe { (api.memcpy_htod)(descs_dev, descs.as_ptr() as *const _, descs.len() * 24) })?;
    let ev = || -> Result<sys::CUevent> {
        let mut e = std::ptr::null_mut();
        ck(unsafe { (api.event_create)(&mut e, sys::CU_EVENT_DEFAULT) })?;
        Ok(e)
    };
    let evs: Vec<(sys::CUevent, sys::CUevent)> = (0..a.steps).map(|_| Ok((ev()?, ev()?))).collect::<Result<_>>()?;
    let measure = || -> Result<Vec<f64>> {
        dev.cur()?;
        for (e0, e1) in &evs {
            unsafe {
                ck((api.event_record)(*e0, s))?;
                if a.workload == "spin" {
                    let (mut out, mut it) = (0u64, a.spin_iters);
                    let mut p: [*mut std::ffi::c_void; 2] = [&mut out as *mut _ as *mut _, &mut it as *mut _ as *mut _];
                    ck((api.launch_kernel)(spin_fn, 264, 1, 1, 256, 1, 1, 0, s, p.as_mut_ptr(), std::ptr::null_mut()))?;
                } else {
                    let (mut d, mut nd, mut sb, mut db) = (descs_dev, descs.len() as u32, src, dst);
                    let mut p: [*mut std::ffi::c_void; 4] = [&mut d as *mut _ as *mut _, &mut nd as *mut _ as *mut _, &mut sb as *mut _ as *mut _, &mut db as *mut _ as *mut _];
                    ck((api.launch_kernel)(copy_fn, nd, 1, 1, 256, 1, 1, 0, s, p.as_mut_ptr(), std::ptr::null_mut()))?;
                }
                ck((api.event_record)(*e1, s))?;
            }
        }
        dev.sync(s)?;
        evs.iter()
            .map(|(e0, e1)| {
                let mut ms = 0f32;
                ck(unsafe { (api.event_elapsed)(&mut ms, *e0, *e1) })?;
                Ok(ms as f64)
            })
            .collect()
    };
    std::thread::sleep(Duration::from_secs_f64(x.warmup_s));
    measure()?;
    let mut base = measure()?;
    let stop = std::sync::atomic::AtomicBool::new(false);
    let (mut with, moved, secs) = std::thread::scope(|sc| -> Result<(Vec<f64>, u64, f64)> {
        let bg = sc.spawn(|| -> Result<(u64, f64)> {
            let t0 = Instant::now();
            let mut bytes = 0u64;
            let mut it = 0u64;
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                let slots = pick_slots(n, pool.nslots, it);
                let mut ids = Vec::new();
                if a.direction != "d2h" {
                    let blocks: Vec<u32> = (0..n as u32).collect();
                    ids.push(engine.load(&LoadRequest { group: 8, epoch: PoolEpoch(1), slots: &slots, gpu_blocks: &blocks, after_stream: None, priority: Priority::Normal }).map_err(|e| anyhow::anyhow!("{e}"))?);
                    bytes += n as u64 * data_bytes;
                }
                if a.direction != "h2d" {
                    let blocks: Vec<u32> = (n as u32..2 * n as u32).collect();
                    let slots2 = pick_slots(n, pool.nslots, it + 1_000_000);
                    ids.push(engine.store(&StoreRequest { group: 8, epoch: PoolEpoch(1), gpu_blocks: &blocks, slots: &slots2, after_stream: None }).map_err(|e| anyhow::anyhow!("{e}"))?);
                    bytes += n as u64 * data_bytes;
                }
                wait_ok(&engine, &ids)?;
                it += 1;
            }
            Ok((bytes, t0.elapsed().as_secs_f64()))
        });
        std::thread::sleep(Duration::from_millis(50));
        let with = measure();
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let (bytes, secs) = bg.join().unwrap()?;
        Ok((with?, bytes, secs))
    })?;
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let (bm, wm) = (mean(&base), mean(&with));
    println!(
        "{{\"bench\":\"interfere\",\"workload\":\"{}\",\"direction\":\"{}\",\"blocks\":{n},\"threads\":{threads},\"step_ms_base_mean\":{bm:.4},\"step_ms_base_p50\":{:.4},\"step_ms_with_mean\":{wm:.4},\"step_ms_with_p50\":{:.4},\"step_ms_with_p99\":{:.4},\"slowdown_pct\":{:.2},\"background_gb_s\":{:.2}}}",
        a.workload,
        a.direction,
        percentile(&mut base, 0.5),
        percentile(&mut with.clone(), 0.5),
        percentile(&mut with, 0.99),
        (wm / bm - 1.0) * 100.0,
        moved as f64 / secs / 1e9
    );
    engine.shutdown();
    Ok(())
}

fn priority(a: &PriorityArgs) -> Result<()> {
    let x = &a.x;
    let n = *list::<usize>(&x.blocks)?.first().context("no block count")?;
    let threads = *list::<u32>(&x.threads)?.first().context("no thread count")?;
    let data_bytes = x.tensors as u64 * x.page_bytes;
    let pool = MemfdPool::new(data_bytes, x.pool_slots, x.pool_numa)?;
    let dev = Dev::new(x.device)?;
    let kv = make_kv(&dev, x, (2 * n + a.probe) as u32, 1)?;
    let engine = engine_for(&pool, None, &kv, x, x.device, threads, 0, 1)?;
    std::thread::sleep(Duration::from_secs_f64(x.warmup_s));
    let stop = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|sc| -> Result<()> {
        let bg = sc.spawn(|| -> Result<()> {
            let mut it = 0u64;
            let blocks: Vec<Vec<u32>> = (0..2).map(|k| (k * n as u32..(k + 1) * n as u32).collect()).collect();
            let mut inflight = std::collections::VecDeque::new();
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                // Two big loads queued at all times.
                while inflight.len() < 2 {
                    let slots = pick_slots(n, pool.nslots, it);
                    inflight.push_back(engine.load(&LoadRequest { group: 8, epoch: PoolEpoch(1), slots: &slots, gpu_blocks: &blocks[(it % 2) as usize], after_stream: None, priority: Priority::Normal }).map_err(|e| anyhow::anyhow!("{e}"))?);
                    it += 1;
                }
                wait_ok(&engine, &[inflight.pop_front().unwrap()])?;
            }
            let rest: Vec<JobId> = inflight.into_iter().collect();
            wait_ok(&engine, &rest)
        });
        std::thread::sleep(Duration::from_millis(50));
        let pblocks: Vec<u32> = (2 * n as u32..(2 * n + a.probe) as u32).collect();
        for prio in [Priority::Normal, Priority::Expedited, Priority::Normal, Priority::Expedited] {
            let mut lat = Vec::new();
            for i in 0..a.probes {
                let slots = pick_slots(a.probe, pool.nslots, 5_000_000 + i as u64);
                let t0 = Instant::now();
                let j = engine.load(&LoadRequest { group: 8, epoch: PoolEpoch(1), slots: &slots, gpu_blocks: &pblocks, after_stream: None, priority: prio }).map_err(|e| anyhow::anyhow!("{e}"))?;
                wait_ok(&engine, &[j])?;
                lat.push(t0.elapsed().as_secs_f64() * 1e3);
                std::thread::sleep(Duration::from_millis(2));
            }
            println!(
                "{{\"bench\":\"priority\",\"priority\":\"{prio:?}\",\"background_blocks\":{n},\"probe_blocks\":{},\"ms_p50\":{:.3},\"ms_p90\":{:.3},\"ms_max\":{:.3}}}",
                a.probe,
                percentile(&mut lat.clone(), 0.5),
                percentile(&mut lat.clone(), 0.9),
                percentile(&mut lat, 1.0)
            );
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        bg.join().unwrap()
    })?;
    engine.shutdown();
    Ok(())
}

fn minor_faults() -> i64 {
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) };
    u.ru_minflt
}

fn cold_store(a: &ColdStoreArgs) -> Result<()> {
    let x = &a.x;
    let n = *list::<usize>(&x.blocks)?.first().context("no block count")?;
    let threads = *list::<u32>(&x.threads)?.first().context("no thread count")?;
    let data_bytes = x.tensors as u64 * x.page_bytes;
    let pool = MemfdPool::new(data_bytes, x.pool_slots, x.pool_numa)?;
    ensure!(n * a.stores <= pool.nslots as usize, "pool too small for {} stores of {n} slots", a.stores);
    // A permutation of the slots (7919 is prime), so batches are disjoint and scattered.
    let nslots = pool.nslots as u64;
    ensure!(nslots % 7919 != 0, "pool_slots must not be a multiple of 7919");
    let batch = |k: usize| -> Vec<u32> { (k * n..(k + 1) * n).map(|i| (i as u64 * 7919 % nslots) as u32).collect() };
    let dev = Dev::new(x.device)?;
    let kv = make_kv(&dev, x, n as u32, 1)?;
    let blocks: Vec<u32> = (0..n as u32).collect();
    let first = pool.map_worker()?;
    let mut t_view = Instant::now();
    let engine = engine_for(&pool, Some(pool.worker_view(&first, 1, 8)), &kv, x, x.device, threads, 0, 1)?;
    drop(first);
    std::thread::sleep(Duration::from_secs_f64(x.warmup_s));
    for (phase, epoch) in [("attach", 1u64), ("remap", 2)] {
        if epoch == 2 {
            let m = pool.map_worker()?;
            t_view = Instant::now();
            engine.remap(pool.worker_view(&m, epoch, 8)).map_err(|e| anyhow::anyhow!("remap: {e}"))?;
        }
        let deadline = Instant::now() + Duration::from_secs_f64(a.settle_s);
        let mut settled = None;
        while !x.no_prefault && Instant::now() < deadline {
            let p = engine.stats().prefault;
            if p.complete {
                settled = Some(t_view.elapsed().as_secs_f64());
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let p = engine.stats().prefault;
        let runs: Vec<(String, Vec<u32>)> = (0..a.stores).map(|k| (k.to_string(), batch(k))).chain([("warm".to_string(), batch(0))]).collect();
        for (name, slots) in runs {
            let f0 = minor_faults();
            let t0 = Instant::now();
            let j = engine.store(&StoreRequest { group: 8, epoch: PoolEpoch(epoch), gpu_blocks: &blocks, slots: &slots, after_stream: None }).map_err(|e| anyhow::anyhow!("{e}"))?;
            wait_ok(&engine, &[j])?;
            let el = t0.elapsed();
            let bytes = n as u64 * data_bytes;
            println!(
                "{{\"bench\":\"cold-store\",\"prefault\":{},\"method\":\"{}\",\"prefault_s\":{},\"pool_gib\":{:.2},\"phase\":\"{phase}\",\"store\":\"{name}\",\"blocks\":{n},\"mb\":{:.1},\"gb_s\":{:.2},\"ms\":{:.2},\"minflt\":{}}}",
                !x.no_prefault,
                p.method.label(),
                settled.map_or("null".into(), |s| format!("{s:.2}")),
                pool.len as f64 / (1u64 << 30) as f64,
                bytes as f64 / 1e6,
                gbps(bytes, el),
                el.as_secs_f64() * 1e3,
                minor_faults() - f0,
            );
        }
    }
    engine.shutdown();
    Ok(())
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Memcpy(a) => memcpy_bench(&a),
        Cmd::H2d(a) => xfer_bench(&a, true),
        Cmd::D2h(a) => xfer_bench(&a, false),
        Cmd::Interfere(a) => interfere(&a),
        Cmd::Priority(a) => priority(&a),
        Cmd::ColdStore(a) => cold_store(&a),
    }
}
