//! Transfer bandwidth against a real `kvpool-node` pool.
//!
//! `daemon_transfer schema FILE` writes the schema the daemon must serve;
//! `daemon_transfer run SOCKET [options]` connects a worker session (which
//! maps the daemon's memfd pool), reserves slots, stores GPU blocks into
//! them, commits, acquires them back and loads them, and reports one JSON
//! line per measurement:
//!
//! - `d2h` / `h2d` passes over slots this process has not touched yet
//!   (`cold`) and again over the same slots (`warm`), so the effect of
//!   `MAP_POPULATE` on first touches shows;
//! - the latency of a sharded load (`stage` + `scatter`) submitted while a
//!   large batch of normal loads is queued, normal and `Expedited`.
//!
//! Options: `--slots N` (per pass, default 16384), `--job N` (slots per job,
//! default 256), `--no-map-populate`, `--threads N` (copy threads),
//! `--device N`, `--numa N` (copy threads' NUMA node), `--warmup-s S` (idle
//! time after the CUDA context exists, so that a GPU keep-alive process on
//! the device notices it and yields before the first measurement; default
//! 4).

use std::ffi::CString;
use std::time::{Duration, Instant};

use kvpool_core::{BlockKey, GroupKind, GroupSpec, Replication, Schema};
use kvpool_cuda::{EngineConfig, GroupLayout, JobId, KvLayout, LoadRequest, Priority, ScatterRequest, StageRequest, StoreRequest, TensorLayout, TpRank, TransferEngine};
use kvpool_proto::hello::Role;
use kvpool_sdk::session::AcquireOptions;
use kvpool_sdk::{CacheSession, SessionConfig};

const GROUP: u32 = 8;
const TENSORS: u32 = 29;
const PAGE: u64 = 4032;
const GPU_BLOCKS: u32 = 1024;
const BLOCK_TOKENS: u32 = 16;

fn schema() -> Schema {
    Schema {
        name: "daemon-transfer".into(),
        fingerprint: 0x7a11_0b0e,
        block_tokens: BLOCK_TOKENS,
        min_useful_hit_tokens: 0,
        groups: vec![GroupSpec {
            id: GROUP,
            kind: GroupKind::Full,
            bytes_per_block: TENSORS as u64 * PAGE,
            replication: Replication::Replicated { ranks: 1 },
            cacheable: true,
            block_tokens: None,
        }],
    }
}

type Malloc = unsafe extern "C" fn(*mut *mut libc::c_void, usize) -> i32;
type Memcpy = unsafe extern "C" fn(*mut libc::c_void, *const libc::c_void, usize, i32) -> i32;

struct Cudart {
    malloc: Malloc,
    memcpy: Memcpy,
}

fn cudart() -> Cudart {
    let lib = ["libcudart.so", "libcudart.so.13", "libcudart.so.12"]
        .iter()
        .map(|n| unsafe { libc::dlopen(CString::new(*n).unwrap().as_ptr(), libc::RTLD_NOW) })
        .find(|h| !h.is_null())
        .expect("libcudart");
    // SAFETY: the symbols have these C signatures.
    unsafe {
        Cudart {
            malloc: std::mem::transmute::<*mut libc::c_void, Malloc>(libc::dlsym(lib, c"cudaMalloc".as_ptr())),
            memcpy: std::mem::transmute::<*mut libc::c_void, Memcpy>(libc::dlsym(lib, c"cudaMemcpy".as_ptr())),
        }
    }
}

struct Opts {
    socket: String,
    slots: usize,
    job: usize,
    map_populate: bool,
    threads: u32,
    device: i32,
    numa: Option<u16>,
    warmup_s: f64,
}

fn opts(args: &[String]) -> Opts {
    let mut o = Opts { socket: args[0].clone(), slots: 16384, job: 256, map_populate: true, threads: 3, device: 0, numa: None, warmup_s: 4.0 };
    let mut i = 1;
    while i < args.len() {
        let v = || args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--slots" => o.slots = v().parse().unwrap(),
            "--job" => o.job = v().parse().unwrap(),
            "--threads" => o.threads = v().parse().unwrap(),
            "--device" => o.device = v().parse().unwrap(),
            "--numa" => o.numa = Some(v().parse().unwrap()),
            "--warmup-s" => o.warmup_s = v().parse().unwrap(),
            "--no-map-populate" => {
                o.map_populate = false;
                i += 1;
                continue;
            }
            other => panic!("unknown option {other}"),
        }
        i += 2;
    }
    o
}

/// Chained keys of one sequence of `n` blocks, and their parents.
fn sequence(s: &Schema, seed: u64, n: usize) -> (Vec<BlockKey>, Vec<BlockKey>) {
    let tokens: Vec<u32> = (0..n as u32 * BLOCK_TOKENS).map(|t| (t as u64 ^ seed.wrapping_mul(0x9e37_79b9)) as u32).collect();
    let keys = s.keys(GROUP, &seed.to_le_bytes(), None, &tokens, &[]).unwrap();
    let parents = std::iter::once(BlockKey::NONE).chain(keys.iter().copied()).take(keys.len()).collect();
    (keys, parents)
}

fn wait_all(e: &TransferEngine, jobs: &[JobId]) {
    let r = e.wait(jobs, Some(Duration::from_secs(120)));
    assert_eq!(r.len(), jobs.len());
    for x in r {
        assert_eq!(x.status, Ok(()), "{x:?}");
    }
}

fn report(what: &str, pass: &str, map_populate: bool, bytes: u64, t: Duration) {
    println!(
        "{{\"bench\":\"daemon_transfer\",\"dir\":\"{what}\",\"pass\":\"{pass}\",\"map_populate\":{map_populate},\"gib\":{:.3},\"secs\":{:.4},\"gb_per_s\":{:.2}}}",
        bytes as f64 / (1u64 << 30) as f64,
        t.as_secs_f64(),
        bytes as f64 / t.as_secs_f64() / 1e9
    );
}

fn run(o: Opts) {
    let s = schema();
    let mut cfg = SessionConfig::new(&o.socket, s.clone(), Role::Worker, "daemon-transfer");
    cfg.map_populate = o.map_populate;
    cfg.connect_timeout = Duration::from_secs(5);
    cfg.default_deadline = Duration::from_secs(2);
    let t = Instant::now();
    let session = CacheSession::connect(cfg).expect("connect");
    let connect_secs = t.elapsed().as_secs_f64();
    let pool = session.pool().expect("worker pool");
    let epoch = pool.epoch();
    let pool_gib: f64 = pool.info().classes.iter().map(|c| c.nslots as f64 * c.slot_bytes as f64).sum::<f64>() / (1u64 << 30) as f64;
    println!("{{\"bench\":\"daemon_connect\",\"map_populate\":{},\"pool_gib\":{pool_gib:.2},\"connect_secs\":{connect_secs:.3}}}", o.map_populate);

    // KV tensors: block b of tensor t holds the byte (t + b) % 251.
    let cuda = cudart();
    let mut tensors = Vec::new();
    for t in 0..TENSORS {
        let mut p: *mut libc::c_void = std::ptr::null_mut();
        let len = (PAGE * GPU_BLOCKS as u64) as usize;
        assert_eq!(unsafe { (cuda.malloc)(&mut p, len) }, 0);
        let host: Vec<u8> = (0..len).map(|i| ((t as usize + i / PAGE as usize) % 251) as u8).collect();
        assert_eq!(unsafe { (cuda.memcpy)(p, host.as_ptr().cast(), len, 1) }, 0);
        tensors.push(TensorLayout { base_ptr: p as u64, num_blocks: GPU_BLOCKS, block_stride_bytes: PAGE, page_bytes: PAGE, page_offset: 0 });
    }
    let layout = KvLayout { device: o.device, groups: vec![GroupLayout { group_id: GROUP, blocks_per_slot: 1, replication: Replication::Replicated { ranks: 1 }, tensors: tensors.clone() }] };
    let ecfg = EngineConfig { device: o.device, tp: TpRank { rank: 0, ranks: 1 }, copy_threads: o.threads, numa: o.numa, gpu_staging_bytes: 512 << 20, ..EngineConfig::default() };
    let engine = TransferEngine::new(pool.view(), layout, ecfg).expect("engine");
    std::thread::sleep(Duration::from_secs_f64(o.warmup_s));
    let section = TENSORS as u64 * PAGE;
    let blocks_of = |j: usize| -> Vec<u32> { (0..o.job as u32).map(|b| (j as u32 * o.job as u32 + b) % GPU_BLOCKS).collect() };

    // Fresh slots: A is written by stores, B is committed as is, C takes
    // one more store pass over untouched slots after A's.
    let mut sets = Vec::new();
    for set in 0..3u64 {
        let mut slots = Vec::new();
        let mut reservations = Vec::new();
        let mut keys = Vec::new();
        for q in 0..o.slots.div_ceil(o.job) {
            let (k, p) = sequence(&s, set * 1_000_000 + q as u64, o.job);
            let r = session.reserve(GROUP, &k, &p, Some(Duration::from_secs(600)), Some(Duration::from_secs(5)));
            assert!(r.status.is_ok(), "reserve: {:?}", r.status);
            let got: Vec<u32> = r.slots.iter().map(|x| x.expect("a free slot for every key")).collect();
            slots.push(got);
            reservations.push(r.id);
            keys.push(k);
        }
        sets.push((slots, reservations, keys));
    }
    let bytes = |set: &Vec<Vec<u32>>| set.iter().map(|v| v.len() as u64).sum::<u64>() * section;

    // Stores into set A, twice.
    let (a_slots, a_res, a_keys) = &sets[0];
    for pass in ["cold", "warm"] {
        let t = Instant::now();
        let jobs: Vec<JobId> = a_slots
            .iter()
            .enumerate()
            .map(|(j, sl)| engine.store(&StoreRequest { group: GROUP, epoch, gpu_blocks: &blocks_of(j), slots: sl, after_stream: None }).unwrap())
            .collect();
        wait_all(&engine, &jobs);
        report("d2h", pass, o.map_populate, bytes(a_slots), t.elapsed());
    }
    // The slot data is the frozen section layout of the stored blocks.
    let (b0, s0) = (blocks_of(0)[3] as usize, a_slots[0][3]);
    let data = unsafe { std::slice::from_raw_parts(pool.slot_addr(GROUP, s0).unwrap() as *const u8, section as usize) };
    for t in 0..TENSORS as usize {
        assert!(data[t * PAGE as usize..(t + 1) * PAGE as usize].iter().all(|&x| x as usize == (t + b0) % 251), "tensor {t} of slot {s0}");
    }
    let (c_slots, c_res, _) = &sets[2];
    let t = Instant::now();
    let jobs: Vec<JobId> = c_slots
        .iter()
        .enumerate()
        .map(|(j, sl)| engine.store(&StoreRequest { group: GROUP, epoch, gpu_blocks: &blocks_of(j), slots: sl, after_stream: None }).unwrap())
        .collect();
    wait_all(&engine, &jobs);
    report("d2h", "cold_second_set", o.map_populate, bytes(c_slots), t.elapsed());
    let (b_slots, b_res, b_keys) = &sets[1];
    for &r in a_res.iter().chain(b_res).chain(c_res) {
        session.commit(r, true, &[]);
    }
    session.flush().unwrap();
    std::thread::sleep(Duration::from_millis(200));

    // Loads of both sets through leases: B cold then warm, A (touched by
    // the stores) once.
    let lease_slots = |keys: &Vec<Vec<BlockKey>>| -> Vec<Vec<u32>> {
        keys.iter()
            .map(|k| {
                let l = session.acquire(GROUP, k, &AcquireOptions { ttl: Some(Duration::from_secs(600)), notify: false, deadline: Some(Duration::from_secs(5)) });
                assert!(l.status.is_ok() && l.ready as usize == k.len(), "acquire: {:?} ready {}", l.status, l.ready);
                l.slots
            })
            .collect()
    };
    let load_pass = |slots: &Vec<Vec<u32>>, priority: Priority| -> Vec<JobId> {
        slots.iter().enumerate().map(|(j, sl)| engine.load(&LoadRequest { group: GROUP, epoch, slots: sl, gpu_blocks: &blocks_of(j), after_stream: None, priority }).unwrap()).collect()
    };
    let bl = lease_slots(b_keys);
    assert_eq!(&bl, b_slots);
    for pass in ["cold", "warm"] {
        let t = Instant::now();
        wait_all(&engine, &load_pass(&bl, Priority::Normal));
        report("h2d", pass, o.map_populate, bytes(&bl), t.elapsed());
    }
    let al = lease_slots(a_keys);
    let t = Instant::now();
    wait_all(&engine, &load_pass(&al, Priority::Normal));
    report("h2d", "after_store", o.map_populate, bytes(&al), t.elapsed());

    // Sharded-load latency behind a queue of normal loads.
    let probe: Vec<u32> = al[0][..64.min(al[0].len())].to_vec();
    let pblocks: Vec<u32> = (0..probe.len() as u32).map(|b| GPU_BLOCKS - 1 - b).collect();
    for priority in [Priority::Normal, Priority::Expedited, Priority::Normal, Priority::Expedited] {
        let mut lat = Vec::new();
        for _ in 0..10 {
            let background = load_pass(&bl, Priority::Normal);
            std::thread::sleep(Duration::from_millis(2));
            let t = Instant::now();
            let st = engine.stage(&StageRequest { group: GROUP, epoch, slots: &probe, total_slots: probe.len() as u32, after_stream: None, priority }).unwrap();
            wait_all(&engine, &[st.job]);
            let j = engine
                .scatter(&ScatterRequest {
                    group: GROUP,
                    gathered_ptr: st.gather_ptr,
                    gathered_bytes: st.gather_bytes,
                    total_slots: probe.len() as u32,
                    gpu_blocks: &pblocks,
                    after_stream: None,
                    release: Some(st.id),
                    priority,
                })
                .unwrap();
            wait_all(&engine, &[j]);
            lat.push(t.elapsed().as_secs_f64() * 1e3);
            wait_all(&engine, &background);
        }
        lat.sort_by(f64::total_cmp);
        println!(
            "{{\"bench\":\"daemon_sharded_latency\",\"priority\":\"{priority:?}\",\"slots\":{},\"background_gib\":{:.2},\"ms_p50\":{:.3},\"ms_max\":{:.3}}}",
            probe.len(),
            bytes(&bl) as f64 / (1u64 << 30) as f64,
            lat[lat.len() / 2],
            lat[lat.len() - 1]
        );
    }
    let m = engine.stats().metrics();
    for k in ["kvpool_transfer_bytes_total{dir=\"h2d\"}", "kvpool_transfer_busy_seconds_total{dir=\"h2d\"}", "kvpool_transfer_bytes_total{dir=\"d2h\"}", "kvpool_transfer_busy_seconds_total{dir=\"d2h\"}"] {
        println!("{{\"metric\":{k:?},\"value\":{}}}", m[k]);
    }
    engine.shutdown();
    session.close();
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("schema") => std::fs::write(&args[1], serde_json::to_string_pretty(&schema()).unwrap()).unwrap(),
        Some("run") => run(opts(&args[1..])),
        _ => {
            eprintln!("usage: daemon_transfer schema FILE | run SOCKET [--slots N] [--job N] [--no-map-populate] [--threads N] [--device N] [--numa N] [--warmup-s S]");
            std::process::exit(2);
        }
    }
}
