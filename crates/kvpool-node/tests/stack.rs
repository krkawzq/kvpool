//! Full-stack smoke tests: two `kvpool-node` processes peered over the `ucx`
//! rail, two `kvpool-router` processes (primary and standby) subscribed to
//! both, and the engine and frontend sides played by `kvpool-sdk`
//! (`CacheSession` for schedulers and workers, `RouterClient` for routes).
//! Nothing is shared in-process: every component talks over its wire
//! protocol only.
//!
//! The router binary is taken from the target directory of the node binary
//! under test (`KVPOOL_ROUTER_BIN` overrides it), so build it first:
//! `cargo build -p kvpool-router --bins && cargo test -p kvpool-node --features nixl --test stack`.
//! Scratch directories go to `KVPOOL_TEST_DIR` when set (slot files need
//! O_DIRECT, which tmpfs lacks).
#![cfg(feature = "nixl")]

use std::collections::BTreeMap;
use std::io::BufReader;
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use kvpool_core::header::{SlotHeader, HEADER_BYTES};
use kvpool_core::{BlockKey, GpuEvent, GroupKind, GroupSpec, KeyList, LoadReport, ReplicaName, ReplicaSpec, Replication, Schema};
use kvpool_proto::frame::{read_frame, write_frame, Flags};
use kvpool_proto::front::Outcome;
use kvpool_proto::hello::{Hello, Role};
use kvpool_proto::stream::Subscribe;
use kvpool_proto::{DaemonRequest, DaemonResponse, FrontRequest, FrontResponse};
use kvpool_sdk::{
    AcquireOptions, CacheSession, CallStatus, DecisionSource, LeastInflight, PoolHandle, QueryOptions, RouteInput, RouteRequest, RouterClient, RouterConfig, SessionConfig, SessionState, Wakeup,
};

const GROUP: u32 = 0;
/// Data bytes per block: one 8 KiB slot with its header.
const DATA: usize = 8192 - HEADER_BYTES;
const FP: u64 = 0x57ac_0e2e;
const BLOCK_TOKENS: u32 = 16;
/// Deadline of the SDK's synchronous calls (generous for loaded test hosts).
const DL: Option<Duration> = Some(Duration::from_secs(2));

fn schema() -> Schema {
    Schema {
        name: "stack".into(),
        fingerprint: FP,
        block_tokens: BLOCK_TOKENS,
        min_useful_hit_tokens: 0,
        groups: vec![GroupSpec { id: GROUP, kind: GroupKind::Full, bytes_per_block: DATA as u64, replication: Replication::Replicated { ranks: 1 }, cacheable: true, block_tokens: None }],
    }
}

/// A prompt of `blocks` full blocks and 5 more tokens.
fn tokens(seed: u32, blocks: usize) -> Vec<u32> {
    (0..blocks as u32 * BLOCK_TOKENS + 5).map(|t| t.wrapping_mul(2_654_435_761) ^ seed.wrapping_mul(0x9e37_79b9)).collect()
}

fn keys_of(tokens: &[u32]) -> Vec<BlockKey> {
    schema().keys(GROUP, b"", None, tokens, &[]).unwrap()
}

fn parents(keys: &[BlockKey]) -> Vec<BlockKey> {
    (0..keys.len()).map(|i| if i == 0 { BlockKey::NONE } else { keys[i - 1] }).collect()
}

fn pattern(key: BlockKey) -> Vec<u8> {
    let b = key.to_le_bytes();
    (0..DATA).map(|i| b[i % 16] ^ (i / 16) as u8).collect()
}

fn wait_until(what: &str, timeout: Duration, mut f: impl FnMut() -> bool) {
    let end = Instant::now() + timeout;
    while !f() {
        assert!(Instant::now() < end, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn scratch() -> tempfile::TempDir {
    match std::env::var_os("KVPOOL_TEST_DIR") {
        Some(d) => {
            std::fs::create_dir_all(&d).unwrap();
            tempfile::tempdir_in(d).unwrap()
        }
        None => tempfile::tempdir().unwrap(),
    }
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

// ---- processes -------------------------------------------------------------------

/// A child process logging to a file; killed when dropped.
struct Proc {
    child: Option<Child>,
    log: PathBuf,
}

impl Proc {
    fn spawn(mut cmd: Command, log: PathBuf) -> Proc {
        let out = std::fs::OpenOptions::new().create(true).append(true).open(&log).unwrap();
        cmd.env("KVPOOL_LOG", "info").env("NO_COLOR", "1").stdin(Stdio::null()).stdout(out.try_clone().unwrap()).stderr(out);
        let child = cmd.spawn().unwrap_or_else(|e| panic!("spawn {cmd:?}: {e}"));
        Proc { child: Some(child), log }
    }

    fn log_text(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }

    fn assert_running(&mut self) {
        let exited = self.child.as_mut().unwrap().try_wait().unwrap();
        assert!(exited.is_none(), "process exited with {exited:?}:\n{}", self.log_text());
    }

    /// SIGTERM and a clean exit.
    fn stop(&mut self) {
        let mut child = self.child.take().expect("running");
        // SAFETY: signals our own child.
        unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
        let end = Instant::now() + Duration::from_secs(30);
        let status = loop {
            if let Some(s) = child.try_wait().unwrap() {
                break s;
            }
            if Instant::now() > end {
                let _ = child.kill();
                panic!("process did not stop on SIGTERM:\n{}", self.log_text());
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        assert!(status.success(), "exited with {status}:\n{}", self.log_text());
    }

    /// SIGKILL: a crash.
    fn kill(&mut self) {
        let mut child = self.child.take().expect("running");
        let _ = child.kill();
        let _ = child.wait();
    }
}

impl Drop for Proc {
    fn drop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

#[derive(Clone)]
struct NodeSpec {
    name: &'static str,
    dir: PathBuf,
    peer_port: u16,
    peers: Vec<String>,
    host_gib: &'static str,
}

impl NodeSpec {
    fn new(root: &Path, name: &'static str) -> NodeSpec {
        let dir = root.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        NodeSpec { name, dir, peer_port: free_port(), peers: Vec::new(), host_gib: "0.03125" }
    }

    fn peer_addr(&self) -> String {
        format!("127.0.0.1:{}", self.peer_port)
    }

    fn socket(&self) -> PathBuf {
        self.dir.join("node.sock")
    }
}

struct Daemon {
    spec: NodeSpec,
    proc: Proc,
}

impl Daemon {
    fn start(spec: &NodeSpec) -> Daemon {
        let schema_file = spec.dir.join("schema.json");
        std::fs::write(&schema_file, serde_json::to_vec(&schema()).unwrap()).unwrap();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_kvpool-node"));
        cmd.arg("--socket")
            .arg(spec.socket())
            .arg("--schema")
            .arg(&schema_file)
            .args(["--node-name", spec.name, "--host-gib", spec.host_gib, "--numa", "0", "--no-mbind", "--hugetlb", "off"])
            .args(["--admission", "off"])
            .arg("--disk")
            .arg(format!("{}:0.0625", spec.dir.join("d0").display()))
            .args(["--io-rings", "1", "--server-threads", "2", "--writeback-min-chain-blocks", "1", "--shutdown-timeout-ms", "5000"])
            .args(["--promote-free-watermark", "1.0", "--rails", "ucx", "--peer-listen", &spec.peer_addr()]);
        if !spec.peers.is_empty() {
            cmd.arg("--peers").arg(spec.peers.join(","));
        }
        let mut d = Daemon { spec: spec.clone(), proc: Proc::spawn(cmd, spec.dir.join("node.log")) };
        let end = Instant::now() + Duration::from_secs(60);
        while std::os::unix::net::UnixStream::connect(spec.socket()).is_err() || TcpStream::connect(spec.peer_addr()).is_err() {
            d.proc.assert_running();
            assert!(Instant::now() < end, "daemon did not come up:\n{}", d.proc.log_text());
            std::thread::sleep(Duration::from_millis(20));
        }
        d
    }

    fn stats(&self) -> BTreeMap<String, f64> {
        let mut c = Raw::connect(&self.spec.peer_addr());
        c.call::<_, DaemonResponse>(&DaemonRequest::Hello(Hello::new(Role::Tool, "stack-tool")));
        match c.call(&DaemonRequest::Stats) {
            DaemonResponse::Stats(s) => s.counters,
            other => panic!("stats answered {other:?}"),
        }
    }

    fn stat(&self, name: &str) -> f64 {
        self.stats().get(name).copied().unwrap_or(0.0)
    }

    fn session(&self, role: Role, replica: Option<&str>) -> CacheSession {
        let mut cfg = SessionConfig::new(self.spec.socket(), schema(), role, format!("stack-{}-{role:?}", self.spec.name));
        cfg.default_deadline = Duration::from_secs(2);
        cfg.connect_timeout = Duration::from_secs(10);
        cfg.reconnect_backoff_max = Duration::from_millis(200);
        cfg.replica = replica.map(|r| ReplicaSpec { name: ReplicaName::new(r).unwrap(), node: self.spec.name.into(), schema_fp: FP, gpu_capacity_blocks: 10_000, attrs: Default::default() });
        let s = CacheSession::connect(cfg).unwrap();
        wait_until("session connected", Duration::from_secs(20), || matches!(s.state(), SessionState::Connected { .. }));
        s
    }
}

struct Router {
    addr: String,
    proc: Proc,
}

fn router_bin() -> PathBuf {
    if let Some(p) = std::env::var_os("KVPOOL_ROUTER_BIN") {
        return p.into();
    }
    let p = Path::new(env!("CARGO_BIN_EXE_kvpool-node")).with_file_name("kvpool-router");
    assert!(p.exists(), "{} is missing: build it first (cargo build -p kvpool-router --bins)", p.display());
    p
}

impl Router {
    fn start(dir: &Path, name: &str, standby: bool, daemons: &[&Daemon]) -> Router {
        let schema_file = dir.join("router-schema.json");
        std::fs::write(&schema_file, serde_json::to_vec(&schema()).unwrap()).unwrap();
        let addr = format!("127.0.0.1:{}", free_port());
        let mut cmd = Command::new(router_bin());
        cmd.args(["--socket", "", "--tcp", &addr, "--name", name])
            .arg("--schema")
            .arg(&schema_file)
            .arg("--daemons")
            .arg(daemons.iter().map(|d| d.spec.peer_addr()).collect::<Vec<_>>().join(","));
        if standby {
            cmd.arg("--standby");
        }
        let mut r = Router { addr, proc: Proc::spawn(cmd, dir.join(format!("{name}.log"))) };
        let end = Instant::now() + Duration::from_secs(30);
        while TcpStream::connect(&r.addr).is_err() {
            r.proc.assert_running();
            assert!(Instant::now() < end, "router did not come up:\n{}", r.proc.log_text());
            std::thread::sleep(Duration::from_millis(20));
        }
        for d in daemons {
            r.wait_stat(&format!("kvpool_router_daemon_connected{{node=\"{}\"}}", d.spec.name), |v| v == 1.0);
        }
        r
    }

    fn stats(&self) -> BTreeMap<String, f64> {
        let mut c = Raw::connect(&self.addr);
        c.call::<_, FrontResponse>(&FrontRequest::Hello(Hello::new(Role::Frontend, "stack-stats")));
        match c.call(&FrontRequest::Stats) {
            FrontResponse::Stats(s) => s.counters,
            other => panic!("stats answered {other:?}"),
        }
    }

    fn wait_stat(&self, name: &str, f: impl Fn(f64) -> bool) {
        let end = Instant::now() + Duration::from_secs(20);
        loop {
            let v = self.stats().get(name).copied().unwrap_or(0.0);
            if f(v) {
                return;
            }
            assert!(Instant::now() < end, "router stat {name} stayed {v}:\n{}", self.proc.log_text());
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

/// One request/reply connection speaking `kvpool-proto` frames.
struct Raw {
    s: BufReader<TcpStream>,
    next: u64,
}

impl Raw {
    fn connect(addr: &str) -> Raw {
        let s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        Raw { s: BufReader::new(s), next: 0 }
    }

    fn send<Q: serde::Serialize>(&mut self, req: &Q) -> u64 {
        self.next += 1;
        write_frame(self.s.get_mut(), Flags::NONE, self.next, req).unwrap();
        self.next
    }

    fn call<Q: serde::Serialize, A: serde::de::DeserializeOwned>(&mut self, req: &Q) -> A {
        let id = self.send(req);
        loop {
            let f = read_frame(&mut self.s).unwrap().expect("connection closed");
            if f.req_id == id && !f.flags.has_more() {
                return f.decode().unwrap();
            }
        }
    }

    fn frame(&mut self) -> DaemonResponse {
        read_frame(&mut self.s).unwrap().expect("connection closed").decode().unwrap()
    }
}

// ---- engine side ------------------------------------------------------------------

/// Stores `keys` through a worker session's mapping; returns the slots written.
fn store(w: &CacheSession, pool: &PoolHandle, keys: &[BlockKey]) -> usize {
    let r = w.reserve(GROUP, keys, &parents(keys), None, DL);
    assert_eq!(r.status, CallStatus::Ok, "reserve");
    let mut n = 0;
    for (k, s) in keys.iter().zip(&r.slots) {
        let Some(s) = s else { continue };
        let addr = pool.slot_addr(GROUP, *s).expect("slot in the pool");
        let data = pattern(*k);
        // SAFETY: the reserved slot is ours to write until the commit.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), addr as *mut u8, DATA) };
        n += 1;
    }
    w.commit(r.id, true, &[]);
    w.flush().unwrap();
    n
}

/// Reads `keys` under a lease and checks header and data.
fn read_back(w: &CacheSession, pool: &PoolHandle, keys: &[BlockKey]) {
    let l = w.acquire(GROUP, keys, &AcquireOptions { deadline: DL, notify: false, ..Default::default() });
    assert_eq!((l.status.clone(), l.ready as usize), (CallStatus::Ok, keys.len()), "{l:?}");
    let slot_bytes = pool.info().classes[0].slot_bytes as usize;
    for (s, k) in l.slots.iter().zip(keys) {
        let addr = pool.slot_addr(GROUP, *s).unwrap();
        // SAFETY: the slot is pinned by the lease while it is read.
        let slot = unsafe { std::slice::from_raw_parts(addr as *const u8, slot_bytes) };
        let h = SlotHeader::decode(slot, FP).expect("valid header");
        assert_eq!(h.key, *k);
        assert!(h.data_matches(slot), "checksum of {k:?}");
        assert!(slot[..DATA] == pattern(*k)[..], "data of {k:?}");
    }
    w.release(l.id, 0);
    w.flush().unwrap();
}

fn host_ready(s: &CacheSession, keys: &[BlockKey]) -> u32 {
    s.query(GROUP, keys, &QueryOptions { prefetch: false, notify: 0, deadline: DL }).ready
}

fn load(replica: &str) -> LoadReport {
    LoadReport {
        replica: ReplicaName::new(replica).unwrap(),
        seq: 1,
        at_ms: 0,
        waiting: vec![],
        prefilling: vec![],
        decoding: 1,
        decoding_kv_tokens: 100,
        kv_usage: 0.1,
        step_tokens: 16,
        step_ms: 10.0,
        step_prefill_tokens: 0,
        transfer: Default::default(),
    }
}

fn route_req(id: &str, tokens: &[u32], candidates: &[&str]) -> RouteRequest {
    RouteRequest {
        id: id.into(),
        schema: schema().name,
        tenant: Vec::new(),
        adapter: None,
        input: RouteInput::Tokens(tokens.to_vec()),
        prompt_tokens: tokens.len() as u32,
        extra_block_hashes: Vec::new(),
        cacheable: true,
        candidates: candidates.iter().map(|c| ReplicaName::new(*c).unwrap()).collect(),
        session: None,
    }
}

fn pair(root: &Path) -> (NodeSpec, NodeSpec) {
    let mut a = NodeSpec::new(root, "na");
    let mut b = NodeSpec::new(root, "nb");
    a.peers = vec![b.peer_addr()];
    b.peers = vec![a.peer_addr()];
    (a, b)
}

// ---- tests ------------------------------------------------------------------------

/// Engines on two nodes register replicas and report load and GPU
/// snapshots; a frontend routes token prompts through the primary router
/// (keys computed in the client), to the GPU holder and, restricted to the
/// other node, with a gather that pulls the prefix there before its worker
/// reads it. The primary crashes and the client fails over to the standby;
/// a daemon restarts and its sessions reconnect into the new epoch, asked
/// for a GPU resync.
#[test]
fn routes_gather_fail_over_and_reconnect_across_processes() {
    let root = scratch();
    let (sa, sb) = pair(root.path());
    let da = Daemon::start(&sa);
    let mut db = Daemon::start(&sb);
    let mut r1 = Router::start(root.path(), "router-1", false, &[&da, &db]);
    let r2 = Router::start(root.path(), "router-2", true, &[&da, &db]);

    // Engines: a scheduler (replica) and a worker per node.
    let sched_a = da.session(Role::Scheduler, Some("na/r0"));
    let sched_b = db.session(Role::Scheduler, Some("nb/r0"));
    let wa = da.session(Role::Worker, None);
    let wb = db.session(Role::Worker, None);
    let (pa, pb) = (wa.pool().expect("worker pool"), wb.pool().expect("worker pool"));
    assert_eq!(pa.epoch(), sched_a.epoch().unwrap(), "scheduler and worker see one epoch");

    // A prefix resident in na/r0's GPU (reported as a snapshot, the first
    // frame of the generation) and another stored in na's pool.
    let p_tokens = tokens(1, 32);
    let p_keys = keys_of(&p_tokens);
    sched_a.report(Some(load("na/r0")), vec![GpuEvent::Snapshot { group: GROUP, keys: KeyList::new(p_keys.clone()) }]);
    sched_a.flush().unwrap();
    sched_b.report(Some(load("nb/r0")), vec![GpuEvent::Snapshot { group: GROUP, keys: KeyList::default() }]);
    sched_b.flush().unwrap();
    let q_tokens = tokens(2, 48);
    let q_keys = keys_of(&q_tokens);
    assert_eq!(store(&wa, &pa, &q_keys), q_keys.len());
    wait_until("stored on na", Duration::from_secs(10), || host_ready(&sched_a, &q_keys) as usize == q_keys.len());
    for r in [&r1, &r2] {
        r.wait_stat("kvpool_router_gpu_view_mode{mode=\"events\",replica=\"na/r0\"}", |v| v == 1.0);
        r.wait_stat("kvpool_router_directory_entries{node=\"na\"}", |v| v >= q_keys.len() as f64);
    }

    // The daemon's subscription stream: every shard in each heartbeat,
    // complete node statistics.
    let mut sub = Raw::connect(&sa.peer_addr());
    sub.call::<_, DaemonResponse>(&DaemonRequest::Hello(Hello::new(Role::Tool, "stack-sub")));
    sub.send(&DaemonRequest::Subscribe(Subscribe { subscriber: "stack-sub".into(), directory: true, telemetry: true, shards: None }));
    let (mut hb, mut ns) = (None, None);
    // Host usage in node_stats is refreshed periodically: wait for one
    // that counts the stored blocks.
    let used = |s: &kvpool_proto::stream::NodeStats| s.classes.first().is_some_and(|c| c.host_free < c.host_slots);
    let end = Instant::now() + Duration::from_secs(15);
    while (hb.is_none() || !ns.as_ref().is_some_and(used)) && Instant::now() < end {
        match sub.frame() {
            DaemonResponse::Heartbeat(h) => hb = Some(h),
            DaemonResponse::NodeStats(s) => ns = Some(s),
            _ => {}
        }
    }
    let (hb, ns) = (hb.expect("heartbeat"), ns.expect("node_stats"));
    assert_eq!((hb.seqs.len(), hb.epoch), (64, pa.epoch()));
    assert_eq!((ns.node.as_str(), ns.epoch, ns.rails_up, ns.rails_total, ns.devices_total), ("na", pa.epoch(), 1, 1, 1));
    assert!(!ns.classes.is_empty() && ns.classes[0].host_slots > 0 && ns.classes[0].host_free < ns.classes[0].host_slots, "{ns:?}");
    drop(sub);

    // Frontend: tokens in, keys computed by the client.
    let mut cfg = RouterConfig::new(vec![r1.addr.parse().unwrap(), r2.addr.parse().unwrap()], "stack-frontend");
    cfg.timeout = Duration::from_secs(2);
    cfg.schemas = vec![schema()];
    let client = RouterClient::new(cfg, Box::new(LeastInflight::new())).unwrap();
    let d = client.route(route_req("p", &p_tokens, &[])).unwrap();
    assert_eq!((d.replica.as_str(), d.source.clone()), ("na/r0", DecisionSource::Router { endpoint: 0 }), "{d:?}");
    assert_eq!(d.cached.gpu as usize, p_keys.len() * BLOCK_TOKENS as usize);
    assert_eq!(d.keys.as_deref(), Some(&p_keys[..]));
    client.started("p");
    client.finished("p", Outcome::Completed);

    // Restricted to nb: priced as a remote hit, gathered to nb ahead of the
    // request, then read there by nb's worker.
    let d = client.route(route_req("q", &q_tokens, &["nb/r0"])).unwrap();
    assert_eq!((d.replica.as_str(), d.cached.remote as usize), ("nb/r0", q_keys.len() * BLOCK_TOKENS as usize), "{d:?}");
    wait_until("gather on nb", Duration::from_secs(20), || db.stat("kvpool_daemon_fills_total{origin=\"gather\",result=\"ok\"}") >= q_keys.len() as f64);
    assert_eq!(host_ready(&wb, &q_keys) as usize, q_keys.len());
    read_back(&wb, &pb, &q_keys);
    client.finished("q", Outcome::Completed);
    r1.wait_stat("kvpool_router_gathers_total{result=\"ok\"}", |v| v >= 1.0);

    // The primary crashes: the next route goes to the standby.
    r1.proc.kill();
    let d = client.route(route_req("p2", &p_tokens, &[])).unwrap();
    assert_eq!((d.replica.as_str(), d.source.clone()), ("na/r0", DecisionSource::Router { endpoint: 1 }), "{d:?}");
    assert_eq!(client.active_endpoint(), Some(1));
    client.finished("p2", Outcome::Completed);
    r2.wait_stat("kvpool_router_active", |v| v == 1.0);

    // nb restarts: a lease held across it is lost at once, then both
    // sessions reconnect into the new epoch and the scheduler is asked for
    // a GPU snapshot of its re-registered replica.
    let held = wb.acquire(GROUP, &q_keys, &AcquireOptions { deadline: DL, ..Default::default() });
    assert_eq!(held.ready as usize, q_keys.len());
    let old_epoch = pb.epoch();
    sched_b.drain_wakeups();
    db.proc.stop();
    wait_until("lease lost on disconnect", Duration::from_secs(10), || wb.lease_state(held.id).is_some_and(|l| l.lost == Some(kvpool_proto::WireError::Gone)));
    db = Daemon::start(&sb);
    wait_until("worker reconnected", Duration::from_secs(20), || matches!(wb.state(), SessionState::Connected { epoch, .. } if epoch != old_epoch));
    wait_until("scheduler reconnected", Duration::from_secs(20), || matches!(sched_b.state(), SessionState::Connected { epoch, .. } if epoch != old_epoch));
    assert_ne!(wb.pool().unwrap().epoch(), old_epoch, "a new pool handle for the new epoch");
    let mut seen = Vec::new();
    wait_until("resync wakeup", Duration::from_secs(10), || {
        seen.extend(sched_b.drain_wakeups());
        seen.contains(&Wakeup::GpuResyncRequested) && seen.contains(&Wakeup::StateChanged)
    });
    assert_eq!(sched_b.replica_generation().map(|g| g.0), Some(1), "registered again on the new daemon");
    r2.wait_stat("kvpool_router_daemon_connected{node=\"nb\"}", |v| v == 1.0);
    r2.wait_stat("kvpool_router_replica_state{replica=\"nb/r0\",state=\"attached\"}", |v| v == 1.0);

    client.close();
    for s in [&sched_a, &sched_b, &wa, &wb] {
        s.close();
    }
    drop((pa, pb));
    db.proc.stop();
    let mut da = da;
    da.proc.stop();
}

/// A block another node holds on disk only is promoted by its source and
/// then pulled: the puller's first lease covers only what was in the
/// source's host pool, the source reports the rest as promoting, and the
/// puller acquires it again once promoted.
#[test]
fn remote_disk_only_blocks_are_promoted_by_the_source_then_pulled() {
    let root = scratch();
    let (sa, sb) = pair(root.path());
    let mut da = Daemon::start(&sa);
    let mut db = Daemon::start(&sb);
    let sched_a = da.session(Role::Scheduler, None);
    let wa = da.session(Role::Worker, None);
    let wb = db.session(Role::Worker, None);
    let (pa, pb) = (wa.pool().unwrap(), wb.pool().unwrap());

    let c_keys = keys_of(&tokens(3, 64));
    assert_eq!(store(&wa, &pa, &c_keys), c_keys.len());
    wait_until("written back", Duration::from_secs(20), || da.stat("kvpool_daemon_writeback_blocks_total{result=\"ok\"}") >= c_keys.len() as f64);
    // Push it out of na's host pool (4096 slots) with newer blocks.
    let slots = pa.info().classes[0].segments.iter().map(|s| s.nslots as usize).sum::<usize>();
    for seed in 0..(slots / 256 + 2) as u32 {
        store(&wa, &pa, &keys_of(&tokens(1000 + seed, 256)));
    }
    wait_until("disk only on na", Duration::from_secs(30), || host_ready(&sched_a, &c_keys) == 0);
    wait_until("peer directory", Duration::from_secs(20), || db.stat("kvpool_daemon_directory_entries") >= c_keys.len() as f64);

    let p = wb.query(GROUP, &c_keys, &QueryOptions { prefetch: true, notify: 7, deadline: DL });
    assert_eq!((p.status.clone(), p.ready, p.tiers.remote as usize), (CallStatus::Ok, 0, c_keys.len()), "{p:?}");
    wait_until("pulled to nb", Duration::from_secs(20), || host_ready(&wb, &c_keys) as usize == c_keys.len());
    read_back(&wb, &pb, &c_keys);
    assert!(da.stat("kvpool_daemon_peer_promoting_blocks_total") >= 1.0);
    assert!(da.stat("kvpool_daemon_promotions_total{result=\"ok\"}") >= 1.0);
    assert!(db.stat("kvpool_daemon_rdma_pull_reacquires_total") >= 1.0);
    assert_eq!(db.stat("kvpool_daemon_rdma_pull_failures_total{scope=\"peer\"}"), 0.0);
    assert_eq!(db.stat("kvpool_daemon_fills_total{origin=\"query\",result=\"ok\"}"), c_keys.len() as f64);

    for s in [&sched_a, &wa, &wb] {
        s.close();
    }
    drop((pa, pb));
    db.proc.stop();
    da.proc.stop();
}
