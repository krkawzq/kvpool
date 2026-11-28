//! End-to-end tests of the `kvpool-node` binary: every daemon is its own
//! process, configured from the command line and driven over the wire
//! protocol only, as engines, routers and peers drive it.
//!
//! Slot files need a filesystem with O_DIRECT, so scratch directories go to
//! `KVPOOL_TEST_DIR` when set (/tmp is often tmpfs). Pulls between two
//! daemon processes need a rail that crosses processes: that test runs with
//! the `nixl` feature over the `ucx` rail (UCX picks TCP or shared memory on
//! hosts without RDMA NICs).

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::os::fd::{AsRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use kvpool_core::header::{SlotHeader, HEADER_BYTES};
use kvpool_core::key::{chain_keys, namespace};
use kvpool_core::pool::SlotClass;
use kvpool_core::{BlockKey, GroupKind, GroupSpec, LeaseId, LoadReport, ReplicaName, ReplicaSpec, Replication, ReservationId, Schema};
use kvpool_proto::frame::{read_frame, recv_frame_with_fds, write_frame};
use kvpool_proto::hello::{Hello, Role};
use kvpool_proto::peer::{PeerAcquire, PeerRelease};
use kvpool_proto::session::{Batch, LeaseView, Op, OpResult, PrefixState, SessionEvent};
use kvpool_proto::stream::Subscribe;
use kvpool_proto::{DaemonRequest, DaemonResponse, Flags, WireError};

const GROUP: u32 = 0;
/// Data bytes per block: one 8 KiB slot with its header.
const DATA: usize = 8192 - HEADER_BYTES;
const FP: u64 = 0x5eed_0e2e;
const BLOCK_TOKENS: u32 = 16;

fn schema() -> Schema {
    Schema {
        name: "e2e".into(),
        fingerprint: FP,
        block_tokens: BLOCK_TOKENS,
        min_useful_hit_tokens: 0,
        groups: vec![GroupSpec { id: GROUP, kind: GroupKind::Full, bytes_per_block: DATA as u64, replication: Replication::Replicated { ranks: 1 }, cacheable: true, block_tokens: None }],
    }
}

/// Keys of a prompt of `blocks` full blocks (spread over the shards).
fn prompt(seed: u32, blocks: usize) -> Vec<BlockKey> {
    let tokens: Vec<u32> = (0..blocks as u32 * BLOCK_TOKENS).map(|t| t.wrapping_mul(2_654_435_761) ^ seed).collect();
    chain_keys(namespace(FP, GROUP, b"e2e", None), &tokens, BLOCK_TOKENS, &[]).unwrap()
}

fn parents(keys: &[BlockKey]) -> Vec<BlockKey> {
    (0..keys.len()).map(|i| if i == 0 { BlockKey::NONE } else { keys[i - 1] }).collect()
}

/// The data a worker writes for `key`.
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

// ---- daemon processes ----------------------------------------------------------

struct Spec {
    name: &'static str,
    peer_port: u16,
    metrics_port: u16,
    rails: Vec<String>,
    peers: Vec<String>,
}

impl Spec {
    fn new(name: &'static str) -> Spec {
        Spec { name, peer_port: free_port(), metrics_port: free_port(), rails: Vec::new(), peers: Vec::new() }
    }

    fn peer_addr(&self) -> String {
        format!("127.0.0.1:{}", self.peer_port)
    }
}

struct Daemon {
    child: Option<Child>,
    socket: PathBuf,
    peer: String,
    metrics: String,
    log: PathBuf,
}

impl Daemon {
    fn start(dir: &Path, spec: &Spec) -> Daemon {
        let schema_file = dir.join("schema.json");
        std::fs::write(&schema_file, serde_json::to_vec(&schema()).unwrap()).unwrap();
        let socket = dir.join(format!("{}.sock", spec.name));
        let log = dir.join(format!("{}.log", spec.name));
        let out = std::fs::OpenOptions::new().create(true).append(true).open(&log).unwrap();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_kvpool-node"));
        cmd.arg("--socket")
            .arg(&socket)
            .arg("--schema")
            .arg(&schema_file)
            .args(["--node-name", spec.name, "--host-gib", "0.03125", "--numa", "0", "--no-mbind", "--hugetlb", "off"])
            .args(["--admission", "off"])
            .arg("--disk")
            .arg(format!("{}:0.0625", dir.join(format!("{}-d0", spec.name)).display()))
            .args(["--io-rings", "1", "--server-threads", "2", "--writeback-min-chain-blocks", "1", "--shutdown-timeout-ms", "5000"])
            .args(["--peer-listen", &spec.peer_addr(), "--metrics-listen", &format!("127.0.0.1:{}", spec.metrics_port)])
            .env("KVPOOL_LOG", "info")
            .env("NO_COLOR", "1")
            .stdin(Stdio::null())
            .stdout(out.try_clone().unwrap())
            .stderr(out);
        if !spec.rails.is_empty() {
            cmd.arg("--rails").arg(spec.rails.join(","));
        }
        if !spec.peers.is_empty() {
            cmd.arg("--peers").arg(spec.peers.join(","));
        }
        let child = cmd.spawn().expect("spawn kvpool-node");
        let mut d = Daemon { child: Some(child), socket, peer: spec.peer_addr(), metrics: format!("127.0.0.1:{}", spec.metrics_port), log };
        let end = Instant::now() + Duration::from_secs(60);
        loop {
            if UnixStream::connect(&d.socket).is_ok() && TcpStream::connect(&d.peer).is_ok() {
                break;
            }
            d.assert_running();
            assert!(Instant::now() < end, "daemon did not come up:\n{}", d.log_text());
            std::thread::sleep(Duration::from_millis(20));
        }
        d
    }

    fn log_text(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }

    fn assert_running(&mut self) {
        let exited = self.child.as_mut().unwrap().try_wait().unwrap();
        assert!(exited.is_none(), "daemon exited with {exited:?}:\n{}", self.log_text());
    }

    /// SIGTERM, then waits for a clean exit.
    fn stop(&mut self) {
        self.signal_stop();
        self.wait_stop();
    }

    fn signal_stop(&self) {
        let child = self.child.as_ref().expect("running");
        // SAFETY: signals our own child.
        unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
    }

    fn wait_stop(&mut self) {
        let mut child = self.child.take().expect("running");
        let end = Instant::now() + Duration::from_secs(30);
        let status = loop {
            if let Some(s) = child.try_wait().unwrap() {
                break s;
            }
            if Instant::now() > end {
                let _ = child.kill();
                panic!("daemon did not stop on SIGTERM:\n{}", self.log_text());
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        let log = self.log_text();
        assert!(status.success(), "daemon exited with {status}:\n{log}");
        assert!(log.contains("stopped"), "no graceful stop in the log:\n{log}");
    }

    fn session(&self, role: Role) -> Client {
        let mut c = Client::unix(&self.socket);
        c.hello(role);
        c
    }

    fn tcp(&self, role: Role) -> Client {
        let mut c = Client::tcp(&self.peer);
        c.hello(role);
        c
    }

    /// A worker session with the host pool mapped.
    fn worker(&self) -> (Client, Pool) {
        let s = UnixStream::connect(&self.socket).unwrap();
        let mut h = Hello::new(Role::Worker, "e2e-worker");
        h.schema = Some(schema());
        h.want_pool_fds = true;
        write_frame(&mut &s, Flags::NONE, 1, &DaemonRequest::Hello(h)).unwrap();
        let (frame, fds) = recv_frame_with_fds(&s).unwrap().expect("hello reply");
        assert!(frame.flags.contains(Flags::FDS | Flags::REPLY));
        let DaemonResponse::Hello(reply) = frame.decode().unwrap() else { panic!("hello refused") };
        let pool = Pool::map(reply.pool.expect("worker sessions get the pool").classes.remove(0), fds);
        let mut c = Client::from(Conn::Unix(s));
        c.next = 2;
        (c, pool)
    }

    fn stats(&self) -> BTreeMap<String, f64> {
        let mut c = self.tcp(Role::Tool);
        let DaemonResponse::Stats(s) = c.call(DaemonRequest::Stats) else { panic!("stats") };
        s.counters
    }

    fn scrape(&self) -> String {
        let mut s = TcpStream::connect(&self.metrics).unwrap();
        s.write_all(b"GET /metrics HTTP/1.1\r\n\r\n").unwrap();
        let mut body = String::new();
        s.read_to_string(&mut body).unwrap();
        body
    }
}

impl Drop for Daemon {
    fn drop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

/// A worker's mapping of one slot class.
struct Pool {
    class: SlotClass,
    maps: Vec<(u32, u32, *mut u8, usize)>,
    _fds: Vec<OwnedFd>,
}

impl Pool {
    fn map(class: SlotClass, fds: Vec<OwnedFd>) -> Pool {
        let maps = class
            .segments
            .iter()
            .map(|seg| {
                let len = seg.nslots as usize * class.slot_bytes as usize;
                // SAFETY: maps a received memfd segment; unmapped on drop.
                let p = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fds[seg.fd_index as usize].as_raw_fd(), 0) };
                assert_ne!(p, libc::MAP_FAILED);
                (seg.first_slot, seg.nslots, p as *mut u8, len)
            })
            .collect();
        Pool { class, maps, _fds: fds }
    }

    #[allow(clippy::mut_from_ref)]
    fn slot(&self, slot: u32) -> &mut [u8] {
        let &(first, _, base, _) = self.maps.iter().find(|m| slot >= m.0 && slot < m.0 + m.1).expect("slot in the pool");
        let sb = self.class.slot_bytes as usize;
        // SAFETY: the slot lies inside the mapping; the tests own it while
        // reserved or read it under a lease.
        unsafe { std::slice::from_raw_parts_mut(base.add((slot - first) as usize * sb), sb) }
    }

    /// Checks a leased slot: header names `key`, data and checksum match.
    fn check(&self, slot: u32, key: BlockKey) {
        let s = self.slot(slot);
        let h = SlotHeader::decode(s, FP).expect("valid header");
        assert_eq!(h.key, key);
        assert!(h.data_matches(s), "checksum of {key:?}");
        assert!(s[..DATA] == pattern(key)[..], "data of {key:?}");
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        for &(_, _, p, len) in &self.maps {
            // SAFETY: unmaps what `map` mapped.
            unsafe { libc::munmap(p as *mut libc::c_void, len) };
        }
    }
}

// ---- protocol client -----------------------------------------------------------

enum Conn {
    Unix(UnixStream),
    Tcp(TcpStream),
}

impl Read for Conn {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Conn::Unix(s) => s.read(buf),
            Conn::Tcp(s) => s.read(buf),
        }
    }
}

impl Write for Conn {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Conn::Unix(s) => s.write(buf),
            Conn::Tcp(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

struct Client {
    conn: Conn,
    next: u64,
    /// Frames read while waiting for something else.
    stash: VecDeque<(Flags, u64, DaemonResponse)>,
}

impl From<Conn> for Client {
    fn from(conn: Conn) -> Client {
        let mut c = Client { conn, next: 1, stash: VecDeque::new() };
        c.timeout(Duration::from_secs(20));
        c
    }
}

impl Client {
    fn unix(path: &Path) -> Client {
        Conn::Unix(UnixStream::connect(path).unwrap()).into()
    }

    fn tcp(addr: &str) -> Client {
        Conn::Tcp(TcpStream::connect(addr).unwrap()).into()
    }

    fn timeout(&mut self, t: Duration) {
        match &self.conn {
            Conn::Unix(s) => s.set_read_timeout(Some(t)).unwrap(),
            Conn::Tcp(s) => s.set_read_timeout(Some(t)).unwrap(),
        }
    }

    fn hello(&mut self, role: Role) {
        let mut h = Hello::new(role, "e2e");
        if matches!(role, Role::Scheduler | Role::Worker) {
            h.schema = Some(schema());
        }
        assert!(matches!(self.call(DaemonRequest::Hello(h)), DaemonResponse::Hello(_)));
    }

    fn send(&mut self, req: &DaemonRequest) -> u64 {
        let id = self.next;
        self.next += 1;
        write_frame(&mut self.conn, Flags::NONE, id, req).unwrap();
        id
    }

    fn frame(&mut self) -> Option<(Flags, u64, DaemonResponse)> {
        let f = read_frame(&mut self.conn).ok()??;
        Some((f.flags, f.req_id, f.decode().unwrap()))
    }

    fn reply(&mut self, id: u64) -> DaemonResponse {
        if let Some(i) = self.stash.iter().position(|x| x.1 == id && !x.0.is_event()) {
            return self.stash.remove(i).unwrap().2;
        }
        loop {
            let f = self.frame().expect("connection closed");
            if f.1 == id && !f.0.is_event() {
                return f.2;
            }
            self.stash.push_back(f);
        }
    }

    fn call(&mut self, req: DaemonRequest) -> DaemonResponse {
        let id = self.send(&req);
        self.reply(id)
    }

    fn batch(&mut self, ops: Vec<Op>) -> Vec<OpResult> {
        match self.call(DaemonRequest::Batch(Batch { epoch: None, ops })) {
            DaemonResponse::Batch(b) => b.results,
            other => panic!("batch answered {other:?}"),
        }
    }

    fn one(&mut self, op: Op) -> OpResult {
        self.batch(vec![op]).remove(0)
    }

    /// The next frame satisfying `want`, within `timeout`.
    fn wait_for<T>(&mut self, what: &str, timeout: Duration, mut want: impl FnMut(&DaemonResponse) -> Option<T>) -> T {
        if let Some(i) = self.stash.iter().position(|f| want(&f.2).is_some()) {
            let f = self.stash.remove(i).unwrap();
            return want(&f.2).unwrap();
        }
        let end = Instant::now() + timeout;
        loop {
            let left = end.saturating_duration_since(Instant::now());
            assert!(!left.is_zero(), "timed out waiting for {what}");
            self.timeout(left.min(Duration::from_secs(1)));
            if let Some(t) = self.frame().and_then(|f| want(&f.2)) {
                self.timeout(Duration::from_secs(20));
                return t;
            }
        }
    }

    fn query(&mut self, keys: &[BlockKey], notify: u64) -> PrefixState {
        match self.one(Op::Query { group: GROUP, keys: keys.into(), prefetch: true, notify }) {
            OpResult::Prefix(p) => p,
            other => panic!("query answered {other:?}"),
        }
    }

    fn query_ready(&mut self, notify: u64) -> PrefixState {
        self.wait_for("query_ready", Duration::from_secs(30), |f| match f {
            DaemonResponse::Event(SessionEvent::QueryReady { notify: n, prefix }) if *n == notify => Some(*prefix),
            _ => None,
        })
    }

    fn acquire(&mut self, lease: u64, keys: &[BlockKey]) -> LeaseView {
        match self.one(Op::Acquire { group: GROUP, lease: LeaseId(lease), keys: keys.into(), ttl_ms: 30_000, notify: false }) {
            OpResult::Lease(v) => v,
            other => panic!("acquire answered {other:?}"),
        }
    }

    fn release(&mut self, lease: u64) {
        assert_eq!(self.one(Op::Release { lease: LeaseId(lease), from: 0 }), OpResult::Ok);
    }

    /// Reserves `keys`, writes their data through `pool` and commits.
    fn store(&mut self, pool: &Pool, rid: u64, keys: &[BlockKey]) -> u32 {
        let r = self.one(Op::Reserve { group: GROUP, reservation: ReservationId(rid), keys: keys.into(), parents: parents(keys).into(), ttl_ms: 10_000 });
        let OpResult::Reserved(v) = r else { panic!("reserve answered {r:?}") };
        for (s, k) in v.slots.iter().zip(keys) {
            if let Some(s) = s {
                pool.slot(*s)[..DATA].copy_from_slice(&pattern(*k));
            }
        }
        match self.one(Op::Commit { reservation: ReservationId(rid), ok: true, failed: vec![] }) {
            OpResult::Committed { published } => published,
            other => panic!("commit answered {other:?}"),
        }
    }
}

/// Keys of one router's view of a daemon's directory, from its stream.
#[derive(Default)]
struct DirView {
    keys: HashSet<BlockKey>,
    snapshots: HashSet<u16>,
}

impl DirView {
    /// Applies a stream frame; true when it was a directory frame.
    fn apply(&mut self, f: &DaemonResponse) -> bool {
        match f {
            DaemonResponse::DirSnapshot(s) => {
                self.keys.retain(|k| k.shard() != s.shard || s.keys.contains(k));
                self.keys.extend(s.keys.iter().copied());
                if s.last {
                    self.snapshots.insert(s.shard);
                }
                true
            }
            DaemonResponse::DirDelta(d) => {
                self.keys.extend(d.present.iter().copied());
                for k in d.absent.iter() {
                    self.keys.remove(k);
                }
                true
            }
            _ => false,
        }
    }
}

fn subscribe(d: &Daemon) -> Client {
    let mut r = d.tcp(Role::Router);
    r.send(&DaemonRequest::Subscribe(Subscribe { subscriber: "e2e-router".into(), directory: true, telemetry: true, shards: None }));
    r
}

fn spec(name: &str, node: &str) -> ReplicaSpec {
    ReplicaSpec { name: ReplicaName::new(name).unwrap(), node: node.into(), schema_fp: FP, gpu_capacity_blocks: 1000, attrs: Default::default() }
}

fn load(name: &str) -> LoadReport {
    LoadReport {
        replica: ReplicaName::new(name).unwrap(),
        seq: 1,
        at_ms: 0,
        waiting: vec![],
        prefilling: vec![],
        decoding: 3,
        decoding_kv_tokens: 300,
        kv_usage: 0.25,
        step_tokens: 64,
        step_ms: 12.0,
        step_prefill_tokens: 32,
        transfer: Default::default(),
    }
}

// ---- tests ---------------------------------------------------------------------

/// One daemon: a worker stores blocks through its mapping of the pool, a
/// scheduler reads them under a lease, a router follows the directory and
/// telemetry; the blocks are written back, the daemon is stopped with
/// SIGTERM and restarted, and the recovered blocks are promoted and read
/// back unchanged.
#[test]
fn a_daemon_serves_sessions_writes_back_and_recovers_after_a_restart() {
    let dir = scratch();
    let a = Spec::new("na");
    let mut d = Daemon::start(dir.path(), &a);

    let mut router = subscribe(&d);
    let mut view = DirView::default();
    router.wait_for("initial snapshots", Duration::from_secs(10), |f| {
        view.apply(f);
        matches!(f, DaemonResponse::SnapshotsDone).then_some(())
    });
    assert_eq!(view.snapshots.len(), kvpool_core::SHARDS as usize);
    assert!(view.keys.is_empty());

    let mut sched = d.session(Role::Scheduler);
    assert!(matches!(sched.one(Op::RegisterReplica { spec: spec("na/r0", "na") }), OpResult::Registered { .. }));
    router.wait_for("replica registration", Duration::from_secs(10), |f| match f {
        DaemonResponse::Replicas(r) if r.replicas.iter().any(|x| x.spec.name.as_str() == "na/r0" && x.attached) => Some(()),
        _ => None,
    });
    assert_eq!(sched.one(Op::ReportLoad { report: load("na/r0") }), OpResult::Ok);
    router.wait_for("load report", Duration::from_secs(10), |f| match f {
        DaemonResponse::ReplicaLoad(l) if l.replica.as_str() == "na/r0" && l.at_ms > 0 => Some(()),
        _ => None,
    });

    let keys = prompt(1, 12);
    let (mut worker, pool) = d.worker();
    assert_eq!(worker.store(&pool, 1, &keys), keys.len() as u32);
    router.wait_for("directory deltas", Duration::from_secs(10), |f| {
        view.apply(f);
        keys.iter().all(|k| view.keys.contains(k)).then_some(())
    });

    let l = sched.acquire(1, &keys);
    assert_eq!((l.ready as usize, l.pending), (keys.len(), 0));
    for (s, k) in l.slots.iter().zip(&keys) {
        pool.check(*s, *k);
    }
    sched.release(1);

    let stats = router.wait_for("node stats", Duration::from_secs(10), |f| match f {
        DaemonResponse::NodeStats(s) => Some(s.clone()),
        _ => None,
    });
    assert_eq!((stats.node.as_str(), stats.devices_up, stats.devices_total), ("na", 1, 1));
    let hb = router.wait_for("heartbeat", Duration::from_secs(10), |f| match f {
        DaemonResponse::Heartbeat(h) => Some(h.clone()),
        _ => None,
    });
    assert_eq!(hb.seqs.len(), kvpool_core::SHARDS as usize);

    // Every block qualifies for write-back (`--writeback-min-chain-blocks 1`).
    wait_until("write-back", Duration::from_secs(20), || d.stats().get("kvpool_daemon_writeback_blocks_total{result=\"ok\"}").copied().unwrap_or(0.0) >= keys.len() as f64);
    let text = d.scrape();
    assert!(text.contains(&format!("kvpool_daemon_disk_used_slots{{node=\"na\",class=\"0\",dev=\"0\"}} {}", keys.len())), "{text}");
    assert!(text.contains("kvpool_daemon_evictions_total{node=\"na\",class=\"0\",tier=\"host\",kind=\"copy\"}"), "{text}");
    drop((worker, pool, sched, router));
    d.stop();

    // A restart recovers the blocks from the slot file.
    let mut d = Daemon::start(dir.path(), &a);
    let mut router = subscribe(&d);
    let mut view = DirView::default();
    router.wait_for("snapshots after the restart", Duration::from_secs(10), |f| {
        view.apply(f);
        matches!(f, DaemonResponse::SnapshotsDone).then_some(())
    });
    assert!(keys.iter().all(|k| view.keys.contains(k)), "recovered blocks are in the directory");
    let (mut worker, pool) = d.worker();
    let p = worker.query(&keys, 7);
    assert_eq!((p.ready, p.pending, p.tiers.disk), (0, keys.len() as u32, keys.len() as u32), "{p:?}");
    let p = worker.query_ready(7);
    assert_eq!(p.ready as usize, keys.len());
    let l = worker.acquire(2, &keys);
    assert_eq!(l.ready as usize, keys.len());
    for (s, k) in l.slots.iter().zip(&keys) {
        pool.check(*s, *k);
    }
    worker.release(2);
    drop((worker, pool, router));
    d.stop();
}

#[test]
fn peer_can_release_an_existing_grant_during_daemon_shutdown() {
    let dir = scratch();
    let mut spec = Spec::new("draining-source");
    spec.rails = vec!["loopback".into()];
    let mut daemon = Daemon::start(dir.path(), &spec);
    let keys = prompt(28, 2);
    let (mut worker, pool) = daemon.worker();
    assert_eq!(worker.store(&pool, 1, &keys), 2);
    let mut peer = daemon.tcp(Role::Peer);
    let acquire = |id| DaemonRequest::PeerAcquire(PeerAcquire { lease: LeaseId(id), keys: keys.as_slice().into(), ttl_ms: 5_000 });
    let DaemonResponse::PeerGrant(grant) = peer.call(acquire(1)) else { panic!("expected a read lease") };
    assert_eq!(grant.slots.len(), 2);

    daemon.signal_stop();
    wait_until("peer listener to close", Duration::from_secs(2), || TcpStream::connect(&daemon.peer).is_err());
    assert!(matches!(peer.call(acquire(2)), DaemonResponse::Error(WireError::Unsupported { .. })));
    assert!(!daemon.log_text().contains("deregistering host pool"));
    let DaemonResponse::PeerReleased(released) = peer.call(DaemonRequest::PeerRelease(PeerRelease { lease: grant.lease, read_bytes: 0 })) else { panic!("expected a release reply") };
    assert!(released.intact);
    daemon.wait_stop();
    let log = daemon.log_text();
    assert!(log.find("peer read lease drain finished").unwrap() < log.find("deregistering host pool").unwrap(), "{log}");
}

/// Two daemons over the `ucx` rail: blocks stored on one are found through
/// the other's peer directory, pulled by a prefetching query and read there
/// unchanged; both sides count the transfer.
#[cfg(feature = "nixl")]
#[test]
fn a_query_on_another_node_pulls_the_blocks_over_rdma() {
    let dir = scratch();
    let mut a = Spec::new("na");
    let mut b = Spec::new("nb");
    a.rails = vec!["ucx".into()];
    b.rails = vec!["ucx".into()];
    a.peers = vec![b.peer_addr()];
    b.peers = vec![a.peer_addr()];
    let da_dir = dir.path().join("a");
    let db_dir = dir.path().join("b");
    std::fs::create_dir_all(&da_dir).unwrap();
    std::fs::create_dir_all(&db_dir).unwrap();
    let mut da = Daemon::start(&da_dir, &a);
    let mut db = Daemon::start(&db_dir, &b);

    let keys = prompt(2, 16);
    let (mut wa, pa) = da.worker();
    assert_eq!(wa.store(&pa, 1, &keys), keys.len() as u32);
    wait_until("peer directory", Duration::from_secs(20), || db.stats().get("kvpool_daemon_directory_entries").copied().unwrap_or(0.0) >= keys.len() as f64);

    let (mut wb, pb) = db.worker();
    let p = wb.query(&keys, 3);
    assert_eq!((p.ready, p.pending, p.tiers.remote), (0, keys.len() as u32, keys.len() as u32), "{p:?}");
    let p = wb.query_ready(3);
    assert_eq!(p.ready as usize, keys.len(), "{p:?}\n{}", db.log_text());
    let l = wb.acquire(1, &keys);
    assert_eq!(l.ready as usize, keys.len());
    for (s, k) in l.slots.iter().zip(&keys) {
        pb.check(*s, *k);
    }
    wb.release(1);

    let sb = db.stats();
    let pulled = sb.get(&format!("kvpool_daemon_rdma_pull_bytes_total{{peer=\"{}\"}}", a.peer_addr())).copied().unwrap_or(0.0);
    assert!(pulled >= (keys.len() * 8192) as f64, "{sb:?}");
    assert_eq!(sb.get("kvpool_daemon_rails_up").copied(), Some(1.0));
    assert_eq!(sb.get("kvpool_daemon_fills_total{origin=\"query\",result=\"ok\"}").copied(), Some(keys.len() as f64));
    let sa = da.stats();
    assert!(sa["kvpool_daemon_rdma_granted_bytes_total"] >= pulled && sa["kvpool_daemon_rdma_read_bytes_total"] >= pulled, "{sa:?}");
    assert!(db.scrape().contains("kvpool_daemon_rail_up{node=\"nb\",index=\"0\",rail=\"ucx\"} 1"));
    drop((wa, pa, wb, pb));
    db.stop();
    da.stop();
}
