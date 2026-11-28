//! Network-plane tests over a fake local pool (sharded index, heap
//! memory) and a minimal peer-port server standing in for C1's server.

use std::collections::{HashMap, HashSet, VecDeque};
use std::io::Write as _;
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

use kvpool_core::header::SlotHeader;
use kvpool_core::index::{ClassConfig, CopyTier, FillOutcome, HostPartition, Presence, ReserveSlot, SlotRef};
use kvpool_core::{AlignedBuf, BlockIndex, ShardedIndex, BlockKey, ClassId, GroupKind, GroupSpec, IndexConfig, KeyList, LeaseId, NowMs, PoolEpoch, Replication, ReservationId, Schema, SessionId};
use kvpool_proto::frame::{encode_frame, read_frame, write_frame};
use kvpool_proto::hello::{Limits, ServerKind};
use kvpool_proto::peer::{PeerAcquire, PeerRelease};
use kvpool_proto::stream::{DirDelta, DirSnapshot, Heartbeat, NodeStats, Replicas, ResetReason, Resync, Subscribe};
use kvpool_proto::{DaemonRequest, DaemonResponse, Flags, HelloReply, WireError};

use super::{loopback, start_plane, NetConfig, NetPlane};
use super::rails::{RailBackend, ReadOp};
use crate::dir::{Directory, PeerHealth};
use crate::iface::{FillPermit, HostSegment, LocalPool, PeerPromotion, PullOrigin, PullRequest, RemotePlane, SinkClosed, StreamSink, TelemetrySource, TelemetryWatch};

const FP: u64 = 0xfeed_f00d;
const SLOT: u64 = 8192;
const DATA: u64 = 4096;
const NSLOTS: u32 = 64;
const CLASS: ClassId = ClassId(0);

fn schema() -> Schema {
    Schema {
        name: "test".into(),
        fingerprint: FP,
        block_tokens: 16,
        min_useful_hit_tokens: 16,
        groups: vec![GroupSpec { id: 0, kind: GroupKind::Full, bytes_per_block: DATA, replication: Replication::Replicated { ranks: 1 }, cacheable: true, block_tokens: None }],
    }
}

fn wait_until(what: &str, timeout: Duration, mut f: impl FnMut() -> bool) {
    let t = Instant::now();
    while !f() {
        assert!(t.elapsed() < timeout, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn pattern(key: BlockKey, data: &mut [u8]) {
    let b = key.to_le_bytes();
    for (i, x) in data.iter_mut().enumerate() {
        *x = b[i % 16] ^ (i as u8);
    }
}

struct FakeTelemetry {
    node: String,
    watchers: Mutex<Vec<crossbeam_channel::Sender<DaemonResponse>>>,
}

impl FakeTelemetry {
    fn push(&self, f: DaemonResponse) {
        self.watchers.lock().retain(|w| w.send(f.clone()).is_ok());
    }
}

impl TelemetrySource for FakeTelemetry {
    fn replicas(&self) -> Replicas {
        Replicas { node: self.node.clone(), replicas: Vec::new() }
    }

    fn watch(&self) -> TelemetryWatch {
        let (tx, rx) = crossbeam_channel::unbounded();
        self.watchers.lock().push(tx);
        TelemetryWatch { rx, alive: Arc::new(()) }
    }

    fn node_stats(&self) -> NodeStats {
        let mut s = NodeStats { node: self.node.clone(), ..Default::default() };
        s.promote.bytes = 7;
        s
    }
}

struct Permit {
    n: usize,
    budget: Arc<AtomicUsize>,
}

impl FillPermit for Permit {
    fn blocks(&self) -> usize {
        self.n
    }
    fn shrink(&mut self, n: usize) {
        let n = n.min(self.n);
        self.n -= n;
        self.budget.fetch_add(n, Ordering::AcqRel);
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        self.budget.fetch_add(self.n, Ordering::AcqRel);
    }
}

/// How the fake's disk tier answers `promote_for_peer`.
#[derive(Clone, Copy, Debug)]
enum FakePromote {
    /// Promotions are admitted and publish after `delay_ms`.
    Admit { delay_ms: u64 },
    /// Admission refuses every promotion.
    Refuse,
    /// Promotions are admitted, then fail (the disk read) after `delay_ms`.
    Fail { delay_ms: u64 },
}

struct FakePool {
    me: Weak<FakePool>,
    /// Disk-only blocks (key to parent), outside the index.
    disk: Mutex<HashMap<BlockKey, BlockKey>>,
    promoting: Mutex<HashSet<BlockKey>>,
    promote: Mutex<FakePromote>,
    promote_calls: AtomicUsize,
    name: String,
    schema: Schema,
    index: Arc<dyn BlockIndex>,
    mem: AlignedBuf,
    segment_slots: u32,
    budget: Arc<AtomicUsize>,
    done: Mutex<Vec<(BlockKey, FillOutcome)>>,
    tele: Arc<FakeTelemetry>,
    t0: Instant,
    skew_ms: AtomicU64,
    next_res: AtomicU64,
}

// SAFETY: the buffer is only accessed through raw slot pointers.
unsafe impl Send for FakePool {}
unsafe impl Sync for FakePool {}

impl FakePool {
    fn new(name: &str) -> Arc<FakePool> {
        FakePool::with_backlog(name, 1 << 16)
    }

    fn with_backlog(name: &str, flip_backlog: usize) -> Arc<FakePool> {
        Self::with_layout(name, flip_backlog, NSLOTS)
    }

    fn with_layout(name: &str, flip_backlog: usize, segment_slots: u32) -> Arc<FakePool> {
        let cfg = IndexConfig {
            classes: vec![ClassConfig { id: CLASS, slot_bytes: SLOT, data_bytes: DATA, host: vec![HostPartition { numa: 0, first_slot: 0, nslots: NSLOTS }], disks: vec![] }],
            flip_backlog,
            ..Default::default()
        };
        Arc::new_cyclic(|me| FakePool {
            me: me.clone(),
            disk: Mutex::new(HashMap::new()),
            promoting: Mutex::new(HashSet::new()),
            promote: Mutex::new(FakePromote::Admit { delay_ms: 20 }),
            promote_calls: AtomicUsize::new(0),
            name: name.into(),
            schema: schema(),
            index: Arc::new(ShardedIndex::new(cfg)),
            mem: AlignedBuf::new((SLOT * NSLOTS as u64) as usize),
            segment_slots,
            budget: Arc::new(AtomicUsize::new(1024)),
            done: Mutex::new(Vec::new()),
            tele: Arc::new(FakeTelemetry { node: name.into(), watchers: Mutex::new(Vec::new()) }),
            t0: Instant::now(),
            skew_ms: AtomicU64::new(0),
            next_res: AtomicU64::new(1),
        })
    }

    #[allow(clippy::mut_from_ref)]
    fn slot(&self, s: SlotRef) -> &mut [u8] {
        // SAFETY: slots are disjoint ranges of `mem`; tests serialise access.
        unsafe { std::slice::from_raw_parts_mut(self.slot_ptr(s), SLOT as usize) }
    }

    /// Writes and publishes `(key, parent)` blocks, as a session commit.
    fn store(&self, blocks: &[(BlockKey, BlockKey)]) {
        let now = self.now_ms();
        let rid = ReservationId(self.next_res.fetch_add(1, Ordering::Relaxed));
        let r = self.index.reserve(SessionId(1000), rid, CLASS, blocks, None, 10_000, now).unwrap();
        for (i, rs) in r.iter().enumerate() {
            if let ReserveSlot::Reserved(s) = rs {
                let buf = self.slot(*s);
                pattern(blocks[i].0, &mut buf[..DATA as usize]);
                SlotHeader { fingerprint: FP, key: blocks[i].0, parent: blocks[i].1, generation: 0, data_len: DATA as u32, crc: None }.encode(buf);
            }
        }
        let t = self.index.take_reservation(SessionId(1000), rid, now).unwrap();
        let n = t.items.len();
        self.index.publish(t, &vec![true; n], now);
    }

    /// Records `(key, parent)` blocks as held on disk only.
    fn store_on_disk(&self, blocks: &[(BlockKey, BlockKey)]) {
        self.disk.lock().extend(blocks.iter().copied());
    }

    fn fills(&self) -> usize {
        self.done.lock().len()
    }

    fn host_ready(&self, keys: &[BlockKey]) -> usize {
        self.index.scan(keys).iter().take_while(|p| matches!(p, Presence::HostReady(_))).count()
    }
}

impl LocalPool for FakePool {
    fn node_name(&self) -> &str {
        &self.name
    }
    fn epoch(&self) -> PoolEpoch {
        PoolEpoch(7)
    }
    fn schema(&self) -> &Schema {
        &self.schema
    }
    fn index(&self) -> &Arc<dyn BlockIndex> {
        &self.index
    }
    fn class_of_group(&self, _group: u32) -> Option<ClassId> {
        Some(CLASS)
    }
    fn class_geometry(&self, class: ClassId) -> Option<(u64, u64)> {
        (class == CLASS).then_some((SLOT, DATA))
    }
    fn host_segments(&self) -> Vec<HostSegment> {
        (0..NSLOTS)
            .step_by(self.segment_slots as usize)
            .map(|first_slot| {
                let nslots = self.segment_slots.min(NSLOTS - first_slot);
                HostSegment {
                    class: CLASS,
                    numa: 0,
                    first_slot,
                    nslots,
                    base: self.slot_ptr(SlotRef { class: CLASS, slot: first_slot, generation: 0 }),
                    len: (SLOT * u64::from(nslots)) as usize,
                }
            })
            .collect()
    }
    fn slot_ptr(&self, slot: SlotRef) -> *mut u8 {
        unsafe { self.mem.as_ptr().add((slot.slot as u64 * SLOT) as usize) }
    }
    fn verify_slot(&self, slot: SlotRef, key: BlockKey) -> Option<BlockKey> {
        let buf = self.slot(slot);
        let h = SlotHeader::decode(buf, FP)?;
        let mut want = vec![0u8; DATA as usize];
        pattern(key, &mut want);
        (h.key == key && h.data_len as u64 == DATA && buf[..DATA as usize] == want[..]).then_some(h.parent)
    }
    fn admit_fill(&self, blocks: usize) -> Option<Box<dyn FillPermit>> {
        let mut n = 0;
        self.budget
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |b| {
                n = b.min(blocks);
                (n > 0).then(|| b - n)
            })
            .ok()?;
        Some(Box::new(Permit { n, budget: self.budget.clone() }))
    }
    fn fills_done(&self, outcomes: Vec<(BlockKey, FillOutcome)>) {
        self.done.lock().extend(outcomes);
    }
    fn promote_for_peer(&self, keys: &[BlockKey]) -> PeerPromotion {
        self.promote_calls.fetch_add(1, Ordering::Relaxed);
        let mode = *self.promote.lock();
        let (mut disk, mut promoting) = (self.disk.lock(), self.promoting.lock());
        let lead = keys.iter().take_while(|k| disk.contains_key(k) || promoting.contains(k)).count();
        let start: Vec<(BlockKey, BlockKey)> = keys[..lead].iter().filter_map(|k| disk.get(k).map(|p| (*k, *p))).collect();
        let delay_ms = match mode {
            FakePromote::Refuse => return PeerPromotion { filling: keys[..lead].iter().take_while(|k| promoting.contains(k)).count() as u32, eta_ms: 1 },
            FakePromote::Admit { delay_ms } | FakePromote::Fail { delay_ms } => delay_ms,
        };
        for (k, _) in &start {
            disk.remove(k);
            promoting.insert(*k);
        }
        drop((disk, promoting));
        if !start.is_empty() {
            let me = self.me.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(delay_ms));
                let Some(pool) = me.upgrade() else { return };
                if matches!(mode, FakePromote::Admit { .. }) {
                    pool.store(&start);
                }
                let mut p = pool.promoting.lock();
                for (k, _) in &start {
                    p.remove(k);
                }
            });
        }
        PeerPromotion { filling: lead as u32, eta_ms: delay_ms as u32 }
    }
    fn telemetry(&self) -> Arc<dyn TelemetrySource> {
        self.tele.clone()
    }
    fn now_ms(&self) -> NowMs {
        self.t0.elapsed().as_millis() as u64 + self.skew_ms.load(Ordering::Relaxed)
    }
}

/// Sink writing stream frames to a socket from its own thread.
struct TestSink {
    q: Mutex<VecDeque<Vec<u8>>>,
    cv: Condvar,
    closed: AtomicBool,
    paused: AtomicBool,
    req_id: u64,
}

impl TestSink {
    fn start(w: Arc<Mutex<TcpStream>>, req_id: u64) -> Arc<TestSink> {
        let s = Arc::new(TestSink { q: Mutex::new(VecDeque::new()), cv: Condvar::new(), closed: AtomicBool::new(false), paused: AtomicBool::new(false), req_id });
        let me = s.clone();
        std::thread::spawn(move || loop {
            let frame = {
                let mut q = me.q.lock();
                if me.paused.load(Ordering::Acquire) || q.is_empty() {
                    if me.closed.load(Ordering::Acquire) {
                        return;
                    }
                    me.cv.wait_for(&mut q, Duration::from_millis(20));
                    continue;
                }
                q.pop_front().unwrap()
            };
            if w.lock().write_all(&frame).is_err() {
                me.closed.store(true, Ordering::Release);
                return;
            }
        });
        s
    }
}

impl StreamSink for TestSink {
    fn send(&self, frame: DaemonResponse) -> Result<(), SinkClosed> {
        if self.closed.load(Ordering::Acquire) {
            return Err(SinkClosed);
        }
        self.q.lock().push_back(encode_frame(Flags::REPLY | Flags::MORE, self.req_id, &frame).unwrap());
        self.cv.notify_one();
        Ok(())
    }
    fn backlog(&self) -> usize {
        self.q.lock().len()
    }
}

/// Sink capturing frames in memory, with a settable backlog.
#[derive(Default)]
struct CaptureSink {
    frames: Mutex<Vec<DaemonResponse>>,
    backlog: AtomicUsize,
}

impl StreamSink for CaptureSink {
    fn send(&self, frame: DaemonResponse) -> Result<(), SinkClosed> {
        self.frames.lock().push(frame);
        Ok(())
    }
    fn backlog(&self) -> usize {
        self.backlog.load(Ordering::Relaxed)
    }
}

impl CaptureSink {
    fn take(&self) -> Vec<DaemonResponse> {
        std::mem::take(&mut *self.frames.lock())
    }

    fn wait_for(&self, what: &str, mut f: impl FnMut(&DaemonResponse) -> bool) -> Vec<DaemonResponse> {
        let mut seen = Vec::new();
        wait_until(what, Duration::from_secs(5), || {
            seen.extend(self.take());
            seen.iter().any(&mut f)
        });
        seen
    }
}

type Sinks = Arc<Mutex<Vec<(String, Arc<TestSink>)>>>;

/// Minimal peer port: hello, peer requests and subscriptions dispatched to
/// the plane, session cleanup on close.
struct Server {
    addr: String,
    stop: Arc<AtomicBool>,
    conns: Arc<Mutex<Vec<TcpStream>>>,
    sinks: Sinks,
}

static SESSIONS: AtomicU64 = AtomicU64::new(1);

impl Server {
    fn start(listener: TcpListener, pool: Arc<FakePool>, plane: Arc<NetPlane>) -> Server {
        let addr = listener.local_addr().unwrap().to_string();
        let stop = Arc::new(AtomicBool::new(false));
        let conns: Arc<Mutex<Vec<TcpStream>>> = Default::default();
        let sinks: Sinks = Default::default();
        listener.set_nonblocking(true).unwrap();
        let (stop2, conns2, sinks2) = (stop.clone(), conns.clone(), sinks.clone());
        std::thread::spawn(move || {
            while !stop2.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((s, _)) => {
                        s.set_nonblocking(false).unwrap();
                        conns2.lock().push(s.try_clone().unwrap());
                        let (pool, plane, sinks) = (pool.clone(), plane.clone(), sinks2.clone());
                        std::thread::spawn(move || serve_conn(s, pool, plane, sinks));
                    }
                    Err(_) => std::thread::sleep(Duration::from_millis(2)),
                }
            }
        });
        Server { addr, stop, conns, sinks }
    }

    fn kill(&self) {
        self.stop.store(true, Ordering::Release);
        for c in self.conns.lock().drain(..) {
            let _ = c.shutdown(std::net::Shutdown::Both);
        }
        for (_, s) in self.sinks.lock().iter() {
            s.closed.store(true, Ordering::Release);
        }
    }
}

fn serve_conn(mut s: TcpStream, pool: Arc<FakePool>, plane: Arc<NetPlane>, sinks: Sinks) {
    let session = SessionId(SESSIONS.fetch_add(1, Ordering::Relaxed));
    let w = Arc::new(Mutex::new(s.try_clone().unwrap()));
    let mut subs = Vec::new();
    let mut mine = Vec::new();
    while let Ok(Some(f)) = read_frame(&mut s) {
        let Ok(req) = f.decode::<DaemonRequest>() else { break };
        let reply = match req {
            DaemonRequest::Hello(_) => DaemonResponse::Hello(HelloReply {
                proto_major: 2,
                proto_minor: 0,
                server: ServerKind::Daemon,
                server_name: "test".into(),
                node: pool.name.clone(),
                session,
                pool: None,
                limits: Limits::default(),
                active: false,
            }),
            r @ (DaemonRequest::NetHello(_) | DaemonRequest::PeerAcquire(_) | DaemonRequest::PeerRelease(_)) => plane.handle_peer(session, r),
            DaemonRequest::Subscribe(sub) => {
                let sink = TestSink::start(w.clone(), f.req_id);
                sinks.lock().push((sub.subscriber.clone(), sink.clone()));
                mine.push(sink.clone());
                match plane.subscribe(session, sub, sink) {
                    Ok(id) => {
                        subs.push(id);
                        continue;
                    }
                    Err(e) => DaemonResponse::Error(e),
                }
            }
            DaemonRequest::Resync(r) => match subs.last() {
                Some(&id) => plane.resync(id, r).map_or_else(DaemonResponse::Error, |_| DaemonResponse::Ok),
                None => DaemonResponse::Error(WireError::bad_request("no subscription")),
            },
            DaemonRequest::Ping => DaemonResponse::Pong,
            _ => DaemonResponse::Error(WireError::bad_request("unsupported in test server")),
        };
        if write_frame(&mut *w.lock(), Flags::REPLY, f.req_id, &reply).is_err() {
            break;
        }
    }
    pool.index.close_session(session, pool.now_ms());
    plane.close_session(session);
    for id in subs {
        plane.unsubscribe(id);
    }
    for s in mine {
        s.closed.store(true, Ordering::Release);
    }
}

struct Node {
    pool: Arc<FakePool>,
    plane: Arc<NetPlane>,
    server: Server,
}

impl Node {
    fn start(name: &str, listener: TcpListener, cfg: NetConfig) -> Node {
        Node::with_pool(FakePool::new(name), listener, cfg)
    }

    fn with_pool(pool: Arc<FakePool>, listener: TcpListener, cfg: NetConfig) -> Node {
        let plane = start_plane(pool.clone(), cfg).unwrap();
        let server = Server::start(listener, pool.clone(), plane.clone());
        Node { pool, plane, server }
    }

    fn addr(&self) -> String {
        self.server.addr.clone()
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        self.server.kill();
        self.plane.shutdown();
    }
}

fn listener() -> TcpListener {
    TcpListener::bind("127.0.0.1:0").unwrap()
}

fn unique(prefix: &str) -> String {
    static N: AtomicU64 = AtomicU64::new(0);
    format!("{prefix}-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed))
}

fn pull_spawn_failures() -> &'static Mutex<HashSet<String>> {
    static FAILURES: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    FAILURES.get_or_init(Mutex::default)
}

pub(super) fn fail_pull_spawn(node: &str, index: usize) -> bool {
    index == 1 && pull_spawn_failures().lock().remove(node)
}

fn cfg(rails: &[&str], peers: Vec<String>) -> NetConfig {
    NetConfig { rails: rails.iter().map(|s| s.to_string()).collect(), peers, peer_connections: 2, read_lease_ttl_ms: 2_000, peer_backoff_ms: (300, 2_000), ..Default::default() }
}

/// Two nodes peered with each other; `a` is the source.
fn pair(rails: &[&str]) -> (Node, Node) {
    let (la, lb) = (listener(), listener());
    let (aa, ab) = (la.local_addr().unwrap().to_string(), lb.local_addr().unwrap().to_string());
    let a = Node::start(&unique("a"), la, cfg(rails, vec![ab]));
    let b = Node::start(&unique("b"), lb, cfg(rails, vec![aa]));
    (a, b)
}

fn chain(seed: u128, n: usize) -> Vec<(BlockKey, BlockKey)> {
    let keys: Vec<BlockKey> = (0..n).map(|i| BlockKey(seed << 64 | (i as u128 + 1))).collect();
    keys.iter().enumerate().map(|(i, &k)| (k, if i == 0 { BlockKey::NONE } else { keys[i - 1] })).collect()
}

fn keys_of(blocks: &[(BlockKey, BlockKey)]) -> Vec<BlockKey> {
    blocks.iter().map(|b| b.0).collect()
}

fn pull(b: &Node, a: &Node, blocks: &[(BlockKey, BlockKey)]) -> Result<crate::iface::PullStarted, WireError> {
    b.plane.start_pull(PullRequest { class: CLASS, addr: a.addr(), blocks: blocks.to_vec(), numa: None, origin: PullOrigin::Query })
}

#[test]
fn pull_located_run_between_two_nodes() {
    let (a, b) = pair(&["loopback0", "loopback1"]);
    let blocks = chain(1, 8);
    let keys = keys_of(&blocks);
    a.pool.store(&blocks);
    wait_until("directory sync", Duration::from_secs(5), || b.plane.locate(&keys, 0).is_some_and(|r| r.to == 8));
    let run = b.plane.locate(&keys, 2).unwrap();
    assert_eq!((run.node.as_str(), run.addr.as_str(), run.from, run.to), (a.pool.name.as_str(), a.addr().as_str(), 2, 8));
    let started = pull(&b, &a, &blocks).unwrap();
    assert_eq!(started.started, 8);
    assert!(started.eta_ms >= 1);
    wait_until("fills", Duration::from_secs(5), || b.pool.fills() == 8);
    assert!(b.pool.done.lock().iter().all(|(_, o)| o.published));
    assert_eq!(b.pool.host_ready(&keys), 8);
    for p in b.pool.index.scan(&keys) {
        let Presence::HostReady(s) = p else { unreachable!() };
        assert!(b.pool.verify_slot(s, b.pool.verify_key(s)).is_some());
    }
    let (sa, sb) = (a.plane.net_stats(), b.plane.net_stats());
    assert_eq!(sa.granted_bytes, 8 * SLOT);
    assert_eq!(sa.read_bytes, 8 * SLOT);
    assert_eq!((sb.pull.bytes, sb.pull.ops, sb.pull.failures), (8 * SLOT, 1, 0));
    assert_eq!((sb.rails_up, sb.rails_total, sb.peers_up, sb.peers_total), (2, 2, 1, 1));
    assert!(loopback::faults(&b.pool.name, 0).reads.load(Ordering::Relaxed) >= 4 && loopback::faults(&b.pool.name, 1).reads.load(Ordering::Relaxed) >= 4, "striped over both rails");
    assert_eq!(a.plane.source.live_leases(), 0, "the read lease was released");
    // Already held: nothing to pull.
    assert_eq!(pull(&b, &a, &blocks).unwrap().started, 0);
    let m = b.plane.metrics();
    let get = |n: &str| m.iter().find(|(k, _)| k == n).map(|x| x.1);
    assert_eq!(get("kvpool_daemon_fills_total{origin=\"query\",result=\"ok\"}"), Some(8.0));
    assert_eq!(get(&format!("kvpool_daemon_rdma_pull_bytes_total{{peer=\"{}\"}}", a.addr())), Some((8 * SLOT) as f64));
}

impl FakePool {
    /// Key recorded in a slot's header.
    fn verify_key(&self, s: SlotRef) -> BlockKey {
        SlotHeader::decode(self.slot(s), FP).unwrap().key
    }
}

#[test]
fn keys_the_source_lacks_fail_alone() {
    let (a, b) = pair(&["loopback"]);
    let blocks = chain(2, 6);
    a.pool.store(&blocks[..4]);
    assert_eq!(pull(&b, &a, &blocks).unwrap().started, 6);
    wait_until("fills", Duration::from_secs(5), || b.pool.fills() == 6);
    let keys = keys_of(&blocks);
    assert_eq!(b.pool.host_ready(&keys), 4);
    assert_eq!(b.pool.index.scan(&keys).len(), 4, "the ungranted tail was freed");
    assert!(b.plane.dir.health().usable(&a.addr()), "a short grant does not back the peer off");
    assert_eq!(b.plane.counters.failures(super::stats::Scope::Run), 1);
    assert_eq!(b.plane.counters.failures(super::stats::Scope::Peer), 0);
}

#[test]
fn a_corrupt_slot_fails_only_its_key() {
    let (a, b) = pair(&["loopback"]);
    let blocks = chain(3, 4);
    a.pool.store(&blocks);
    loopback::faults(&b.pool.name, 0).corrupt_next.store(1, Ordering::Relaxed);
    pull(&b, &a, &blocks).unwrap();
    wait_until("fills", Duration::from_secs(5), || b.pool.fills() == 4);
    let done = b.pool.done.lock().clone();
    assert!(!done[0].1.published, "the corrupted first block is rejected");
    assert!(done[1..].iter().all(|(_, o)| o.published), "later blocks verify on their own");
    assert_eq!(b.plane.counters.failures(super::stats::Scope::Key), 1);
    assert!(b.plane.dir.health().usable(&a.addr()));
    // The key can be pulled again.
    assert_eq!(pull(&b, &a, &blocks[..1]).unwrap().started, 1);
    wait_until("refill", Duration::from_secs(5), || b.pool.fills() == 5);
    assert_eq!(b.pool.host_ready(&keys_of(&blocks)), 4);
}

#[test]
fn an_expired_read_lease_discards_the_data() {
    let (la, lb) = (listener(), listener());
    let a = Node::start(&unique("a"), la, cfg(&["loopback"], vec![]));
    let mut c = cfg(&["loopback"], vec![]);
    c.read_lease_ttl_ms = 50;
    let b = Node::start(&unique("b"), lb, c);
    let blocks = chain(4, 3);
    a.pool.store(&blocks);
    loopback::faults(&b.pool.name, 0).delay_ms.store(300, Ordering::Relaxed);
    pull(&b, &a, &blocks).unwrap();
    wait_until("fills", Duration::from_secs(5), || b.pool.fills() == 3);
    assert!(b.pool.done.lock().iter().all(|(_, o)| !o.published), "nothing read under an expired lease is kept");
    assert_eq!(b.pool.index.scan(&keys_of(&blocks)).len(), 0);
    assert_eq!(b.plane.counters.failures(super::stats::Scope::Run), 1);
    assert!(b.plane.dir.health().usable(&a.addr()));
    assert_eq!(a.plane.source.live_leases(), 0);
    // The source's pins are gone: the blocks can be evicted or dropped.
    assert_eq!(a.pool.index.stats().leases, 0);
}

#[test]
fn a_failing_rail_is_skipped_and_its_blocks_reread() {
    let (la, lb) = (listener(), listener());
    let (aa, ab) = (la.local_addr().unwrap().to_string(), lb.local_addr().unwrap().to_string());
    let a = Node::start(&unique("a"), la, cfg(&["loopback0", "loopback1"], vec![ab]));
    // The rail's back-off (the peer back-off settings) must outlast the
    // whole test: what follows checks the rail while it is disabled, and
    // with the rest of the suite running in this process the re-read alone
    // (its verify threads starting) can take longer than the 300 ms of
    // `cfg`.
    let mut c = cfg(&["loopback0", "loopback1"], vec![aa]);
    c.peer_backoff_ms = (60_000, 60_000);
    let b = Node::start(&unique("b"), lb, c);
    let blocks = chain(5, 8);
    a.pool.store(&blocks);
    loopback::faults(&b.pool.name, 1).fail_post.store(true, Ordering::Relaxed);
    pull(&b, &a, &blocks).unwrap();
    wait_until("fills", Duration::from_secs(5), || b.pool.fills() == 8);
    assert!(b.pool.done.lock().iter().all(|(_, o)| o.published), "every block arrived over the healthy rail");
    assert_eq!(b.plane.counters.failures(super::stats::Scope::Rail), 1);
    let s = b.plane.net_stats();
    assert_eq!((s.rails_up, s.rails_total, s.peers_up), (1, 2, 1));
    // While rail 1 is disabled for this peer, pulls use rail 0 only.
    let more = chain(6, 4);
    a.pool.store(&more);
    let before = loopback::faults(&b.pool.name, 1).reads.load(Ordering::Relaxed);
    pull(&b, &a, &more).unwrap();
    wait_until("fills", Duration::from_secs(5), || b.pool.fills() == 12);
    assert_eq!(loopback::faults(&b.pool.name, 1).reads.load(Ordering::Relaxed), before);
    assert_eq!(b.plane.counters.failures(super::stats::Scope::Peer), 0);
}

#[test]
fn a_timed_out_rail_does_not_fail_the_pull() {
    let (a, b) = pair(&["loopback0", "loopback1"]);
    let mut c = cfg(&["loopback0", "loopback1"], vec![a.addr()]);
    // Long enough that the stalled rail's timeout, the re-read and the
    // release fit inside the lease on a loaded host.
    c.read_lease_ttl_ms = 3_000;
    drop(b);
    let b = Node::start(&unique("b"), listener(), c);
    // A first pull sets up both rails to the peer.
    let warm = chain(17, 4);
    a.pool.store(&warm);
    pull(&b, &a, &warm).unwrap();
    wait_until("warm-up fills", Duration::from_secs(5), || b.pool.fills() == 4);
    let blocks = chain(7, 4);
    a.pool.store(&blocks);
    loopback::faults(&b.pool.name, 0).stall.store(true, Ordering::Relaxed);
    let t0 = Instant::now();
    pull(&b, &a, &blocks).unwrap();
    wait_until("fills", Duration::from_secs(5), || b.pool.fills() == 8);
    // The stalled rail times out after a few times its expected transfer
    // time (the 50 ms floor here), not after half the lease, and its
    // blocks are re-read over the other rail before the release.
    assert!(t0.elapsed() < Duration::from_millis(600), "{:?}", t0.elapsed());
    assert!(b.pool.done.lock().iter().all(|(_, o)| o.published));
    assert_eq!(b.plane.counters.failures(super::stats::Scope::Rail), 1);
    assert_eq!(b.plane.counters.failures(super::stats::Scope::Run), 0);
}

#[test]
fn a_release_failure_retires_its_slots_and_downs_the_rail() {
    let (a, b) = pair(&["loopback0", "loopback1"]);
    let blocks = chain(8, 4);
    a.pool.store(&blocks);
    loopback::faults(&b.pool.name, 1).fail_release.store(true, Ordering::Relaxed);
    let used = b.pool.index.stats().classes[0].host_used;
    pull(&b, &a, &blocks).unwrap();
    // Every fill is reported at once, the retired ones as failures.
    wait_until("fills", Duration::from_secs(5), || b.pool.fills() == 4);
    let published = b.pool.done.lock().iter().filter(|(_, o)| o.published).count();
    assert_eq!(published, 2);
    let keys = keys_of(&blocks);
    // Each rail read a contiguous range: the retired blocks are the tail,
    // the healthy rail's blocks a usable prefix.
    assert_eq!(b.pool.host_ready(&keys), 2);
    assert!(!b.pool.index.scan(&keys).iter().any(|p| matches!(p, Presence::HostFilling)), "no fill is left hanging");
    let c = &b.pool.index.stats().classes[0];
    assert_eq!(c.retired_slots, 2);
    assert_eq!(c.host_used, used + 4, "retired slots stay allocated");
    assert!(!b.plane.rails.get(1).unwrap().up());
    assert_eq!(b.plane.net_stats().rails_up, 1);
    // The remaining rail keeps working.
    let more = chain(9, 3);
    a.pool.store(&more);
    pull(&b, &a, &more).unwrap();
    wait_until("fills", Duration::from_secs(5), || b.pool.fills() == 7);
    assert_eq!(b.pool.host_ready(&keys_of(&more)), 3);
    b.server.kill();
    b.plane.shutdown();
    assert!(loopback::faults(&b.pool.name, 1).deregistrations.lock().is_empty());
}

#[test]
fn unproven_post_or_completion_retires_every_destination_on_the_rail() {
    for partial_post in [true, false] {
        let (a, b) = pair(&["loopback0", "loopback1"]);
        let fault = loopback::faults(&b.pool.name, 1);
        if partial_post {
            fault.fail_after_reads.store(1, Ordering::Relaxed);
        } else {
            fault.unproven_completion.store(true, Ordering::Relaxed);
        }
        let blocks = chain(27, 4);
        a.pool.store(&blocks);
        assert_eq!(pull(&b, &a, &blocks).unwrap().started, 4);
        wait_until("fills", Duration::from_secs(5), || b.pool.fills() == 4);
        assert_eq!(fault.reads.load(Ordering::Relaxed), if partial_post { 1 } else { 2 });
        assert_eq!(fault.release_successes.load(Ordering::Relaxed), u64::from(!partial_post));
        assert_eq!(b.pool.host_ready(&keys_of(&blocks)), 2);
        assert_eq!(b.pool.index.stats().classes[0].retired_slots, 2);
        assert!(!b.plane.rails.get(1).unwrap().up());

        let followup = chain(28, 4);
        a.pool.store(&followup);
        assert_eq!(pull(&b, &a, &followup).unwrap().started, 4);
        wait_until("follow-up fills", Duration::from_secs(5), || b.pool.fills() == 8);
        assert_eq!(b.pool.host_ready(&keys_of(&followup)), 4);
        b.plane.shutdown();
        assert!(fault.deregistrations.lock().is_empty());
    }
}

#[test]
fn shutdown_waits_for_a_delayed_read_and_rejects_new_grants() {
    let (a, b) = pair(&["loopback"]);
    let blocks = chain(29, 4);
    a.pool.store(&blocks);
    let (entered, posted) = crossbeam_channel::bounded(1);
    let (continue_read, resume) = crossbeam_channel::bounded(1);
    *loopback::faults(&b.pool.name, 0).before_read.lock() = Some(Box::new(move || {
        entered.send(()).unwrap();
        resume.recv_timeout(Duration::from_secs(3)).unwrap();
    }));
    let source = loopback::faults(&a.pool.name, 0);
    assert_eq!(pull(&b, &a, &blocks).unwrap().started, 4);
    posted.recv_timeout(Duration::from_secs(2)).unwrap();
    std::thread::scope(|s| {
        let shutdown = s.spawn(|| a.plane.shutdown());
        wait_until("source drain", Duration::from_secs(1), || {
            matches!(a.plane.handle_peer(SessionId(81), DaemonRequest::PeerAcquire(PeerAcquire {
                lease: LeaseId(1), keys: KeyList::new(Vec::new()), ttl_ms: 100,
            })), DaemonResponse::Error(WireError::Unsupported { .. }))
        });
        assert_eq!(a.plane.source.live_leases(), 1);
        assert!(source.deregistrations.lock().is_empty());
        assert!(!shutdown.is_finished());
        continue_read.send(()).unwrap();
        shutdown.join().unwrap();
    });
    wait_until("fills", Duration::from_secs(5), || b.pool.fills() == 4);
    assert_eq!(b.pool.host_ready(&keys_of(&blocks)), 4);
    assert_eq!(a.plane.net_stats().read_bytes, 4 * SLOT);
    assert_eq!(*source.deregistrations.lock(), *source.registrations.lock());
}

#[test]
fn disconnected_source_grant_keeps_its_shutdown_deadline() {
    let name = unique("read-drain-disconnect");
    let pool = FakePool::new(&name);
    let blocks = chain(30, 1);
    pool.store(&blocks);
    let cfg = NetConfig { read_lease_ttl_ms: 250, ..cfg(&["loopback"], vec![]) };
    let plane = start_plane(pool.clone(), cfg).unwrap();
    let session = SessionId(81);
    let start = Instant::now();
    let DaemonResponse::PeerGrant(grant) = plane.handle_peer(session, DaemonRequest::PeerAcquire(PeerAcquire {
        lease: LeaseId(1), keys: KeyList::new(keys_of(&blocks)), ttl_ms: 10_000,
    })) else { panic!("expected a read lease") };
    assert_eq!(grant.ttl_ms, 250);
    pool.index.close_session(session, pool.now_ms());
    plane.close_session(session);
    assert_eq!(plane.source.live_leases(), 0);
    plane.shutdown();
    assert!(start.elapsed() >= Duration::from_millis(grant.ttl_ms.into()));
    assert!(!loopback::faults(&name, 0).deregistrations.lock().is_empty());
}

#[test]
fn loopback_read_holds_the_source_mapping_through_teardown() {
    let source = FakePool::new(&unique("loopback-source"));
    let dest = FakePool::new(&unique("loopback-dest"));
    let src = loopback::Loopback::with_pool(&source.name, 0, "loopback", Some(source.clone()));
    let dst = loopback::Loopback::with_pool(&dest.name, 0, "loopback", Some(dest.clone()));
    let src_seg = source.host_segments()[0];
    let dst_seg = dest.host_segments()[0];
    // SAFETY: each backend owns the mapping used by its registration.
    unsafe {
        src.register(src_seg.base, src_seg.len).unwrap();
        dst.register(dst_seg.base, dst_seg.len).unwrap();
    }
    let remote = dst.connect(&src.metadata().unwrap()).unwrap();
    let op = ReadOp { remote: src_seg.base as u64, local: dst_seg.base as u64, len: SLOT };
    let (entered, posted) = crossbeam_channel::bounded(1);
    let (continue_read, resume) = crossbeam_channel::bounded(1);
    *loopback::faults(&dest.name, 0).before_read.lock() = Some(Box::new(move || {
        entered.send(()).unwrap();
        resume.recv_timeout(Duration::from_secs(3)).unwrap();
    }));
    let mapped = Arc::downgrade(&source);
    std::thread::scope(|scope| {
        let read = scope.spawn(|| {
            // SAFETY: the fixture owns the destination, and the source
            // agent checks registration while holding the mapping alive.
            unsafe { dst.post(&remote, &[op]) }.err().expect("registration was withdrawn")
        });
        posted.recv_timeout(Duration::from_secs(2)).unwrap();
        // SAFETY: the read is at the gate before checking the source region.
        unsafe { src.deregister(src_seg.base, src_seg.len).unwrap() };
        drop(src);
        drop(source);
        assert!(mapped.upgrade().is_some(), "the read holds the source mapping");
        continue_read.send(()).unwrap();
        assert!(read.join().unwrap().to_string().contains("is not registered"));
    });
    assert!(mapped.upgrade().is_none());
}

#[test]
fn a_rail_that_does_not_come_up_is_down_and_the_others_serve() {
    let la = listener();
    let a = Node::start(&unique("a"), la, cfg(&["loopback0", "loopback1"], vec![]));
    let name = unique("b");
    loopback::faults(&name, 1).fail_init.store(true, Ordering::Relaxed);
    let b = Node::start(&name, listener(), cfg(&["loopback0", "loopback1"], vec![a.addr()]));
    let s = b.plane.net_stats();
    assert_eq!((s.rails_up, s.rails_total), (1, 2));
    let m = b.plane.metrics();
    let get = |n: &str| m.iter().find(|(k, _)| k == n).map(|x| x.1);
    assert_eq!(get("kvpool_daemon_rail_up{index=\"0\",rail=\"loopback0\"}"), Some(1.0));
    assert_eq!(get("kvpool_daemon_rail_up{index=\"1\",rail=\"loopback1\"}"), Some(0.0));
    let blocks = chain(13, 6);
    a.pool.store(&blocks);
    assert_eq!(pull(&b, &a, &blocks).unwrap().started, 6);
    wait_until("fills", Duration::from_secs(5), || b.pool.fills() == 6);
    assert!(b.pool.done.lock().iter().all(|(_, o)| o.published));
    assert_eq!(loopback::faults(&name, 1).reads.load(Ordering::Relaxed), 0);
    // A plane none of whose rails comes up does not start.
    let none = unique("c");
    loopback::faults(&none, 0).fail_init.store(true, Ordering::Relaxed);
    assert!(start_plane(FakePool::new(&none), cfg(&["loopback0"], vec![])).is_err());
}

#[test]
fn rails_with_the_same_device_have_distinct_series() {
    let a = Node::start(&unique("a"), listener(), cfg(&["loopback", "loopback"], vec![]));
    let m = a.plane.metrics();
    let ups: Vec<&String> = m.iter().map(|(k, _)| k).filter(|k| k.starts_with("kvpool_daemon_rail_up")).collect();
    assert_eq!(ups, ["kvpool_daemon_rail_up{index=\"0\",rail=\"loopback\"}", "kvpool_daemon_rail_up{index=\"1\",rail=\"loopback\"}"]);
}

#[test]
fn shutdown_deregisters_each_segment_and_skips_a_dead_rail() {
    let name = unique("deregister-dead");
    let (live, dead) = (loopback::faults(&name, 0), loopback::faults(&name, 1));
    dead.fail_init.store(true, Ordering::Relaxed);
    let pool = FakePool::with_layout(&name, 1 << 16, NSLOTS / 4);
    let plane = start_plane(pool, cfg(&["loopback", "loopback"], vec![])).unwrap();
    let metric = |metric, index| {
        let series = format!("kvpool_daemon_rail_{metric}{{index=\"{index}\",rail=\"loopback\"}}");
        plane.metrics().into_iter().find(|(k, _)| k == &series).unwrap().1
    };
    assert_eq!(metric("registered_bytes", 0), (SLOT * u64::from(NSLOTS)) as f64);
    assert!(metric("registration_seconds", 0) > 0.0);
    assert_eq!(metric("deregistration_seconds", 0), 0.0);
    assert_eq!(metric("registered_bytes", 1), 0.0);
    assert_eq!(plane.shutdown_with_status(), 0);
    plane.shutdown();
    assert_eq!(live.registrations.lock().len(), 4);
    assert_eq!(*live.deregistrations.lock(), *live.registrations.lock());
    assert!(dead.deregistrations.lock().is_empty());
    assert_eq!(metric("registered_bytes", 0), 0.0);
    assert!(metric("deregistration_seconds", 0) > 0.0);
    assert_eq!(metric("deregistration_seconds", 1), 0.0);
}

#[test]
fn failed_registration_or_metadata_rolls_back_registered_segments() {
    let name = unique("partial-registration");
    let (partial, metadata) = (loopback::faults(&name, 1), loopback::faults(&name, 2));
    partial.fail_register_after.store(2, Ordering::Relaxed);
    metadata.fail_metadata.store(true, Ordering::Relaxed);
    let pool = FakePool::with_layout(&name, 1 << 16, NSLOTS / 4);
    let plane = start_plane(pool, cfg(&["loopback", "loopback", "loopback"], vec![])).unwrap();
    assert_eq!(plane.rails.up_count(), 1);
    for (index, fault, count) in [(1, partial, 2), (2, metadata, 4)] {
        assert_eq!(fault.registrations.lock().len(), count);
        assert_eq!(*fault.deregistrations.lock(), *fault.registrations.lock());
        let m: HashMap<_, _> = plane.metrics().into_iter().collect();
        assert_eq!(m[&format!("kvpool_daemon_rail_registered_bytes{{index=\"{index}\",rail=\"loopback\"}}")], 0.0);
        assert!(m[&format!("kvpool_daemon_rail_deregistration_seconds{{index=\"{index}\",rail=\"loopback\"}}") ] > 0.0);
    }
}

#[test]
fn worker_spawn_failure_joins_workers_and_unregisters_all_rails() {
    for rail_spawn in [true, false] {
        let name = unique("spawn-failure");
        let faults: Vec<_> = (0..3).map(|i| loopback::faults(&name, i)).collect();
        let failed_stage = if rail_spawn {
            faults[1].fail_worker_start.store(true, Ordering::Relaxed);
            "rail"
        } else {
            pull_spawn_failures().lock().insert(name.clone());
            "pull"
        };
        let pool = FakePool::with_layout(&name, 1 << 16, NSLOTS / 4);
        let mapped = Arc::downgrade(&pool);
        let err = start_plane(pool, cfg(&["loopback", "loopback", "loopback"], vec![])).err().unwrap();
        assert!(format!("{err:#}").contains(&format!("start {failed_stage} worker 1")));
        for fault in faults {
            assert_eq!(fault.registrations.lock().len(), 4);
            assert_eq!(*fault.deregistrations.lock(), *fault.registrations.lock());
        }
        assert!(mapped.upgrade().is_none(), "all partially started workers released their pool references");
    }
}

#[test]
fn rails_deregister_in_parallel_and_continue_after_a_segment_error() {
    let name = unique("deregister-parallel");
    let (entered, first_calls) = crossbeam_channel::bounded(2);
    let (release, gate) = crossbeam_channel::bounded(2);
    let faults = [loopback::faults(&name, 0), loopback::faults(&name, 1)];
    for (i, fault) in faults.iter().enumerate() {
        let (entered, gate) = (entered.clone(), gate.clone());
        *fault.before_deregister.lock() = Some(Box::new(move || {
            entered.send(i).unwrap();
            gate.recv_timeout(Duration::from_secs(5)).unwrap();
        }));
    }
    faults[0].fail_next_deregister.store(true, Ordering::Relaxed);
    let pool = FakePool::with_layout(&name, 1 << 16, NSLOTS / 4);
    let plane = start_plane(pool, cfg(&["loopback0", "loopback1"], vec![])).unwrap();
    std::thread::scope(|s| {
        let shutdown = s.spawn(|| plane.shutdown());
        let a = first_calls.recv_timeout(Duration::from_secs(3)).unwrap();
        let b = first_calls.recv_timeout(Duration::from_secs(3)).unwrap();
        assert_ne!(a, b);
        assert!(faults.iter().all(|f| f.deregistrations.lock().len() == 1));
        release.send(()).unwrap();
        release.send(()).unwrap();
        shutdown.join().unwrap();
    });
    for fault in faults {
        assert_eq!(*fault.deregistrations.lock(), *fault.registrations.lock());
    }
}

#[test]
fn shutdown_times_out_during_a_deregistration_and_skips_remaining_segments() {
    let name = unique("deregister-timeout");
    let fault = loopback::faults(&name, 0);
    let (entered, first_call) = crossbeam_channel::bounded(1);
    let (release, gate) = crossbeam_channel::bounded(1);
    *fault.before_deregister.lock() = Some(Box::new(move || {
        entered.send(()).unwrap();
        gate.recv_timeout(Duration::from_secs(5)).unwrap();
    }));
    let pool = FakePool::with_layout(&name, 1 << 16, NSLOTS / 4);
    let mapped = Arc::downgrade(&pool);
    let cfg = NetConfig { dereg_timeout_ms: 300, ..cfg(&["loopback"], vec![]) };
    let plane = start_plane(pool, cfg).unwrap();
    let (exited, exit) = crossbeam_channel::bounded(1);
    let t = std::thread::spawn(move || {
        assert_eq!(plane.shutdown_with_status(), 1);
        drop(plane);
        exited.send(()).unwrap();
    });
    first_call.recv_timeout(Duration::from_secs(2)).unwrap();
    exit.recv_timeout(Duration::from_secs(2)).unwrap();
    t.join().unwrap();
    assert!(mapped.upgrade().is_some(), "the backend still needs its host mapping");
    release.send(()).unwrap();
    wait_until("timed-out worker to release its host mapping", Duration::from_secs(3), || mapped.upgrade().is_none());
    assert_eq!(*fault.deregistrations.lock(), fault.registrations.lock()[..1]);
}

#[test]
fn contiguous_ranges_split_a_run_in_order() {
    let ids: Vec<usize> = (0..10).collect();
    assert_eq!(super::pull::contiguous(&ids, 3), vec![vec![0, 1, 2, 3], vec![4, 5, 6], vec![7, 8, 9]]);
    assert_eq!(super::pull::contiguous(&ids[..2], 4), vec![vec![0], vec![1], vec![], vec![]]);
}

/// Cost of the data CRC of one pull of 1024 slots of 128 KiB: checked one
/// after the other on the pulling thread, and spread like `round` does.
#[test]
#[ignore = "measurement: cargo test -p kvpool-node --release -- --ignored crc_of_a_pull --nocapture"]
fn crc_of_a_pull_serial_vs_parallel() {
    let (n, len) = (1024usize, 128usize << 10);
    let buf: Vec<u8> = (0..n * len).map(|i| (i * 31 % 251) as u8).collect();
    let slots: Vec<&[u8]> = buf.chunks(len).collect();
    let serial = (0..5)
        .map(|_| {
            let t = Instant::now();
            let c: u32 = slots.iter().map(|s| kvpool_core::header::checksum(s)).fold(0, |a, b| a ^ b);
            std::hint::black_box(c);
            t.elapsed()
        })
        .min()
        .unwrap();
    let chunk = n.div_ceil(16).max(16);
    let parallel = (0..5)
        .map(|_| {
            let t = Instant::now();
            std::thread::scope(|s| {
                for part in slots.chunks(chunk) {
                    s.spawn(move || std::hint::black_box(part.iter().map(|s| kvpool_core::header::checksum(s)).fold(0, |a, b| a ^ b)));
                }
            });
            t.elapsed()
        })
        .min()
        .unwrap();
    let gb = (n * len) as f64 / 1e9;
    println!("crc of {n} x {} KiB: serial {:.2} ms ({:.1} GB/s), parallel {:.2} ms ({:.1} GB/s)", len >> 10, serial.as_secs_f64() * 1e3, gb / serial.as_secs_f64(), parallel.as_secs_f64() * 1e3, gb / parallel.as_secs_f64());
}

#[test]
fn an_unreachable_peer_is_backed_off_exponentially() {
    let dead = {
        let l = listener();
        l.local_addr().unwrap().to_string()
    };
    let b = Node::start(&unique("b"), listener(), cfg(&["loopback"], vec![]));
    let blocks = chain(10, 2);
    let req = |b: &Node| b.plane.start_pull(PullRequest { class: CLASS, addr: dead.clone(), blocks: blocks.clone(), numa: None, origin: PullOrigin::Gather });
    assert_eq!(req(&b).unwrap().started, 2);
    wait_until("fills", Duration::from_secs(5), || b.pool.fills() == 2);
    assert!(b.pool.done.lock().iter().all(|(_, o)| !o.published));
    assert!(!b.plane.dir.health().usable(&dead));
    assert_eq!(req(&b).unwrap().started, 0, "a peer in back-off starts nothing");
    let first = b.plane.dir.health().backoff(&dead);
    wait_until("back-off over", Duration::from_secs(2), || b.plane.dir.health().usable(&dead));
    assert_eq!(req(&b).unwrap().started, 2);
    wait_until("fills", Duration::from_secs(5), || b.pool.fills() == 4);
    assert!(b.plane.dir.health().backoff(&dead) > first, "the second failure doubles the back-off");
    assert_eq!(b.plane.counters.failures(super::stats::Scope::Peer), 2);
    assert_eq!(b.plane.counters.fills(PullOrigin::Gather, super::stats::FillResult::Rejected), 2);
    assert_eq!(b.pool.index.scan(&keys_of(&blocks)).len(), 0);
}

#[test]
fn admission_and_rails_gate_start_pull() {
    let a = Node::start(&unique("a"), listener(), cfg(&[], vec![]));
    let req = PullRequest { class: CLASS, addr: "127.0.0.1:1".into(), blocks: chain(11, 2), numa: None, origin: PullOrigin::Query };
    assert!(matches!(a.plane.start_pull(req.clone()), Err(WireError::Unsupported { .. })));
    assert_eq!(a.plane.locate(&keys_of(&req.blocks), 0), None);
    let b = Node::start(&unique("b"), listener(), cfg(&["loopback"], vec![]));
    b.pool.budget.store(0, Ordering::Relaxed);
    assert!(matches!(b.plane.start_pull(req.clone()), Err(WireError::Busy { retry_after_ms }) if retry_after_ms >= 5));
    assert_eq!(b.pool.budget.load(Ordering::Relaxed), 0, "a refused admission takes nothing");
    assert_eq!(b.pool.index.scan(&keys_of(&req.blocks)).len(), 0, "nothing was allocated");
    // Without rails the source refuses read leases.
    let r = a.plane.handle_peer(SessionId(5), DaemonRequest::PeerAcquire(PeerAcquire { lease: LeaseId(1), keys: KeyList::new(vec![BlockKey(1)]), ttl_ms: 100 }));
    assert!(matches!(r, DaemonResponse::Error(WireError::Unsupported { .. })));
}

#[test]
fn a_run_longer_than_the_fill_budget_is_pulled_in_parts() {
    let (a, b) = pair(&["loopback0"]);
    let blocks = chain(12, 8);
    let keys = keys_of(&blocks);
    a.pool.store(&blocks);
    wait_until("directory sync", Duration::from_secs(5), || b.plane.locate(&keys, 0).is_some_and(|r| r.to == 8));
    b.pool.budget.store(3, Ordering::Relaxed);
    let first = pull(&b, &a, &blocks).unwrap();
    assert_eq!(first.started, 3, "the leading part the budget covers");
    assert!(first.busy_retry_ms >= 5, "the cut tail is reported busy: {first:?}");
    assert_eq!(b.pool.index.scan(&keys).len(), 3, "nothing was allocated past the admitted part");
    wait_until("first part", Duration::from_secs(5), || b.pool.host_ready(&keys) == 3 && b.pool.budget.load(Ordering::Relaxed) == 3);
    let mut from = 3;
    while from < keys.len() {
        let st = pull(&b, &a, &blocks[from..]).unwrap();
        assert!(st.started >= 1 && st.started <= 3, "{st:?}");
        assert_eq!(st.busy_retry_ms > 0, from + (st.started as usize) < keys.len(), "busy only while a tail is cut: {st:?}");
        from += st.started as usize;
        wait_until("part", Duration::from_secs(5), || b.pool.host_ready(&keys) == from && b.pool.budget.load(Ordering::Relaxed) == 3);
    }
    assert!(b.pool.done.lock().iter().all(|(_, o)| o.published));
    let m = b.plane.metrics();
    let get = |n: &str| m.iter().find(|(k, _)| k == n).map(|x| x.1);
    assert_eq!(get("kvpool_daemon_fills_total{origin=\"query\",result=\"ok\"}"), Some(8.0));
    assert_eq!(get("kvpool_daemon_fills_total{origin=\"query\",result=\"rejected\"}"), Some(5.0 + 2.0), "8-3 then 5-3 refused for budget");
}

#[test]
fn source_leases_pin_ready_keys_until_release_or_ttl() {
    let a = Node::start(&unique("a"), listener(), cfg(&["loopback"], vec![]));
    let blocks = chain(12, 3);
    a.pool.store(&blocks[..2]);
    let keys = KeyList::new(keys_of(&blocks));
    let s = SessionId(77);
    let DaemonResponse::PeerGrant(g) = a.plane.handle_peer(s, DaemonRequest::PeerAcquire(PeerAcquire { lease: LeaseId(1), keys: keys.clone(), ttl_ms: 1_000 })) else { panic!() };
    assert_eq!((g.slots.len(), g.epoch, g.ttl_ms), (2, PoolEpoch(7), 1_000));
    assert_eq!(a.plane.source.granted(s, LeaseId(1)), Some(2 * SLOT));
    assert_eq!(a.pool.index.drop_copy(blocks[0].0, CopyTier::Host, a.pool.now_ms()), 2, "pinned blocks become invisible");
    let r = a.plane.handle_peer(s, DaemonRequest::PeerRelease(PeerRelease { lease: LeaseId(1), read_bytes: 10 * SLOT }));
    assert_eq!(r, DaemonResponse::PeerReleased(kvpool_proto::peer::PeerReleased { intact: true }));
    assert_eq!(a.plane.net_stats().read_bytes, 2 * SLOT, "read bytes are capped by the grant");
    // TTL: the sweep releases the lease and a late release reports it.
    a.pool.store(&blocks);
    let DaemonResponse::PeerGrant(g) = a.plane.handle_peer(s, DaemonRequest::PeerAcquire(PeerAcquire { lease: LeaseId(2), keys: keys.clone(), ttl_ms: 100 })) else { panic!() };
    assert_eq!(g.slots.len(), 3);
    a.pool.skew_ms.store(500, Ordering::Relaxed);
    wait_until("sweep", Duration::from_secs(2), || a.plane.source.live_leases() == 0);
    assert_eq!(a.pool.index.stats().leases, 0);
    let r = a.plane.handle_peer(s, DaemonRequest::PeerRelease(PeerRelease { lease: LeaseId(2), read_bytes: 0 }));
    assert_eq!(r, DaemonResponse::PeerReleased(kvpool_proto::peer::PeerReleased { intact: false }));
    let r = a.plane.handle_peer(s, DaemonRequest::PeerRelease(PeerRelease { lease: LeaseId(3), read_bytes: 0 }));
    assert_eq!(r, DaemonResponse::Error(WireError::Gone));
    // Closing the session forgets its leases.
    let _ = a.plane.handle_peer(s, DaemonRequest::PeerAcquire(PeerAcquire { lease: LeaseId(4), keys, ttl_ms: 1_000 }));
    assert_eq!(a.plane.source.live_leases(), 1);
    a.pool.index.close_session(s, a.pool.now_ms());
    a.plane.close_session(s);
    assert_eq!(a.plane.source.live_leases(), 0);
    assert_eq!(a.pool.index.stats().leases, 0);
}

fn snapshot_keys(frames: &[DaemonResponse], shard: u16) -> Vec<BlockKey> {
    frames.iter().filter_map(|f| if let DaemonResponse::DirSnapshot(s) = f { (s.shard == shard).then(|| s.keys.as_slice().to_vec()) } else { None }).flatten().collect()
}

#[test]
fn publisher_streams_snapshots_then_deltas() {
    let blocks = chain(0, 3);
    let pool = FakePool::new(&unique("p"));
    pool.store(&blocks);
    let plane = start_plane(pool.clone(), cfg(&[], vec![])).unwrap();
    let sink = Arc::new(CaptureSink::default());
    let id = plane.subscribe(SessionId(3), Subscribe { subscriber: "r".into(), directory: true, telemetry: false, shards: Some(vec![0, 5]) }, sink.clone()).unwrap();
    let frames = sink.wait_for("snapshots", |f| *f == DaemonResponse::SnapshotsDone);
    let snaps: Vec<&DirSnapshot> = frames.iter().filter_map(|f| if let DaemonResponse::DirSnapshot(s) = f { Some(s) } else { None }).collect();
    assert_eq!(snaps.iter().map(|s| s.shard).collect::<Vec<_>>(), vec![0, 5]);
    assert!(snaps.iter().all(|s| s.last));
    assert_eq!(snapshot_keys(&frames, 0), keys_of(&blocks));
    let seq0 = snaps[0].seq;
    assert_eq!(seq0, 3);
    // A delta continues from the snapshot.
    pool.index.drop_copy(blocks[2].0, CopyTier::Host, pool.now_ms());
    let more = chain(0, 5);
    pool.store(&more[3..]);
    let frames = sink.wait_for("delta", |f| matches!(f, DaemonResponse::DirDelta(d) if d.seq == 6));
    let deltas: Vec<&DirDelta> = frames.iter().filter_map(|f| if let DaemonResponse::DirDelta(d) = f { Some(d) } else { None }).collect();
    assert_eq!(deltas[0].base_seq, seq0);
    let mut present: Vec<BlockKey> = deltas.iter().flat_map(|d| d.present.as_slice().to_vec()).collect();
    present.sort();
    assert_eq!(present, keys_of(&more[3..]));
    assert_eq!(deltas.iter().flat_map(|d| d.absent.as_slice().to_vec()).collect::<Vec<_>>(), vec![blocks[2].0]);
    for w in deltas.windows(2) {
        assert_eq!(w[1].base_seq, w[0].seq, "deltas chain");
    }
    // Heartbeats carry the subscribed shards' sequences.
    let frames = sink.wait_for("heartbeat", |f| matches!(f, DaemonResponse::Heartbeat(_)));
    let hb: &Heartbeat = frames.iter().rev().find_map(|f| if let DaemonResponse::Heartbeat(h) = f { Some(h) } else { None }).unwrap();
    assert_eq!((hb.seqs.clone(), hb.epoch), (vec![6, 0], PoolEpoch(7)));
    // resync of one shard: reset then a fresh snapshot at the current seq.
    plane.resync(id, Resync { shard: 0 }).unwrap();
    assert!(matches!(plane.resync(id, Resync { shard: 1 }), Err(WireError::BadRequest { .. })));
    let frames = sink.wait_for("resync snapshot", |f| matches!(f, DaemonResponse::DirSnapshot(s) if s.shard == 0 && s.last));
    let i = frames.iter().position(|f| matches!(f, DaemonResponse::DirReset(r) if r.shard == 0 && r.reason == ResetReason::Requested)).expect("reset");
    let DaemonResponse::DirSnapshot(s) = frames[i + 1..].iter().find(|f| matches!(f, DaemonResponse::DirSnapshot(_))).unwrap() else { unreachable!() };
    assert_eq!(s.seq, 6);
    let mut want = keys_of(&more);
    want.retain(|k| *k != blocks[2].0);
    assert_eq!(snapshot_keys(&frames[i..], 0), want);
    plane.unsubscribe(id);
    assert_eq!(plane.publisher.subscribers(), 0);
    plane.shutdown();
}

#[test]
fn a_lagging_subscriber_is_reset_per_shard_without_disconnecting() {
    let pool = FakePool::new(&unique("p"));
    let plane = start_plane(pool.clone(), NetConfig { subscriber_backlog: 8, ..cfg(&[], vec![]) }).unwrap();
    let sink = Arc::new(CaptureSink::default());
    let id = plane.subscribe(SessionId(3), Subscribe { subscriber: "slow".into(), directory: true, telemetry: false, shards: None }, sink.clone()).unwrap();
    sink.wait_for("snapshots", |f| *f == DaemonResponse::SnapshotsDone);
    sink.backlog.store(100, Ordering::Relaxed);
    let blocks = chain(0, 4);
    pool.store(&blocks);
    std::thread::sleep(Duration::from_millis(100));
    assert!(!sink.take().iter().any(|f| matches!(f, DaemonResponse::DirDelta(_) | DaemonResponse::DirSnapshot(_))), "nothing queued while lagging");
    sink.backlog.store(0, Ordering::Relaxed);
    let frames = sink.wait_for("reset snapshot", |f| matches!(f, DaemonResponse::DirSnapshot(s) if s.shard == 0 && s.last));
    assert!(frames.iter().any(|f| matches!(f, DaemonResponse::DirReset(r) if r.shard == 0 && r.reason == ResetReason::Backlog)));
    assert_eq!(snapshot_keys(&frames, 0), keys_of(&blocks));
    // Only the shard that missed a delta is reset.
    assert_eq!(frames.iter().filter(|f| matches!(f, DaemonResponse::DirReset(_))).count(), 1);
    // And deltas flow again.
    pool.store(&chain(0, 5)[4..]);
    sink.wait_for("delta", |f| matches!(f, DaemonResponse::DirDelta(d) if d.base_seq == 4 && d.seq == 5));
    assert_eq!(plane.publisher.subscribers(), 1);
    let m = plane.metrics();
    assert_eq!(m.iter().find(|(k, _)| k == "kvpool_daemon_dir_resets_total{reason=\"backlog\"}").unwrap().1, 1.0);
    plane.unsubscribe(id);
    plane.shutdown();
}

#[test]
fn a_flip_overflow_resets_the_shard() {
    let pool = FakePool::with_backlog(&unique("p"), 2);
    let plane = start_plane(pool.clone(), cfg(&[], vec![])).unwrap();
    let sink = Arc::new(CaptureSink::default());
    plane.subscribe(SessionId(3), Subscribe { subscriber: "r".into(), directory: true, telemetry: false, shards: Some(vec![0]) }, sink.clone()).unwrap();
    sink.wait_for("snapshots", |f| *f == DaemonResponse::SnapshotsDone);
    let blocks = chain(0, 6);
    pool.store(&blocks);
    let frames = sink.wait_for("overflow snapshot", |f| matches!(f, DaemonResponse::DirSnapshot(s) if s.last));
    assert!(frames.iter().any(|f| matches!(f, DaemonResponse::DirReset(r) if r.reason == ResetReason::Overflow)));
    assert_eq!(snapshot_keys(&frames, 0), keys_of(&blocks));
    plane.shutdown();
}

#[test]
fn telemetry_is_forwarded_with_node_stats() {
    let pool = FakePool::new(&unique("p"));
    let plane = start_plane(pool.clone(), cfg(&["loopback"], vec![])).unwrap();
    let sink = Arc::new(CaptureSink::default());
    plane.subscribe(SessionId(3), Subscribe { subscriber: "router".into(), directory: false, telemetry: true, shards: None }, sink.clone()).unwrap();
    let frames = sink.wait_for("replicas", |f| matches!(f, DaemonResponse::Replicas(_)));
    assert!(matches!(frames.iter().find(|f| !matches!(f, DaemonResponse::Heartbeat(_))), Some(DaemonResponse::Replicas(_))), "the replica set comes first");
    let load = kvpool_core::LoadReport {
        replica: kvpool_core::ReplicaName::new("n0/r0").unwrap(),
        seq: 1,
        at_ms: 1,
        waiting: vec![],
        prefilling: vec![],
        decoding: 0,
        decoding_kv_tokens: 0,
        kv_usage: 0.0,
        step_tokens: 0,
        step_ms: 0.0,
        step_prefill_tokens: 0,
        transfer: Default::default(),
    };
    pool.tele.push(DaemonResponse::ReplicaLoad(load.clone()));
    sink.wait_for("load", |f| *f == DaemonResponse::ReplicaLoad(load.clone()));
    let frames = sink.wait_for("node stats", |f| matches!(f, DaemonResponse::NodeStats(_)));
    let DaemonResponse::NodeStats(s) = frames.iter().find(|f| matches!(f, DaemonResponse::NodeStats(_))).unwrap() else { unreachable!() };
    assert_eq!((s.promote.bytes, s.rails_total, s.rails_up, s.epoch), (7, 1, 1, PoolEpoch(7)));
    assert!(s.at_ms > 0);
    assert!(!frames.iter().any(|f| matches!(f, DaemonResponse::DirSnapshot(_) | DaemonResponse::SnapshotsDone)));
    plane.shutdown();
}

#[test]
fn a_disconnected_peer_is_forgotten() {
    let (a, b) = pair(&["loopback"]);
    let blocks = chain(13, 5);
    let keys = keys_of(&blocks);
    a.pool.store(&blocks);
    wait_until("directory sync", Duration::from_secs(5), || b.plane.directory().entries() >= 5);
    a.pool.index.drop_copy(blocks[3].0, CopyTier::Host, a.pool.now_ms());
    wait_until("delta", Duration::from_secs(5), || b.plane.locate(&keys, 0).is_some_and(|r| r.to == 3));
    a.server.kill();
    wait_until("forget", Duration::from_secs(5), || b.plane.directory().entries() == 0);
    assert_eq!(b.plane.locate(&keys, 0), None);
    assert_eq!(b.plane.net_stats().peers_up, 0);
}

/// A scripted publisher: checks that the follower resyncs exactly the shard
/// with a gap, from a delta and from a heartbeat.
#[test]
fn the_follower_resyncs_only_the_shard_with_a_gap() {
    let l = listener();
    let addr = l.local_addr().unwrap().to_string();
    let k = |i: u128| BlockKey(i);
    let other = BlockKey(1u128 << 122 | 9);
    let (tx, rx) = crossbeam_channel::unbounded::<u16>();
    let script = std::thread::spawn(move || {
        let (mut s, _) = l.accept().unwrap();
        let f = read_frame(&mut s).unwrap().unwrap();
        let hello = DaemonResponse::Hello(HelloReply { proto_major: 2, proto_minor: 0, server: ServerKind::Daemon, server_name: "x".into(), node: "src".into(), session: SessionId(1), pool: None, limits: Limits::default(), active: false });
        write_frame(&mut s, Flags::REPLY, f.req_id, &hello).unwrap();
        let f = read_frame(&mut s).unwrap().unwrap();
        assert!(matches!(f.decode::<DaemonRequest>().unwrap(), DaemonRequest::Subscribe(_)));
        let sub = f.req_id;
        let send = |s: &mut TcpStream, m: DaemonResponse| write_frame(s, Flags::REPLY | Flags::MORE, sub, &m).unwrap();
        let snap = |shard, seq, keys: Vec<BlockKey>| DaemonResponse::DirSnapshot(DirSnapshot { shard, seq, keys: KeyList::new(keys), last: true });
        send(&mut s, snap(0, 5, vec![k(1)]));
        send(&mut s, snap(1, 2, vec![other]));
        for shard in 2..64 {
            send(&mut s, snap(shard, 0, vec![]));
        }
        send(&mut s, DaemonResponse::SnapshotsDone);
        send(&mut s, DaemonResponse::DirDelta(DirDelta { shard: 0, base_seq: 5, seq: 6, present: KeyList::new(vec![k(2)]), absent: KeyList::new(vec![]) }));
        // Stale: skipped.
        send(&mut s, DaemonResponse::DirDelta(DirDelta { shard: 0, base_seq: 4, seq: 5, present: KeyList::new(vec![]), absent: KeyList::new(vec![k(1)]) }));
        // Gap on shard 0 only.
        send(&mut s, DaemonResponse::DirDelta(DirDelta { shard: 0, base_seq: 8, seq: 9, present: KeyList::new(vec![k(9)]), absent: KeyList::new(vec![]) }));
        let f = read_frame(&mut s).unwrap().unwrap();
        let DaemonRequest::Resync(r) = f.decode::<DaemonRequest>().unwrap() else { panic!("expected resync") };
        tx.send(r.shard).unwrap();
        write_frame(&mut s, Flags::REPLY, f.req_id, &DaemonResponse::Ok).unwrap();
        send(&mut s, snap(0, 9, vec![k(1), k(2), k(3)]));
        // A heartbeat ahead of shard 1 is a silent gap.
        let mut seqs = vec![0u64; 64];
        seqs[0] = 9;
        seqs[1] = 3;
        send(&mut s, DaemonResponse::Heartbeat(Heartbeat { node: "src".into(), epoch: PoolEpoch(1), at_ms: 1, seqs }));
        let f = read_frame(&mut s).unwrap().unwrap();
        let DaemonRequest::Resync(r) = f.decode::<DaemonRequest>().unwrap() else { panic!("expected resync") };
        tx.send(r.shard).unwrap();
        write_frame(&mut s, Flags::REPLY, f.req_id, &DaemonResponse::Ok).unwrap();
        send(&mut s, snap(1, 3, vec![]));
        // Keep the subscription open until the test is done.
        let _ = read_frame(&mut s);
    });
    let dir = Directory::new("me", std::slice::from_ref(&addr), Arc::new(PeerHealth::new(50, 400)));
    dir.start().unwrap();
    assert_eq!(rx.recv_timeout(Duration::from_secs(5)).unwrap(), 0);
    wait_until("resynced shard 0", Duration::from_secs(5), || dir.locate(&[k(1), k(2), k(3)], 0).is_some_and(|r| r.to == 3));
    assert_eq!(dir.locate(&[other], 0).map(|r| r.node), Some("src".to_string()), "shard 1 untouched by shard 0's resync");
    assert_eq!(rx.recv_timeout(Duration::from_secs(5)).unwrap(), 1);
    wait_until("resynced shard 1", Duration::from_secs(5), || dir.locate(&[other], 0).is_none());
    assert_eq!(dir.locate(&[k(9)], 0), None, "the delta after the gap was not applied");
    assert_eq!(dir.peers()[0].3, 2);
    dir.shutdown();
    script.join().unwrap();
}

#[cfg(feature = "nixl")]
#[test]
fn pull_over_ucx_with_nixl() {
    // Needs NIXL_PLUGIN_DIR pointing at the wheel's plugins; UCX picks TCP
    // or shared memory on hosts without RDMA NICs.
    let (a, b) = pair(&["ucx", "ucx"]);
    let blocks = chain(14, 16);
    let keys = keys_of(&blocks);
    a.pool.store(&blocks);
    wait_until("directory sync", Duration::from_secs(10), || b.plane.locate(&keys, 0).is_some_and(|r| r.to == 16));
    assert_eq!(pull(&b, &a, &blocks).unwrap().started, 16);
    wait_until("fills", Duration::from_secs(20), || b.pool.fills() == 16);
    assert!(b.pool.done.lock().iter().all(|(_, o)| o.published), "{:?}", b.plane.metrics());
    assert_eq!(b.pool.host_ready(&keys), 16);
    assert_eq!(a.plane.net_stats().read_bytes, 16 * SLOT);
}

#[test]
fn grants_report_the_disk_only_keys_being_promoted() {
    let (a, _b) = pair(&["loopback"]);
    let blocks = chain(40, 5);
    a.pool.store(&blocks[..2]);
    a.pool.store_on_disk(&blocks[2..]);
    *a.pool.promote.lock() = FakePromote::Admit { delay_ms: 200 };
    let s = SessionId(77);
    let keys = KeyList::new(keys_of(&blocks));
    let DaemonResponse::PeerGrant(g) = a.plane.handle_peer(s, DaemonRequest::PeerAcquire(PeerAcquire { lease: LeaseId(1), keys: keys.clone(), ttl_ms: 1_000 })) else { panic!() };
    assert_eq!((g.slots.len(), g.promoting, g.retry_after_ms), (2, 3, 200));
    // Asked again while the promotions run: still reported, nothing started twice.
    let DaemonResponse::PeerGrant(g2) = a.plane.handle_peer(s, DaemonRequest::PeerAcquire(PeerAcquire { lease: LeaseId(2), keys: KeyList::new(keys_of(&blocks[2..])), ttl_ms: 1_000 })) else { panic!() };
    assert_eq!((g2.slots.len(), g2.promoting), (0, 3));
    wait_until("promotions", Duration::from_secs(5), || a.pool.host_ready(&keys_of(&blocks)) == 5);
    let DaemonResponse::PeerGrant(g3) = a.plane.handle_peer(s, DaemonRequest::PeerAcquire(PeerAcquire { lease: LeaseId(3), keys, ttl_ms: 1_000 })) else { panic!() };
    assert_eq!((g3.slots.len(), g3.promoting, g3.retry_after_ms), (5, 0, 0));
    // Nothing on disk after the grant: no promotion is asked for.
    let calls = a.pool.promote_calls.load(Ordering::Relaxed);
    let DaemonResponse::PeerGrant(g4) = a.plane.handle_peer(s, DaemonRequest::PeerAcquire(PeerAcquire { lease: LeaseId(4), keys: KeyList::new(keys_of(&blocks[..2])), ttl_ms: 1_000 })) else { panic!() };
    assert_eq!((g4.slots.len(), g4.promoting), (2, 0));
    assert_eq!(a.pool.promote_calls.load(Ordering::Relaxed), calls);
    for l in 1..=4 {
        let _ = a.plane.handle_peer(s, DaemonRequest::PeerRelease(PeerRelease { lease: LeaseId(l), read_bytes: 0 }));
    }
}

#[test]
fn disk_only_blocks_are_promoted_at_the_source_then_pulled() {
    let (a, b) = pair(&["loopback0", "loopback1"]);
    let blocks = chain(41, 8);
    a.pool.store(&blocks[..3]);
    a.pool.store_on_disk(&blocks[3..]);
    *a.pool.promote.lock() = FakePromote::Admit { delay_ms: 30 };
    assert_eq!(pull(&b, &a, &blocks).unwrap().started, 8);
    wait_until("fills", Duration::from_secs(5), || b.pool.fills() == 8);
    assert!(b.pool.done.lock().iter().all(|(_, o)| o.published), "the promoted tail arrives with the rest");
    assert_eq!(b.pool.host_ready(&keys_of(&blocks)), 8);
    assert!(b.plane.counters.reacquires.load(Ordering::Relaxed) >= 1);
    assert_eq!(b.plane.counters.failures(super::stats::Scope::Run), 0);
    assert_eq!(a.plane.source.live_leases(), 0, "every round's lease was released");
    assert_eq!(a.plane.net_stats().read_bytes, 8 * SLOT);
}

#[test]
fn a_refused_promotion_fails_only_its_blocks() {
    let (a, b) = pair(&["loopback"]);
    let blocks = chain(42, 6);
    a.pool.store(&blocks[..2]);
    a.pool.store_on_disk(&blocks[2..]);
    *a.pool.promote.lock() = FakePromote::Refuse;
    pull(&b, &a, &blocks).unwrap();
    wait_until("fills", Duration::from_secs(5), || b.pool.fills() == 6);
    assert_eq!(b.pool.done.lock().iter().filter(|(_, o)| o.published).count(), 2);
    assert_eq!(b.pool.index.scan(&keys_of(&blocks)).len(), 2, "the refused tail was freed");
    assert_eq!(b.plane.counters.reacquires.load(Ordering::Relaxed), 0, "no wait for refused promotions");
    assert_eq!(b.plane.counters.failures(super::stats::Scope::Peer), 0);
    assert!(b.plane.dir.health().usable(&a.addr()), "the peer is not backed off");
}

#[test]
fn a_failed_promotion_fails_only_its_blocks_by_the_deadline() {
    let (la, lb) = (listener(), listener());
    let a = Node::start(&unique("a"), la, cfg(&["loopback"], vec![]));
    let mut c = cfg(&["loopback"], vec![]);
    c.fill_deadline_ms = 1_500;
    let b = Node::start(&unique("b"), lb, c);
    let blocks = chain(43, 5);
    a.pool.store(&blocks[..1]);
    a.pool.store_on_disk(&blocks[1..]);
    *a.pool.promote.lock() = FakePromote::Fail { delay_ms: 20 };
    let t = Instant::now();
    pull(&b, &a, &blocks).unwrap();
    wait_until("fills", Duration::from_secs(5), || b.pool.fills() == 5);
    assert!(t.elapsed() < Duration::from_millis(1_400), "the job ends once the source stops promoting");
    assert_eq!(b.pool.done.lock().iter().filter(|(_, o)| o.published).count(), 1);
    assert!(b.plane.counters.reacquires.load(Ordering::Relaxed) >= 1);
    assert_eq!(b.plane.counters.failures(super::stats::Scope::Peer), 0);
    assert!(b.plane.dir.health().usable(&a.addr()));
    // Promoting forever ends at the fill deadline.
    let more = chain(44, 3);
    a.pool.promoting.lock().extend(keys_of(&more));
    *a.pool.promote.lock() = FakePromote::Refuse;
    let t = Instant::now();
    pull(&b, &a, &more).unwrap();
    wait_until("fills", Duration::from_secs(5), || b.pool.fills() == 8);
    assert!(t.elapsed() >= Duration::from_millis(1_400) && t.elapsed() < Duration::from_secs(4), "{:?}", t.elapsed());
    assert!(!b.pool.done.lock()[5..].iter().any(|(_, o)| o.published));
}
