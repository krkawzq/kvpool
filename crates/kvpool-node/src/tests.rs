//! Protocol and behaviour tests of the local plane over real Unix sockets,
//! with a fake network plane that fills slots the way pulls do.

use std::collections::VecDeque;
use std::os::fd::{AsRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use kvpool_core::index::{CopyTier, Presence};
use kvpool_core::{BlockKey, GpuEvent, GroupKind, GroupSpec, KeyList, LeaseId, LoadReport, ReplicaName, ReplicaSpec, Replication, ReservationId, Schema, SessionId};
use kvpool_proto::frame::{read_frame, recv_frame_with_fds, write_frame};
use kvpool_proto::hello::{Hello, Role};
use kvpool_proto::session::{Batch, LeaseView, Op, OpResult, PrefixState, SessionEvent};
use kvpool_proto::stream::{Gather, GatherSource, GpuResync, Subscribe};
use kvpool_proto::{DaemonRequest, DaemonResponse, Flags, WireError};
use parking_lot::{Condvar, Mutex};

use crate::config::{DiskSpec, NodeConfig};
use crate::iface::{LocalPool, NetStats, PullRequest, PullStarted, RemotePlane, RemoteRun, StreamSink, SubscriptionId, TelemetrySource};
use crate::node::{Node, OpenOptions, Remote};
use crate::server::Server;
use crate::slot::{seal, verify, Expect};
use kvpool_core::header::checksum;

const GROUP: u32 = 0;
/// One page per slot.
const DATA: u64 = 4096 - 512;
const FP: u64 = 0xabcd;

fn schema(fp: u64) -> Schema {
    Schema {
        name: "test".into(),
        fingerprint: fp,
        block_tokens: 16,
        min_useful_hit_tokens: 0,
        groups: vec![GroupSpec { id: GROUP, kind: GroupKind::Full, bytes_per_block: DATA, replication: Replication::Replicated { ranks: 1 }, cacheable: true, block_tokens: None }],
    }
}

fn chain(n: u128, base: u128) -> Vec<BlockKey> {
    (1..=n).map(|i| BlockKey(base + i)).collect()
}

fn parents(keys: &[BlockKey]) -> Vec<BlockKey> {
    (0..keys.len()).map(|i| if i == 0 { BlockKey::NONE } else { keys[i - 1] }).collect()
}

fn wait_until(what: &str, timeout: Duration, mut f: impl FnMut() -> bool) {
    let end = Instant::now() + timeout;
    while !f() {
        assert!(Instant::now() < end, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

// ---- fake network plane --------------------------------------------------------

/// Network plane stand-in: `locate` answers from `run`, `start_pull` fills
/// the slots like a real pull (budget, `begin_fills`, data, header,
/// `verify_slot`, `finish_fill`, `fills_done`), held while `hold` is set.
#[derive(Default)]
pub(crate) struct FakeRemote {
    local: OnceLock<Arc<dyn LocalPool>>,
    /// `(addr, blocks)` the fake peer holds from any position.
    pub run: Mutex<Option<(String, usize)>>,
    pub refuse: Mutex<Option<WireError>>,
    pub fail_fills: AtomicBool,
    hold: Mutex<bool>,
    released: Condvar,
    /// Pulls block inside `start_pull` (not in the fill) while set.
    pub block_start: Mutex<bool>,
    pub pulls: Mutex<Vec<PullRequest>>,
    pub sinks: Mutex<Vec<Arc<dyn StreamSink>>>,
    pub resyncs: AtomicU64,
    pub closed: Mutex<Vec<SessionId>>,
    pub peer_requests: AtomicU64,
}

impl FakeRemote {
    pub fn hold(&self, on: bool) {
        *self.hold.lock() = on;
        self.released.notify_all();
    }

    pub fn block_start(&self, on: bool) {
        *self.block_start.lock() = on;
        self.released.notify_all();
    }

    fn local(&self) -> &Arc<dyn LocalPool> {
        self.local.get().expect("started")
    }
}

impl RemotePlane for FakeRemote {
    fn locate(&self, keys: &[BlockKey], from: usize) -> Option<RemoteRun> {
        let (addr, n) = self.run.lock().clone()?;
        let to = (from + n).min(keys.len());
        (to > from).then(|| RemoteRun { node: "peer".into(), addr, from, to })
    }

    fn start_pull(&self, req: PullRequest) -> Result<PullStarted, WireError> {
        self.pulls.lock().push(req.clone());
        {
            let mut b = self.block_start.lock();
            while *b {
                self.released.wait(&mut b);
            }
        }
        if let Some(e) = self.refuse.lock().clone() {
            return Err(e);
        }
        let local = self.local().clone();
        let permit = local.admit_fill(req.blocks.len()).ok_or(WireError::Busy { retry_after_ms: 1 })?;
        let admitted = permit.blocks();
        let slots = local.index().begin_fills(req.class, &req.blocks[..admitted], req.numa, local.now_ms())?;
        let started = slots.iter().take_while(|s| s.is_some()).count();
        let busy_retry_ms = if started == admitted && admitted < req.blocks.len() { 7 } else { 0 };
        let work: Vec<_> = req.blocks.iter().zip(&slots).filter_map(|(b, s)| s.map(|s| (*b, s))).collect();
        let fail = self.fail_fills.load(Ordering::Acquire);
        let me: *const FakeRemote = self;
        let me = me as usize;
        std::thread::spawn(move || {
            // SAFETY: the fake outlives every test node (it is kept in an Arc by the test).
            let this = unsafe { &*(me as *const FakeRemote) };
            {
                let mut h = this.hold.lock();
                while *h {
                    this.released.wait(&mut h);
                }
            }
            let (_, data) = local.class_geometry(req.class).unwrap();
            let mut outcomes = Vec::new();
            for ((key, parent), slot) in work {
                let p = local.slot_ptr(slot);
                let ok = !fail && {
                    let (slot_bytes, _) = local.class_geometry(slot.class).unwrap();
                    // SAFETY: the fill owns the slot until finish_fill.
                    let buf = unsafe { std::slice::from_raw_parts_mut(p, slot_bytes as usize) };
                    buf[..data as usize].fill(key.0 as u8);
                    seal(buf, local.schema().fingerprint, key, parent, 0, data as usize);
                    local.verify_slot(slot, key) == Some(parent)
                };
                outcomes.push((key, local.index().finish_fill(key, slot, parent, ok, local.now_ms())));
            }
            local.fills_done(outcomes);
            drop(permit);
        });
        Ok(PullStarted { started: started as u32, eta_ms: 3, busy_retry_ms })
    }

    fn handle_peer(&self, _session: SessionId, _req: DaemonRequest) -> DaemonResponse {
        self.peer_requests.fetch_add(1, Ordering::Relaxed);
        DaemonResponse::Error(WireError::Unsupported { what: "fake".into() })
    }

    fn subscribe(&self, _session: SessionId, _sub: Subscribe, sink: Arc<dyn StreamSink>) -> Result<SubscriptionId, WireError> {
        sink.send(DaemonResponse::SnapshotsDone).map_err(|_| WireError::Gone)?;
        let mut s = self.sinks.lock();
        s.push(sink);
        Ok(SubscriptionId(s.len() as u64))
    }

    fn resync(&self, _id: SubscriptionId, _req: kvpool_proto::stream::Resync) -> Result<(), WireError> {
        self.resyncs.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn unsubscribe(&self, _id: SubscriptionId) {}

    fn close_session(&self, session: SessionId) {
        self.closed.lock().push(session);
    }

    fn net_stats(&self) -> NetStats {
        NetStats { granted_bytes: 7, ..Default::default() }
    }

    fn shutdown(&self) {}
}

// ---- test daemon ---------------------------------------------------------------

struct Daemon {
    node: Arc<Node>,
    server: Option<Server>,
    remote: Arc<FakeRemote>,
    socket: PathBuf,
}

impl Daemon {
    fn start(dir: &Path, tweak: impl FnOnce(&mut NodeConfig)) -> Daemon {
        let mut cfg = NodeConfig::for_schema(schema(FP), dir.join("kv.sock"), 4 << 20);
        cfg.limits.max_inflight = 8;
        tweak(&mut cfg);
        let remote = Arc::new(FakeRemote::default());
        let r = remote.clone();
        let opts = OpenOptions {
            index: Box::new(crate::node::default_index),
            remote: Box::new(move |local, _| {
                let _ = r.local.set(local);
                Ok(Remote::new(r as Arc<dyn RemotePlane>))
            }),
        };
        let node = Node::open(cfg, opts).unwrap();
        let socket = node.config().socket.clone();
        let server = crate::server::start(node.clone()).unwrap();
        Daemon { node, server: Some(server), remote, socket }
    }

    fn client(&self) -> Client {
        Client::connect(&self.socket)
    }

    /// Stops serving and waits until the node is gone (its slot files are
    /// unlocked).
    fn stop(self) {
        let Daemon { node, server, .. } = self;
        server.unwrap().shutdown();
        node.shutdown();
        let weak = Arc::downgrade(&node);
        drop(node);
        wait_until("node dropped", Duration::from_secs(10), || weak.strong_count() == 0);
    }

    /// Writes data into reserved slots as a worker would.
    fn fill_slots(&self, slots: &[Option<u32>], keys: &[BlockKey]) {
        let class = self.node.class_of_group(GROUP).unwrap();
        for (s, k) in slots.iter().zip(keys) {
            if let Some(s) = s {
                // SAFETY: the test session owns the reservation.
                let buf = unsafe { self.node.host().slot_mut(class, *s).unwrap() };
                buf[..DATA as usize].fill(k.0 as u8 ^ 0x5a);
            }
        }
    }

    /// Reserves, fills and commits `keys` on `c`.
    fn store(&self, c: &mut Client, rid: u64, keys: &[BlockKey]) -> u32 {
        let r = c.batch(vec![Op::Reserve { group: GROUP, reservation: ReservationId(rid), keys: keys.into(), parents: parents(keys).into(), ttl_ms: 10_000 }]);
        let OpResult::Reserved(v) = &r[0] else { panic!("{r:?}") };
        self.fill_slots(&v.slots, keys);
        let r = c.batch(vec![Op::Commit { reservation: ReservationId(rid), ok: true, failed: vec![] }]);
        let OpResult::Committed { published } = r[0] else { panic!("{r:?}") };
        published
    }
}

fn tmp() -> tempfile::TempDir {
    crate::disk::tests::scratch()
}

// ---- test client ---------------------------------------------------------------

struct Client {
    s: UnixStream,
    next: u64,
    events: VecDeque<SessionEvent>,
    /// Replies read while waiting for another one.
    stash: Vec<(Flags, u64, DaemonResponse)>,
}

impl Client {
    fn connect(path: &Path) -> Client {
        let s = UnixStream::connect(path).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        Client { s, next: 1, events: VecDeque::new(), stash: Vec::new() }
    }

    fn send_as(&mut self, req_id: u64, req: &DaemonRequest) {
        write_frame(&mut self.s, Flags::NONE, req_id, req).unwrap();
    }

    fn send(&mut self, req: &DaemonRequest) -> u64 {
        let id = self.next;
        self.next += 1;
        self.send_as(id, req);
        id
    }

    /// The next frame, `None` when the connection closed.
    fn frame(&mut self) -> Option<(Flags, u64, DaemonResponse)> {
        let f = read_frame(&mut self.s).ok()??;
        let msg: DaemonResponse = f.decode().unwrap();
        Some((f.flags, f.req_id, msg))
    }

    fn reply(&mut self, id: u64) -> DaemonResponse {
        if let Some(i) = self.stash.iter().position(|x| x.1 == id) {
            return self.stash.remove(i).2;
        }
        loop {
            let (flags, rid, msg) = self.frame().expect("connection closed");
            if flags.is_event() {
                let DaemonResponse::Event(e) = msg else { panic!("event frame with {msg:?}") };
                self.events.push_back(e);
            } else if rid == id {
                assert!(flags.is_reply());
                return msg;
            } else {
                self.stash.push((flags, rid, msg));
            }
        }
    }

    fn call(&mut self, req: DaemonRequest) -> DaemonResponse {
        let id = self.send(&req);
        self.reply(id)
    }

    fn hello(&mut self, h: Hello) -> DaemonResponse {
        self.call(DaemonRequest::Hello(h))
    }

    fn batch(&mut self, ops: Vec<Op>) -> Vec<OpResult> {
        self.batch_at(None, ops)
    }

    fn batch_at(&mut self, epoch: Option<kvpool_core::PoolEpoch>, ops: Vec<Op>) -> Vec<OpResult> {
        match self.call(DaemonRequest::Batch(Batch { epoch, ops })) {
            DaemonResponse::Batch(b) => b.results,
            other => panic!("batch answered {other:?}"),
        }
    }

    fn event(&mut self, timeout: Duration) -> Option<SessionEvent> {
        if let Some(e) = self.events.pop_front() {
            return Some(e);
        }
        self.s.set_read_timeout(Some(timeout)).unwrap();
        let r = loop {
            match self.frame() {
                Some((flags, _, DaemonResponse::Event(e))) if flags.is_event() => break Some(e),
                Some(other) => self.stash.push(other),
                None => break None,
            }
        };
        self.s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        r
    }

    fn closed(&mut self) -> bool {
        self.frame().is_none()
    }
}

fn hello(role: Role) -> Hello {
    let mut h = Hello::new(role, "test");
    if matches!(role, Role::Scheduler | Role::Worker) {
        h.schema = Some(schema(FP));
    }
    h
}

fn session(d: &Daemon, role: Role) -> Client {
    let mut c = d.client();
    assert!(matches!(c.hello(hello(role)), DaemonResponse::Hello(_)));
    c
}

fn query(c: &mut Client, keys: &[BlockKey], prefetch: bool, notify: u64) -> PrefixState {
    match &c.batch(vec![Op::Query { group: GROUP, keys: keys.into(), prefetch, notify }])[0] {
        OpResult::Prefix(p) => *p,
        other => panic!("{other:?}"),
    }
}

fn acquire(c: &mut Client, lease: u64, keys: &[BlockKey], ttl_ms: u32, notify: bool) -> Result<LeaseView, WireError> {
    match c.batch(vec![Op::Acquire { group: GROUP, lease: LeaseId(lease), keys: keys.into(), ttl_ms, notify }]).remove(0) {
        OpResult::Lease(v) => Ok(v),
        OpResult::Error(e) => Err(e),
        other => panic!("{other:?}"),
    }
}

fn bad(r: &DaemonResponse) -> bool {
    matches!(r, DaemonResponse::Error(WireError::BadRequest { .. }))
}

// ---- hello and roles -----------------------------------------------------------

#[test]
fn hello_is_required_and_mismatches_close_the_connection() {
    let dir = tmp();
    let d = Daemon::start(dir.path(), |_| {});
    let mut c = d.client();
    assert!(bad(&c.call(DaemonRequest::Ping)), "requests before hello are refused");
    let DaemonResponse::Hello(h) = c.hello(hello(Role::Scheduler)) else { panic!() };
    assert_eq!((h.node.as_str(), h.pool.as_ref().unwrap().epoch), ("node", d.node.epoch()));
    assert_eq!(h.pool.unwrap().classes[0].groups, vec![GROUP]);
    assert!(bad(&c.hello(hello(Role::Scheduler))), "a second hello is refused");

    let mut c = d.client();
    let mut h = hello(Role::Tool);
    h.proto_major = 1;
    assert!(matches!(c.hello(h), DaemonResponse::Error(WireError::VersionMismatch { expected: 2, got: 1 })));
    assert!(c.closed());

    let mut c = d.client();
    let mut h = hello(Role::Worker);
    h.schema = Some(schema(FP + 1));
    assert!(matches!(c.hello(h), DaemonResponse::Error(WireError::SchemaMismatch { .. })));
    assert!(c.closed());

    let mut c = d.client();
    let mut h = hello(Role::Scheduler);
    h.schema = None;
    assert!(matches!(c.hello(h), DaemonResponse::Error(WireError::SchemaMismatch { .. })), "schedulers must declare a schema");
    assert!(c.closed());

    let mut c = d.client();
    assert!(bad(&c.hello(hello(Role::Frontend))));
    assert!(c.closed());

    let mut c = d.client();
    write_frame(&mut c.s, Flags::NONE, 9, &serde_json_like_v1_lookup()).unwrap();
    assert!(bad(&c.reply(9)), "a v1 op does not decode");
    d.stop();
}

/// A body with an op name the v2 protocol does not know.
fn serde_json_like_v1_lookup() -> std::collections::BTreeMap<String, String> {
    [("op".to_string(), "lookup".to_string())].into_iter().collect()
}

#[test]
fn roles_limit_the_requests_a_session_may_send() {
    let dir = tmp();
    let d = Daemon::start(dir.path(), |_| {});
    let mut tool = session(&d, Role::Tool);
    assert!(bad(&tool.call(DaemonRequest::Batch(Batch { epoch: None, ops: vec![Op::Ping] }))));
    assert!(matches!(tool.call(DaemonRequest::Ping), DaemonResponse::Pong));
    let DaemonResponse::Stats(st) = tool.call(DaemonRequest::Stats) else { panic!() };
    assert_eq!(st.info["node"], "node");
    assert!(st.counters["kvpool_daemon_requests_total{op=\"stats\"}"] >= 1.0);
    assert_eq!(st.counters["kvpool_daemon_rdma_granted_bytes_total"], 7.0, "network counters are merged");
    assert!(bad(&tool.call(DaemonRequest::GpuResync(GpuResync { replica: ReplicaName::new("n0/r0").unwrap() }))), "gpu_resync is router-only");
    let g = Gather { group: GROUP, keys: KeyList::default(), parents: KeyList::default(), sources: vec![], promote: true, request_id: None };
    assert!(bad(&tool.call(DaemonRequest::Gather(g.clone()))), "gather is router-only");
    // Subscriptions stream on the request's id.
    let id = tool.send(&DaemonRequest::Subscribe(Subscribe { subscriber: "t".into(), directory: true, telemetry: false, shards: None }));
    let (flags, rid, msg) = tool.frame().unwrap();
    assert_eq!((flags, rid, msg), (Flags::REPLY | Flags::MORE, id, DaemonResponse::SnapshotsDone));
    assert!(matches!(tool.call(DaemonRequest::Resync(kvpool_proto::stream::Resync { shard: 3 })), DaemonResponse::Ok));
    assert_eq!(d.remote.resyncs.load(Ordering::Relaxed), 1);

    let mut sched = session(&d, Role::Scheduler);
    assert!(bad(&sched.call(DaemonRequest::Gather(g.clone()))));
    assert!(bad(&sched.call(DaemonRequest::PeerRelease(kvpool_proto::peer::PeerRelease { lease: LeaseId(1), read_bytes: 0 }))));
    assert!(bad(&sched.call(DaemonRequest::Subscribe(Subscribe { subscriber: "s".into(), directory: true, telemetry: false, shards: None }))));

    let mut peer = session(&d, Role::Peer);
    let r = peer.call(DaemonRequest::PeerRelease(kvpool_proto::peer::PeerRelease { lease: LeaseId(1), read_bytes: 0 }));
    assert!(matches!(r, DaemonResponse::Error(WireError::Unsupported { .. })), "peer requests reach the network plane");
    assert_eq!(d.remote.peer_requests.load(Ordering::Relaxed), 1);

    let mut router = session(&d, Role::Router);
    assert!(matches!(router.call(DaemonRequest::Gather(g)), DaemonResponse::Gathered(_)));
    drop(peer);
    wait_until("peer session closed", Duration::from_secs(5), || !d.remote.closed.lock().is_empty());
    d.stop();
}

#[test]
fn workers_receive_the_pool_descriptors_and_populate() {
    let dir = tmp();
    let d = Daemon::start(dir.path(), |_| {});
    let populate_metric = "kvpool_daemon_host_populate_seconds";
    assert_eq!(d.node.stats_reply().counters[populate_metric], 0.0);
    let s = UnixStream::connect(&d.socket).unwrap();
    let mut h = hello(Role::Worker);
    h.want_pool_fds = true;
    h.populate = true;
    write_frame(&mut &s, Flags::NONE, 1, &DaemonRequest::Hello(h)).unwrap();
    let (frame, fds): (_, Vec<OwnedFd>) = recv_frame_with_fds(&s).unwrap().unwrap();
    assert!(frame.flags.contains(Flags::FDS | Flags::REPLY));
    let DaemonResponse::Hello(reply) = frame.decode().unwrap() else { panic!() };
    let pool = reply.pool.unwrap();
    let segs: Vec<_> = pool.classes.iter().flat_map(|c| &c.segments).collect();
    assert_eq!(fds.len(), segs.len());
    assert!(d.node.host().is_populated());
    assert!(d.node.stats_reply().counters[populate_metric] > 0.0);
    assert!(d.node.disks().fixed_regions_set(), "a populated pool is offered as fixed buffers");
    let c = &pool.classes[0];
    let seg = &c.segments[0];
    let len = seg.nslots as usize * c.slot_bytes as usize;
    // SAFETY: maps the received segment; unmapped below.
    let p = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fds[seg.fd_index as usize].as_raw_fd(), 0) };
    assert_ne!(p, libc::MAP_FAILED);
    unsafe { *(p as *mut u8).add(c.slot_bytes as usize) = 0x77 };
    let daemon_view = unsafe { d.node.host().slot(c.id, seg.first_slot + 1).unwrap()[0] };
    assert_eq!(daemon_view, 0x77, "the worker's mapping is the daemon's memory");
    unsafe { libc::munmap(p, len) };
    d.stop();
}

// ---- batches ---------------------------------------------------------------------

#[test]
fn reserve_commit_query_acquire_release() {
    let dir = tmp();
    let d = Daemon::start(dir.path(), |_| {});
    let mut c = session(&d, Role::Scheduler);
    let keys = chain(4, 100);
    let r = c.batch(vec![Op::Reserve { group: GROUP, reservation: ReservationId(1), keys: keys.clone().into(), parents: parents(&keys).into(), ttl_ms: 10_000 }]);
    let OpResult::Reserved(v) = &r[0] else { panic!("{r:?}") };
    assert_eq!((v.epoch, v.present, v.full, v.slots.iter().flatten().count()), (d.node.epoch(), 0, 0, 4));
    d.fill_slots(&v.slots, &keys);
    let p = query(&mut c, &keys, false, 0);
    assert_eq!((p.ready, p.pending), (0, 4), "reserved blocks are not readable, only pending");
    let r = c.batch(vec![Op::Commit { reservation: ReservationId(1), ok: true, failed: vec![2] }]);
    assert_eq!(r[0], OpResult::Committed { published: 3 });
    // The daemon wrote each header with a CRC-32C of the data.
    let class = d.node.class_of_group(GROUP).unwrap();
    for (i, k) in keys.iter().enumerate().filter(|(i, _)| *i != 2) {
        let slot = unsafe { d.node.host().slot(class, v.slots[i].unwrap()).unwrap() };
        let h = verify(slot, &Expect { fingerprint: FP, key: *k, data_bytes: DATA as usize, generation: None, check_data: true }).expect("sealed");
        assert_eq!((h.parent, h.crc), (parents(&keys)[i], Some(checksum(&slot[..DATA as usize]))));
    }
    let p = query(&mut c, &keys, false, 0);
    assert_eq!((p.ready, p.pending, p.tiers.host), (2, 0, 2), "the failed position ends the prefix");
    let l = acquire(&mut c, 1, &keys, 5_000, false).unwrap();
    assert_eq!((l.ready, l.pending, l.slots.len(), l.epoch), (2, 0, 2, d.node.epoch()));
    assert_eq!(l.slots, vec![v.slots[0].unwrap(), v.slots[1].unwrap()]);
    assert!(l.expires_in_ms > 4_000 && l.expires_in_ms <= 5_000);
    let r = c.batch(vec![
        Op::LeaseState { lease: LeaseId(1) },
        Op::Extend { lease: LeaseId(1), ttl_ms: 20_000 },
        Op::Release { lease: LeaseId(1), from: 1 },
        Op::LeaseState { lease: LeaseId(1) },
        Op::Release { lease: LeaseId(1), from: 0 },
        Op::LeaseState { lease: LeaseId(1) },
        Op::Touch { group: GROUP, keys: keys.clone().into() },
        Op::PinPrefix { group: GROUP, keys: keys.clone().into(), ttl_ms: 1000 },
        Op::Ping,
    ]);
    assert!(matches!(&r[0], OpResult::Lease(v) if v.ready == 2));
    assert_eq!(r[1], OpResult::Ok);
    assert!(matches!(&r[3], OpResult::Lease(v) if v.ready == 1 && v.expires_in_ms > 15_000));
    assert_eq!(r[5], OpResult::Error(WireError::Gone));
    assert_eq!((r[6].clone(), r[7].clone(), r[8].clone()), (OpResult::Ok, OpResult::Pinned { count: 3 }, OpResult::Pong));
    // Storing again finds the published blocks present.
    let r = c.batch(vec![Op::Reserve { group: GROUP, reservation: ReservationId(2), keys: keys.clone().into(), parents: parents(&keys).into(), ttl_ms: 10_000 }]);
    let OpResult::Reserved(v2) = &r[0] else { panic!() };
    assert_eq!((v2.present, v2.slots.iter().flatten().count()), (3, 1));
    assert_eq!(c.batch(vec![Op::Commit { reservation: ReservationId(2), ok: false, failed: vec![] }])[0], OpResult::Committed { published: 0 });
    assert_eq!(c.batch(vec![Op::Commit { reservation: ReservationId(2), ok: true, failed: vec![] }])[0], OpResult::Error(WireError::Gone));
    d.stop();
}

#[test]
fn ids_groups_and_epochs_are_checked_per_op() {
    let dir = tmp();
    let d = Daemon::start(dir.path(), |_| {});
    let mut c = session(&d, Role::Scheduler);
    let keys = chain(2, 200);
    assert_eq!(d.store(&mut c, 1, &keys), 2);
    let r = c.batch(vec![
        Op::Acquire { group: GROUP, lease: LeaseId(5), keys: keys.clone().into(), ttl_ms: 1000, notify: false },
        Op::Acquire { group: GROUP, lease: LeaseId(5), keys: keys.clone().into(), ttl_ms: 1000, notify: false },
        Op::Reserve { group: GROUP, reservation: ReservationId(9), keys: chain(1, 300).into(), parents: vec![BlockKey::NONE].into(), ttl_ms: 1000 },
        Op::Reserve { group: GROUP, reservation: ReservationId(9), keys: chain(1, 400).into(), parents: vec![BlockKey::NONE].into(), ttl_ms: 1000 },
        Op::Query { group: 77, keys: keys.clone().into(), prefetch: true, notify: 0 },
        Op::Reserve { group: GROUP, reservation: ReservationId(10), keys: keys.clone().into(), parents: vec![].into(), ttl_ms: 1000 },
        Op::Acquire { group: GROUP, lease: LeaseId(6), keys: keys.clone().into(), ttl_ms: 0, notify: false },
    ]);
    assert!(matches!(r[0], OpResult::Lease(_)));
    assert!(matches!(&r[1], OpResult::Error(WireError::BadRequest { message }) if message.contains("in use")), "{:?}", r[1]);
    assert!(matches!(r[2], OpResult::Reserved(_)));
    assert!(matches!(r[3], OpResult::Error(WireError::BadRequest { .. })), "duplicate reservation id");
    assert!(matches!(r[4], OpResult::Error(WireError::BadRequest { .. })), "unknown group");
    assert!(matches!(r[5], OpResult::Error(WireError::BadRequest { .. })), "parents not parallel");
    assert!(matches!(r[6], OpResult::Error(WireError::BadRequest { .. })), "zero ttl");
    let stale = kvpool_core::PoolEpoch(d.node.epoch().0 + 1);
    let r = c.batch_at(Some(stale), vec![Op::Ping, Op::Query { group: GROUP, keys: keys.clone().into(), prefetch: false, notify: 0 }]);
    assert_eq!(r, vec![OpResult::Error(WireError::EpochChanged { current: d.node.epoch() }); 2]);
    assert!(matches!(c.batch_at(Some(d.node.epoch()), vec![Op::Ping])[0], OpResult::Pong));
    let DaemonResponse::Stats(st) = c.call(DaemonRequest::Stats) else { panic!() };
    assert!(st.counters["kvpool_daemon_op_errors_total{code=\"epoch_changed\",op=\"query\"}"] >= 1.0);
    d.stop();
}

#[test]
fn requests_multiplex_with_out_of_order_replies_and_limits() {
    let dir = tmp();
    let d = Daemon::start(dir.path(), |cfg| cfg.limits.max_inflight = 3);
    *d.remote.run.lock() = Some(("peer:1".into(), 1));
    d.remote.block_start(true);
    let mut router = session(&d, Role::Router);
    let g = |base: u128, n: u32| {
        let keys = chain(n as u128, base);
        Gather { group: GROUP, keys: keys.clone().into(), parents: parents(&keys).into(), sources: vec![GatherSource { node: "peer".into(), addr: "peer:1".into(), from: 0, to: n }], promote: false, request_id: None }
    };
    let a = router.send(&DaemonRequest::Gather(g(500, 2)));
    router.send_as(a, &DaemonRequest::Ping);
    assert!(bad(&router.reply(a)), "a req_id still in flight is refused");
    let b = router.send(&DaemonRequest::Gather(g(600, 1)));
    let ping = router.send(&DaemonRequest::Ping);
    assert!(matches!(router.reply(ping), DaemonResponse::Pong), "a later request overtakes blocked ones");
    d.remote.block_start(false);
    let ga = router.reply(a);
    let gb = router.reply(b);
    assert!(matches!(ga, DaemonResponse::Gathered(g) if g.pulling == 2), "{ga:?}");
    assert!(matches!(gb, DaemonResponse::Gathered(g) if g.pulling == 1), "{gb:?}");
    d.stop();
}

#[test]
fn the_inflight_limit_answers_overloaded() {
    let dir = tmp();
    let d = Daemon::start(dir.path(), |cfg| cfg.limits.max_inflight = 2);
    d.remote.block_start(true);
    let mut router = session(&d, Role::Router);
    let g = Gather { group: GROUP, keys: chain(1, 1).into(), parents: vec![BlockKey::NONE].into(), sources: vec![GatherSource { node: "p".into(), addr: "p:1".into(), from: 0, to: 1 }], promote: false, request_id: None };
    let a = router.send(&DaemonRequest::Gather(g.clone()));
    let b = router.send(&DaemonRequest::Gather(g));
    // Both gathers are blocked in the network plane; the limit is reached.
    wait_until("both gathers started", Duration::from_secs(5), || d.remote.pulls.lock().len() == 2);
    assert!(matches!(router.call(DaemonRequest::Ping), DaemonResponse::Error(WireError::Overloaded { .. })));
    d.remote.block_start(false);
    assert!(matches!(router.reply(a), DaemonResponse::Gathered(_)));
    assert!(matches!(router.reply(b), DaemonResponse::Gathered(_)));
    assert!(matches!(router.call(DaemonRequest::Ping), DaemonResponse::Pong));
    d.stop();
}

// ---- fills, events and prefetch ----------------------------------------------------

#[test]
fn query_prefetch_pulls_counts_only_admitted_fills_and_notifies() {
    let dir = tmp();
    let d = Daemon::start(dir.path(), |_| {});
    let mut c = session(&d, Role::Scheduler);
    let keys = chain(5, 1000);
    assert_eq!(d.store(&mut c, 1, &keys[..2]), 2);
    *d.remote.run.lock() = Some(("peer:7".into(), 2));

    // A refused pull is not pending (B3); a refusal for budget says when to
    // ask again.
    *d.remote.refuse.lock() = Some(WireError::Busy { retry_after_ms: 5 });
    assert_eq!(query(&mut c, &keys, true, 0), PrefixState { ready: 2, pending: 0, eta_ms: 0, tiers: kvpool_core::TierCounts { host: 2, ..Default::default() }, busy_retry_ms: 5 });
    *d.remote.refuse.lock() = Some(WireError::Overloaded { retry_after_ms: 5 });
    assert_eq!(query(&mut c, &keys, true, 0).busy_retry_ms, 0, "overload is not a budget refusal");
    *d.remote.refuse.lock() = None;
    assert_eq!(query(&mut c, &keys, false, 0).pending, 0, "without prefetch nothing starts");

    d.remote.hold(true);
    let p = query(&mut c, &keys, true, 42);
    assert_eq!((p.ready, p.pending, p.tiers.host, p.tiers.remote), (2, 2, 2, 2));
    assert!(p.eta_ms > 0);
    let req = d.remote.pulls.lock().last().cloned().unwrap();
    assert_eq!(req.blocks, vec![(keys[2], keys[1]), (keys[3], keys[2])]);
    assert_eq!(req.origin, crate::iface::PullOrigin::Query);
    // The fills are pending: a second query reports them without a new pull.
    let pulls = d.remote.pulls.lock().len();
    let p = query(&mut c, &keys[..4], true, 0);
    assert_eq!((p.ready, p.pending, p.tiers.remote), (2, 2, 2));
    assert_eq!(d.remote.pulls.lock().len(), pulls);
    // acquire pins filling keys as pending and never starts a fill (B4).
    let l = acquire(&mut c, 3, &keys, 5_000, true).unwrap();
    assert_eq!((l.ready, l.pending), (2, 2));
    assert_eq!(d.remote.pulls.lock().len(), pulls);
    d.remote.hold(false);
    let mut got_update = None;
    let mut got_ready = None;
    while got_update.is_none() || got_ready.is_none() {
        match c.event(Duration::from_secs(5)).expect("events") {
            SessionEvent::LeaseUpdate(v) if v.pending == 0 => got_update = Some(v),
            SessionEvent::LeaseUpdate(_) => {}
            SessionEvent::QueryReady { notify, prefix } => got_ready = Some((notify, prefix)),
            e => panic!("unexpected {e:?}"),
        }
    }
    let v = got_update.unwrap();
    assert_eq!((v.lease, v.ready, v.slots.len()), (LeaseId(3), 4, 4));
    let (notify, prefix) = got_ready.unwrap();
    assert_eq!((notify, prefix.ready, prefix.pending), (42, 4, 0));
    assert!(c.event(Duration::from_millis(100)).is_none(), "no duplicate events");
    d.stop();
}

#[test]
fn a_fill_budget_cut_is_reported_busy_and_the_rest_follows() {
    let dir = tmp();
    let d = Daemon::start(dir.path(), |cfg| cfg.fill_inflight_blocks = 2);
    let mut c = session(&d, Role::Scheduler);
    let keys = chain(5, 1500);
    *d.remote.run.lock() = Some(("peer:7".into(), 5));
    d.remote.hold(true);
    let p = query(&mut c, &keys, true, 0);
    assert_eq!((p.ready, p.pending, p.tiers.remote, p.busy_retry_ms), (0, 2, 2, 7), "the leading part the budget covers is pending");
    // While the budget is taken, the rest is refused outright.
    let p = query(&mut c, &keys, true, 0);
    assert_eq!((p.ready, p.pending), (0, 2));
    assert!(p.busy_retry_ms > 0, "{p:?}");
    d.remote.hold(false);
    wait_until("first part", Duration::from_secs(5), || query(&mut c, &keys[..2], false, 0).ready == 2);
    let mut got = 2;
    while got < 5 {
        let p = query(&mut c, &keys, true, 0);
        assert!(p.ready >= got as u32, "{p:?}");
        got = (p.ready + p.pending) as usize;
        wait_until("next part", Duration::from_secs(5), || query(&mut c, &keys, false, 0).ready as usize == got);
    }
    let DaemonResponse::Stats(st) = c.call(DaemonRequest::Stats) else { panic!() };
    assert!(st.counters["kvpool_daemon_query_busy_total"] >= 2.0);
    d.stop();
}

#[test]
fn concurrent_queries_of_one_run_both_see_it_pending() {
    let dir = tmp();
    let d = Daemon::start(dir.path(), |_| {});
    let keys = chain(4, 1700);
    *d.remote.run.lock() = Some(("peer:7".into(), 4));
    d.remote.hold(true);
    // Both queries find the run absent and reach `start_pull` before
    // either begins its fills; only one of them gets the fills.
    d.remote.block_start(true);
    let threads: Vec<_> = (0..2u64)
        .map(|i| {
            let mut c = session(&d, Role::Scheduler);
            let keys = keys.clone();
            std::thread::spawn(move || {
                let p = query(&mut c, &keys, true, 10 + i);
                (c, p)
            })
        })
        .collect();
    wait_until("both in start_pull", Duration::from_secs(5), || d.remote.pulls.lock().len() == 2);
    d.remote.block_start(false);
    let mut clients = Vec::new();
    for t in threads {
        let (c, p) = t.join().unwrap();
        assert_eq!((p.ready, p.pending, p.tiers.remote), (0, 4, 4), "a fill begun by the other query is pending too");
        clients.push(c);
    }
    d.remote.hold(false);
    for (i, c) in clients.iter_mut().enumerate() {
        match c.event(Duration::from_secs(5)).expect("query_ready") {
            SessionEvent::QueryReady { notify, prefix } => assert_eq!((notify, prefix.ready), (10 + i as u64, 4)),
            e => panic!("{e:?}"),
        }
    }
    d.stop();
}

#[test]
fn failed_fills_cut_notify_leases() {
    let dir = tmp();
    let d = Daemon::start(dir.path(), |_| {});
    let mut c = session(&d, Role::Scheduler);
    let keys = chain(3, 2000);
    *d.remote.run.lock() = Some(("peer:7".into(), 3));
    d.remote.fail_fills.store(true, Ordering::Release);
    d.remote.hold(true);
    assert_eq!(query(&mut c, &keys, true, 0).pending, 3);
    let l = acquire(&mut c, 1, &keys, 5_000, true).unwrap();
    assert_eq!((l.ready, l.pending), (0, 3));
    d.remote.hold(false);
    let ev = loop {
        match c.event(Duration::from_secs(5)).expect("lease update") {
            SessionEvent::LeaseUpdate(v) if v.pending == 0 => break v,
            SessionEvent::LeaseUpdate(_) => {}
            e => panic!("{e:?}"),
        }
    };
    assert_eq!((ev.ready, ev.pending), (0, 0), "the lease is cut at the failed block");
    assert_eq!(query(&mut c, &keys, false, 0), PrefixState::default());
    d.stop();
}

#[test]
fn expiry_is_reported_as_lost_leases_and_reservations() {
    let dir = tmp();
    let d = Daemon::start(dir.path(), |_| {});
    let mut c = session(&d, Role::Scheduler);
    let keys = chain(2, 3000);
    let ready = chain(2, 3200);
    assert_eq!(d.store(&mut c, 1, &ready), 2);
    *d.remote.run.lock() = Some(("peer:7".into(), 2));
    d.remote.hold(true);
    assert_eq!(query(&mut c, &keys, true, 0).pending, 2);
    acquire(&mut c, 8, &keys, 100, true).unwrap();
    // A notify lease with nothing pending still learns of its expiry; one
    // without notify does not.
    assert_eq!(acquire(&mut c, 9, &ready, 100, true).unwrap().ready, 2);
    assert_eq!(acquire(&mut c, 10, &ready, 100, false).unwrap().ready, 2);
    let r = c.batch(vec![Op::Reserve { group: GROUP, reservation: ReservationId(4), keys: chain(1, 3100).into(), parents: vec![BlockKey::NONE].into(), ttl_ms: 100 }]);
    assert!(matches!(r[0], OpResult::Reserved(_)));
    let mut lost = (false, false);
    let mut leases = Vec::new();
    while lost != (true, true) || leases.len() < 2 {
        match c.event(Duration::from_secs(5)).expect("expiry events") {
            SessionEvent::LeaseLost { lease, error } => {
                assert_eq!(error, WireError::Expired);
                leases.push(lease);
                lost.0 = true;
            }
            SessionEvent::ReservationLost { reservation, error } => {
                assert_eq!((reservation, error), (ReservationId(4), WireError::Expired));
                lost.1 = true;
            }
            e => panic!("{e:?}"),
        }
    }
    leases.sort();
    assert_eq!(leases, vec![LeaseId(8), LeaseId(9)]);
    assert!(c.event(Duration::from_millis(300)).is_none(), "no event for the lease without notify");
    d.remote.hold(false);
    // Ending a lost lease, or one that never existed, is a no-op.
    let r = c.batch(vec![Op::Release { lease: LeaseId(8), from: 0 }, Op::Release { lease: LeaseId(99), from: 0 }, Op::Release { lease: LeaseId(99), from: 1 }]);
    assert_eq!(&r[..2], &[OpResult::Ok, OpResult::Ok]);
    assert_eq!(r[2], OpResult::Error(WireError::Gone), "truncating a lease that is gone still fails");
    let DaemonResponse::Stats(st) = c.call(DaemonRequest::Stats) else { panic!() };
    assert_eq!(st.counters["kvpool_daemon_lease_expired_total"], 3.0);
    assert_eq!(st.counters["kvpool_daemon_reservation_expired_total"], 1.0);
    assert!(st.counters["kvpool_daemon_events_sent_total{event=\"lease_lost\"}"] >= 1.0);
    d.stop();
}

#[test]
fn closing_a_connection_releases_its_pins() {
    let dir = tmp();
    let d = Daemon::start(dir.path(), |_| {});
    let mut c = session(&d, Role::Scheduler);
    let keys = chain(3, 4000);
    d.store(&mut c, 1, &keys);
    acquire(&mut c, 1, &keys, 60_000, false).unwrap();
    c.batch(vec![Op::Reserve { group: GROUP, reservation: ReservationId(2), keys: chain(2, 4100).into(), parents: parents(&chain(2, 4100)).into(), ttl_ms: 60_000 }]);
    assert_eq!((d.node.index().stats().leases, d.node.index().stats().reservations), (1, 1));
    drop(c);
    wait_until("session released", Duration::from_secs(5), || {
        let s = d.node.index().stats();
        s.leases == 0 && s.reservations == 0
    });
    d.stop();
}

// ---- replicas ------------------------------------------------------------------

fn spec(name: &str) -> ReplicaSpec {
    ReplicaSpec { name: ReplicaName::new(name).unwrap(), node: "node".into(), schema_fp: FP, gpu_capacity_blocks: 100, attrs: Default::default() }
}

fn load(name: &str) -> LoadReport {
    LoadReport {
        replica: ReplicaName::new(name).unwrap(),
        seq: 1,
        at_ms: 0,
        waiting: vec![],
        prefilling: vec![],
        decoding: 1,
        decoding_kv_tokens: 10,
        kv_usage: 0.5,
        step_tokens: 1,
        step_ms: 1.0,
        step_prefill_tokens: 0,
        transfer: Default::default(),
    }
}

#[test]
fn replicas_are_replaced_by_name_and_detach_with_their_session() {
    let dir = tmp();
    let d = Daemon::start(dir.path(), |_| {});
    let watch = d.node.telemetry().watch();
    let mut a = session(&d, Role::Scheduler);
    let mut b = session(&d, Role::Scheduler);
    let mut worker = session(&d, Role::Worker);
    assert!(matches!(worker.batch(vec![Op::RegisterReplica { spec: spec("n0/r0") }])[0], OpResult::Error(WireError::BadRequest { .. })));
    assert_eq!(a.batch(vec![Op::RegisterReplica { spec: spec("n0/r0") }])[0], OpResult::Registered { generation: kvpool_core::ReplicaGeneration(1) });
    assert!(matches!(a.batch(vec![Op::RegisterReplica { spec: spec("n0/r1") }])[0], OpResult::Error(WireError::BadRequest { .. })), "one replica per session");
    assert_eq!(b.batch(vec![Op::RegisterReplica { spec: spec("n0/r0") }])[0], OpResult::Registered { generation: kvpool_core::ReplicaGeneration(2) });
    let r = a.batch(vec![Op::ReportLoad { report: load("n0/r0") }, Op::GpuEvents { events: vec![GpuEvent::Cleared] }]);
    assert_eq!(r, vec![OpResult::Error(WireError::Gone), OpResult::Error(WireError::Gone)], "the replaced session's reports are void");
    let snap = GpuEvent::Snapshot { group: GROUP, keys: chain(2, 1).into() };
    let r = b.batch(vec![Op::ReportLoad { report: load("n0/r0") }, Op::GpuEvents { events: vec![snap.clone()] }]);
    assert_eq!(r, vec![OpResult::Ok, OpResult::Ok]);

    let mut router = session(&d, Role::Router);
    let resync = || DaemonRequest::GpuResync(GpuResync { replica: ReplicaName::new("n0/r0").unwrap() });
    assert!(matches!(router.call(resync()), DaemonResponse::Ok));
    assert_eq!(b.event(Duration::from_secs(5)), Some(SessionEvent::GpuResyncRequested));
    assert!(a.event(Duration::from_millis(50)).is_none(), "only the current session is asked");
    assert!(matches!(router.call(DaemonRequest::GpuResync(GpuResync { replica: ReplicaName::new("n0/zz").unwrap() })), DaemonResponse::Error(WireError::Gone)));

    let reps = d.node.telemetry().replicas();
    assert_eq!((reps.replicas.len(), reps.replicas[0].attached, reps.replicas[0].generation.0), (1, true, 2));
    drop(b);
    wait_until("replica detached", Duration::from_secs(5), || !d.node.telemetry().replicas().replicas[0].attached);
    assert!(matches!(router.call(resync()), DaemonResponse::Error(WireError::Gone)), "a detached replica cannot be asked");

    let frames: Vec<DaemonResponse> = watch.try_iter().collect();
    let load_at = frames.iter().find_map(|f| if let DaemonResponse::ReplicaLoad(l) = f { Some(l.at_ms) } else { None }).expect("load forwarded");
    assert!(load_at > 0, "the daemon stamps at_ms");
    let gpu: Vec<_> = frames.iter().filter_map(|f| if let DaemonResponse::GpuEvents(g) = f { Some(g.clone()) } else { None }).collect();
    assert_eq!(gpu.len(), 1);
    assert_eq!((gpu[0].generation.0, gpu[0].seq, gpu[0].events.clone()), (2, 1, vec![snap]));
    let attached: Vec<bool> = frames.iter().filter_map(|f| if let DaemonResponse::Replicas(r) = f { r.replicas.first().map(|x| x.attached) } else { None }).collect();
    assert_eq!(attached.last(), Some(&false));
    drop(a);
    d.stop();
}

// ---- disks -----------------------------------------------------------------------

fn disk_cfg(dirs: &[PathBuf]) -> impl FnOnce(&mut NodeConfig) + '_ {
    move |cfg: &mut NodeConfig| {
        cfg.disks = dirs.iter().map(|d| DiskSpec { dir: d.clone(), bytes: 2 << 20, weight: 1 }).collect();
        cfg.writeback.min_hits = 1;
        cfg.writeback.min_chain_blocks = 1;
    }
}

/// Waits until `total` write-backs of the node finished successfully.
fn wait_written_back(d: &Daemon, total: usize) {
    wait_until("write-back", Duration::from_secs(10), || d.node.metrics.writeback_blocks.get("ok") as usize >= total);
}

fn make_disk_only(d: &Daemon, keys: &[BlockKey]) {
    let now = d.node.now_ms();
    for &k in keys {
        d.node.index().drop_copy(k, CopyTier::Host, now);
    }
    let pres = d.node.index().scan(keys);
    assert!(pres.len() == keys.len() && pres.iter().all(|p| matches!(p, Presence::Disk { .. })), "{pres:?}");
}

#[test]
fn disk_blocks_are_promoted_by_query_not_acquire() {
    let dir = tmp();
    let disks = vec![dir.path().join("d0")];
    let d = Daemon::start(dir.path(), disk_cfg(&disks));
    let mut c = session(&d, Role::Scheduler);
    let keys = chain(4, 5000);
    d.store(&mut c, 1, &keys);
    wait_written_back(&d, keys.len());
    make_disk_only(&d, &keys);
    let l = acquire(&mut c, 1, &keys, 5_000, false).unwrap();
    assert_eq!((l.ready, l.pending), (0, 0), "acquire never promotes (B4)");
    assert_eq!(d.node.metrics.promotions.get("ok") + d.node.metrics.promotions.get("error"), 0);
    let p = query(&mut c, &keys, true, 9);
    assert_eq!((p.ready, p.pending + p.ready, p.tiers.disk + p.tiers.host), (0, 4, 4));
    let SessionEvent::QueryReady { notify, prefix } = c.event(Duration::from_secs(5)).expect("query_ready") else { panic!() };
    assert_eq!((notify, prefix.ready), (9, 4));
    let l = acquire(&mut c, 2, &keys, 5_000, false).unwrap();
    assert_eq!(l.ready, 4);
    // The promoted data is the stored data, checksum included.
    let class = d.node.class_of_group(GROUP).unwrap();
    for (k, s) in keys.iter().zip(&l.slots) {
        let slot = unsafe { d.node.host().slot(class, *s).unwrap() };
        assert!(verify(slot, &Expect { fingerprint: FP, key: *k, data_bytes: DATA as usize, generation: None, check_data: true }).is_some());
        assert_eq!(slot[0], k.0 as u8 ^ 0x5a);
    }
    assert_eq!(d.node.metrics.promotions.get("ok"), 4);
    d.stop();
}

#[test]
fn restart_recovers_disk_blocks_and_a_new_schema_rebuilds() {
    let dir = tmp();
    let disks = vec![dir.path().join("d0")];
    let keys = chain(6, 6000);
    {
        let d = Daemon::start(dir.path(), disk_cfg(&disks));
        let mut c = session(&d, Role::Scheduler);
        d.store(&mut c, 1, &keys);
        wait_written_back(&d, keys.len());
        drop(c);
        d.stop();
    }
    {
        let d = Daemon::start(dir.path(), disk_cfg(&disks));
        let pres = d.node.index().scan(&keys);
        assert_eq!(pres.len(), 6);
        assert!(pres.iter().all(|p| matches!(p, Presence::Disk { dev: 0 })), "{pres:?}");
        let mut c = session(&d, Role::Scheduler);
        query(&mut c, &keys, true, 1);
        assert!(matches!(c.event(Duration::from_secs(5)), Some(SessionEvent::QueryReady { prefix, .. }) if prefix.ready == 6));
        drop(c);
        d.stop();
    }
    let d = Daemon::start(dir.path(), |cfg| {
        cfg.schema = schema(FP + 5);
        disk_cfg(&disks)(cfg);
    });
    assert!(d.node.index().scan(&keys).is_empty(), "another fingerprint rebuilds the slot files");
    d.stop();
}

#[test]
fn a_failed_device_goes_offline_alone() {
    let dir = tmp();
    let disks = vec![dir.path().join("d0"), dir.path().join("d1")];
    let d = Daemon::start(dir.path(), disk_cfg(&disks));
    let mut c = session(&d, Role::Scheduler);
    d.node.disks().device(0).unwrap().inject_failures(1000);
    let keys = chain(8, 7000);
    d.store(&mut c, 1, &keys);
    wait_until("device 0 offline", Duration::from_secs(10), || !d.node.disks().device(0).unwrap().is_up());
    assert!(d.node.disks().device(1).unwrap().is_up());
    // Write-back continues on the healthy device.
    wait_written_back(&d, keys.len());
    let text = d.node.render_metrics();
    assert!(text.contains("kvpool_daemon_disk_device_up{node=\"node\",dev=\"0\"} 0"), "{text}");
    assert!(text.contains("kvpool_daemon_disk_device_up{node=\"node\",dev=\"1\"} 1"));
    assert!(d.node.disks().device(0).unwrap().errors().1 >= 1);
    assert_eq!(d.node.disks().device(1).unwrap().errors(), (0, 0));
    assert_eq!(d.node.local_pool().telemetry().node_stats().devices_up, 1);
    // The index takes the device out right after the failed I/O completes;
    // a write-back to it still in flight then keeps its slot until it
    // finishes.
    wait_until("device 0 out of the index", Duration::from_secs(10), || {
        let d0 = &d.node.index().stats().classes[0].disks[0];
        !d0.online && d0.used == 0
    });
    let disks = d.node.index().stats().classes[0].disks.clone();
    assert!(disks[1].online, "the index stopped using device 0 only: {disks:?}");
    let text = d.node.render_metrics();
    assert_eq!(disks[1].used as usize, keys.len());
    assert!(text.contains("kvpool_daemon_disk_used_slots{node=\"node\",class=\"0\",dev=\"0\"} 0"), "{text}");
    make_disk_only(&d, &keys);
    let p = query(&mut c, &keys, true, 3);
    assert_eq!(p.ready, 0);
    let SessionEvent::QueryReady { prefix, .. } = c.event(Duration::from_secs(5)).unwrap() else { panic!() };
    assert_eq!(prefix.ready as usize, keys.len(), "blocks written to the healthy device are promoted");
    d.stop();
}

#[test]
fn promotions_a_broken_ring_lost_retire_their_slots() {
    let dir = tmp();
    let disks = vec![dir.path().join("d0")];
    let d = Daemon::start(dir.path(), disk_cfg(&disks));
    let mut c = session(&d, Role::Scheduler);
    let keys = chain(4, 7100);
    d.store(&mut c, 1, &keys);
    wait_written_back(&d, keys.len());
    make_disk_only(&d, &keys);
    d.node.disks().device(0).unwrap().inject_stuck(1000);
    let p = query(&mut c, &keys, true, 3);
    assert!(p.pending > 0, "{p:?}");
    let SessionEvent::QueryReady { prefix, .. } = c.event(Duration::from_secs(5)).unwrap() else { panic!() };
    assert_eq!(prefix.ready, 0, "a lost promotion is a failed one");
    wait_until("device 0 offline", Duration::from_secs(10), || !d.node.disks().device(0).unwrap().is_up());
    let st = d.node.index().stats();
    assert_eq!(st.classes[0].retired_slots, p.pending, "the host slots the kernel may still write are retired");
    assert_eq!(st.classes[0].host_pinned, 0);
    assert!(d.node.index().scan(&keys).is_empty());
    d.stop();
}

#[test]
fn write_back_admits_only_hit_or_deep_blocks_until_pressure() {
    let dir = tmp();
    let disks = vec![dir.path().join("d0")];
    let d = Daemon::start(dir.path(), |cfg| {
        disk_cfg(&disks)(cfg);
        cfg.writeback.min_hits = 1;
        cfg.writeback.min_chain_blocks = 3;
        cfg.writeback.pressure_watermark = 1.0;
    });
    let mut c = session(&d, Role::Scheduler);
    let keys = chain(4, 8000);
    d.store(&mut c, 1, &keys);
    // Depth 3 and 4 qualify by chain length.
    wait_until("deep blocks written", Duration::from_secs(10), || d.node.index().stats().classes[0].disk_used == 2);
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(d.node.index().stats().writeback_backlog, 2, "shallow unread blocks stay host-only");
    assert_eq!(d.node.metrics.writeback_admitted.get("chain"), 2);
    // A read makes the first block qualify.
    acquire(&mut c, 1, &keys[..1], 1000, false).unwrap();
    wait_until("hit block written", Duration::from_secs(10), || d.node.index().stats().classes[0].disk_used == 3);
    assert_eq!(d.node.metrics.writeback_admitted.get("hit"), 1);
    assert!(d.node.metrics.writeback_candidates.load(Ordering::Relaxed) > 3);
    d.stop();

    let dir = tmp();
    let disks = vec![dir.path().join("d0")];
    let d = Daemon::start(dir.path(), |cfg| {
        disk_cfg(&disks)(cfg);
        cfg.writeback.min_chain_blocks = 100;
        cfg.writeback.pressure_watermark = 0.0;
    });
    let mut c = session(&d, Role::Scheduler);
    d.store(&mut c, 1, &chain(4, 9000));
    wait_until("pressure writes everything", Duration::from_secs(10), || d.node.index().stats().classes[0].disk_used == 4);
    assert_eq!(d.node.metrics.writeback_admitted.get("pressure"), 4);
    d.stop();
}

#[test]
fn gather_promotes_and_pulls_without_pinning() {
    let dir = tmp();
    let disks = vec![dir.path().join("d0")];
    let d = Daemon::start(dir.path(), disk_cfg(&disks));
    let mut c = session(&d, Role::Scheduler);
    let keys = chain(5, 10_000);
    d.store(&mut c, 1, &keys[..2]);
    wait_written_back(&d, 2);
    make_disk_only(&d, &keys[..2]);
    let mut router = session(&d, Role::Router);
    let g = Gather {
        group: GROUP,
        keys: keys.clone().into(),
        parents: parents(&keys).into(),
        sources: vec![GatherSource { node: "peer".into(), addr: "peer:9".into(), from: 2, to: 5 }],
        promote: true,
        request_id: Some("req-1".into()),
    };
    let DaemonResponse::Gathered(r) = router.call(DaemonRequest::Gather(g.clone())) else { panic!() };
    assert_eq!((r.promoting, r.pulling, r.rejected), (2, 3, 0));
    assert_eq!(d.remote.pulls.lock()[0].origin, crate::iface::PullOrigin::Gather);
    wait_until("gathered blocks ready", Duration::from_secs(5), || d.node.index().scan(&keys).iter().all(|p| matches!(p, Presence::HostReady(_))));
    assert_eq!(d.node.index().stats().leases, 0, "gather pins nothing");
    *d.remote.refuse.lock() = Some(WireError::Busy { retry_after_ms: 1 });
    let g2 = Gather { keys: chain(3, 11_000).into(), parents: parents(&chain(3, 11_000)).into(), sources: vec![GatherSource { from: 0, to: 3, ..g.sources[0].clone() }], ..g };
    let DaemonResponse::Gathered(r) = router.call(DaemonRequest::Gather(g2)) else { panic!() };
    assert_eq!((r.pulling, r.rejected), (0, 3));
    d.stop();
}

#[test]
fn peer_reads_promote_the_disk_only_tail_within_admission() {
    let dir = tmp();
    let disks = vec![dir.path().join("d0")];
    let d = Daemon::start(dir.path(), disk_cfg(&disks));
    let mut c = session(&d, Role::Scheduler);
    let keys = chain(6, 12_000);
    d.store(&mut c, 1, &keys);
    wait_written_back(&d, keys.len());
    make_disk_only(&d, &keys[3..]);
    let local = d.node.local_pool();
    // The source's grant ended at keys[3]: the disk-only rest is promoted.
    let p = local.promote_for_peer(&keys[3..]);
    assert_eq!(p.filling, 3);
    assert!(p.eta_ms >= 1);
    wait_until("promoted", Duration::from_secs(5), || d.node.index().scan(&keys).iter().all(|p| matches!(p, Presence::HostReady(_))));
    assert_eq!(d.node.metrics.promotions.get("ok"), 3);
    // Without promotion budget nothing starts and nothing is reported.
    make_disk_only(&d, &keys[4..]);
    let all = d.node.promote.budget.available() as usize;
    assert!(d.node.promote.budget.take(all));
    assert_eq!(local.promote_for_peer(&keys[4..]).filling, 0);
    assert!(d.node.metrics.promotions.get("rejected") >= 2);
    d.node.promote.budget.give(all);
    // Absent keys are not promoting.
    assert_eq!(local.promote_for_peer(&chain(2, 12_100)).filling, 0);
    d.stop();
}

#[test]
fn metrics_endpoint_serves_the_registry() {
    let dir = tmp();
    let d = Daemon::start(dir.path(), |cfg| {
        cfg.metrics_listen = "127.0.0.1:0".into();
        cfg.admission.mode = crate::config::AdmissionMode::Off;
    });
    let addr = d.server.as_ref().unwrap().metrics_addr.unwrap();
    let mut s = std::net::TcpStream::connect(addr).unwrap();
    use std::io::{Read, Write};
    s.write_all(b"GET /metrics HTTP/1.1\r\n\r\n").unwrap();
    let mut body = String::new();
    s.read_to_string(&mut body).unwrap();
    for name in [
        "kvpool_daemon_info{",
        "kvpool_daemon_host_slots{",
        "kvpool_daemon_host_populate_seconds{",
        "kvpool_daemon_sessions{",
        "kvpool_daemon_batch_seconds_bucket{",
        "kvpool_daemon_replicas{",
    ] {
        assert!(body.contains(name), "missing {name}");
    }
    assert!(body.lines().any(|line| line.starts_with("kvpool_daemon_admission_headroom_bytes{node=") && line.ends_with("} 0") && !line.contains("scope=")));
    assert_eq!(d.node.stats_reply().counters["kvpool_daemon_admission_headroom_bytes"], 0.0);
    d.stop();
}
