//! In-process fakes of a node daemon and a router, speaking the real wire
//! protocol (`kvpool-proto`). They model just enough behaviour to exercise
//! the SDK: a host-ready key set with slots, pending fills a test completes,
//! leases and reservations per session, replica registration, and injected
//! faults (reply delays, Busy, Overloaded, restarts with a new epoch,
//! dropped connections, hello refusals, a silent or slow router).
//!
//! Every fake answers from its own threads; tests steer it through the
//! public fields of its state (`FakeDaemon::state`, `FakeRouter::state`).

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::io::ErrorKind;
use std::net::{TcpListener, TcpStream};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use parking_lot::{Mutex, MutexGuard};

use kvpool_core::pool::{SegmentInfo, SlotClass};
use kvpool_core::{BlockKey, ClassId, GpuEvent, KeyList, LeaseId, LoadReport, PoolEpoch, ReplicaGeneration, ReplicaName, ReservationId, Schema, SessionId, TierCounts};
use kvpool_proto::frame::{read_frame, send_frame_with_fds, write_frame};
use kvpool_proto::front::{CachedTokens, Held, LookupReply, LookupRequest, Outcome, ReplicaLookup, RouteInput, RouteRequest, Routed, RoutedReplica};
use kvpool_proto::hello::{HelloReply, Limits, PoolInfo, Role, ServerKind};
use kvpool_proto::session::{BatchReply, LeaseView, Op, OpResult, PrefixState, ReservedView, SessionEvent};
use kvpool_proto::{DaemonRequest, DaemonResponse, Flags, FrontRequest, FrontResponse, WireError};

/// Bytes per slot of the fake pool (data plus header).
pub const SLOT_BYTES: u64 = 8192;

fn memfd(len: u64) -> OwnedFd {
    // SAFETY: creates and sizes an anonymous memory file owned by the result.
    unsafe {
        let fd = libc::memfd_create(c"kvpool-fake".as_ptr(), libc::MFD_CLOEXEC);
        assert!(fd >= 0, "memfd_create failed");
        assert_eq!(libc::ftruncate(fd, len as i64), 0, "ftruncate failed");
        OwnedFd::from_raw_fd(fd)
    }
}

struct Peer {
    writer: Mutex<UnixStream>,
}

impl Peer {
    fn send(&self, flags: Flags, req_id: u64, msg: &DaemonResponse) {
        let w = self.writer.lock();
        let _ = write_frame(&mut &*w, flags, req_id, msg);
    }

    fn kill(&self) {
        let _ = self.writer.lock().shutdown(std::net::Shutdown::Both);
    }
}

#[derive(Clone, Debug)]
pub struct FakeLease {
    pub keys: Vec<BlockKey>,
    pub ready: u32,
    pub notify: bool,
}

#[derive(Clone, Debug)]
pub struct FakeReservation {
    pub keys: Vec<BlockKey>,
    pub slots: Vec<Option<u32>>,
}

/// The fake daemon's state; tests read and modify it directly.
pub struct DaemonState {
    pub schema: Schema,
    pub node: String,
    pub epoch: PoolEpoch,
    pub nslots: u32,
    /// Host-ready keys and their slots.
    pub blocks: HashMap<BlockKey, u32>,
    /// Keys with a fill in flight (counted as pending by query and acquire).
    pub filling: HashSet<BlockKey>,
    pub next_slot: u32,
    pub leases: HashMap<(SessionId, LeaseId), FakeLease>,
    pub reservations: HashMap<(SessionId, ReservationId), FakeReservation>,
    /// Query notify tags waiting for `complete_fills`.
    pub query_waiters: Vec<(SessionId, u64)>,
    pub generations: HashMap<ReplicaName, u64>,
    pub reports: Vec<LoadReport>,
    pub gpu_events: Vec<GpuEvent>,
    /// Batch frames received (one per SDK round trip).
    pub batches: u64,
    /// Ops received, by op name.
    pub ops: BTreeMap<&'static str, u64>,
    /// Names of the ops received, in order.
    pub op_log: Vec<&'static str>,
    pub hellos: u64,
    /// Delay before each batch reply (the ops take effect at once).
    pub reply_delay: Duration,
    /// Groups answering `busy { retry_after_ms }` to query/acquire/reserve.
    pub busy: HashMap<u32, u32>,
    /// Groups whose prefetching queries report `busy_retry_ms` (fills past
    /// the prefix refused for budget).
    pub fill_busy: HashMap<u32, u32>,
    /// Key count of every query received.
    pub query_lens: Vec<usize>,
    pub overloaded: Option<u32>,
    /// Hello answered with this error (and the connection closed).
    pub hello_error: Option<WireError>,
    /// Hello not answered at all.
    pub hello_silent: bool,
    /// Answers to the next `register_replica` ops, taken in order (the
    /// replica is registered once this is empty).
    pub register_errors: VecDeque<WireError>,
    sessions: HashMap<SessionId, Arc<Peer>>,
    next_session: u64,
    fds: Vec<OwnedFd>,
}

impl DaemonState {
    fn pool_info(&self) -> PoolInfo {
        let groups: Vec<u32> = self.schema.groups.iter().filter(|g| g.cacheable).map(|g| g.id).collect();
        let data = self.schema.groups.iter().filter(|g| g.cacheable).map(|g| g.bytes_per_block).max().unwrap_or(0);
        PoolInfo {
            epoch: self.epoch,
            schema_fp: self.schema.fingerprint,
            header_bytes: 512,
            classes: vec![SlotClass {
                id: ClassId(0),
                slot_bytes: SLOT_BYTES,
                data_bytes: data,
                nslots: self.nslots,
                groups,
                segments: vec![SegmentInfo { numa: 0, first_slot: 0, nslots: self.nslots, fd_index: 0 }],
            }],
        }
    }

    fn count(&mut self, op: &'static str) {
        *self.ops.entry(op).or_insert(0) += 1;
        self.op_log.push(op);
    }

    /// Leading host-ready keys, then leading filling keys after them.
    fn prefix(&self, keys: &[BlockKey], with_pending: bool) -> (u32, u32) {
        let ready = keys.iter().take_while(|k| self.blocks.contains_key(k)).count();
        let pending = if with_pending { keys[ready..].iter().take_while(|k| self.filling.contains(k)).count() } else { 0 };
        (ready as u32, pending as u32)
    }

    fn view(&self, lease: LeaseId, l: &FakeLease, ttl_ms: u32) -> LeaseView {
        let (ready, pending) = self.prefix(&l.keys, true);
        let slots = l.keys[..ready as usize].iter().map(|k| self.blocks[k]).collect();
        LeaseView { lease, epoch: self.epoch, ready, pending, slots, expires_in_ms: ttl_ms }
    }

    fn admission(&self, group: u32) -> Option<WireError> {
        if let Some(r) = self.overloaded {
            return Some(WireError::Overloaded { retry_after_ms: r });
        }
        self.busy.get(&group).map(|&r| WireError::Busy { retry_after_ms: r })
    }

    fn alloc(&mut self) -> Option<u32> {
        (self.next_slot < self.nslots).then(|| {
            self.next_slot += 1;
            self.next_slot - 1
        })
    }

    /// Makes `keys` host-ready (slots allocated in order).
    pub fn put(&mut self, keys: &[BlockKey]) {
        for &k in keys {
            if !self.blocks.contains_key(&k) {
                let s = self.alloc().expect("fake pool full");
                self.blocks.insert(k, s);
            }
            self.filling.remove(&k);
        }
    }

    fn exec(&mut self, sid: SessionId, op: Op) -> OpResult {
        match op {
            Op::Query { group, keys, prefetch, notify } => {
                self.count("query");
                self.query_lens.push(keys.len());
                if let Some(e) = self.admission(group) {
                    return OpResult::Error(e);
                }
                let (ready, pending) = self.prefix(&keys, prefetch);
                if notify != 0 && pending > 0 {
                    self.query_waiters.push((sid, notify));
                }
                let tiers = TierCounts { host: ready, remote: pending, ..TierCounts::default() };
                let busy_retry_ms = match self.fill_busy.get(&group) {
                    Some(&r) if prefetch && ((ready + pending) as usize) < keys.len() => r,
                    _ => 0,
                };
                OpResult::Prefix(PrefixState { ready, pending, eta_ms: if pending > 0 { 5 } else { 0 }, tiers, busy_retry_ms })
            }
            Op::Acquire { group, lease, keys, ttl_ms, notify } => {
                self.count("acquire");
                if let Some(e) = self.admission(group) {
                    return OpResult::Error(e);
                }
                if self.leases.contains_key(&(sid, lease)) {
                    return OpResult::Error(WireError::bad_request("lease id in use"));
                }
                let (ready, pending) = self.prefix(&keys, true);
                let l = FakeLease { keys: keys[..(ready + pending) as usize].to_vec(), ready, notify };
                let v = self.view(lease, &l, ttl_ms);
                if ready + pending > 0 {
                    self.leases.insert((sid, lease), l);
                }
                OpResult::Lease(v)
            }
            Op::LeaseState { lease } => {
                self.count("lease_state");
                match self.leases.get(&(sid, lease)) {
                    Some(l) => OpResult::Lease(self.view(lease, l, 1000)),
                    None => OpResult::Error(WireError::Gone),
                }
            }
            Op::Extend { lease, .. } => {
                self.count("extend");
                if self.leases.contains_key(&(sid, lease)) {
                    OpResult::Ok
                } else {
                    OpResult::Error(WireError::Gone)
                }
            }
            Op::Release { lease, from } => {
                self.count("release");
                match self.leases.get_mut(&(sid, lease)) {
                    None => OpResult::Error(WireError::Gone),
                    Some(_) if from == 0 => {
                        self.leases.remove(&(sid, lease));
                        OpResult::Ok
                    }
                    Some(l) => {
                        l.keys.truncate(from as usize);
                        OpResult::Ok
                    }
                }
            }
            Op::Reserve { group, reservation, keys, ttl_ms: _, .. } => {
                self.count("reserve");
                if let Some(e) = self.admission(group) {
                    return OpResult::Error(e);
                }
                if self.reservations.contains_key(&(sid, reservation)) {
                    return OpResult::Error(WireError::bad_request("reservation id in use"));
                }
                let (mut present, mut full) = (0, 0);
                let mut slots = Vec::with_capacity(keys.len());
                for k in keys.iter() {
                    if self.blocks.contains_key(k) {
                        present += 1;
                        slots.push(None);
                    } else {
                        let s = self.alloc();
                        full += u32::from(s.is_none());
                        slots.push(s);
                    }
                }
                self.reservations.insert((sid, reservation), FakeReservation { keys: keys.into_inner(), slots: slots.clone() });
                OpResult::Reserved(ReservedView { reservation, epoch: self.epoch, slots, present, full })
            }
            Op::Commit { reservation, ok, failed } => {
                self.count("commit");
                let Some(r) = self.reservations.remove(&(sid, reservation)) else {
                    return OpResult::Error(WireError::Gone);
                };
                let mut published = 0;
                if ok {
                    for (i, (k, s)) in r.keys.iter().zip(&r.slots).enumerate() {
                        if let (Some(s), false) = (s, failed.contains(&(i as u32))) {
                            self.blocks.insert(*k, *s);
                            published += 1;
                        }
                    }
                }
                OpResult::Committed { published }
            }
            Op::Touch { .. } => {
                self.count("touch");
                OpResult::Ok
            }
            Op::PinPrefix { keys, .. } => {
                self.count("pin_prefix");
                let (ready, _) = self.prefix(&keys, false);
                OpResult::Pinned { count: ready }
            }
            Op::RegisterReplica { spec } => {
                self.count("register_replica");
                if let Some(e) = self.register_errors.pop_front() {
                    return OpResult::Error(e);
                }
                let g = self.generations.entry(spec.name).or_insert(0);
                *g += 1;
                OpResult::Registered { generation: ReplicaGeneration(*g) }
            }
            Op::ReportLoad { report } => {
                self.count("report_load");
                self.reports.push(report);
                OpResult::Ok
            }
            Op::GpuEvents { events } => {
                self.count("gpu_events");
                self.gpu_events.extend(events);
                OpResult::Ok
            }
            Op::Ping => OpResult::Pong,
        }
    }
}

struct DaemonInner {
    path: PathBuf,
    state: Mutex<DaemonState>,
    listening: AtomicBool,
    stop: AtomicBool,
}

/// A fake node daemon on a Unix socket.
pub struct FakeDaemon {
    inner: Arc<DaemonInner>,
    accept: Mutex<Option<JoinHandle<()>>>,
}

impl FakeDaemon {
    /// Listens on `path` with a pool of `nslots` slots in epoch 1.
    pub fn start(path: impl AsRef<Path>, schema: Schema, nslots: u32) -> Self {
        reserve_descriptors();
        let path = path.as_ref().to_path_buf();
        let state = DaemonState {
            schema,
            node: "n0".into(),
            epoch: PoolEpoch(1),
            nslots,
            blocks: HashMap::new(),
            filling: HashSet::new(),
            next_slot: 0,
            leases: HashMap::new(),
            reservations: HashMap::new(),
            query_waiters: Vec::new(),
            generations: HashMap::new(),
            reports: Vec::new(),
            gpu_events: Vec::new(),
            batches: 0,
            ops: BTreeMap::new(),
            op_log: Vec::new(),
            hellos: 0,
            reply_delay: Duration::ZERO,
            busy: HashMap::new(),
            fill_busy: HashMap::new(),
            query_lens: Vec::new(),
            overloaded: None,
            hello_error: None,
            hello_silent: false,
            register_errors: VecDeque::new(),
            sessions: HashMap::new(),
            next_session: 1,
            fds: vec![memfd(nslots as u64 * SLOT_BYTES)],
        };
        let d = FakeDaemon {
            inner: Arc::new(DaemonInner { path, state: Mutex::new(state), listening: AtomicBool::new(false), stop: AtomicBool::new(false) }),
            accept: Mutex::new(None),
        };
        d.listen();
        d
    }

    pub fn path(&self) -> &Path {
        &self.inner.path
    }

    pub fn state(&self) -> MutexGuard<'_, DaemonState> {
        self.inner.state.lock()
    }

    fn listen(&self) {
        let _ = std::fs::remove_file(&self.inner.path);
        let listener = UnixListener::bind(&self.inner.path).expect("bind fake daemon socket");
        listener.set_nonblocking(true).unwrap();
        self.inner.stop.store(false, Ordering::SeqCst);
        self.inner.listening.store(true, Ordering::SeqCst);
        let inner = self.inner.clone();
        let t = std::thread::spawn(move || {
            while !inner.stop.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((s, _)) => {
                        let inner = inner.clone();
                        std::thread::spawn(move || serve_daemon(inner, s));
                    }
                    Err(e) if e.kind() == ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(2)),
                    Err(_) => break,
                }
            }
        });
        *self.accept.lock() = Some(t);
    }

    /// Stops listening (the socket file is removed) and drops every session.
    pub fn stop(&self) {
        self.inner.stop.store(true, Ordering::SeqCst);
        if let Some(t) = self.accept.lock().take() {
            let _ = t.join();
        }
        self.inner.listening.store(false, Ordering::SeqCst);
        let _ = std::fs::remove_file(&self.inner.path);
        self.kill_sessions();
    }

    /// Listens again after `stop`.
    pub fn resume(&self) {
        if !self.inner.listening.load(Ordering::SeqCst) {
            self.listen();
        }
    }

    /// Drops every connection; the daemon keeps its epoch and blocks.
    pub fn kill_sessions(&self) {
        let peers: Vec<Arc<Peer>> = self.state().sessions.drain().map(|(_, p)| p).collect();
        for p in peers {
            p.kill();
        }
    }

    /// A daemon restart: new epoch, empty pool, every session dropped.
    pub fn restart(&self) {
        {
            let mut st = self.state();
            st.epoch = PoolEpoch(st.epoch.0 + 1);
            st.blocks.clear();
            st.filling.clear();
            st.next_slot = 0;
            st.leases.clear();
            st.reservations.clear();
            st.query_waiters.clear();
            st.fds = vec![memfd(st.nslots as u64 * SLOT_BYTES)];
        }
        self.kill_sessions();
    }

    /// Sends `ev` to every session.
    pub fn push_event(&self, ev: SessionEvent) {
        let peers: Vec<Arc<Peer>> = self.state().sessions.values().cloned().collect();
        for p in peers {
            p.send(Flags::EVENT, 0, &DaemonResponse::Event(ev.clone()));
        }
    }

    /// Finishes every fill: filling keys become host-ready; notify leases
    /// get `lease_update`, notify queries `query_ready`.
    pub fn complete_fills(&self) {
        let mut out: Vec<(Arc<Peer>, SessionEvent)> = Vec::new();
        {
            let mut st = self.state();
            let keys: Vec<BlockKey> = st.filling.iter().copied().collect();
            st.put(&keys);
            let views: Vec<(SessionId, LeaseView)> =
                st.leases.iter().filter(|(_, l)| l.notify).map(|(&(sid, id), l)| (sid, st.view(id, l, 1000))).filter(|(_, v)| v.pending == 0).collect();
            for (sid, v) in views {
                if let Some(p) = st.sessions.get(&sid) {
                    out.push((p.clone(), SessionEvent::LeaseUpdate(v)));
                }
            }
            for (sid, notify) in std::mem::take(&mut st.query_waiters) {
                if let Some(p) = st.sessions.get(&sid) {
                    out.push((p.clone(), SessionEvent::QueryReady { notify, prefix: PrefixState::default() }));
                }
            }
        }
        for (p, ev) in out {
            p.send(Flags::EVENT, 0, &DaemonResponse::Event(ev));
        }
    }

    pub fn live_leases(&self) -> usize {
        self.state().leases.len()
    }

    pub fn sessions(&self) -> usize {
        self.state().sessions.len()
    }

    pub fn op_count(&self, op: &str) -> u64 {
        self.state().ops.get(op).copied().unwrap_or(0)
    }
}

impl Drop for FakeDaemon {
    fn drop(&mut self) {
        self.stop();
    }
}

fn serve_daemon(inner: Arc<DaemonInner>, stream: UnixStream) {
    let peer = Arc::new(Peer { writer: Mutex::new(stream.try_clone().unwrap()) });
    let mut reader = stream;
    let mut sid: Option<SessionId> = None;
    while let Ok(Some(frame)) = read_frame(&mut reader) {
        let Ok(req) = frame.decode::<DaemonRequest>() else {
            peer.send(Flags::REPLY, frame.req_id, &DaemonResponse::Error(WireError::bad_request("undecodable")));
            continue;
        };
        match req {
            DaemonRequest::Hello(h) => {
                let mut st = inner.state.lock();
                st.hellos += 1;
                if st.hello_silent {
                    continue;
                }
                let refusal = h.check_version().and_then(|_| h.check_schema(&st.schema)).err().or_else(|| st.hello_error.clone());
                if let Some(e) = refusal {
                    drop(st);
                    peer.send(Flags::REPLY, frame.req_id, &DaemonResponse::Error(e));
                    break;
                }
                let id = SessionId(st.next_session);
                st.next_session += 1;
                st.sessions.insert(id, peer.clone());
                sid = Some(id);
                let reply = DaemonResponse::Hello(HelloReply {
                    proto_major: kvpool_proto::PROTO_MAJOR,
                    proto_minor: kvpool_proto::PROTO_MINOR,
                    server: ServerKind::Daemon,
                    server_name: "fake-daemon".into(),
                    node: st.node.clone(),
                    session: id,
                    pool: Some(st.pool_info()),
                    limits: Limits::default(),
                    active: false,
                });
                let fds: Vec<RawFd> = if h.want_pool_fds && h.role == Role::Worker { st.fds.iter().map(|f| f.as_raw_fd()).collect() } else { Vec::new() };
                let w = peer.writer.lock();
                let _ = send_frame_with_fds(&w, Flags::REPLY, frame.req_id, &reply, &fds);
            }
            DaemonRequest::Batch(b) => {
                let Some(id) = sid else {
                    peer.send(Flags::REPLY, frame.req_id, &DaemonResponse::Error(WireError::bad_request("hello first")));
                    continue;
                };
                let (reply, delay) = {
                    let mut st = inner.state.lock();
                    st.batches += 1;
                    let results = match b.epoch {
                        Some(e) if e != st.epoch => b.ops.iter().map(|_| OpResult::Error(WireError::EpochChanged { current: st.epoch })).collect(),
                        _ => b.ops.into_iter().map(|op| st.exec(id, op)).collect(),
                    };
                    (DaemonResponse::Batch(BatchReply { results }), st.reply_delay)
                };
                if delay.is_zero() {
                    peer.send(Flags::REPLY, frame.req_id, &reply);
                } else {
                    let p = peer.clone();
                    std::thread::spawn(move || {
                        std::thread::sleep(delay);
                        p.send(Flags::REPLY, frame.req_id, &reply);
                    });
                }
            }
            DaemonRequest::Ping => peer.send(Flags::REPLY, frame.req_id, &DaemonResponse::Pong),
            _ => peer.send(Flags::REPLY, frame.req_id, &DaemonResponse::Error(WireError::bad_request("not supported by the fake"))),
        }
    }
    if let Some(id) = sid {
        let mut st = inner.state.lock();
        // A connection replaced by `restart` must not touch the new state.
        if st.sessions.get(&id).is_some_and(|p| Arc::ptr_eq(p, &peer)) {
            st.sessions.remove(&id);
        }
        st.leases.retain(|(s, _), _| *s != id);
        st.reservations.retain(|(s, _), _| *s != id);
    }
}

// ---- router ------------------------------------------------------------

/// How the fake router answers `route`.
#[derive(Clone, Debug)]
pub enum RouteBehavior {
    /// `routed` to `replica` after `after`.
    Route { replica: String, node: String, after: Duration },
    /// `held { until_ms }` at once, then `routed` after `after`.
    Hold { until_ms: u32, replica: String, after: Duration },
    Error(WireError),
    /// Never answers.
    Silent,
}

pub struct RouterState {
    pub behavior: RouteBehavior,
    pub routes: Vec<RouteRequest>,
    pub lookups: Vec<LookupRequest>,
    pub started: Vec<String>,
    pub finished: Vec<(String, Outcome)>,
    pub pings: u64,
    pub hellos: u64,
    /// Hello and ping not answered (the endpoint looks down to probes).
    pub mute: bool,
    peers: Vec<Writer>,
    kill: Vec<Box<dyn Fn() + Send>>,
}

struct RouterInner {
    state: Mutex<RouterState>,
    stop: AtomicBool,
}

/// A fake router frontend port (Unix socket or TCP).
pub struct FakeRouter {
    inner: Arc<RouterInner>,
    endpoint: String,
    unix: Option<PathBuf>,
    tcp: Option<String>,
    accept: Mutex<Option<JoinHandle<()>>>,
}

/// Reading half, writing half and a shutdown hook of one accepted connection.
type Accepted = (Box<dyn std::io::Read + Send>, Box<dyn std::io::Write + Send>, Box<dyn Fn() + Send>);
type Writer = Arc<Mutex<Box<dyn std::io::Write + Send>>>;

trait Listener: Send + 'static {
    fn accept_one(&self) -> std::io::Result<Accepted>;
}

impl Listener for UnixListener {
    fn accept_one(&self) -> std::io::Result<Accepted> {
        let (s, _) = self.accept()?;
        s.set_nonblocking(false)?;
        let w = s.try_clone()?;
        let k = s.try_clone()?;
        Ok((Box::new(s), Box::new(w), Box::new(move || drop(k.shutdown(std::net::Shutdown::Both)))))
    }
}

impl Listener for TcpListener {
    fn accept_one(&self) -> std::io::Result<Accepted> {
        let (s, _): (TcpStream, _) = self.accept()?;
        s.set_nonblocking(false)?;
        let _ = s.set_nodelay(true);
        let w = s.try_clone()?;
        let k = s.try_clone()?;
        Ok((Box::new(s), Box::new(w), Box::new(move || drop(k.shutdown(std::net::Shutdown::Both)))))
    }
}

impl FakeRouter {
    fn new_state(behavior: RouteBehavior) -> RouterState {
        RouterState { behavior, routes: Vec::new(), lookups: Vec::new(), started: Vec::new(), finished: Vec::new(), pings: 0, hellos: 0, mute: false, peers: Vec::new(), kill: Vec::new() }
    }

    /// Listens on a Unix socket at `path`.
    pub fn start_unix(path: impl AsRef<Path>, behavior: RouteBehavior) -> Self {
        reserve_descriptors();
        let path = path.as_ref().to_path_buf();
        let r = FakeRouter {
            inner: Arc::new(RouterInner { state: Mutex::new(Self::new_state(behavior)), stop: AtomicBool::new(false) }),
            endpoint: path.display().to_string(),
            unix: Some(path),
            tcp: None,
            accept: Mutex::new(None),
        };
        r.listen();
        r
    }

    /// Listens on TCP at `127.0.0.1:<free port>`.
    pub fn start_tcp(behavior: RouteBehavior) -> Self {
        reserve_descriptors();
        let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let addr = format!("127.0.0.1:{port}");
        let r = FakeRouter {
            inner: Arc::new(RouterInner { state: Mutex::new(Self::new_state(behavior)), stop: AtomicBool::new(false) }),
            endpoint: addr.clone(),
            unix: None,
            tcp: Some(addr),
            accept: Mutex::new(None),
        };
        r.listen();
        r
    }

    /// The endpoint string for `RouterConfig` (`/path` or `host:port`).
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    pub fn state(&self) -> MutexGuard<'_, RouterState> {
        self.inner.state.lock()
    }

    fn listen(&self) {
        let listener: Box<dyn Listener> = if let Some(p) = &self.unix {
            let _ = std::fs::remove_file(p);
            let l = UnixListener::bind(p).expect("bind fake router socket");
            l.set_nonblocking(true).unwrap();
            Box::new(l)
        } else {
            let l = TcpListener::bind(self.tcp.as_ref().unwrap()).expect("bind fake router port");
            l.set_nonblocking(true).unwrap();
            Box::new(l)
        };
        self.inner.stop.store(false, Ordering::SeqCst);
        let inner = self.inner.clone();
        let t = std::thread::spawn(move || {
            while !inner.stop.load(Ordering::SeqCst) {
                match listener.accept_one() {
                    Ok((r, w, k)) => {
                        let w = Arc::new(Mutex::new(w));
                        {
                            let mut st = inner.state.lock();
                            st.peers.push(w.clone());
                            st.kill.push(k);
                        }
                        let inner = inner.clone();
                        std::thread::spawn(move || serve_router(inner, r, w));
                    }
                    Err(e) if e.kind() == ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(2)),
                    Err(_) => break,
                }
            }
        });
        *self.accept.lock() = Some(t);
    }

    /// Stops listening and drops every connection (the endpoint is down).
    pub fn stop(&self) {
        self.inner.stop.store(true, Ordering::SeqCst);
        if let Some(t) = self.accept.lock().take() {
            let _ = t.join();
        }
        if let Some(p) = &self.unix {
            let _ = std::fs::remove_file(p);
        }
        let kills: Vec<Box<dyn Fn() + Send>> = std::mem::take(&mut self.state().kill);
        for k in kills {
            k();
        }
        self.state().peers.clear();
    }

    pub fn resume(&self) {
        if self.accept.lock().is_none() {
            self.listen();
        }
    }
}

impl Drop for FakeRouter {
    fn drop(&mut self) {
        self.stop();
    }
}

fn routed(req: &RouteRequest, replica: &str, node: &str, held_ms: u32) -> FrontResponse {
    let keys = match &req.input {
        RouteInput::Tokens { tokens } => Some(KeyList(vec![BlockKey(tokens.0.len() as u128 + 1)])),
        RouteInput::Keys { .. } => None,
    };
    FrontResponse::Routed(Routed {
        id: req.id.clone(),
        replica: RoutedReplica {
            name: ReplicaName::new(replica).unwrap(),
            node: node.into(),
            generation: ReplicaGeneration(1),
            attrs: BTreeMap::from([("dynamo.instance_id".to_string(), format!("{replica}-id"))]),
        },
        cached: CachedTokens { gpu: 64, host: 128, disk: 0, remote: 0 },
        prompt_tokens: req.prompt_tokens,
        held_ms,
        est_ttft_ms: 12.5,
        keys,
        gathering: false,
    })
}

/// A lookup answer: `replica` reuses half the prompt.
fn looked_up(req: &LookupRequest, replica: &str) -> FrontResponse {
    let prompt = match (&req.input, req.prompt_tokens) {
        (RouteInput::Tokens { tokens }, 0) => tokens.0.len() as u32,
        (_, p) => p,
    };
    let hit = prompt / 2;
    FrontResponse::Lookup(LookupReply {
        prompt_tokens: prompt,
        hit_tokens: hit,
        replicas: vec![ReplicaLookup {
            name: ReplicaName::new(replica).unwrap(),
            attached: true,
            hit_tokens: hit,
            gpu_tokens: 0,
            queued_tokens: 1000,
            inflight: 2,
            waiting: 1,
            prefilling: 1,
            decoding: 3,
            decoding_kv_tokens: 4096,
            kv_usage: 0.5,
        }],
    })
}

fn serve_router(inner: Arc<RouterInner>, mut r: Box<dyn std::io::Read + Send>, w: Writer) {
    let send = |w: &Writer, flags: Flags, req_id: u64, msg: &FrontResponse| {
        let mut g = w.lock();
        let _ = write_frame(&mut *g, flags, req_id, msg);
    };
    while let Ok(Some(frame)) = read_frame(&mut r) {
        let Ok(req) = frame.decode::<FrontRequest>() else { continue };
        let id = frame.req_id;
        match req {
            FrontRequest::Hello(_) => {
                let mut st = inner.state.lock();
                st.hellos += 1;
                if st.mute {
                    continue;
                }
                drop(st);
                let reply = FrontResponse::Hello(HelloReply {
                    proto_major: kvpool_proto::PROTO_MAJOR,
                    proto_minor: kvpool_proto::PROTO_MINOR,
                    server: ServerKind::Router,
                    server_name: "fake-router".into(),
                    node: String::new(),
                    session: SessionId(1),
                    pool: None,
                    limits: Limits::default(),
                    active: true,
                });
                send(&w, Flags::REPLY, id, &reply);
            }
            FrontRequest::Ping => {
                let mut st = inner.state.lock();
                st.pings += 1;
                if !st.mute {
                    drop(st);
                    send(&w, Flags::REPLY, id, &FrontResponse::Pong);
                }
            }
            FrontRequest::Route(req) => {
                let behavior = {
                    let mut st = inner.state.lock();
                    st.routes.push(req.clone());
                    st.behavior.clone()
                };
                let w = w.clone();
                std::thread::spawn(move || match behavior {
                    RouteBehavior::Route { replica, node, after } => {
                        std::thread::sleep(after);
                        send(&w, Flags::REPLY, id, &routed(&req, &replica, &node, 0));
                    }
                    RouteBehavior::Hold { until_ms, replica, after } => {
                        let t = Instant::now();
                        send(&w, Flags::REPLY | Flags::MORE, id, &FrontResponse::Held(Held { id: req.id.clone(), until_ms }));
                        std::thread::sleep(after);
                        send(&w, Flags::REPLY, id, &routed(&req, &replica, "n1", t.elapsed().as_millis() as u32));
                    }
                    RouteBehavior::Error(e) => send(&w, Flags::REPLY, id, &FrontResponse::Error(e)),
                    RouteBehavior::Silent => {}
                });
            }
            FrontRequest::Started { id: rid } => {
                inner.state.lock().started.push(rid);
                send(&w, Flags::REPLY, id, &FrontResponse::Ok);
            }
            FrontRequest::Finished { id: rid, outcome } => {
                inner.state.lock().finished.push((rid, outcome));
                send(&w, Flags::REPLY, id, &FrontResponse::Ok);
            }
            FrontRequest::Lookup(req) => {
                let behavior = {
                    let mut st = inner.state.lock();
                    st.lookups.push(req.clone());
                    st.behavior.clone()
                };
                let w = w.clone();
                std::thread::spawn(move || match behavior {
                    RouteBehavior::Route { replica, after, .. } | RouteBehavior::Hold { replica, after, .. } => {
                        std::thread::sleep(after);
                        send(&w, Flags::REPLY, id, &looked_up(&req, &replica));
                    }
                    RouteBehavior::Error(e) => send(&w, Flags::REPLY, id, &FrontResponse::Error(e)),
                    RouteBehavior::Silent => {}
                });
            }
            FrontRequest::Stats => send(&w, Flags::REPLY, id, &FrontResponse::Stats(Default::default())),
        }
    }
}

/// Grows this process's descriptor table once, up front. Growing it later,
/// while many threads run, waits for an RCU grace period inside `socket(2)`
/// and friends (hundreds of ms on a busy host), which would distort the
/// timing of tests that open many descriptors in parallel.
pub fn reserve_descriptors() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let mut lim = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
        // SAFETY: getrlimit into a valid struct; dup2/close on descriptors
        // this function owns.
        unsafe {
            libc::getrlimit(libc::RLIMIT_NOFILE, &mut lim);
            let high = (lim.rlim_cur.min(4096) as i32) - 1;
            if high > 64 && libc::dup2(0, high) == high {
                libc::close(high);
            }
        }
    });
}

/// Polls `cond` every millisecond until it holds or `timeout` passes.
pub fn wait_until(timeout: Duration, mut cond: impl FnMut() -> bool) -> bool {
    let until = Instant::now() + timeout;
    loop {
        if cond() {
            return true;
        }
        if Instant::now() >= until {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}
