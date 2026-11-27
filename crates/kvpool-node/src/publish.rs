//! Subscription publisher (package C2): streams directory snapshots and
//! deltas of this node per shard to routers and peer daemons, consuming the
//! index's flips, and forwards telemetry (`replicas`, `replica_load`,
//! `gpu_events`, `node_stats`) to subscribers that ask for it.
//!
//! One publisher thread owns every subscription's state; `subscribe`,
//! `resync` and `unsubscribe` only queue commands for it, and the index's
//! flip notifier only sets a dirty bit, so no caller ever waits on the
//! publisher and the publisher calls the index and the sinks without
//! holding a lock.
//!
//! Per shard the publisher keeps the sequence it has consumed up to, and per
//! subscriber shard the sequence the subscriber is at. A snapshot is taken
//! right after draining the shard's flips, so its sequence is at or beyond
//! the consumed one; the next delta is then sent with `base_seq` rewritten
//! to the subscriber's sequence (deltas carry final states, so the overlap
//! is harmless) or skipped when it is already covered. A subscriber whose
//! connection backlog exceeds `subscriber_backlog` gets no more deltas; once
//! it drains, each shard that missed one is reset (`dir_reset{backlog}`)
//! and re-snapshotted, without closing the connection. Snapshots are sent
//! one whole shard at a time, and only while the subscriber's backlog is
//! under the bound, so the initial sync is streamed shard by shard.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crossbeam_channel::{Receiver, RecvTimeoutError, Sender};
use parking_lot::Mutex;
use tracing::debug;

use kvpool_core::index::{Flip, ShardSnapshot};
use kvpool_core::{BlockKey, KeyList, SessionId, SHARDS};
use kvpool_proto::stream::{DirDelta, DirReset, DirSnapshot, Heartbeat, NodeStats, ResetReason, Subscribe};
use kvpool_proto::{DaemonResponse, WireError};

use crate::iface::{LocalPool, NetStats, StreamSink, SubscriptionId};
use crate::net::stats::Histogram;

/// Keys per `dir_snapshot` chunk.
const CHUNK_KEYS: usize = 16 * 1024;
/// Flips taken from the index per call.
const TAKE_FLIPS: usize = 4096;

pub(crate) type NetStatsFn = Box<dyn Fn() -> NetStats + Send + Sync>;

#[derive(Default)]
pub(crate) struct PubStats {
    pub flips: AtomicU64,
    /// Indexed by `reset_index`.
    pub resets: [AtomicU64; 3],
    pub snapshot_lock: Option<Histogram>,
}

fn reset_index(r: ResetReason) -> usize {
    match r {
        ResetReason::Backlog => 0,
        ResetReason::Requested => 1,
        ResetReason::Overflow => 2,
    }
}

pub(crate) const RESET_REASONS: [&str; 3] = ["backlog", "requested", "overflow"];

enum Cmd {
    Wake,
    Add(Box<NewSub>),
    Remove(u64),
    Resync(u64, u16),
}

struct NewSub {
    id: u64,
    sink: Arc<dyn StreamSink>,
    directory: bool,
    telemetry: bool,
    shards: Vec<u16>,
}

struct Meta {
    session: SessionId,
    directory: bool,
    shards: Vec<u16>,
    telemetry_stop: Option<Arc<AtomicBool>>,
}

pub struct Publisher {
    local: Arc<dyn LocalPool>,
    backlog: usize,
    tx: Sender<Cmd>,
    rx: Mutex<Option<Receiver<Cmd>>>,
    dirty: AtomicU64,
    woken: AtomicBool,
    next_id: AtomicU64,
    meta: Mutex<HashMap<u64, Meta>>,
    pub(crate) stats: PubStats,
    net_stats: NetStatsFn,
    stop: AtomicBool,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl Publisher {
    pub(crate) fn new(local: Arc<dyn LocalPool>, backlog: usize, net_stats: NetStatsFn) -> Arc<Publisher> {
        let (tx, rx) = crossbeam_channel::unbounded();
        Arc::new(Publisher {
            local,
            backlog: backlog.max(1),
            tx,
            rx: Mutex::new(Some(rx)),
            dirty: AtomicU64::new(u64::MAX),
            woken: AtomicBool::new(false),
            next_id: AtomicU64::new(1),
            meta: Mutex::new(HashMap::new()),
            stats: PubStats { snapshot_lock: Some(Histogram::latency()), ..Default::default() },
            net_stats,
            stop: AtomicBool::new(false),
            thread: Mutex::new(None),
        })
    }

    /// Installs the index's flip notifier and starts the publisher thread.
    pub(crate) fn start(self: &Arc<Self>) -> anyhow::Result<()> {
        let weak = Arc::downgrade(self);
        self.local.index().set_flip_notifier(Box::new(move |shard| {
            if let Some(p) = weak.upgrade() {
                p.notify(shard);
            }
        }));
        let rx = self.rx.lock().take().expect("publisher started twice");
        let me = self.clone();
        let h = std::thread::Builder::new().name("kvpool-publish".into()).spawn(move || Run::new(me, rx).run())?;
        *self.thread.lock() = Some(h);
        Ok(())
    }

    fn notify(&self, shard: u16) {
        self.dirty.fetch_or(1u64 << (shard % SHARDS), Ordering::AcqRel);
        if !self.woken.swap(true, Ordering::AcqRel) {
            let _ = self.tx.send(Cmd::Wake);
        }
    }

    pub fn subscribers(&self) -> usize {
        self.meta.lock().len()
    }

    pub(crate) fn subscribe(&self, session: SessionId, sub: Subscribe, sink: Arc<dyn StreamSink>) -> Result<SubscriptionId, WireError> {
        let shards = match &sub.shards {
            None => (0..SHARDS).collect::<Vec<u16>>(),
            Some(list) => {
                if let Some(bad) = list.iter().find(|&&s| s >= SHARDS) {
                    return Err(WireError::bad_request(format!("shard {bad} out of range")));
                }
                let mut v = list.clone();
                v.sort_unstable();
                v.dedup();
                v
            }
        };
        if self.stop.load(Ordering::Acquire) {
            return Err(WireError::Unsupported { what: "subscriptions after shutdown".into() });
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let telemetry_stop = sub.telemetry.then(|| self.spawn_telemetry(id, &sub.subscriber, sink.clone())).transpose().map_err(|e| WireError::internal(format!("telemetry forwarder: {e}")))?;
        self.meta.lock().insert(id, Meta { session, directory: sub.directory, shards: shards.clone(), telemetry_stop });
        debug!(subscriber = sub.subscriber, id, directory = sub.directory, telemetry = sub.telemetry, "subscription started");
        let _ = self.tx.send(Cmd::Add(Box::new(NewSub { id, sink, directory: sub.directory, telemetry: sub.telemetry, shards })));
        Ok(SubscriptionId(id))
    }

    pub(crate) fn resync(&self, id: SubscriptionId, shard: u16) -> Result<(), WireError> {
        match self.meta.lock().get(&id.0) {
            None => return Err(WireError::Gone),
            Some(m) if !m.directory || m.shards.binary_search(&shard).is_err() => {
                return Err(WireError::bad_request(format!("shard {shard} is not part of the subscription")));
            }
            Some(_) => {}
        }
        let _ = self.tx.send(Cmd::Resync(id.0, shard));
        Ok(())
    }

    pub(crate) fn unsubscribe(&self, id: SubscriptionId) {
        if let Some(m) = self.meta.lock().remove(&id.0) {
            if let Some(stop) = m.telemetry_stop {
                stop.store(true, Ordering::Release);
            }
            let _ = self.tx.send(Cmd::Remove(id.0));
        }
    }

    pub(crate) fn close_session(&self, session: SessionId) {
        let ids: Vec<u64> = self.meta.lock().iter().filter(|(_, m)| m.session == session).map(|(&id, _)| id).collect();
        for id in ids {
            self.unsubscribe(SubscriptionId(id));
        }
    }

    pub(crate) fn shutdown(&self) {
        self.stop.store(true, Ordering::Release);
        let ids: Vec<u64> = self.meta.lock().keys().copied().collect();
        for id in ids {
            self.unsubscribe(SubscriptionId(id));
        }
        let _ = self.tx.send(Cmd::Wake);
        if let Some(h) = self.thread.lock().take() {
            crate::net::join(h);
        }
    }

    /// Forwards the telemetry source's frames to one sink: the replica set
    /// first, then every frame in order, until the sink closes or the
    /// subscription ends.
    fn spawn_telemetry(&self, id: u64, subscriber: &str, sink: Arc<dyn StreamSink>) -> anyhow::Result<Arc<AtomicBool>> {
        let stop = Arc::new(AtomicBool::new(false));
        let telemetry = self.local.telemetry();
        let rx = telemetry.watch();
        let flag = stop.clone();
        let name = subscriber.to_string();
        std::thread::Builder::new().name(format!("kvpool-telemetry-{id}")).spawn(move || {
            if sink.send(DaemonResponse::Replicas(telemetry.replicas())).is_err() {
                return;
            }
            while !flag.load(Ordering::Acquire) {
                match rx.recv_timeout(Duration::from_millis(200)) {
                    Ok(frame) => {
                        if sink.send(frame).is_err() {
                            break;
                        }
                    }
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            }
            debug!(subscriber = name, "telemetry forwarding ended");
        })?;
        Ok(stop)
    }
}

#[derive(Clone, Copy, Default)]
struct SubShard {
    /// Sequence the subscriber is at (last snapshot or delta sent).
    sent: u64,
    /// Deltas flow to this shard.
    synced: bool,
    /// A snapshot is owed, preceded by `dir_reset` when a reason is set.
    need: Option<Option<ResetReason>>,
    first_done: bool,
}

struct Sub {
    sink: Arc<dyn StreamSink>,
    directory: bool,
    telemetry: bool,
    shards: Vec<u16>,
    state: Vec<SubShard>,
    initial_left: usize,
    done_sent: bool,
    lagging: bool,
    closed: bool,
}

impl Sub {
    fn covers(&self, shard: u16) -> bool {
        self.directory && self.shards.binary_search(&shard).is_ok()
    }

    fn send(&mut self, frame: DaemonResponse) {
        if !self.closed && self.sink.send(frame).is_err() {
            self.closed = true;
        }
    }
}

struct Run {
    p: Arc<Publisher>,
    rx: Receiver<Cmd>,
    consumed: Vec<u64>,
    subs: BTreeMap<u64, Sub>,
    next_beat: Instant,
    flips: Vec<Flip>,
}

impl Run {
    fn new(p: Arc<Publisher>, rx: Receiver<Cmd>) -> Run {
        Run { p, rx, consumed: vec![0; SHARDS as usize], subs: BTreeMap::new(), next_beat: Instant::now() + Duration::from_secs(1), flips: Vec::new() }
    }

    fn run(mut self) {
        loop {
            let owed = self.subs.values().any(|s| s.state.iter().any(|st| st.need.is_some()));
            let timeout = if owed { Duration::from_millis(5) } else { self.next_beat.saturating_duration_since(Instant::now()) };
            match self.rx.recv_timeout(timeout) {
                Ok(cmd) => {
                    self.apply(cmd);
                    while let Ok(cmd) = self.rx.try_recv() {
                        self.apply(cmd);
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
            if self.p.stop.load(Ordering::Acquire) {
                break;
            }
            self.round();
        }
    }

    fn apply(&mut self, cmd: Cmd) {
        match cmd {
            Cmd::Wake => self.p.woken.store(false, Ordering::Release),
            Cmd::Add(n) => {
                let mut state = vec![SubShard::default(); SHARDS as usize];
                if n.directory {
                    for &s in &n.shards {
                        state[s as usize].need = Some(None);
                    }
                }
                let initial_left = if n.directory { n.shards.len() } else { 0 };
                self.subs.insert(n.id, Sub { sink: n.sink, directory: n.directory, telemetry: n.telemetry, shards: n.shards, state, initial_left, done_sent: !n.directory, lagging: false, closed: false });
            }
            Cmd::Remove(id) => {
                self.subs.remove(&id);
            }
            Cmd::Resync(id, shard) => {
                if let Some(s) = self.subs.get_mut(&id) {
                    if s.covers(shard) {
                        let st = &mut s.state[shard as usize];
                        st.synced = false;
                        st.need = Some(Some(ResetReason::Requested));
                    }
                }
            }
        }
    }

    fn round(&mut self) {
        let backlog = self.p.backlog;
        for s in self.subs.values_mut() {
            s.lagging = s.sink.backlog() > backlog;
        }
        let dirty = self.p.dirty.swap(0, Ordering::AcqRel);
        for shard in 0..SHARDS {
            if dirty & (1u64 << shard) != 0 {
                self.consume(shard);
            }
        }
        self.snapshots();
        if Instant::now() >= self.next_beat {
            self.next_beat = Instant::now() + Duration::from_secs(1);
            self.heartbeat();
        }
        self.subs.retain(|_, s| !s.closed);
    }

    /// Takes the shard's buffered flips and fans them out as one delta.
    fn consume(&mut self, shard: u16) {
        let index = self.p.local.index().clone();
        self.flips.clear();
        let mut overflowed = false;
        let mut seq;
        loop {
            let before = self.flips.len();
            let b = index.take_flips(shard, TAKE_FLIPS, &mut self.flips);
            seq = b.seq;
            overflowed |= b.overflowed;
            if self.flips.len() - before < TAKE_FLIPS || self.flips.len() >= 1 << 20 {
                break;
            }
        }
        if self.flips.len() >= 1 << 20 {
            // Leave the rest for the next round without starving others.
            self.p.dirty.fetch_or(1u64 << shard, Ordering::AcqRel);
        }
        self.p.stats.flips.fetch_add(self.flips.len() as u64, Ordering::Relaxed);
        let base = self.consumed[shard as usize];
        self.consumed[shard as usize] = seq.max(base);
        if overflowed {
            for s in self.subs.values_mut().filter(|s| s.covers(shard)) {
                let st = &mut s.state[shard as usize];
                st.synced = false;
                st.need = Some(Some(ResetReason::Overflow));
            }
            return;
        }
        if self.flips.is_empty() || seq <= base {
            return;
        }
        let mut last: HashMap<BlockKey, bool> = HashMap::with_capacity(self.flips.len());
        for f in &self.flips {
            last.insert(f.key, f.present);
        }
        let (mut present, mut absent) = (Vec::new(), Vec::new());
        for (k, p) in last {
            if p {
                present.push(k);
            } else {
                absent.push(k);
            }
        }
        let (present, absent) = (KeyList::new(present), KeyList::new(absent));
        for s in self.subs.values_mut().filter(|s| s.covers(shard)) {
            let st = s.state[shard as usize];
            if !st.synced || seq <= st.sent {
                continue;
            }
            if base > st.sent {
                // Flips between the subscriber's sequence and this delta
                // were never sent to it.
                let st = &mut s.state[shard as usize];
                st.synced = false;
                st.need = Some(Some(ResetReason::Overflow));
                continue;
            }
            if s.lagging {
                let st = &mut s.state[shard as usize];
                st.synced = false;
                st.need = Some(Some(ResetReason::Backlog));
                continue;
            }
            s.send(DaemonResponse::DirDelta(DirDelta { shard, base_seq: st.sent, seq, present: present.clone(), absent: absent.clone() }));
            s.state[shard as usize].sent = seq;
        }
    }

    /// Sends owed snapshots, one whole shard at a time, to subscribers whose
    /// backlog allows it.
    fn snapshots(&mut self) {
        let backlog = self.p.backlog;
        for shard in 0..SHARDS {
            let wants: Vec<u64> = self.subs.iter().filter(|(_, s)| !s.lagging && !s.closed && s.covers(shard) && s.state[shard as usize].need.is_some()).map(|(&id, _)| id).collect();
            if wants.is_empty() {
                continue;
            }
            // Drain first so the snapshot is at or beyond the consumed
            // sequence and the next delta continues it.
            self.consume(shard);
            let snap = self.snapshot(shard);
            for id in wants {
                let Some(s) = self.subs.get_mut(&id) else { continue };
                let Some(reason) = s.state[shard as usize].need else { continue };
                if let Some(r) = reason {
                    self.p.stats.resets[reset_index(r)].fetch_add(1, Ordering::Relaxed);
                    s.send(DaemonResponse::DirReset(DirReset { shard, reason: r }));
                }
                send_snapshot(s, &snap);
                let st = &mut s.state[shard as usize];
                st.need = None;
                st.synced = true;
                st.sent = snap.seq;
                if !st.first_done {
                    st.first_done = true;
                    s.initial_left -= 1;
                }
                if s.initial_left == 0 && !s.done_sent {
                    s.done_sent = true;
                    s.send(DaemonResponse::SnapshotsDone);
                }
                s.lagging = s.sink.backlog() > backlog;
            }
        }
    }

    fn snapshot(&self, shard: u16) -> ShardSnapshot {
        let t = Instant::now();
        let snap = self.p.local.index().shard_snapshot(shard);
        if let Some(h) = &self.p.stats.snapshot_lock {
            h.observe(t.elapsed());
        }
        snap
    }

    fn heartbeat(&mut self) {
        if self.subs.is_empty() {
            return;
        }
        let at_ms = unix_ms();
        let node = self.p.local.node_name().to_string();
        let epoch = self.p.local.epoch();
        let stats = self.subs.values().any(|s| s.telemetry && !s.closed).then(|| self.node_stats(at_ms));
        for s in self.subs.values_mut() {
            let seqs = if s.directory { s.shards.iter().map(|&sh| s.state[sh as usize].sent).collect() } else { Vec::new() };
            s.send(DaemonResponse::Heartbeat(Heartbeat { node: node.clone(), epoch, at_ms, seqs }));
        }
        if let Some(stats) = stats {
            for s in self.subs.values_mut().filter(|s| s.telemetry) {
                s.send(DaemonResponse::NodeStats(stats.clone()));
            }
        }
    }

    fn node_stats(&self, at_ms: u64) -> NodeStats {
        let mut s = self.p.local.telemetry().node_stats();
        let net = (self.p.net_stats)();
        if s.node.is_empty() {
            s.node = self.p.local.node_name().to_string();
        }
        s.epoch = self.p.local.epoch();
        if s.at_ms == 0 {
            s.at_ms = at_ms;
        }
        s.rdma_pull = net.pull;
        s.rdma_granted_bytes = net.granted_bytes;
        s.rdma_read_bytes = net.read_bytes;
        s.rails_up = net.rails_up;
        s.rails_total = net.rails_total;
        s
    }
}

fn send_snapshot(s: &mut Sub, snap: &ShardSnapshot) {
    let mut chunks = snap.keys.chunks(CHUNK_KEYS).peekable();
    if chunks.peek().is_none() {
        s.send(DaemonResponse::DirSnapshot(DirSnapshot { shard: snap.shard, seq: snap.seq, keys: KeyList::new(Vec::new()), last: true }));
        return;
    }
    while let Some(c) = chunks.next() {
        let last = chunks.peek().is_none();
        s.send(DaemonResponse::DirSnapshot(DirSnapshot { shard: snap.shard, seq: snap.seq, keys: KeyList::new(c.to_vec()), last }));
    }
}

pub(crate) fn unix_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}
