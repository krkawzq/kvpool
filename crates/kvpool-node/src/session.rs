//! Connection sessions (package C1): the per-connection outbox every reply,
//! stream frame and event goes through, the session's client-side state
//! (notify leases, open reservations, subscriptions), and the waiter table
//! that turns finished fills into `lease_update` and `query_ready` events.
//!
//! The outbox never blocks: frames are encoded by the sender and queued for
//! the connection's writer thread, so the index, the network plane and the
//! fill completions can push events without waiting on a slow client.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use crossbeam_channel::{unbounded, Receiver, Sender};
use kvpool_core::{BlockKey, ClassId, LeaseId, NowMs, ReservationId, SessionId, SHARDS};
use kvpool_proto::frame::encode_frame;
use kvpool_proto::hello::Role;
use kvpool_proto::session::SessionEvent;
use kvpool_proto::{DaemonResponse, Flags};
use parking_lot::Mutex;

use crate::iface::{SinkClosed, StreamSink, SubscriptionId};

pub enum Out {
    Frame(Vec<u8>),
    /// Flush what is queued, then close the connection.
    Close,
}

/// Frames queued for one connection.
pub struct Outbox {
    tx: Sender<Out>,
    closed: AtomicBool,
    queued: AtomicUsize,
}

impl Outbox {
    pub fn new() -> (Arc<Outbox>, Receiver<Out>) {
        let (tx, rx) = unbounded();
        (Arc::new(Outbox { tx, closed: AtomicBool::new(false), queued: AtomicUsize::new(0) }), rx)
    }

    pub fn send(&self, flags: Flags, req_id: u64, msg: &DaemonResponse) -> Result<(), SinkClosed> {
        if self.closed.load(Ordering::Acquire) {
            return Err(SinkClosed);
        }
        let bytes = encode_frame(flags, req_id, msg).map_err(|_| SinkClosed)?;
        self.queued.fetch_add(1, Ordering::AcqRel);
        self.tx.send(Out::Frame(bytes)).map_err(|_| SinkClosed)
    }

    pub fn reply(&self, req_id: u64, msg: &DaemonResponse) -> Result<(), SinkClosed> {
        self.send(Flags::REPLY, req_id, msg)
    }

    pub fn event(&self, ev: SessionEvent) -> Result<(), SinkClosed> {
        self.send(Flags::EVENT, 0, &DaemonResponse::Event(ev))
    }

    /// The writer took a frame off the queue.
    pub fn written(&self) {
        self.queued.fetch_sub(1, Ordering::AcqRel);
    }

    pub fn backlog(&self) -> usize {
        self.queued.load(Ordering::Acquire)
    }

    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// No more frames are accepted; the writer drains and exits.
    pub fn close(&self) {
        if !self.closed.swap(true, Ordering::AcqRel) {
            let _ = self.tx.send(Out::Close);
        }
    }
}

/// A subscription stream: frames on one `req_id` with `REPLY | MORE`.
pub struct ConnSink {
    pub out: Arc<Outbox>,
    pub req_id: u64,
}

impl StreamSink for ConnSink {
    fn send(&self, frame: DaemonResponse) -> Result<(), SinkClosed> {
        self.out.send(Flags::REPLY | Flags::MORE, self.req_id, &frame)
    }

    fn backlog(&self) -> usize {
        self.out.backlog()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transport {
    Unix,
    Tcp,
}

/// A `notify` lease being watched for changes.
pub struct LeaseWatch {
    /// The keys the lease pinned, in order.
    pub keys: Vec<BlockKey>,
    /// `(ready, pending)` last reported to the client.
    pub last: Mutex<(u32, u32)>,
    pub gate: EvalGate,
}

pub struct Reservation {
    pub class: ClassId,
    pub keys: Vec<BlockKey>,
}

#[derive(Default)]
pub struct State {
    /// Leases watched for pending keys becoming ready.
    pub leases: HashMap<LeaseId, Arc<LeaseWatch>>,
    /// Every live lease acquired with `notify`: its loss (expiry) is pushed
    /// as `lease_lost` whether or not keys are still pending.
    pub notify_leases: HashSet<LeaseId>,
    pub reservations: HashMap<ReservationId, Reservation>,
    pub subscriptions: Vec<SubscriptionId>,
    /// The replica this session registered (its registration may have been
    /// superseded since).
    pub replica: Option<kvpool_core::ReplicaName>,
    /// `req_id`s of requests not answered yet (streams stay forever).
    pub outstanding: HashSet<u64>,
}

pub struct Session {
    pub id: SessionId,
    pub role: Role,
    pub client_name: String,
    pub numa: Option<u16>,
    pub transport: Transport,
    pub out: Arc<Outbox>,
    pub state: Mutex<State>,
}

impl Session {
    pub fn new(id: SessionId, role: Role, client_name: String, numa: Option<u16>, transport: Transport, out: Arc<Outbox>) -> Self {
        Session { id, role, client_name, numa, transport, out, state: Mutex::new(State::default()) }
    }

    pub fn lease_watch(&self, lease: LeaseId) -> Option<Arc<LeaseWatch>> {
        self.state.lock().leases.get(&lease).cloned()
    }
}

/// Serialises evaluations of one watcher without holding a lock while it
/// runs: concurrent triggers mark it dirty and the running evaluator loops.
#[derive(Default)]
pub struct EvalGate {
    running: AtomicBool,
    dirty: AtomicBool,
}

impl EvalGate {
    /// Runs `f` until no trigger arrived during the last run. `f` returns
    /// false when the watcher is finished (no further runs).
    pub fn run(&self, mut f: impl FnMut() -> bool) {
        self.dirty.store(true, Ordering::Release);
        loop {
            if self.running.swap(true, Ordering::AcqRel) {
                return;
            }
            let mut alive = true;
            while alive && self.dirty.swap(false, Ordering::AcqRel) {
                alive = f();
            }
            self.running.store(false, Ordering::Release);
            if !alive || !self.dirty.load(Ordering::Acquire) {
                return;
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WaitId {
    Lease(SessionId, LeaseId),
    Query(u64),
}

/// A `query` with `notify` waiting for its pending fills.
pub struct QueryWait {
    pub session: SessionId,
    pub notify: u64,
    /// The queried keys up to the end of the pending run.
    pub keys: Vec<BlockKey>,
    pub deadline: NowMs,
    pub gate: EvalGate,
    pub fired: AtomicBool,
}

/// Which watchers wait on which keys, sharded like the index.
pub struct Waiters {
    shards: Vec<Mutex<HashMap<BlockKey, Vec<WaitId>>>>,
    queries: Mutex<HashMap<u64, Arc<QueryWait>>>,
    next_query: AtomicU64,
}

impl Default for Waiters {
    fn default() -> Self {
        Waiters { shards: (0..SHARDS).map(|_| Mutex::new(HashMap::new())).collect(), queries: Mutex::new(HashMap::new()), next_query: AtomicU64::new(1) }
    }
}

impl Waiters {
    pub fn add(&self, id: WaitId, keys: &[BlockKey]) {
        for &k in keys {
            let mut s = self.shards[k.shard() as usize].lock();
            let v = s.entry(k).or_default();
            if !v.contains(&id) {
                v.push(id);
            }
        }
    }

    pub fn remove(&self, id: WaitId, keys: &[BlockKey]) {
        for &k in keys {
            let mut s = self.shards[k.shard() as usize].lock();
            if let Some(v) = s.get_mut(&k) {
                v.retain(|x| *x != id);
                if v.is_empty() {
                    s.remove(&k);
                }
            }
        }
    }

    /// Watchers waiting on any of `keys`.
    pub fn on(&self, keys: &[BlockKey]) -> HashSet<WaitId> {
        let mut out = HashSet::new();
        for &k in keys {
            if let Some(v) = self.shards[k.shard() as usize].lock().get(&k) {
                out.extend(v.iter().copied());
            }
        }
        out
    }

    pub fn add_query(&self, q: QueryWait) -> (u64, Arc<QueryWait>) {
        let id = self.next_query.fetch_add(1, Ordering::Relaxed);
        let q = Arc::new(q);
        self.queries.lock().insert(id, q.clone());
        (id, q)
    }

    pub fn query(&self, id: u64) -> Option<Arc<QueryWait>> {
        self.queries.lock().get(&id).cloned()
    }

    pub fn remove_query(&self, id: u64) -> Option<Arc<QueryWait>> {
        self.queries.lock().remove(&id)
    }

    /// Queries past their deadline, or belonging to `session` if given.
    pub fn queries_matching(&self, f: impl Fn(&QueryWait) -> bool) -> Vec<u64> {
        self.queries.lock().iter().filter(|(_, q)| f(q)).map(|(id, _)| *id).collect()
    }

    pub fn len(&self) -> (usize, usize) {
        (self.shards.iter().map(|s| s.lock().len()).sum(), self.queries.lock().len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_gate_reruns_on_concurrent_triggers_only() {
        let g = Arc::new(EvalGate::default());
        let runs = Arc::new(AtomicUsize::new(0));
        let (g2, r2) = (g.clone(), runs.clone());
        g.run(|| {
            r2.fetch_add(1, Ordering::Relaxed);
            if r2.load(Ordering::Relaxed) == 1 {
                // A trigger while running: the running evaluator loops once more.
                g2.run(|| unreachable!("a nested trigger never runs itself"));
            }
            true
        });
        assert_eq!(runs.load(Ordering::Relaxed), 2);
        g.run(|| false);
        let mut n = 0;
        g.run(|| {
            n += 1;
            true
        });
        assert_eq!(n, 1);
    }

    #[test]
    fn waiters_index_by_key() {
        let w = Waiters::default();
        let a = WaitId::Lease(SessionId(1), LeaseId(1));
        let b = WaitId::Query(7);
        w.add(a, &[BlockKey(1), BlockKey(2)]);
        w.add(b, &[BlockKey(2)]);
        assert_eq!(w.on(&[BlockKey(2)]).len(), 2);
        w.remove(a, &[BlockKey(1), BlockKey(2)]);
        assert_eq!(w.on(&[BlockKey(1), BlockKey(2)]), HashSet::from([b]));
        w.remove(b, &[BlockKey(2)]);
        assert_eq!(w.len().0, 0);
    }

    #[test]
    fn closed_outbox_refuses_frames() {
        let (o, rx) = Outbox::new();
        o.reply(1, &DaemonResponse::Pong).unwrap();
        assert_eq!(o.backlog(), 1);
        o.close();
        assert!(o.reply(2, &DaemonResponse::Pong).is_err());
        assert!(matches!(rx.recv(), Ok(Out::Frame(_))));
        assert!(matches!(rx.recv(), Ok(Out::Close)));
    }
}
