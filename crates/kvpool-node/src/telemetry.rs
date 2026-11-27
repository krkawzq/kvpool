//! Replica registry and telemetry (package C1): the
//! [`crate::iface::TelemetrySource`] the subscription publisher forwards to
//! routers, and the transfer meters behind `NodeStats`.
//!
//! A replica is registered by its scheduler session. Registering a name
//! again (from any session) bumps its generation and moves it to the new
//! session; the previous session's registration is void from then on, so its
//! late reports are answered `gone`. A session registers at most one name.
//! When the registering session closes, the replica stays known but
//! `attached = false` until it registers again.
//!
//! Frames are broadcast to watchers in the order the changes happened (one
//! lock orders mutation and broadcast). Each watcher has a bounded queue; a
//! watcher that falls behind loses its oldest frames and is sent a fresh
//! `replicas` frame. A watcher whose watch handle was dropped is forgotten
//! at the next broadcast or watch, however full its queue.

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock, Weak};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crossbeam_channel::{bounded, Receiver, Sender, TrySendError};
use kvpool_core::{GpuEvent, LoadReport, ReplicaGeneration, ReplicaName, ReplicaSpec, SessionId};
use kvpool_proto::stream::{GpuEvents, NodeStats, ReplicaState, Replicas, XferStat};
use kvpool_proto::{DaemonResponse, WireError};
use parking_lot::Mutex;

use crate::iface::{TelemetrySource, TelemetryWatch};

/// Frames a watcher may have queued.
pub const WATCH_BOUND: usize = 4096;

pub fn unix_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

struct Record {
    state: ReplicaState,
    /// Session whose registration is current; `None` while detached.
    session: Option<SessionId>,
    gpu_seq: u64,
}

struct Watcher {
    tx: Sender<DaemonResponse>,
    /// Lets the broadcaster drop the oldest frame when the queue is full
    /// (it also keeps the channel connected after the watch is dropped).
    rx: Receiver<DaemonResponse>,
    /// Gone once the watch handle is dropped.
    alive: Weak<()>,
}

#[derive(Default)]
struct Inner {
    replicas: BTreeMap<ReplicaName, Record>,
    watchers: Vec<Watcher>,
}

type StatsFn = Box<dyn Fn() -> NodeStats + Send + Sync>;

pub struct Telemetry {
    node: String,
    schema_fp: u64,
    inner: Mutex<Inner>,
    stats: OnceLock<StatsFn>,
}

impl Telemetry {
    pub fn new(node: String, schema_fp: u64) -> Self {
        Telemetry { node, schema_fp, inner: Mutex::new(Inner::default()), stats: OnceLock::new() }
    }

    /// Sets the provider of the local `NodeStats` (once).
    pub fn set_stats(&self, f: StatsFn) {
        let _ = self.stats.set(f);
    }

    fn replicas_frame(&self, inner: &Inner) -> Replicas {
        Replicas { node: self.node.clone(), replicas: inner.replicas.values().map(|r| r.state.clone()).collect() }
    }

    fn broadcast(&self, inner: &mut Inner, frame: DaemonResponse) {
        let Inner { replicas, watchers } = inner;
        watchers.retain_mut(|w| {
            if w.alive.strong_count() == 0 {
                return false;
            }
            match w.tx.try_send(frame.clone()) {
            Ok(()) => true,
            Err(TrySendError::Disconnected(_)) => false,
            Err(TrySendError::Full(f)) => {
                // Make room for the frame and a fresh replica set.
                let _ = w.rx.try_recv();
                let _ = w.rx.try_recv();
                let _ = w.tx.try_send(f);
                let fresh = Replicas { node: self.node.clone(), replicas: replicas.values().map(|r| r.state.clone()).collect() };
                let _ = w.tx.try_send(DaemonResponse::Replicas(fresh));
                true
            }
            }
        });
    }

    fn changed(&self, inner: &mut Inner) {
        let frame = DaemonResponse::Replicas(self.replicas_frame(inner));
        self.broadcast(inner, frame);
    }

    /// Registers `spec` for `session`; returns the new generation.
    pub fn register(&self, session: SessionId, spec: ReplicaSpec) -> Result<ReplicaGeneration, WireError> {
        if spec.schema_fp != self.schema_fp {
            return Err(WireError::bad_request(format!("replica schema fingerprint {:#x} is not the daemon's {:#x}", spec.schema_fp, self.schema_fp)));
        }
        let mut g = self.inner.lock();
        if let Some((name, _)) = g.replicas.iter().find(|(n, r)| r.session == Some(session) && **n != spec.name) {
            return Err(WireError::bad_request(format!("this session already registered replica {name}")));
        }
        let now = unix_ms();
        let generation = g.replicas.get(&spec.name).map_or(ReplicaGeneration(1), |r| ReplicaGeneration(r.state.generation.0 + 1));
        let name = spec.name.clone();
        g.replicas.insert(name, Record { state: ReplicaState { spec, generation, attached: true, since_ms: now }, session: Some(session), gpu_seq: 0 });
        self.changed(&mut g);
        Ok(generation)
    }

    fn current<'a>(inner: &'a mut Inner, session: SessionId, name: &ReplicaName) -> Result<&'a mut Record, WireError> {
        match inner.replicas.get_mut(name) {
            Some(r) if r.session == Some(session) => Ok(r),
            Some(_) => Err(WireError::Gone),
            None => Err(WireError::bad_request(format!("replica {name} is not registered"))),
        }
    }

    /// The name `session` registered, if its registration is current.
    pub fn registered_by(&self, session: SessionId) -> Option<ReplicaName> {
        self.inner.lock().replicas.iter().find(|(_, r)| r.session == Some(session)).map(|(n, _)| n.clone())
    }

    pub fn report_load(&self, session: SessionId, mut report: LoadReport) -> Result<(), WireError> {
        let mut g = self.inner.lock();
        Self::current(&mut g, session, &report.replica)?;
        report.at_ms = unix_ms();
        self.broadcast(&mut g, DaemonResponse::ReplicaLoad(report));
        Ok(())
    }

    /// Forwards GPU events of the session's replica as one frame.
    /// `name` is the replica the session registered (`None` if it never did).
    pub fn gpu_events(&self, session: SessionId, events: Vec<GpuEvent>, name: Option<ReplicaName>) -> Result<(), WireError> {
        let mut g = self.inner.lock();
        let Some(name) = name else { return Err(WireError::bad_request("gpu_events before register_replica")) };
        let r = Self::current(&mut g, session, &name)?;
        r.gpu_seq += 1;
        let frame = GpuEvents { replica: name, generation: r.state.generation, seq: r.gpu_seq, events };
        self.broadcast(&mut g, DaemonResponse::GpuEvents(frame));
        Ok(())
    }

    /// The session's replica is detached (its connection closed).
    pub fn detach(&self, session: SessionId) {
        let mut g = self.inner.lock();
        let mut any = false;
        for r in g.replicas.values_mut().filter(|r| r.session == Some(session)) {
            r.session = None;
            r.state.attached = false;
            r.state.since_ms = unix_ms();
            any = true;
        }
        if any {
            self.changed(&mut g);
        }
    }

    /// The session currently attached under `name`.
    pub fn session_of(&self, name: &ReplicaName) -> Option<SessionId> {
        self.inner.lock().replicas.get(name).and_then(|r| r.session)
    }

    /// `(attached, detached)` replica counts.
    pub fn counts(&self) -> (u64, u64) {
        let g = self.inner.lock();
        let attached = g.replicas.values().filter(|r| r.state.attached).count() as u64;
        (attached, g.replicas.len() as u64 - attached)
    }
}

impl TelemetrySource for Telemetry {
    fn replicas(&self) -> Replicas {
        self.replicas_frame(&self.inner.lock())
    }

    /// The new receiver starts with the current replica set, so a watcher
    /// never misses a change between reading the set and watching.
    fn watch(&self) -> TelemetryWatch {
        let (tx, rx) = bounded(WATCH_BOUND);
        let alive = Arc::new(());
        let mut g = self.inner.lock();
        g.watchers.retain(|w| w.alive.strong_count() > 0);
        let _ = tx.try_send(DaemonResponse::Replicas(self.replicas_frame(&g)));
        g.watchers.push(Watcher { tx, rx: rx.clone(), alive: Arc::downgrade(&alive) });
        TelemetryWatch { rx, alive }
    }

    fn node_stats(&self) -> NodeStats {
        self.stats.get().map_or_else(|| NodeStats { node: self.node.clone(), at_ms: unix_ms(), ..Default::default() }, |f| f())
    }
}

/// Cumulative transfer counters with busy time: wall time during which at
/// least one transfer of the kind was in flight.
#[derive(Default)]
pub struct XferMeter {
    inner: Mutex<MeterInner>,
}

#[derive(Default)]
struct MeterInner {
    stat: XferStat,
    inflight: u64,
    busy_since: Option<Instant>,
}

impl XferMeter {
    pub fn begin(&self, ops: u64) {
        let mut g = self.inner.lock();
        if g.inflight == 0 {
            g.busy_since = Some(Instant::now());
        }
        g.inflight += ops;
    }

    pub fn end(&self, ops: u64, bytes: u64, failures: u64) {
        let mut g = self.inner.lock();
        g.inflight = g.inflight.saturating_sub(ops);
        g.stat.ops += ops - failures.min(ops);
        g.stat.bytes += bytes;
        g.stat.failures += failures;
        if g.inflight == 0 {
            if let Some(t) = g.busy_since.take() {
                g.stat.busy_us += t.elapsed().as_micros() as u64;
            }
        }
    }

    pub fn snapshot(&self) -> XferStat {
        let g = self.inner.lock();
        let mut s = g.stat;
        if let Some(t) = g.busy_since {
            s.busy_us += t.elapsed().as_micros() as u64;
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn spec(name: &str) -> ReplicaSpec {
        ReplicaSpec { name: ReplicaName::new(name).unwrap(), node: "n0".into(), schema_fp: 7, gpu_capacity_blocks: 10, attrs: Default::default() }
    }

    fn load(name: &str) -> LoadReport {
        LoadReport {
            replica: ReplicaName::new(name).unwrap(),
            seq: 1,
            at_ms: 0,
            waiting: vec![],
            prefilling: vec![],
            decoding: 0,
            decoding_kv_tokens: 0,
            kv_usage: 0.0,
            step_tokens: 0,
            step_ms: 0.0,
            step_prefill_tokens: 0,
            transfer: Default::default(),
        }
    }

    #[test]
    fn re_registration_replaces_and_voids_the_old_session() {
        let t = Telemetry::new("n0".into(), 7);
        let rx = t.watch();
        assert!(matches!(rx.try_recv(), Ok(DaemonResponse::Replicas(r)) if r.replicas.is_empty()));
        let (s1, s2) = (SessionId(1), SessionId(2));
        assert_eq!(t.register(s1, spec("n0/r0")), Ok(ReplicaGeneration(1)));
        assert!(t.register(s1, spec("n0/r1")).is_err(), "one replica per session");
        assert!(t.register(s1, ReplicaSpec { schema_fp: 8, ..spec("n0/r0") }).is_err());
        assert_eq!(t.register(s2, spec("n0/r0")), Ok(ReplicaGeneration(2)));
        assert_eq!(t.report_load(s1, load("n0/r0")), Err(WireError::Gone), "the old session's registration is void");
        assert!(t.report_load(s2, load("n0/r0")).is_ok());
        assert!(matches!(t.report_load(s2, load("n0/r9")), Err(WireError::BadRequest { .. })));
        t.gpu_events(s2, vec![GpuEvent::Cleared], t.registered_by(s2)).unwrap();
        t.gpu_events(s2, vec![GpuEvent::Cleared], t.registered_by(s2)).unwrap();
        t.detach(s1);
        assert_eq!(t.counts(), (1, 0), "detaching the old session changes nothing");
        t.detach(s2);
        assert_eq!(t.counts(), (0, 1));
        assert_eq!(t.session_of(&ReplicaName::new("n0/r0").unwrap()), None);
        let frames: Vec<_> = rx.try_iter().collect();
        let kinds: Vec<&str> = frames
            .iter()
            .map(|f| match f {
                DaemonResponse::Replicas(_) => "replicas",
                DaemonResponse::ReplicaLoad(_) => "load",
                DaemonResponse::GpuEvents(_) => "gpu",
                _ => "other",
            })
            .collect();
        assert_eq!(kinds, ["replicas", "replicas", "load", "gpu", "gpu", "replicas"]);
        let seqs: Vec<(u64, u64)> = frames.iter().filter_map(|f| if let DaemonResponse::GpuEvents(g) = f { Some((g.generation.0, g.seq)) } else { None }).collect();
        assert_eq!(seqs, [(2, 1), (2, 2)]);
        let DaemonResponse::Replicas(last) = frames.last().unwrap() else { unreachable!() };
        assert_eq!((last.replicas[0].attached, last.replicas[0].generation), (false, ReplicaGeneration(2)));
    }

    #[test]
    fn a_lagging_watcher_loses_old_frames_and_gets_the_replica_set() {
        let t = Telemetry::new("n0".into(), 7);
        let rx = t.watch();
        t.register(SessionId(1), spec("n0/r0")).unwrap();
        for _ in 0..WATCH_BOUND + 10 {
            t.report_load(SessionId(1), load("n0/r0")).unwrap();
        }
        let frames: Vec<_> = rx.try_iter().collect();
        assert!(frames.len() <= WATCH_BOUND);
        assert!(matches!(frames.last(), Some(DaemonResponse::Replicas(_))), "a fresh replica set follows a loss");
        // A dropped watch is forgotten at the next frame, full queue or not.
        let other = t.watch();
        drop(rx);
        t.report_load(SessionId(1), load("n0/r0")).unwrap();
        assert_eq!(t.inner.lock().watchers.len(), 1);
        drop(other);
        let _third = t.watch();
        assert_eq!(t.inner.lock().watchers.len(), 1, "a new watch also forgets dropped ones");
    }

    #[test]
    fn meters_count_busy_time_only_while_transfers_run() {
        let m = XferMeter::default();
        m.begin(2);
        std::thread::sleep(Duration::from_millis(20));
        m.end(1, 100, 0);
        m.end(1, 50, 1);
        let s = m.snapshot();
        assert_eq!((s.ops, s.bytes, s.failures), (1, 150, 1));
        assert!(s.busy_us >= 20_000);
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(m.snapshot().busy_us, s.busy_us);
    }
}
