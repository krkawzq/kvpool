//! Replicas served by this node and their latest load, kept for routers.
//!
//! A Dynamo vLLM worker registers its replica on its own control session and
//! the replica's scheduler reports its load on another; each entry lives only
//! as long as the session that wrote it, so a router never sees a replica
//! whose worker or scheduler is gone. Routers that subscribe with telemetry
//! are woken through one-slot channels and read the latest state themselves:
//! a report is one map insert and never waits for, or queues behind, a slow
//! subscriber.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Result;
use crossbeam_channel::{Receiver, Sender, TrySendError};
use kvpool_core::index::SessionId;

use crate::proto::{LoadReport, Replica};

/// Bounds what local clients can make the daemon keep and stream.
const MAX_REPLICAS: usize = 256;
const MAX_NAME_BYTES: usize = 1024;

/// The latest report of one replica.
#[derive(Clone)]
pub struct Load {
    /// Increases with every report the daemon receives, across replicas.
    pub version: u64,
    pub report: Arc<LoadReport>,
    session: SessionId,
}

#[derive(Default)]
pub struct Telemetry {
    replicas: Vec<(SessionId, Replica)>,
    replicas_version: u64,
    loads: HashMap<String, Load>,
    load_version: u64,
    watchers: Vec<Sender<()>>,
}

impl Telemetry {
    /// Registers (or replaces) the replica with this `engine_id` for `session`.
    pub fn register(&mut self, session: SessionId, replica: Replica) -> Result<()> {
        check_name("engine_id", &replica.engine_id)?;
        anyhow::ensure!(replica.endpoint.len() <= MAX_NAME_BYTES, "endpoint exceeds {MAX_NAME_BYTES} bytes");
        match self.replicas.iter_mut().find(|(_, r)| r.engine_id == replica.engine_id) {
            Some(entry) if entry.0 == session && entry.1 == replica => return Ok(()),
            Some(entry) => *entry = (session, replica),
            None => {
                anyhow::ensure!(self.replicas.len() < MAX_REPLICAS, "this node already has {MAX_REPLICAS} replicas");
                self.replicas.push((session, replica));
            }
        }
        self.replicas_version += 1;
        self.wake();
        Ok(())
    }

    /// Keeps `report` as the latest load of its replica.
    pub fn report(&mut self, session: SessionId, report: LoadReport) -> Result<()> {
        check_name("engine_id", &report.engine_id)?;
        anyhow::ensure!(
            self.loads.len() < MAX_REPLICAS || self.loads.contains_key(&report.engine_id),
            "this node already has load reports of {MAX_REPLICAS} replicas"
        );
        self.load_version += 1;
        let load = Load { version: self.load_version, report: Arc::new(report), session };
        self.loads.insert(load.report.engine_id.clone(), load);
        self.wake();
        Ok(())
    }

    /// Forgets the replicas and load reports `session` wrote.
    pub fn close_session(&mut self, session: SessionId) {
        let (replicas, loads) = (self.replicas.len(), self.loads.len());
        self.replicas.retain(|(s, _)| *s != session);
        self.loads.retain(|_, l| l.session != session);
        if self.replicas.len() != replicas {
            self.replicas_version += 1;
        }
        if self.replicas.len() != replicas || self.loads.len() != loads {
            self.wake();
        }
    }

    /// A channel that receives a wake-up after every change. Wake-ups
    /// coalesce: one pending wake-up stands for any number of changes.
    pub fn watch(&mut self) -> Receiver<()> {
        let (tx, rx) = crossbeam_channel::bounded(1);
        self.watchers.push(tx);
        rx
    }

    pub fn replicas_version(&self) -> u64 {
        self.replicas_version
    }

    /// The registered replicas, in registration order, and their version.
    pub fn replicas(&self) -> (u64, Vec<Replica>) {
        (self.replicas_version, self.replicas.iter().map(|(_, r)| r.clone()).collect())
    }

    pub fn loads(&self) -> Vec<Load> {
        self.loads.values().cloned().collect()
    }

    fn wake(&mut self) {
        // A full slot already holds a wake-up; only gone subscribers are dropped.
        self.watchers.retain(|w| !matches!(w.try_send(()), Err(TrySendError::Disconnected(()))));
    }
}

fn check_name(what: &str, name: &str) -> Result<()> {
    anyhow::ensure!(!name.is_empty() && name.len() <= MAX_NAME_BYTES, "{what} must be 1..={MAX_NAME_BYTES} bytes");
    Ok(())
}

/// Wall-clock milliseconds since the Unix epoch, as routers compare them
/// across nodes.
pub fn unix_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn replica(engine_id: &str, instance_id: u64) -> Replica {
        Replica { engine_id: engine_id.into(), instance_id, dp_rank: 0, endpoint: "dyn://ns.backend.generate".into(), gpu_kv_tokens: 1 << 20 }
    }

    pub(crate) fn report(engine_id: &str, seq: u64) -> LoadReport {
        LoadReport {
            engine_id: engine_id.into(),
            seq,
            at_ms: 0,
            waiting: vec![("req-1".into(), 4096, 0)],
            prefilling: vec![],
            decoding: 3,
            decoding_kv_tokens: 9000,
            kv_usage: 0.25,
            step_tokens: 3,
            step_ms: 21.5,
        }
    }

    #[test]
    fn entries_live_as_long_as_the_session_that_wrote_them() {
        let mut t = Telemetry::default();
        let watch = t.watch();
        t.register(1, replica("e0", 10)).unwrap();
        t.register(2, replica("e1", 11)).unwrap();
        t.report(3, report("e0", 1)).unwrap();
        assert_eq!(watch.try_iter().count(), 1, "wake-ups coalesce into one pending slot");
        let (v, rs) = t.replicas();
        assert_eq!(rs.iter().map(|r| r.instance_id).collect::<Vec<_>>(), vec![10, 11]);

        t.close_session(1);
        assert_eq!(t.replicas().1, vec![replica("e1", 11)]);
        assert!(t.replicas_version() > v);
        assert_eq!(t.loads().len(), 1, "the scheduler's own session still reports e0");
        assert_eq!(watch.try_iter().count(), 1);

        t.close_session(3);
        assert!(t.loads().is_empty());
        let v = t.replicas_version();
        t.close_session(3);
        assert_eq!(t.replicas_version(), v);
        assert_eq!(watch.try_iter().count(), 1, "removing the load woke the watcher once");
    }

    #[test]
    fn reregistration_replaces_by_engine_id_and_identical_ones_change_nothing() {
        let mut t = Telemetry::default();
        t.register(1, replica("e0", 10)).unwrap();
        let v = t.replicas_version();
        t.register(1, replica("e0", 10)).unwrap();
        assert_eq!(t.replicas_version(), v);
        // A restarted worker registers the same engine before its old session closes.
        t.register(2, replica("e0", 20)).unwrap();
        assert_eq!(t.replicas().1, vec![replica("e0", 20)]);
        t.close_session(1);
        assert_eq!(t.replicas().1, vec![replica("e0", 20)], "the old session no longer owns the entry");
        assert!(t.register(2, replica("", 1)).is_err());
    }

    #[test]
    fn the_latest_report_wins_and_versions_increase() {
        let mut t = Telemetry::default();
        t.report(1, report("e0", 1)).unwrap();
        let first = t.loads()[0].version;
        t.report(1, report("e0", 2)).unwrap();
        let loads = t.loads();
        assert_eq!(loads.len(), 1);
        assert_eq!(loads[0].report.seq, 2);
        assert!(loads[0].version > first);
    }

    #[test]
    fn dropped_watchers_are_forgotten() {
        let mut t = Telemetry::default();
        drop(t.watch());
        let kept = t.watch();
        t.report(1, report("e0", 1)).unwrap();
        assert_eq!(t.watchers.len(), 1);
        assert!(kept.try_recv().is_ok());
    }
}
