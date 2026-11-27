//! Counters of the network plane, kept as atomics so the hot paths never
//! take a lock to count, and exported under the names of the metrics
//! registry (`docs/v2/metrics.md`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use kvpool_proto::stream::XferStat;

use crate::iface::PullOrigin;

/// Latency buckets of the registry, in seconds.
pub(crate) const LATENCY_BUCKETS: &[f64] = &[50e-6, 100e-6, 250e-6, 500e-6, 1e-3, 2.5e-3, 5e-3, 10e-3, 25e-3, 50e-3, 100e-3, 250e-3, 1.0, 5.0];

/// Cumulative histogram with fixed upper bounds.
pub(crate) struct Histogram {
    bounds: &'static [f64],
    buckets: Vec<AtomicU64>,
    sum_ns: AtomicU64,
    count: AtomicU64,
}

impl Histogram {
    pub(crate) fn latency() -> Self {
        Histogram { bounds: LATENCY_BUCKETS, buckets: LATENCY_BUCKETS.iter().map(|_| AtomicU64::new(0)).collect(), sum_ns: AtomicU64::new(0), count: AtomicU64::new(0) }
    }

    pub(crate) fn observe(&self, d: Duration) {
        let s = d.as_secs_f64();
        if let Some(i) = self.bounds.iter().position(|&b| s <= b) {
            self.buckets[i].fetch_add(1, Ordering::Relaxed);
        }
        self.sum_ns.fetch_add(d.as_nanos().min(u64::MAX as u128) as u64, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
    }

    /// `name_bucket{..,le}` (cumulative), `name_sum`, `name_count`.
    pub(crate) fn export(&self, name: &str, labels: &str, out: &mut Vec<(String, f64)>) {
        let sep = if labels.is_empty() { "" } else { "," };
        let mut acc = 0u64;
        for (b, n) in self.bounds.iter().zip(&self.buckets) {
            acc += n.load(Ordering::Relaxed);
            out.push((format!("{name}_bucket{{{labels}{sep}le=\"{b}\"}}"), acc as f64));
        }
        let count = self.count.load(Ordering::Relaxed);
        out.push((format!("{name}_bucket{{{labels}{sep}le=\"+Inf\"}}"), count as f64));
        out.push((with_labels(&format!("{name}_sum"), labels), self.sum_ns.load(Ordering::Relaxed) as f64 * 1e-9));
        out.push((with_labels(&format!("{name}_count"), labels), count as f64));
    }
}

pub(crate) fn with_labels(name: &str, labels: &str) -> String {
    if labels.is_empty() {
        name.to_string()
    } else {
        format!("{name}{{{labels}}}")
    }
}

/// Wall time with at least one operation in flight (`XferStat::busy_us`).
#[derive(Default)]
pub(crate) struct BusyClock {
    state: Mutex<BusyState>,
}

#[derive(Default)]
struct BusyState {
    inflight: u32,
    since: Option<Instant>,
    busy: Duration,
}

impl BusyClock {
    pub(crate) fn enter(&self) {
        let mut s = self.state.lock();
        if s.inflight == 0 {
            s.since = Some(Instant::now());
        }
        s.inflight += 1;
    }

    pub(crate) fn exit(&self) {
        let mut s = self.state.lock();
        s.inflight = s.inflight.saturating_sub(1);
        if s.inflight == 0 {
            if let Some(t) = s.since.take() {
                s.busy += t.elapsed();
            }
        }
    }

    pub(crate) fn busy_us(&self) -> u64 {
        let s = self.state.lock();
        let open = s.since.map_or(Duration::ZERO, |t| t.elapsed());
        (s.busy + open).as_micros() as u64
    }
}

/// Granularity of a pull failure (B2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Scope {
    Key = 0,
    Run = 1,
    Rail = 2,
    Peer = 3,
}

const SCOPES: [&str; 4] = ["key", "run", "rail", "peer"];
const ORIGINS: [&str; 2] = ["query", "gather"];
const RESULTS: [&str; 3] = ["ok", "failed", "rejected"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FillResult {
    Ok = 0,
    Failed = 1,
    Rejected = 2,
}

fn origin_index(o: PullOrigin) -> usize {
    match o {
        PullOrigin::Query => 0,
        PullOrigin::Gather => 1,
    }
}

#[derive(Default)]
pub(crate) struct NetCounters {
    fills: [[AtomicU64; 3]; 2],
    failures: [AtomicU64; 4],
    /// Bytes this node read from peers (verified or not).
    pub(crate) pull_bytes: AtomicU64,
    pub(crate) pull_ops: AtomicU64,
    pub(crate) pull_failed_ops: AtomicU64,
    pub(crate) pull_busy: BusyClock,
    /// Source side: bytes of slots granted to peers' reads.
    pub(crate) granted_bytes: AtomicU64,
    /// Source side: bytes peers reported as read.
    pub(crate) read_bytes: AtomicU64,
    pub(crate) pulls_sampled: AtomicU64,
    /// Source side: keys reported to peers as promoting (`PeerGrant.promoting`).
    pub(crate) promoting_for_peers: AtomicU64,
    /// Puller side: `peer_acquire` repeated for keys the source was promoting.
    pub(crate) reacquires: AtomicU64,
}

impl NetCounters {
    pub(crate) fn fill(&self, origin: PullOrigin, result: FillResult, n: usize) {
        if n > 0 {
            self.fills[origin_index(origin)][result as usize].fetch_add(n as u64, Ordering::Relaxed);
        }
    }

    #[cfg(test)]
    pub(crate) fn fills(&self, origin: PullOrigin, result: FillResult) -> u64 {
        self.fills[origin_index(origin)][result as usize].load(Ordering::Relaxed)
    }

    pub(crate) fn failure(&self, scope: Scope, n: u64) {
        if n > 0 {
            self.failures[scope as usize].fetch_add(n, Ordering::Relaxed);
        }
    }

    #[cfg(test)]
    pub(crate) fn failures(&self, scope: Scope) -> u64 {
        self.failures[scope as usize].load(Ordering::Relaxed)
    }

    pub(crate) fn pull_stat(&self) -> XferStat {
        XferStat {
            bytes: self.pull_bytes.load(Ordering::Relaxed),
            ops: self.pull_ops.load(Ordering::Relaxed),
            busy_us: self.pull_busy.busy_us(),
            failures: self.pull_failed_ops.load(Ordering::Relaxed),
        }
    }

    pub(crate) fn export(&self, out: &mut Vec<(String, f64)>) {
        for (o, origin) in ORIGINS.iter().enumerate() {
            for (r, result) in RESULTS.iter().enumerate() {
                out.push((format!("kvpool_daemon_fills_total{{origin=\"{origin}\",result=\"{result}\"}}"), self.fills[o][r].load(Ordering::Relaxed) as f64));
            }
        }
        for (i, scope) in SCOPES.iter().enumerate() {
            out.push((format!("kvpool_daemon_rdma_pull_failures_total{{scope=\"{scope}\"}}"), self.failures[i].load(Ordering::Relaxed) as f64));
        }
        out.push(("kvpool_daemon_rdma_granted_bytes_total".into(), self.granted_bytes.load(Ordering::Relaxed) as f64));
        out.push(("kvpool_daemon_rdma_read_bytes_total".into(), self.read_bytes.load(Ordering::Relaxed) as f64));
        out.push(("kvpool_daemon_peer_promoting_blocks_total".into(), self.promoting_for_peers.load(Ordering::Relaxed) as f64));
        out.push(("kvpool_daemon_rdma_pull_reacquires_total".into(), self.reacquires.load(Ordering::Relaxed) as f64));
    }
}
