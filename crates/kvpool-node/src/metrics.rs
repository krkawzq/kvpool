//! Metrics (package C1): the daemon's counters and histograms, rendered as
//! Prometheus text on the metrics port and as the `stats` reply. Names are
//! those of `docs/v2/metrics.md`; in the stats reply a sample without labels
//! is keyed by its name and a labelled one by `name{label="v",...}` with the
//! labels in alphabetical order (the common `node` label is left out there).
//! The network plane's samples arrive already named (`name{labels}`) and are
//! added with [`MetricSet::raw`].

use std::fmt::Write as _;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;
use tracing::{info, warn};

/// Latency buckets in seconds (metrics.md).
pub const LATENCY_BUCKETS: [f64; 14] = [50e-6, 100e-6, 250e-6, 500e-6, 1e-3, 2.5e-3, 5e-3, 10e-3, 25e-3, 50e-3, 100e-3, 250e-3, 1.0, 5.0];

pub struct Histogram {
    bounds: &'static [f64],
    counts: Vec<AtomicU64>,
    count: AtomicU64,
    /// Sum in nanoseconds (or the unit's billionths).
    sum_nanos: AtomicU64,
}

impl Histogram {
    pub fn new(bounds: &'static [f64]) -> Self {
        Histogram { bounds, counts: bounds.iter().map(|_| AtomicU64::new(0)).collect(), count: AtomicU64::new(0), sum_nanos: AtomicU64::new(0) }
    }

    pub fn latency() -> Self {
        Self::new(&LATENCY_BUCKETS)
    }

    pub fn observe(&self, v: f64) {
        if let Some(i) = self.bounds.iter().position(|&b| v <= b) {
            self.counts[i].fetch_add(1, Ordering::Relaxed);
        }
        self.count.fetch_add(1, Ordering::Relaxed);
        self.sum_nanos.fetch_add((v * 1e9) as u64, Ordering::Relaxed);
    }

    pub fn observe_duration(&self, d: Duration) {
        self.observe(d.as_secs_f64());
    }

    pub fn count(&self) -> u64 {
        self.count.load(Ordering::Relaxed)
    }
}

/// Counters keyed by a small label set that is not known in advance (e.g.
/// `op` x `code` of errors). Updated off the hot path only.
#[derive(Default)]
pub struct LabeledCounter {
    values: Mutex<std::collections::BTreeMap<Vec<(&'static str, String)>, u64>>,
}

impl LabeledCounter {
    pub fn add(&self, labels: Vec<(&'static str, String)>, n: u64) {
        *self.values.lock().entry(labels).or_default() += n;
    }

    pub fn snapshot(&self) -> Vec<(Vec<(&'static str, String)>, u64)> {
        self.values.lock().iter().map(|(k, v)| (k.clone(), *v)).collect()
    }
}

/// A counter per member of a fixed label set.
pub struct CounterVec {
    pub label: &'static str,
    pub names: &'static [&'static str],
    values: Vec<AtomicU64>,
}

impl CounterVec {
    pub fn new(label: &'static str, names: &'static [&'static str]) -> Self {
        CounterVec { label, names, values: names.iter().map(|_| AtomicU64::new(0)).collect() }
    }

    pub fn add(&self, name: &str, n: u64) {
        if let Some(i) = self.names.iter().position(|&x| x == name) {
            self.values[i].fetch_add(n, Ordering::Relaxed);
        }
    }

    pub fn get(&self, name: &str) -> u64 {
        self.names.iter().position(|&x| x == name).map_or(0, |i| self.values[i].load(Ordering::Relaxed))
    }

    pub fn samples(&self) -> impl Iterator<Item = (&'static str, u64)> + '_ {
        self.names.iter().zip(&self.values).map(|(n, v)| (*n, v.load(Ordering::Relaxed)))
    }
}

pub const OPS: &[&str] = &[
    "hello", "batch", "stats", "ping", "net_hello", "peer_acquire", "peer_release", "subscribe", "resync", "gather", "gpu_resync", "query", "acquire", "lease_state",
    "extend", "release", "reserve", "commit", "touch", "pin_prefix", "register_replica", "report_load", "gpu_events",
];
pub const EVENTS: &[&str] = &["lease_update", "lease_lost", "query_ready", "reservation_lost", "gpu_resync_requested"];
pub const ROLES: &[&str] = &["scheduler", "worker", "frontend", "router", "peer", "tool"];

/// The daemon's own counters (gauges are read from their sources when
/// rendering).
pub struct Metrics {
    pub requests: CounterVec,
    pub op_errors: LabeledCounter,
    pub events_sent: CounterVec,
    pub batch_seconds: Histogram,
    pub promotions: CounterVec,
    pub promotion_seconds: Histogram,
    pub promote_bytes: AtomicU64,
    pub writeback_candidates: AtomicU64,
    pub writeback_admitted: CounterVec,
    pub writeback_blocks: CounterVec,
    pub writeback_bytes: AtomicU64,
    pub lease_expired: AtomicU64,
    pub reservation_expired: AtomicU64,
    /// Prefetching queries answered with `busy_retry_ms`.
    pub query_busy: AtomicU64,
}

impl Default for Metrics {
    fn default() -> Self {
        Metrics {
            requests: CounterVec::new("op", OPS),
            op_errors: LabeledCounter::default(),
            events_sent: CounterVec::new("event", EVENTS),
            batch_seconds: Histogram::latency(),
            promotions: CounterVec::new("result", &["ok", "error", "rejected"]),
            promotion_seconds: Histogram::latency(),
            promote_bytes: AtomicU64::new(0),
            writeback_candidates: AtomicU64::new(0),
            writeback_admitted: CounterVec::new("reason", &["hit", "chain", "pressure"]),
            writeback_blocks: CounterVec::new("result", &["ok", "error"]),
            writeback_bytes: AtomicU64::new(0),
            lease_expired: AtomicU64::new(0),
            reservation_expired: AtomicU64::new(0),
            query_busy: AtomicU64::new(0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Counter,
    Gauge,
    Histogram,
}

/// `(labels, (bound, cumulative count) per bucket, count, sum)`.
type HistSample = (Vec<(String, String)>, Vec<(f64, u64)>, u64, f64);

/// `(sample name, labels, value)`; for histograms the name carries the
/// `_bucket`/`_sum`/`_count` suffix.
type RawSample = (String, Vec<(String, String)>, f64);

struct Family {
    name: String,
    kind: Kind,
    help: &'static str,
    samples: Vec<(Vec<(String, String)>, f64)>,
    hist: Vec<HistSample>,
    raw: Vec<RawSample>,
}

/// A snapshot of every metric, built per scrape or stats request.
#[derive(Default)]
pub struct MetricSet {
    families: Vec<Family>,
}

fn own(labels: &[(&str, String)]) -> Vec<(String, String)> {
    labels.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
}

impl MetricSet {
    fn family(&mut self, name: &str, kind: Kind, help: &'static str) -> &mut Family {
        if let Some(i) = self.families.iter().position(|f| f.name == name) {
            return &mut self.families[i];
        }
        self.families.push(Family { name: name.into(), kind, help, samples: Vec::new(), hist: Vec::new(), raw: Vec::new() });
        self.families.last_mut().unwrap()
    }

    pub fn counter(&mut self, name: &str, help: &'static str, labels: &[(&str, String)], v: f64) {
        self.family(name, Kind::Counter, help).samples.push((own(labels), v));
    }

    pub fn gauge(&mut self, name: &str, help: &'static str, labels: &[(&str, String)], v: f64) {
        self.family(name, Kind::Gauge, help).samples.push((own(labels), v));
    }

    pub fn histogram(&mut self, name: &str, help: &'static str, labels: &[(&str, String)], h: &Histogram) {
        let mut cum = 0;
        let buckets = h.bounds.iter().zip(&h.counts).map(|(&b, c)| {
            cum += c.load(Ordering::Relaxed);
            (b, cum)
        });
        let buckets: Vec<_> = buckets.collect();
        let entry = (own(labels), buckets, h.count(), h.sum_nanos.load(Ordering::Relaxed) as f64 / 1e9);
        self.family(name, Kind::Histogram, help).hist.push(entry);
    }

    /// Adds a sample written as `name{label="v",...}`. Names ending in
    /// `_total` are counters; `_bucket`, `_sum` and `_count` of a `_seconds`
    /// metric join that histogram; anything else is a gauge.
    pub fn raw(&mut self, sample: &str, v: f64) {
        let Some((name, labels)) = parse_sample(sample) else {
            warn!(sample, "unparsable metric sample dropped");
            return;
        };
        let hist = ["_bucket", "_sum", "_count"].iter().find_map(|sfx| name.strip_suffix(sfx)).filter(|b| b.ends_with("_seconds"));
        let (family, kind) = match hist {
            Some(base) => (base.to_string(), Kind::Histogram),
            None if name.ends_with("_total") => (name.clone(), Kind::Counter),
            None => (name.clone(), Kind::Gauge),
        };
        let help = help_of(&family);
        self.family(&family, kind, help).raw.push((name, labels, v));
    }

    pub fn counters(&mut self, name: &str, help: &'static str, c: &CounterVec) {
        for (n, v) in c.samples() {
            self.counter(name, help, &[(c.label, n.to_string())], v as f64);
        }
    }

    /// Prometheus text exposition (version 0.0.4); `common` labels are added
    /// to every sample.
    pub fn render(&self, common: &[(&str, String)]) -> String {
        let mut out = String::new();
        let fmt_labels = |labels: &[(String, String)], extra: Option<(&str, String)>| {
            let mut all: Vec<String> = common.iter().map(|(k, v)| format!("{k}=\"{}\"", escape(v))).collect();
            all.extend(labels.iter().map(|(k, v)| format!("{k}=\"{}\"", escape(v))));
            if let Some((k, v)) = extra {
                all.push(format!("{k}=\"{v}\""));
            }
            if all.is_empty() {
                String::new()
            } else {
                format!("{{{}}}", all.join(","))
            }
        };
        for f in &self.families {
            let kind = match f.kind {
                Kind::Counter => "counter",
                Kind::Gauge => "gauge",
                Kind::Histogram => "histogram",
            };
            let _ = writeln!(out, "# HELP {} {}", f.name, f.help);
            let _ = writeln!(out, "# TYPE {} {kind}", f.name);
            for (labels, v) in &f.samples {
                let _ = writeln!(out, "{}{} {}", f.name, fmt_labels(labels, None), num(*v));
            }
            for (labels, buckets, count, sum) in &f.hist {
                for (b, c) in buckets {
                    let _ = writeln!(out, "{}_bucket{} {c}", f.name, fmt_labels(labels, Some(("le", num(*b)))));
                }
                let _ = writeln!(out, "{}_bucket{} {count}", f.name, fmt_labels(labels, Some(("le", "+Inf".into()))));
                let _ = writeln!(out, "{}_sum{} {}", f.name, fmt_labels(labels, None), num(*sum));
                let _ = writeln!(out, "{}_count{} {count}", f.name, fmt_labels(labels, None));
            }
            for (name, labels, v) in &f.raw {
                let _ = writeln!(out, "{name}{} {}", fmt_labels(labels, None), num(*v));
            }
        }
        out
    }

    /// The `stats` reply's counters.
    pub fn stats_map(&self) -> std::collections::BTreeMap<String, f64> {
        let key = |name: &str, labels: &[(String, String)]| {
            if labels.is_empty() {
                name.to_string()
            } else {
                let mut l: Vec<String> = labels.iter().map(|(k, v)| format!("{k}=\"{}\"", escape(v))).collect();
                l.sort();
                format!("{name}{{{}}}", l.join(","))
            }
        };
        let mut m = std::collections::BTreeMap::new();
        for f in &self.families {
            for (labels, v) in &f.samples {
                m.insert(key(&f.name, labels), *v);
            }
            for (labels, _, count, sum) in &f.hist {
                m.insert(key(&format!("{}_count", f.name), labels), *count as f64);
                m.insert(key(&format!("{}_sum", f.name), labels), *sum);
            }
            for (name, labels, v) in f.raw.iter().filter(|r| !r.0.ends_with("_bucket")) {
                m.insert(key(name, labels), *v);
            }
        }
        m
    }
}

/// Splits `name{k="v",...}` into the name and its labels.
fn parse_sample(s: &str) -> Option<(String, Vec<(String, String)>)> {
    let Some((name, rest)) = s.split_once('{') else { return Some((s.to_string(), Vec::new())) };
    let body = rest.strip_suffix('}')?;
    let mut labels = Vec::new();
    let mut chars = body.chars().peekable();
    while chars.peek().is_some() {
        let k: String = chars.by_ref().take_while(|&c| c != '=').collect();
        if chars.next()? != '"' {
            return None;
        }
        let mut v = String::new();
        loop {
            match chars.next()? {
                '\\' => v.push(match chars.next()? {
                    'n' => '\n',
                    c => c,
                }),
                '"' => break,
                c => v.push(c),
            }
        }
        labels.push((k.trim().to_string(), v));
        match chars.next() {
            None | Some(',') => {}
            Some(_) => return None,
        }
    }
    Some((name.to_string(), labels))
}

/// Help text of the network-plane families.
fn help_of(family: &str) -> &'static str {
    match family {
        "kvpool_daemon_fills_total" => "Remote fills",
        "kvpool_daemon_rdma_pull_failures_total" => "Pull failures by scope",
        "kvpool_daemon_rdma_granted_bytes_total" => "Bytes granted to peer reads",
        "kvpool_daemon_rdma_read_bytes_total" => "Bytes peers reported read",
        "kvpool_daemon_rail_up" => "RDMA rail online",
        "kvpool_daemon_peer_up" => "Peer usable",
        "kvpool_daemon_peer_backoff_seconds" => "Current peer back-off",
        "kvpool_daemon_rdma_pull_bytes_total" => "Bytes read from a peer",
        "kvpool_daemon_rdma_pull_seconds" => "Pull latency (acquire to release)",
        "kvpool_daemon_dir_resyncs_total" => "Shard resyncs of a peer's directory",
        "kvpool_daemon_dir_flips_total" => "Holding flips published",
        "kvpool_daemon_dir_subscribers" => "Directory subscribers",
        "kvpool_daemon_dir_resets_total" => "Subscriber shard resets",
        "kvpool_daemon_dir_snapshot_lock_seconds" => "Shard snapshot lock time",
        "kvpool_daemon_directory_entries" => "Peer directory entries",
        "kvpool_daemon_peer_read_leases" => "Live read leases granted to peers",
        _ => "Network plane",
    }
}

fn escape(v: &str) -> String {
    v.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}

fn num(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

/// Serves `GET /metrics` on `addr` from a background thread; `render`
/// produces the body per scrape. Returns the bound address.
pub fn serve(addr: &str, render: Arc<dyn Fn() -> String + Send + Sync>) -> anyhow::Result<std::net::SocketAddr> {
    let listener = TcpListener::bind(addr)?;
    let local = listener.local_addr()?;
    info!(addr = %local, "metrics endpoint listening");
    std::thread::Builder::new().name("metrics".into()).spawn(move || {
        for conn in listener.incoming() {
            let Ok(conn) = conn else { continue };
            let render = render.clone();
            let _ = std::thread::Builder::new().name("metrics-conn".into()).spawn(move || {
                if let Err(e) = answer(conn, &*render) {
                    warn!(error = %e, "metrics request failed");
                }
            });
        }
    })?;
    Ok(local)
}

fn answer(mut conn: TcpStream, render: &dyn Fn() -> String) -> std::io::Result<()> {
    conn.set_read_timeout(Some(Duration::from_secs(5)))?;
    let mut req = Vec::new();
    let mut buf = [0u8; 1024];
    while !req.windows(4).any(|w| w == b"\r\n\r\n") && req.len() < 8192 {
        let n = conn.read(&mut buf)?;
        if n == 0 {
            break;
        }
        req.extend_from_slice(&buf[..n]);
    }
    let line = String::from_utf8_lossy(&req);
    let path = line.split_whitespace().nth(1).unwrap_or("");
    let (status, body, ctype) = if line.starts_with("GET ") && (path == "/metrics" || path.starts_with("/metrics?")) {
        ("200 OK", render(), "text/plain; version=0.0.4; charset=utf-8")
    } else {
        ("404 Not Found", "not found\n".to_string(), "text/plain")
    };
    write!(conn, "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())?;
    conn.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_prometheus_text_and_stats_keys() {
        let h = Histogram::latency();
        h.observe(0.0002);
        h.observe(2.0);
        let mut m = MetricSet::default();
        m.gauge("kvpool_daemon_blocks_held", "held", &[], 5.0);
        m.counter("kvpool_daemon_requests_total", "reqs", &[("op", "query".into())], 3.0);
        m.histogram("kvpool_daemon_batch_seconds", "batch", &[], &h);
        let text = m.render(&[("node", "n0".into())]);
        assert!(text.contains("# TYPE kvpool_daemon_blocks_held gauge\nkvpool_daemon_blocks_held{node=\"n0\"} 5\n"), "{text}");
        assert!(text.contains("kvpool_daemon_requests_total{node=\"n0\",op=\"query\"} 3"));
        assert!(text.contains("kvpool_daemon_batch_seconds_bucket{node=\"n0\",le=\"0.00025\"} 1"));
        assert!(text.contains("kvpool_daemon_batch_seconds_bucket{node=\"n0\",le=\"+Inf\"} 2"));
        assert!(text.contains("kvpool_daemon_batch_seconds_count{node=\"n0\"} 2"));
        let s = m.stats_map();
        assert_eq!(s["kvpool_daemon_blocks_held"], 5.0);
        assert_eq!(s["kvpool_daemon_requests_total{op=\"query\"}"], 3.0);
        assert_eq!(s["kvpool_daemon_batch_seconds_count"], 2.0);
    }

    #[test]
    fn named_samples_join_their_families_and_stats_keys_sort_labels() {
        let mut m = MetricSet::default();
        m.counter("kvpool_daemon_op_errors_total", "errors", &[("op", "query".into()), ("code", "busy".into())], 1.0);
        m.raw("kvpool_daemon_rail_up{rail=\"mlx5_0\"}", 1.0);
        m.raw("kvpool_daemon_rdma_pull_bytes_total{peer=\"10.0.0.2:7701\"}", 64.0);
        m.raw("kvpool_daemon_rdma_pull_seconds_bucket{peer=\"p\",le=\"0.001\"}", 2.0);
        m.raw("kvpool_daemon_rdma_pull_seconds_count{peer=\"p\"}", 2.0);
        m.raw("kvpool_daemon_peer_read_leases", 3.0);
        let text = m.render(&[("node", "n0".into())]);
        assert!(text.contains("# TYPE kvpool_daemon_rail_up gauge\nkvpool_daemon_rail_up{node=\"n0\",rail=\"mlx5_0\"} 1\n"), "{text}");
        assert!(text.contains("# TYPE kvpool_daemon_rdma_pull_bytes_total counter\n"));
        assert!(text.contains("# TYPE kvpool_daemon_rdma_pull_seconds histogram\nkvpool_daemon_rdma_pull_seconds_bucket{node=\"n0\",peer=\"p\",le=\"0.001\"} 2\n"), "{text}");
        let s = m.stats_map();
        assert_eq!(s["kvpool_daemon_op_errors_total{code=\"busy\",op=\"query\"}"], 1.0);
        assert_eq!(s["kvpool_daemon_rdma_pull_bytes_total{peer=\"10.0.0.2:7701\"}"], 64.0);
        assert_eq!(s["kvpool_daemon_rdma_pull_seconds_count{peer=\"p\"}"], 2.0);
        assert_eq!(s["kvpool_daemon_peer_read_leases"], 3.0);
        assert!(!s.keys().any(|k| k.contains("_bucket")));
        assert_eq!(parse_sample("x{a=\"1\",b=\"q\\\"z\"}"), Some(("x".into(), vec![("a".into(), "1".into()), ("b".into(), "q\"z".into())])));
        assert_eq!(parse_sample("x{a=1}"), None);
    }

    #[test]
    fn serves_metrics_over_http() {
        let addr = serve("127.0.0.1:0", Arc::new(|| "x 1\n".to_string())).unwrap();
        let mut c = TcpStream::connect(addr).unwrap();
        c.write_all(b"GET /metrics HTTP/1.1\r\nHost: x\r\n\r\n").unwrap();
        let mut body = String::new();
        c.read_to_string(&mut body).unwrap();
        assert!(body.starts_with("HTTP/1.1 200 OK") && body.ends_with("\r\n\r\nx 1\n"), "{body}");
        let mut c = TcpStream::connect(addr).unwrap();
        c.write_all(b"GET /other HTTP/1.1\r\n\r\n").unwrap();
        let mut body = String::new();
        c.read_to_string(&mut body).unwrap();
        assert!(body.starts_with("HTTP/1.1 404"));
    }
}
