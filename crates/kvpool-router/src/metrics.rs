//! Metric building blocks: histograms, one exposition writer that produces
//! both the Prometheus text format and the `stats` RPC map (same names, see
//! `docs/metrics.md`), and a minimal HTTP endpoint for `/metrics`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// Default latency buckets (seconds).
pub const LATENCY_BUCKETS: &[f64] = &[50e-6, 100e-6, 250e-6, 500e-6, 1e-3, 2.5e-3, 5e-3, 10e-3, 25e-3, 50e-3, 100e-3, 250e-3, 1.0, 5.0];
/// Signed estimate errors (seconds).
pub const ERROR_S_BUCKETS: &[f64] = &[-5.0, -1.0, -0.25, -0.1, -0.025, 0.0, 0.025, 0.1, 0.25, 1.0, 5.0];
/// Signed token errors.
pub const TOKEN_ERROR_BUCKETS: &[f64] = &[-65536.0, -16384.0, -4096.0, -1024.0, -256.0, -64.0, 0.0, 64.0, 256.0, 1024.0, 4096.0, 16384.0, 65536.0];

#[derive(Clone, Debug)]
pub struct Histogram {
    bounds: &'static [f64],
    counts: Vec<u64>,
    sum: f64,
    count: u64,
}

impl Histogram {
    pub fn new(bounds: &'static [f64]) -> Self {
        Histogram { bounds, counts: vec![0; bounds.len() + 1], sum: 0.0, count: 0 }
    }

    pub fn observe(&mut self, v: f64) {
        if !v.is_finite() {
            return;
        }
        let i = self.bounds.partition_point(|b| *b < v);
        self.counts[i] += 1;
        self.sum += v;
        self.count += 1;
    }

    pub fn count(&self) -> u64 {
        self.count
    }

    pub fn sum(&self) -> f64 {
        self.sum
    }

    /// Upper bound of the bucket holding quantile `q` (the last finite bound
    /// for the overflow bucket).
    pub fn quantile(&self, q: f64) -> f64 {
        if self.count == 0 {
            return 0.0;
        }
        let rank = (q * self.count as f64).ceil().max(1.0) as u64;
        let mut acc = 0;
        for (i, c) in self.counts.iter().enumerate() {
            acc += c;
            if acc >= rank {
                return self.bounds.get(i).copied().unwrap_or(*self.bounds.last().unwrap_or(&0.0));
            }
        }
        *self.bounds.last().unwrap_or(&0.0)
    }
}

fn escape(v: &str) -> String {
    v.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}

/// `name{a="..",b=".."}` with the labels sorted by name, so a series has one
/// spelling whatever order the caller listed its labels in.
fn series(name: &str, labels: &[(&str, &str)]) -> String {
    if labels.is_empty() {
        return name.to_string();
    }
    let mut sorted = labels.to_vec();
    sorted.sort_by_key(|l| l.0);
    let mut s = String::with_capacity(name.len() + 16 * labels.len());
    s.push_str(name);
    s.push('{');
    for (i, (k, v)) in sorted.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "{k}=\"{}\"", escape(v));
    }
    s.push('}');
    s
}

fn num(v: f64) -> String {
    if v.is_finite() {
        format!("{v}")
    } else if v > 0.0 {
        "+Inf".into()
    } else if v < 0.0 {
        "-Inf".into()
    } else {
        "NaN".into()
    }
}

/// Writes every sample twice: as Prometheus text and into the stats map.
#[derive(Default)]
pub struct Exposition {
    pub text: String,
    pub map: BTreeMap<String, f64>,
    family: String,
}

impl Exposition {
    pub fn new() -> Self {
        Self::default()
    }

    fn family(&mut self, name: &str, kind: &str) {
        if self.family != name {
            self.family = name.to_string();
            let _ = writeln!(self.text, "# TYPE {name} {kind}");
        }
    }

    fn sample(&mut self, name: &str, labels: &[(&str, &str)], v: f64) {
        let s = series(name, labels);
        let _ = writeln!(self.text, "{s} {}", num(v));
        self.map.insert(s, v);
    }

    pub fn counter(&mut self, name: &str, labels: &[(&str, &str)], v: f64) {
        self.family(name, "counter");
        self.sample(name, labels, v);
    }

    pub fn gauge(&mut self, name: &str, labels: &[(&str, &str)], v: f64) {
        self.family(name, "gauge");
        self.sample(name, labels, v);
    }

    pub fn histogram(&mut self, name: &str, labels: &[(&str, &str)], h: &Histogram) {
        self.family(name, "histogram");
        let mut acc = 0;
        let bucket = format!("{name}_bucket");
        for (i, c) in h.counts.iter().enumerate() {
            acc += c;
            let le = h.bounds.get(i).map_or("+Inf".to_string(), |b| num(*b));
            let mut l: Vec<(&str, &str)> = labels.to_vec();
            l.push(("le", &le));
            let _ = writeln!(self.text, "{} {acc}", series(&bucket, &l));
        }
        let _ = writeln!(self.text, "{} {}", series(&format!("{name}_sum"), labels), num(h.sum));
        let _ = writeln!(self.text, "{} {}", series(&format!("{name}_count"), labels), h.count);
        self.map.insert(series(&format!("{name}_sum"), labels), h.sum);
        self.map.insert(series(&format!("{name}_count"), labels), h.count as f64);
        for (q, qs) in [(0.5, "0.5"), (0.99, "0.99")] {
            let mut l: Vec<(&str, &str)> = labels.to_vec();
            l.push(("quantile", qs));
            self.map.insert(series(name, &l), h.quantile(q));
        }
    }
}

/// Serves `GET /metrics` with whatever `render` returns, until `stop`.
pub fn serve_http(listener: TcpListener, stop: Arc<AtomicBool>, render: impl Fn() -> Option<String>) {
    let _ = listener.set_nonblocking(true);
    while !stop.load(Ordering::Relaxed) {
        let (mut conn, _) = match listener.accept() {
            Ok(c) => c,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(20));
                continue;
            }
            Err(_) => continue,
        };
        let _ = conn.set_nonblocking(false);
        let _ = conn.set_read_timeout(Some(Duration::from_secs(2)));
        let mut buf = [0u8; 4096];
        let mut req = Vec::new();
        while !req.windows(4).any(|w| w == b"\r\n\r\n") && req.len() < 64 * 1024 {
            match conn.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => req.extend_from_slice(&buf[..n]),
            }
        }
        let line = String::from_utf8_lossy(&req);
        let path = line.split_whitespace().nth(1).unwrap_or("");
        let resp = if line.starts_with("GET ") && (path == "/metrics" || path.starts_with("/metrics?")) {
            match render() {
                Some(body) => format!("HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()),
                None => "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string(),
            }
        } else {
            "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string()
        };
        let _ = conn.write_all(resp.as_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histograms_and_exposition() {
        let mut h = Histogram::new(LATENCY_BUCKETS);
        for v in [40e-6, 200e-6, 200e-6, 3e-3] {
            h.observe(v);
        }
        assert_eq!(h.count(), 4);
        assert_eq!(h.quantile(0.5), 250e-6);
        assert_eq!(h.quantile(0.99), 5e-3);
        let mut e = Exposition::new();
        e.counter("kvpool_router_routes_total", &[("result", "routed"), ("cacheable", "true")], 3.0);
        e.histogram("kvpool_router_route_seconds", &[], &h);
        e.gauge("kvpool_router_info", &[("version", env!("CARGO_PKG_VERSION")), ("role", "pri\"mary")], 1.0);
        assert_eq!(e.map["kvpool_router_routes_total{cacheable=\"true\",result=\"routed\"}"], 3.0);
        assert_eq!(e.map["kvpool_router_route_seconds_count"], 4.0);
        assert!(e.text.contains("# TYPE kvpool_router_route_seconds histogram"));
        assert!(e.text.contains("kvpool_router_route_seconds_bucket{le=\"+Inf\"} 4"));
        assert!(e.text.contains("role=\"pri\\\"mary\""));
    }
}
