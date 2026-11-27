//! SDK metrics (`docs/v2/metrics.md`, prefix `kvpool_sdk_`).
//!
//! Values are exported as a flat map from series name to value, the same
//! shape as the daemon's `stats` reply: a labelled series is keyed
//! `name{label="v"}`, a histogram contributes `name_bucket{le="..."}`,
//! `name_sum` and `name_count`. The common labels `client` and `role` are
//! not part of the keys; the adapter adds them when it registers the series
//! with the engine's own metrics.

use std::collections::BTreeMap;
use std::time::Duration;

use parking_lot::Mutex;

/// Latency buckets in seconds.
pub(crate) const LATENCY_BUCKETS: [f64; 14] = [50e-6, 100e-6, 250e-6, 500e-6, 1e-3, 2.5e-3, 5e-3, 10e-3, 25e-3, 50e-3, 100e-3, 250e-3, 1.0, 5.0];

#[derive(Clone, Default)]
struct Histogram {
    buckets: [u64; LATENCY_BUCKETS.len()],
    sum: f64,
    count: u64,
}

#[derive(Default)]
struct Inner {
    values: BTreeMap<String, f64>,
    histograms: BTreeMap<String, (String, Histogram)>,
}

#[derive(Default)]
pub(crate) struct Registry {
    inner: Mutex<Inner>,
}

fn series(name: &str, labels: &[(&str, &str)]) -> String {
    if labels.is_empty() {
        return name.to_string();
    }
    let mut s = String::with_capacity(name.len() + 16 * labels.len());
    s.push_str(name);
    s.push('{');
    for (i, (k, v)) in labels.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(k);
        s.push_str("=\"");
        s.push_str(v);
        s.push('"');
    }
    s.push('}');
    s
}

impl Registry {
    pub(crate) fn add(&self, name: &str, labels: &[(&str, &str)], v: f64) {
        let key = series(name, labels);
        *self.inner.lock().values.entry(key).or_insert(0.0) += v;
    }

    pub(crate) fn inc(&self, name: &str, labels: &[(&str, &str)]) {
        self.add(name, labels, 1.0);
    }

    pub(crate) fn set(&self, name: &str, labels: &[(&str, &str)], v: f64) {
        self.inner.lock().values.insert(series(name, labels), v);
    }

    pub(crate) fn get(&self, name: &str, labels: &[(&str, &str)]) -> f64 {
        self.inner.lock().values.get(&series(name, labels)).copied().unwrap_or(0.0)
    }

    /// Sum over every label combination of `name`.
    pub(crate) fn total(&self, name: &str) -> f64 {
        let g = self.inner.lock();
        g.values.iter().filter(|(k, _)| k.as_str() == name || (k.starts_with(name) && k[name.len()..].starts_with('{'))).map(|(_, v)| v).sum()
    }

    pub(crate) fn observe(&self, name: &str, labels: &[(&str, &str)], d: Duration) {
        let secs = d.as_secs_f64();
        let key = series(name, labels);
        let mut g = self.inner.lock();
        let (_, h) = g.histograms.entry(key).or_insert_with(|| (name.to_string(), Histogram::default()));
        if let Some(i) = LATENCY_BUCKETS.iter().position(|&b| secs <= b) {
            h.buckets[i] += 1;
        }
        h.sum += secs;
        h.count += 1;
    }

    pub(crate) fn export(&self) -> BTreeMap<String, f64> {
        let g = self.inner.lock();
        let mut out = g.values.clone();
        for (key, (name, h)) in &g.histograms {
            // Labels of the series, without the braces, to merge with `le`.
            let labels = key.strip_prefix(name.as_str()).and_then(|l| l.strip_prefix('{')).and_then(|l| l.strip_suffix('}')).unwrap_or("");
            let sep = if labels.is_empty() { "" } else { "," };
            let mut cumulative = 0;
            for (b, n) in LATENCY_BUCKETS.iter().zip(h.buckets) {
                cumulative += n;
                out.insert(format!("{name}_bucket{{{labels}{sep}le=\"{b}\"}}"), cumulative as f64);
            }
            out.insert(format!("{name}_bucket{{{labels}{sep}le=\"+Inf\"}}"), h.count as f64);
            let suffix = if labels.is_empty() { String::new() } else { format!("{{{labels}}}") };
            out.insert(format!("{name}_sum{suffix}"), h.sum);
            out.insert(format!("{name}_count{suffix}"), h.count as f64);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn series_and_histograms_export_flat() {
        let r = Registry::default();
        r.inc("kvpool_sdk_timeouts_total", &[("op", "query")]);
        r.inc("kvpool_sdk_timeouts_total", &[("op", "query")]);
        r.inc("kvpool_sdk_timeouts_total", &[("op", "acquire")]);
        r.set("kvpool_sdk_epoch", &[], 7.0);
        r.observe("kvpool_sdk_rpc_seconds", &[("op", "query")], Duration::from_micros(300));
        let m = r.export();
        assert_eq!(m["kvpool_sdk_timeouts_total{op=\"query\"}"], 2.0);
        assert_eq!(r.total("kvpool_sdk_timeouts_total"), 3.0);
        assert_eq!(m["kvpool_sdk_epoch"], 7.0);
        assert_eq!(m["kvpool_sdk_rpc_seconds_bucket{op=\"query\",le=\"0.00025\"}"], 0.0);
        assert_eq!(m["kvpool_sdk_rpc_seconds_bucket{op=\"query\",le=\"0.0005\"}"], 1.0);
        assert_eq!(m["kvpool_sdk_rpc_seconds_bucket{op=\"query\",le=\"+Inf\"}"], 1.0);
        assert_eq!(m["kvpool_sdk_rpc_seconds_count{op=\"query\"}"], 1.0);
    }
}
