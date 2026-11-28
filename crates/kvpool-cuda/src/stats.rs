//! Export of `EngineStats` under the `kvpool_transfer_*` names of
//! `docs/metrics.md`.
//!
//! The shape is the SDK's flat series map: a labelled series is keyed
//! `name{a="x",b="y"}` with labels in alphabetical order, and a histogram
//! contributes cumulative `name_bucket{...,le="..."}` series (ending with
//! `le="+Inf"`), `name_sum` and `name_count`. The common labels `client` and
//! `role` are added by the adapter.

use std::collections::BTreeMap;

use crate::{EngineStats, FailReason, Histogram, JobKind, PrefaultMethod, BANDWIDTH_BUCKETS, D2H, H2D, JOB_SECONDS_BUCKETS};

const DIRS: [(usize, &str); 2] = [(H2D, "h2d"), (D2H, "d2h")];

fn histogram<const N: usize>(out: &mut BTreeMap<String, f64>, name: &str, labels: &str, bounds: &[f64; N], h: &Histogram<N>) {
    let mut cumulative = 0;
    for (b, n) in bounds.iter().zip(h.buckets) {
        cumulative += n;
        out.insert(format!("{name}_bucket{{{labels},le=\"{b}\"}}"), cumulative as f64);
    }
    out.insert(format!("{name}_bucket{{{labels},le=\"+Inf\"}}"), h.count as f64);
    out.insert(format!("{name}_sum{{{labels}}}"), h.sum);
    out.insert(format!("{name}_count{{{labels}}}"), h.count as f64);
}

impl EngineStats {
    /// Every `kvpool_transfer_*` series, keyed by series name. Labelled
    /// counters are present for every label combination, zero or not.
    pub fn metrics(&self) -> BTreeMap<String, f64> {
        let mut m = BTreeMap::new();
        let per_dir = [(self.h2d_bytes, self.h2d_busy_us, self.h2d_jobs), (self.d2h_bytes, self.d2h_busy_us, self.d2h_jobs)];
        for (d, dir) in DIRS {
            let (bytes, busy_us, jobs) = per_dir[d];
            m.insert(format!("kvpool_transfer_bytes_total{{dir=\"{dir}\"}}"), bytes as f64);
            m.insert(format!("kvpool_transfer_busy_seconds_total{{dir=\"{dir}\"}}"), busy_us as f64 / 1e6);
            m.insert(format!("kvpool_transfer_jobs_total{{dir=\"{dir}\"}}"), jobs as f64);
            histogram(&mut m, "kvpool_transfer_bandwidth_bytes_per_second", &format!("dir=\"{dir}\""), &BANDWIDTH_BUCKETS, &self.bandwidth[d]);
        }
        for kind in JobKind::ALL {
            let k = kind.label();
            histogram(&mut m, "kvpool_transfer_job_seconds", &format!("kind=\"{k}\""), &JOB_SECONDS_BUCKETS, &self.job_seconds[kind as usize]);
            for reason in FailReason::ALL {
                m.insert(format!("kvpool_transfer_jobs_failed_total{{kind=\"{k}\",reason=\"{}\"}}", reason.label()), self.failed(kind, reason) as f64);
            }
        }
        m.insert("kvpool_transfer_staging_bytes".into(), self.staging_bytes as f64);
        m.insert("kvpool_transfer_registered_host_bytes".into(), self.registered_host_bytes as f64);
        m.insert("kvpool_transfer_staging_in_use_bytes".into(), self.staging_in_use as f64);
        m.insert("kvpool_transfer_gpu_staging_in_use_bytes".into(), self.gpu_staging_in_use as f64);
        m.insert("kvpool_transfer_staging_exhausted_total".into(), self.staging_exhausted as f64);
        m.insert("kvpool_transfer_inflight_jobs".into(), self.inflight_jobs as f64);
        m.insert("kvpool_transfer_zero_copy".into(), if self.zero_copy { 1.0 } else { 0.0 });
        let pf = &self.prefault;
        m.insert("kvpool_transfer_prefault_bytes_total".into(), pf.bytes_total as f64);
        m.insert("kvpool_transfer_prefault_view_bytes".into(), pf.view_bytes as f64);
        m.insert("kvpool_transfer_prefault_pending_bytes".into(), pf.pending_bytes() as f64);
        m.insert("kvpool_transfer_prefault_complete".into(), if pf.complete { 1.0 } else { 0.0 });
        for method in PrefaultMethod::ALL {
            m.insert(format!("kvpool_transfer_prefault_method{{method=\"{}\"}}", method.label()), if pf.method == method { 1.0 } else { 0.0 });
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stats_export_under_the_registry_names() {
        let mut s = EngineStats { h2d_bytes: 4096, h2d_busy_us: 2_000_000, staging_exhausted: 3, ..EngineStats::default() };
        s.jobs_failed[JobKind::Load as usize][FailReason::Cuda as usize] = 2;
        s.job_seconds[JobKind::Stage as usize].observe(&JOB_SECONDS_BUCKETS, 300e-6);
        s.job_seconds[JobKind::Stage as usize].observe(&JOB_SECONDS_BUCKETS, 9.0);
        s.bandwidth[H2D].observe(&BANDWIDTH_BUCKETS, 25e9);
        let m = s.metrics();
        assert_eq!(m["kvpool_transfer_bytes_total{dir=\"h2d\"}"], 4096.0);
        assert_eq!(m["kvpool_transfer_busy_seconds_total{dir=\"h2d\"}"], 2.0);
        assert_eq!(m["kvpool_transfer_jobs_failed_total{kind=\"load\",reason=\"cuda\"}"], 2.0);
        assert_eq!(m["kvpool_transfer_jobs_failed_total{kind=\"scatter\",reason=\"shutdown\"}"], 0.0);
        assert_eq!(m.keys().filter(|k| k.starts_with("kvpool_transfer_jobs_failed_total{")).count(), 16);
        assert_eq!(m["kvpool_transfer_job_seconds_bucket{kind=\"stage\",le=\"0.00025\"}"], 0.0);
        assert_eq!(m["kvpool_transfer_job_seconds_bucket{kind=\"stage\",le=\"0.0005\"}"], 1.0);
        assert_eq!(m["kvpool_transfer_job_seconds_bucket{kind=\"stage\",le=\"5\"}"], 1.0);
        assert_eq!(m["kvpool_transfer_job_seconds_bucket{kind=\"stage\",le=\"+Inf\"}"], 2.0);
        assert_eq!(m["kvpool_transfer_job_seconds_count{kind=\"stage\"}"], 2.0);
        assert_eq!(m["kvpool_transfer_bandwidth_bytes_per_second_bucket{dir=\"h2d\",le=\"20000000000\"}"], 0.0);
        assert_eq!(m["kvpool_transfer_bandwidth_bytes_per_second_bucket{dir=\"h2d\",le=\"40000000000\"}"], 1.0);
        assert_eq!(m["kvpool_transfer_bandwidth_bytes_per_second_sum{dir=\"h2d\"}"], 25e9);
        assert_eq!(m["kvpool_transfer_bandwidth_bytes_per_second_count{dir=\"d2h\"}"], 0.0);
        assert_eq!(m["kvpool_transfer_staging_exhausted_total"], 3.0);
        assert_eq!(m["kvpool_transfer_zero_copy"], 0.0);
        assert_eq!(m["kvpool_transfer_prefault_method{method=\"off\"}"], 1.0);
        assert_eq!(m["kvpool_transfer_prefault_pending_bytes"], 0.0);
        let s = EngineStats { prefault: crate::PrefaultStats { method: PrefaultMethod::Touch, bytes_total: 12 << 20, view_bytes: 8 << 20, done_bytes: 3 << 20, complete: false }, ..EngineStats::default() };
        let m = s.metrics();
        assert_eq!(m["kvpool_transfer_prefault_bytes_total"], (12 << 20) as f64);
        assert_eq!(m["kvpool_transfer_prefault_view_bytes"], (8 << 20) as f64);
        assert_eq!(m["kvpool_transfer_prefault_pending_bytes"], (5 << 20) as f64);
        assert_eq!(m["kvpool_transfer_prefault_complete"], 0.0);
        assert_eq!(m.keys().filter(|k| k.starts_with("kvpool_transfer_prefault_method{")).count(), 5);
        assert_eq!(m["kvpool_transfer_prefault_method{method=\"touch\"}"], 1.0);
        assert_eq!(m["kvpool_transfer_prefault_method{method=\"off\"}"], 0.0);
    }
}
