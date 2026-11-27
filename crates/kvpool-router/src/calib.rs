//! Online calibration. Rates start at the configured priors and move towards
//! what daemons (`node_stats`: cumulative bytes and busy time per transfer
//! path, RDMA byte counters, rail health) and engines (`replica_load`:
//! transfer counters, prefill tokens per step) report, as exponentially
//! weighted averages clamped to a band around the prior, so one bad sample
//! cannot drive a decision far off.

use std::collections::VecDeque;

use kvpool_core::{LoadReport, PoolEpoch, TransferCounters};
use kvpool_proto::stream::{NodeStats, XferStat};

use crate::config::Config;
use crate::timers::{diff_s, secs, Time};

/// Bytes a delta must carry before it says anything about a bandwidth.
const MIN_SAMPLE_BYTES: u64 = 1 << 20;

#[derive(Clone, Copy, Debug)]
pub struct Ewma {
    value: f64,
    prior: f64,
    samples: u64,
}

impl Ewma {
    pub fn new(prior: f64) -> Self {
        Ewma { value: prior, prior, samples: 0 }
    }

    pub fn get(&self) -> f64 {
        self.value
    }

    pub fn samples(&self) -> u64 {
        self.samples
    }

    /// Early samples weigh more (1/2, 1/3, ...) until `alpha` takes over;
    /// the result stays within `[lo, hi]` times the prior.
    pub fn observe(&mut self, sample: f64, alpha: f64, (lo, hi): (f64, f64)) {
        if !sample.is_finite() || sample <= 0.0 {
            return;
        }
        let w = alpha.max(1.0 / (self.samples as f64 + 2.0));
        self.samples += 1;
        self.value = ((1.0 - w) * self.value + w * sample).clamp(lo * self.prior, hi * self.prior);
    }
}

#[derive(Clone, Copy, Debug)]
struct NodeSample {
    at_ms: u64,
    promote: XferStat,
    pull: XferStat,
    read_bytes: u64,
    granted_bytes: u64,
}

/// Transfer state of one node.
#[derive(Clone, Debug)]
pub struct NodeCalib {
    epoch: Option<PoolEpoch>,
    last: Option<NodeSample>,
    /// Disk to host bandwidth while promotions run.
    pub disk_bw: Ewma,
    /// RDMA pull bandwidth into this node while pulls run.
    pub rdma_bw: Ewma,
    /// Measured RDMA receive and transmit rates (bytes/s).
    pub rx_rate: f64,
    pub tx_rate: f64,
    /// RDMA capacity scaled by the share of rails up.
    pub capacity: f64,
    /// Host slots in use and in total (all classes).
    pub host_used: u64,
    pub host_slots: u64,
    booked: VecDeque<(Time, f64, f64)>,
}

impl NodeCalib {
    pub fn new(cfg: &Config) -> Self {
        NodeCalib {
            epoch: None,
            last: None,
            disk_bw: Ewma::new(cfg.disk_bytes_per_s),
            rdma_bw: Ewma::new(cfg.pull_bytes_per_s),
            rx_rate: 0.0,
            tx_rate: 0.0,
            capacity: cfg.nic_bytes_per_s,
            host_used: 0,
            host_slots: 0,
            booked: VecDeque::new(),
        }
    }

    /// Forgets counter baselines and rates (subscription lost); learned
    /// bandwidths are properties of the hardware and stay.
    pub fn reset_counters(&mut self) {
        self.epoch = None;
        self.last = None;
        self.rx_rate = 0.0;
        self.tx_rate = 0.0;
        self.booked.clear();
    }

    pub fn observe(&mut self, s: &NodeStats, cfg: &Config) {
        if s.rails_total > 0 {
            self.capacity = cfg.nic_bytes_per_s * s.rails_up as f64 / s.rails_total as f64;
        }
        self.host_slots = s.classes.iter().map(|c| c.host_slots as u64).sum();
        self.host_used = s.classes.iter().map(|c| c.host_slots.saturating_sub(c.host_free) as u64).sum();
        let cur = NodeSample { at_ms: s.at_ms, promote: s.promote, pull: s.rdma_pull, read_bytes: s.rdma_read_bytes, granted_bytes: s.rdma_granted_bytes };
        if self.epoch != Some(s.epoch) {
            self.epoch = Some(s.epoch);
            self.last = Some(cur);
            self.rx_rate = 0.0;
            self.tx_rate = 0.0;
            return;
        }
        let Some(prev) = self.last else {
            self.last = Some(cur);
            return;
        };
        let dt = cur.at_ms.saturating_sub(prev.at_ms) as f64 / 1000.0;
        if dt < 0.05 {
            return;
        }
        let bw = |a: XferStat, b: XferStat| -> Option<f64> {
            let (bytes, busy) = (b.bytes.checked_sub(a.bytes)?, b.busy_us.checked_sub(a.busy_us)?);
            (bytes >= MIN_SAMPLE_BYTES && busy > 0).then(|| bytes as f64 / (busy as f64 / 1e6))
        };
        let band = (0.05, 4.0);
        if let Some(v) = bw(prev.promote, cur.promote) {
            self.disk_bw.observe(v, cfg.calib_alpha, band);
        }
        if let Some(v) = bw(prev.pull, cur.pull) {
            self.rdma_bw.observe(v, cfg.calib_alpha, band);
        }
        self.rx_rate = cur.pull.bytes.saturating_sub(prev.pull.bytes) as f64 / dt;
        // Peers' receipts count what was really read; grants overcount reads
        // that ended early but are all an older daemon reports.
        let tx = if cur.read_bytes > 0 { cur.read_bytes.saturating_sub(prev.read_bytes) } else { cur.granted_bytes.saturating_sub(prev.granted_bytes) };
        self.tx_rate = tx as f64 / dt;
        self.last = Some(cur);
    }

    /// Records a transfer the router started (gather plan).
    pub fn book(&mut self, now: Time, rx: f64, tx: f64, cfg: &Config) {
        let window = secs(cfg.link_window_s);
        while self.booked.front().is_some_and(|b| b.0 + window < now) {
            self.booked.pop_front();
        }
        self.booked.push_back((now, rx, tx));
    }

    /// Free receive and transmit bandwidth, never below `min_link_fraction`
    /// of capacity.
    pub fn headroom(&self, now: Time, cfg: &Config) -> (f64, f64) {
        let window = cfg.link_window_s.max(1e-3);
        let (rx, tx) = self.booked.iter().filter(|b| diff_s(now, b.0) <= window).fold((0.0, 0.0), |(rx, tx), b| (rx + b.1, tx + b.2));
        let (rx, tx) = (self.rx_rate.max(rx / window), self.tx_rate.max(tx / window));
        let floor = self.capacity.max(1.0) * cfg.min_link_fraction;
        ((self.capacity - rx).max(floor), (self.capacity - tx).max(floor))
    }

    /// Expected share of this node's held blocks that are on disk only.
    pub fn disk_fraction(&self, held_blocks: u64) -> f64 {
        if held_blocks == 0 || self.host_slots == 0 {
            return 0.0;
        }
        (held_blocks.saturating_sub(self.host_used) as f64 / held_blocks as f64).clamp(0.0, 1.0)
    }
}

/// Learned rates of one replica.
#[derive(Clone, Debug)]
pub struct ReplicaCalib {
    /// Prefill seconds per token at zero context (`a` of the model).
    pub prefill_a: Ewma,
    /// Host-to-GPU seconds per cached prompt token.
    pub h2d_s_per_token: Ewma,
    last_xfer: Option<TransferCounters>,
}

impl ReplicaCalib {
    pub fn new(cfg: &Config) -> Self {
        ReplicaCalib { prefill_a: Ewma::new(cfg.prefill_s_per_token), h2d_s_per_token: Ewma::new(cfg.h2d_s_per_ktok / 1000.0), last_xfer: None }
    }

    /// New session: transfer counters restart.
    pub fn reset_counters(&mut self) {
        self.last_xfer = None;
    }

    /// `ctx_mean`: mean cached context of the requests the step prefilled.
    pub fn observe(&mut self, r: &LoadReport, bytes_per_token: f64, ctx_mean: f64, cfg: &Config) {
        if r.step_prefill_tokens >= cfg.rate_min_step_tokens && r.step_ms > 0.0 {
            let per_token = r.step_ms as f64 / 1000.0 / r.step_prefill_tokens as f64;
            let a = per_token / (1.0 + (ctx_mean + r.step_prefill_tokens as f64 / 2.0) / cfg.prefill_ctx_scale_tokens);
            self.prefill_a.observe(a, cfg.calib_alpha, cfg.prefill_rate_bounds);
        }
        let cur = r.transfer;
        if let Some(prev) = self.last_xfer {
            if cur.h2d_bytes >= prev.h2d_bytes && cur.h2d_busy_us >= prev.h2d_busy_us {
                let (bytes, busy) = (cur.h2d_bytes - prev.h2d_bytes, cur.h2d_busy_us - prev.h2d_busy_us);
                if bytes < MIN_SAMPLE_BYTES {
                    // Too little to measure; keep accumulating from `prev`.
                    return;
                }
                if busy > 0 {
                    let tokens = bytes as f64 / bytes_per_token.max(1.0);
                    self.h2d_s_per_token.observe(busy as f64 / 1e6 / tokens, cfg.calib_alpha, cfg.h2d_bounds);
                }
            }
        }
        self.last_xfer = Some(cur);
    }

    /// Prefill seconds of `n` new tokens after `ctx` cached ones.
    pub fn prefill_s(&self, n: f64, ctx: f64, cfg: &Config) -> f64 {
        prefill_s(self.prefill_a.get(), n, ctx, cfg)
    }
}

pub fn prefill_s(a: f64, n: f64, ctx: f64, cfg: &Config) -> f64 {
    a * n * (1.0 + (ctx + n / 2.0) / cfg.prefill_ctx_scale_tokens)
}

/// `n` tokens after `ctx`, in "zero-context tokens": the quantity that,
/// times a replica's `a`, is its prefill time. Queues are kept in this unit
/// so a change of `a` reprices them without a pass over the queue.
pub fn work_tokens(n: f64, ctx: f64, cfg: &Config) -> f64 {
    n * (1.0 + (ctx + n / 2.0) / cfg.prefill_ctx_scale_tokens)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kvpool_core::ReplicaName;
    use kvpool_proto::stream::ClassUsage;

    fn report(step_prefill: u32, step_ms: f32, h2d_bytes: u64, h2d_busy_us: u64) -> LoadReport {
        LoadReport {
            replica: ReplicaName::new("r").unwrap(),
            seq: 1,
            at_ms: 0,
            waiting: vec![],
            prefilling: vec![],
            decoding: 0,
            decoding_kv_tokens: 0,
            kv_usage: 0.0,
            step_tokens: step_prefill,
            step_ms,
            step_prefill_tokens: step_prefill,
            transfer: TransferCounters { h2d_bytes, h2d_busy_us, ..Default::default() },
        }
    }

    #[test]
    fn replica_rates_follow_reports_within_bounds() {
        let cfg = Config::default();
        let mut c = ReplicaCalib::new(&cfg);
        // 8192 tokens in 300 ms at no context: 36.6 us/token.
        for _ in 0..200 {
            c.observe(&report(8192, 300.0, 0, 0), 1827.0, 0.0, &cfg);
        }
        let expect = 0.3 / 8192.0 / (1.0 + 4096.0 / cfg.prefill_ctx_scale_tokens);
        assert!((c.prefill_a.get() - expect).abs() / expect < 0.01, "{}", c.prefill_a.get());
        // Small steps teach nothing.
        let before = c.prefill_a.get();
        c.observe(&report(100, 1000.0, 0, 0), 1827.0, 0.0, &cfg);
        assert_eq!(c.prefill_a.get(), before);
        // 1827 B/token, 182.7 MB in 180 ms: 1.8 us/token.
        c.observe(&report(0, 0.0, 0, 0), 1827.0, 0.0, &cfg);
        for i in 1..=100u64 {
            c.observe(&report(0, 0.0, i * 182_700_000, i * 180_000), 1827.0, 0.0, &cfg);
        }
        assert!((c.h2d_s_per_token.get() - 1.8e-6).abs() < 0.05e-6, "{}", c.h2d_s_per_token.get());
        // Absurd samples are clamped to the band.
        for i in 101..=400u64 {
            c.observe(&report(0, 0.0, i * 182_700_000, i * 180_000 + (i - 100) * 1_000_000_000), 1827.0, 0.0, &cfg);
        }
        assert!(c.h2d_s_per_token.get() <= cfg.h2d_s_per_ktok / 1000.0 * cfg.h2d_bounds.1 + 1e-12);
    }

    #[test]
    fn node_rates_and_headroom() {
        let cfg = Config::default();
        let mut n = NodeCalib::new(&cfg);
        let stats = |at_ms: u64, pull: u64, busy: u64, read: u64| NodeStats {
            node: "n0".into(),
            epoch: PoolEpoch(1),
            at_ms,
            classes: vec![ClassUsage { class: kvpool_core::ClassId(0), host_slots: 100, host_free: 40, disk_slots: 0, disk_free: 0 }],
            rdma_pull: XferStat { bytes: pull, ops: 1, busy_us: busy, failures: 0 },
            rdma_read_bytes: read,
            rails_up: 4,
            rails_total: 8,
            ..Default::default()
        };
        n.observe(&stats(1000, 0, 0, 0), &cfg);
        n.observe(&stats(2000, 20_000_000_000, 1_000_000, 50_000_000_000), &cfg);
        assert_eq!(n.capacity, 100e9, "half the rails");
        assert!((n.rx_rate - 20e9).abs() < 1.0 && (n.tx_rate - 50e9).abs() < 1.0);
        assert!(n.rdma_bw.get() < cfg.pull_bytes_per_s, "20 GB/s sample pulls the 36 GB/s prior down");
        let (rx, tx) = n.headroom(0, &cfg);
        assert!((rx - 80e9).abs() < 1.0 && (tx - 50e9).abs() < 1.0);
        n.book(0, 99.5e9, 0.0, &cfg);
        assert_eq!(n.headroom(0, &cfg).0, 100e9 * cfg.min_link_fraction);
        assert!((n.headroom(secs(2.0), &cfg).0 - 80e9).abs() < 1.0, "bookings age out");
        assert!((n.disk_fraction(100) - 0.4).abs() < 1e-9);
        // A restarted daemon (new epoch) restarts the baselines.
        let mut s = stats(3000, 5, 5, 5);
        s.epoch = PoolEpoch(2);
        n.observe(&s, &cfg);
        assert_eq!(n.rx_rate, 0.0);
    }
}
