//! Disk-to-host promotion (package C1): admission control with a frequency
//! sketch and the host watermark, and the promotion I/O.
//!
//! While a class's host pool has room (usage below `free_watermark`) every
//! promotion is admitted. Above it a block is promoted only once it was
//! requested at least `min_frequency` times recently, so one scan over cold
//! data cannot push hot blocks out. Requests are counted in a count-min
//! sketch whose counters are halved periodically (recent frequency, not
//! all-time). Admission follows the prefix: the first refused block ends the
//! promoted run. A budget bounds the promotions in flight.

use std::sync::atomic::{AtomicI64, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Instant;

use kvpool_core::index::Promotion;
use kvpool_core::{BlockKey, ClassId};
use tracing::debug;

use crate::config::PromoteConfig;
use crate::disk::SlotIo;
use crate::node::Node;
use crate::slot::{verify, Expect};

const ROWS: usize = 4;
const MAX_COUNT: u8 = 15;

/// Count-min sketch of recent request counts.
pub struct FrequencySketch {
    rows: Vec<Vec<AtomicU8>>,
    mask: u64,
    additions: AtomicU64,
    reset_every: u64,
}

impl FrequencySketch {
    pub fn new(width: usize) -> Self {
        let width = width.next_power_of_two().max(64);
        FrequencySketch {
            rows: (0..ROWS).map(|_| (0..width).map(|_| AtomicU8::new(0)).collect()).collect(),
            mask: width as u64 - 1,
            additions: AtomicU64::new(0),
            reset_every: 10 * width as u64,
        }
    }

    fn slot(&self, key: BlockKey, row: usize) -> usize {
        const SEEDS: [u64; ROWS] = [0x9e37_79b9_7f4a_7c15, 0xc2b2_ae3d_27d4_eb4f, 0x1656_67b1_9e37_79f9, 0x27d4_eb2f_1656_67c5];
        let h = (key.0 as u64) ^ ((key.0 >> 64) as u64).rotate_left(17);
        let h = (h ^ (h >> 29)).wrapping_mul(SEEDS[row]);
        ((h >> 32) & self.mask) as usize
    }

    pub fn record(&self, key: BlockKey) {
        for r in 0..ROWS {
            let c = &self.rows[r][self.slot(key, r)];
            let _ = c.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| (v < MAX_COUNT).then_some(v + 1));
        }
        if self.additions.fetch_add(1, Ordering::Relaxed) + 1 >= self.reset_every {
            self.additions.store(0, Ordering::Relaxed);
            for row in &self.rows {
                for c in row {
                    let _ = c.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| Some(v / 2));
                }
            }
        }
    }

    pub fn estimate(&self, key: BlockKey) -> u8 {
        (0..ROWS).map(|r| self.rows[r][self.slot(key, r)].load(Ordering::Relaxed)).min().unwrap_or(0)
    }
}

/// A shared budget of units (blocks).
pub struct Budget {
    avail: AtomicI64,
}

impl Budget {
    pub fn new(units: usize) -> Arc<Self> {
        Arc::new(Budget { avail: AtomicI64::new(units as i64) })
    }

    /// Takes up to `n` units; returns how many were taken.
    pub fn take_up_to(&self, n: usize) -> usize {
        let mut cur = self.avail.load(Ordering::Acquire);
        loop {
            let t = (n as i64).min(cur.max(0));
            if t == 0 {
                return 0;
            }
            match self.avail.compare_exchange_weak(cur, cur - t, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return t as usize,
                Err(c) => cur = c,
            }
        }
    }

    /// Takes exactly `n` units or nothing.
    pub fn take(&self, n: usize) -> bool {
        self.avail.fetch_update(Ordering::AcqRel, Ordering::Acquire, |a| (a >= n as i64).then(|| a - n as i64)).is_ok()
    }

    pub fn give(&self, n: usize) {
        self.avail.fetch_add(n as i64, Ordering::AcqRel);
    }

    pub fn available(&self) -> i64 {
        self.avail.load(Ordering::Acquire)
    }
}

pub struct PromoteAdmission {
    cfg: PromoteConfig,
    sketch: FrequencySketch,
    pub budget: Arc<Budget>,
}

impl PromoteAdmission {
    pub fn new(cfg: PromoteConfig) -> Self {
        PromoteAdmission { cfg, sketch: FrequencySketch::new(cfg.sketch_width), budget: Budget::new(cfg.inflight_blocks) }
    }

    /// Counts a request for each of `candidates` (disk-only blocks in chain
    /// order) and returns how many leading ones may be promoted at
    /// `host_usage`, and how many of those the policy wanted but the
    /// in-flight budget could not cover. The granted units of the budget
    /// are taken and must be given back as promotions finish (or are not
    /// started).
    pub fn admit(&self, candidates: &[BlockKey], host_usage: f32) -> Admitted {
        for &k in candidates {
            self.sketch.record(k);
        }
        let wanted = if host_usage < self.cfg.free_watermark {
            candidates.len()
        } else {
            candidates.iter().take_while(|&&k| self.sketch.estimate(k) >= self.cfg.min_frequency).count()
        };
        let granted = self.budget.take_up_to(wanted);
        Admitted { granted, over_budget: wanted - granted }
    }

    /// Blocks whose promotion holds budget now.
    pub fn in_flight(&self) -> usize {
        (self.cfg.inflight_blocks as i64 - self.budget.available()).max(0) as usize
    }
}

/// Answer of [`PromoteAdmission::admit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Admitted {
    pub granted: usize,
    /// Wanted by the policy, refused for lack of in-flight budget.
    pub over_budget: usize,
}

/// Promotions grouped for submission: blocks per device job.
const JOB_BLOCKS: usize = 64;

impl Node {
    /// Starts the I/O of promotions the index handed out. `budget` units were
    /// taken for at least `promos.len()` blocks; one is returned per finished
    /// promotion.
    pub(crate) fn start_promotions(self: &Arc<Self>, promos: Vec<Promotion>) {
        if promos.is_empty() {
            return;
        }
        let mut by_dev: std::collections::BTreeMap<(u8, ClassId), Vec<Promotion>> = Default::default();
        for p in promos {
            self.mark_source(p.key, kvpool_core::Tier::Disk);
            by_dev.entry((p.dev, p.host.class)).or_default().push(p);
        }
        for ((dev, class), items) in by_dev {
            let Some(c) = self.host.class(class) else {
                self.finish_promotions(&items, &[], false, Instant::now());
                continue;
            };
            let slot_bytes = c.slot_bytes as usize;
            for part in items.chunks(JOB_BLOCKS) {
                let part = part.to_vec();
                let ios: Vec<SlotIo> = part
                    .iter()
                    .map(|p| SlotIo { slot: p.disk.slot, offset: 0, buf: c.slot_ptr(p.host.slot).expect("index slots lie in the pool"), len: slot_bytes })
                    .collect();
                self.xfer_promote.begin(part.len() as u64);
                let started = Instant::now();
                let node = self.clone();
                let done: crate::disk::Done = Box::new(move |res| {
                    if let Err(e) = &res {
                        debug!(dev, error = %e, "promotion read failed");
                    }
                    let ok: Vec<bool> = part.iter().map(|p| res.is_ok() && node.promoted_slot_holds(p)).collect();
                    // The kernel may still write the host slots of a job its
                    // ring lost track of: they are retired, not freed.
                    let stuck = matches!(res, Err(crate::disk::IoError::Stuck { .. }));
                    node.finish_promotions(&part, &ok, stuck, started);
                    if res.is_err() {
                        node.sync_devices();
                    }
                    node.trace_promotion(dev, &ok, started);
                });
                match self.disks.device(dev) {
                    // SAFETY: each host slot is a DAEMON fill owned by this
                    // promotion until `finish_promotion`, run by `done`.
                    Some(d) => unsafe { d.submit(class, ios, false, done) },
                    None => done(Err(crate::disk::IoError::Offline(dev))),
                }
            }
        }
    }

    /// Sampled `kvpool::trace` record of one promotion job.
    fn trace_promotion(&self, dev: u8, ok: &[bool], started: Instant) {
        let n = self.promotions_done.fetch_add(1, Ordering::Relaxed);
        if self.trace_every == 0 || n % self.trace_every != 0 {
            return;
        }
        let rec = serde_json::json!({
            "event": "promote",
            "node": self.cfg.node_name,
            "dev": dev,
            "blocks": ok.len(),
            "ok": ok.iter().filter(|x| **x).count(),
            "ms": started.elapsed().as_secs_f64() * 1e3,
        });
        tracing::info!(target: "kvpool::trace", "{rec}");
    }

    fn promoted_slot_holds(&self, p: &Promotion) -> bool {
        let Some(c) = self.host.class(p.host.class) else { return false };
        // SAFETY: the slot was just filled for this promotion; nobody else
        // reads or writes it until it is published.
        let Some(slot) = (unsafe { self.host.slot(p.host.class, p.host.slot) }) else { return false };
        let expect = Expect {
            fingerprint: self.schema.fingerprint,
            key: p.key,
            data_bytes: c.data_bytes as usize,
            generation: Some(p.disk.generation),
            check_data: p.verify && self.cfg.verify_recovered,
        };
        verify(slot, &expect).is_some()
    }

    /// Reports promotions to the index; `ok` shorter than `items` counts the
    /// rest as failed. `retire` ends them all as failed with their host slots
    /// retired (`BlockIndex::retire_fill`).
    fn finish_promotions(&self, items: &[Promotion], ok: &[bool], retire: bool, started: Instant) {
        let now = self.now_ms();
        let mut keys = Vec::with_capacity(items.len());
        let mut waiters = Vec::new();
        let (mut good, mut bytes) = (0u64, 0u64);
        for (i, p) in items.iter().enumerate() {
            let success = !retire && ok.get(i).copied().unwrap_or(false);
            let out = if retire { self.index.retire_fill(p.key, p.host, now) } else { self.index.finish_promotion(p, success, now) };
            waiters.extend(out.waiters);
            if success {
                good += 1;
                bytes += self.host.class(p.host.class).map_or(0, |c| c.slot_bytes);
            }
            self.clear_source(p.key);
            keys.push(p.key);
        }
        let n = items.len() as u64;
        self.xfer_promote.end(n, bytes, n - good);
        self.metrics.promotions.add("ok", good);
        self.metrics.promotions.add("error", n - good);
        self.metrics.promote_bytes.fetch_add(bytes, Ordering::Relaxed);
        let secs = started.elapsed();
        for _ in 0..n {
            self.metrics.promotion_seconds.observe_duration(secs);
        }
        self.promote.budget.give(items.len());
        self.resolve(&keys, &waiters);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> PromoteConfig {
        PromoteConfig { inflight_blocks: 10, free_watermark: 0.8, min_frequency: 2, sketch_width: 1024 }
    }

    fn adm(granted: usize, over_budget: usize) -> Admitted {
        Admitted { granted, over_budget }
    }

    #[test]
    fn cold_blocks_wait_for_a_second_request_under_pressure() {
        let a = PromoteAdmission::new(cfg());
        let keys: Vec<BlockKey> = (1..=4).map(BlockKey).collect();
        assert_eq!(a.admit(&keys[..2], 0.5), adm(2, 0), "room left: everything is admitted");
        a.budget.give(2);
        assert_eq!(a.admit(&keys[2..], 0.95), adm(0, 0), "first request under pressure: cold, not over budget");
        assert_eq!(a.admit(&keys[2..], 0.95), adm(2, 0), "second request");
        a.budget.give(2);
        // Key 9 is new: admission stops at the first refusal.
        let mixed = [keys[2], BlockKey(9), keys[3]];
        assert_eq!(a.admit(&mixed, 0.95), adm(1, 0));
        a.budget.give(1);
    }

    #[test]
    fn the_budget_bounds_promotions_in_flight() {
        let a = PromoteAdmission::new(cfg());
        let keys: Vec<BlockKey> = (1..=30).map(BlockKey).collect();
        assert_eq!(a.admit(&keys, 0.0), adm(10, 20));
        assert_eq!(a.in_flight(), 10);
        assert_eq!(a.admit(&keys, 0.0), adm(0, 30), "an exhausted budget refuses what the policy wants");
        a.budget.give(3);
        assert_eq!(a.admit(&keys, 0.0), adm(3, 27));
        assert!(!a.budget.take(1));
        a.budget.give(5);
        assert!(a.budget.take(5) && !a.budget.take(1));
    }

    #[test]
    fn sketch_counts_decay() {
        let s = FrequencySketch::new(64);
        for _ in 0..20 {
            s.record(BlockKey(5));
        }
        assert_eq!(s.estimate(BlockKey(5)), MAX_COUNT);
        assert_eq!(s.estimate(BlockKey(6 << 70)), 0);
        for i in 0..640 {
            s.record(BlockKey(1000 + i));
        }
        assert!(s.estimate(BlockKey(5)) < MAX_COUNT, "halved after the reset period");
    }
}
