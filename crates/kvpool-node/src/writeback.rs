//! Selective write-back (package C1): the `admit` policy given to
//! `BlockIndex::take_writebacks` and the host-to-disk copy loop.
//!
//! A host-ready block without a disk copy is written back when it was read
//! at least `min_hits` times, when it is at least `min_chain_blocks` deep in
//! its chain (a long session prefix), or, once the class's host usage passes
//! `pressure_watermark`, unconditionally, so eviction does not lose blocks.
//! Everything else stays host-only until it qualifies.
//!
//! The copy writes the slot's data straight from the host pool and the last
//! page from a staging buffer, because the disk copy's header names the disk
//! slot's generation. The loop polls the index with a back-off while there
//! is nothing to admit and after failed batches.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Weak};
use std::time::Duration;

use kvpool_core::header::SlotHeader;
use kvpool_core::index::{CopyTier, WriteBack, WritebackCandidate};
use kvpool_core::{AlignedBuf, ClassId, PAGE};
use parking_lot::{Condvar, Mutex};
use tracing::{info, warn};

use crate::config::WritebackConfig;
use crate::disk::SlotIo;
use crate::metrics::Metrics;
use crate::node::Node;

/// Why a candidate was admitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    Hit,
    Chain,
    Pressure,
}

impl Reason {
    pub fn label(self) -> &'static str {
        match self {
            Reason::Hit => "hit",
            Reason::Chain => "chain",
            Reason::Pressure => "pressure",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct WritebackPolicy {
    pub cfg: WritebackConfig,
}

impl WritebackPolicy {
    pub fn decide(&self, c: &WritebackCandidate) -> Option<Reason> {
        if c.hits >= self.cfg.min_hits.max(1) {
            Some(Reason::Hit)
        } else if c.depth >= self.cfg.min_chain_blocks {
            Some(Reason::Chain)
        } else if c.host_usage >= self.cfg.pressure_watermark {
            Some(Reason::Pressure)
        } else {
            None
        }
    }

    /// `decide` with the candidate and admission counters.
    pub fn admit(&self, c: &WritebackCandidate, m: &Metrics) -> bool {
        m.writeback_candidates.fetch_add(1, Ordering::Relaxed);
        match self.decide(c) {
            Some(r) => {
                m.writeback_admitted.add(r.label(), 1);
                true
            }
            None => false,
        }
    }
}

/// Wakes the write-back loop when new blocks were published.
#[derive(Default)]
pub struct Wake {
    flag: Mutex<bool>,
    cv: Condvar,
}

impl Wake {
    pub fn notify(&self) {
        *self.flag.lock() = true;
        self.cv.notify_all();
    }

    fn wait(&self, d: Duration) {
        let mut f = self.flag.lock();
        if !*f {
            self.cv.wait_for(&mut f, d);
        }
        *f = false;
    }
}

const IDLE_MIN: Duration = Duration::from_millis(20);
const IDLE_MAX: Duration = Duration::from_millis(500);
const RETRY_MAX: Duration = Duration::from_secs(1);

pub(crate) fn run(weak: Weak<Node>) {
    let mut idle = IDLE_MIN;
    loop {
        let Some(node) = weak.upgrade() else { return };
        if node.is_shut_down() {
            return;
        }
        let wake = node.wb_wake.clone();
        if node.disks.devices_up() == 0 || node.wb_inflight.load(Ordering::Acquire) >= node.cfg.writeback.inflight_batches {
            drop(node);
            wake.wait(IDLE_MIN);
            continue;
        }
        let policy = node.wb_policy;
        let now = node.now_ms();
        let wbs = node.index.take_writebacks(node.cfg.writeback.batch_blocks, &mut |c| policy.admit(c, &node.metrics), now);
        let found = !wbs.is_empty();
        if found {
            idle = IDLE_MIN;
            node.submit_writebacks(wbs);
        } else {
            idle = (idle * 2).min(IDLE_MAX);
        }
        let wait = if node.wb_failed.swap(false, Ordering::AcqRel) {
            node.wb_retry.lock().bump()
        } else {
            node.wb_retry.lock().reset();
            if found {
                Duration::ZERO
            } else {
                idle
            }
        };
        drop(node);
        if !wait.is_zero() {
            wake.wait(wait);
        }
    }
}

/// Back-off after failed batches.
pub struct Retry {
    delay: Duration,
}

impl Default for Retry {
    fn default() -> Self {
        Retry { delay: Duration::ZERO }
    }
}

impl Retry {
    fn bump(&mut self) -> Duration {
        self.delay = (self.delay * 2).clamp(IDLE_MIN, RETRY_MAX);
        self.delay
    }

    fn reset(&mut self) {
        if self.delay > Duration::ZERO {
            info!("write-back recovered");
        }
        self.delay = Duration::ZERO;
    }
}

struct Staged {
    wb: WriteBack,
    /// Last page of the slot with the disk header; `None` when the host
    /// copy's header is damaged.
    tail: Option<AlignedBuf>,
}

impl Node {
    pub(crate) fn submit_writebacks(self: &Arc<Self>, wbs: Vec<WriteBack>) {
        let mut by_dev: BTreeMap<(u8, ClassId), Vec<Staged>> = BTreeMap::new();
        for wb in wbs {
            let tail = self.stage_tail(&wb);
            by_dev.entry((wb.dev, wb.host.class)).or_default().push(Staged { wb, tail });
        }
        for ((dev, class), staged) in by_dev {
            let (good, bad): (Vec<Staged>, Vec<Staged>) = staged.into_iter().partition(|s| s.tail.is_some());
            if !bad.is_empty() {
                let now = self.now_ms();
                warn!(blocks = bad.len(), "host copies with damaged headers dropped instead of written back");
                for s in &bad {
                    self.index.finish_writeback(s.wb.key, false, now);
                    self.index.drop_copy(s.wb.key, CopyTier::Host, now);
                }
                self.metrics.writeback_blocks.add("error", bad.len() as u64);
            }
            if good.is_empty() {
                continue;
            }
            let Some(c) = self.host.class(class) else { continue };
            let slot_bytes = c.slot_bytes as usize;
            let tail_at = slot_bytes - PAGE;
            let mut ios = Vec::with_capacity(good.len() * 2);
            for s in &good {
                let host = c.slot_ptr(s.wb.host.slot).expect("index slots lie in the pool");
                if tail_at > 0 {
                    ios.push(SlotIo { slot: s.wb.disk.slot, offset: 0, buf: host, len: tail_at });
                }
                ios.push(SlotIo { slot: s.wb.disk.slot, offset: tail_at, buf: s.tail.as_ref().unwrap().as_ptr(), len: PAGE });
            }
            let n = good.len() as u64;
            self.xfer_writeback.begin(n);
            self.wb_inflight.fetch_add(1, Ordering::AcqRel);
            let node = self.clone();
            let done: crate::disk::Done = Box::new(move |res| {
                let ok = res.is_ok();
                let now = node.now_ms();
                for s in &good {
                    node.index.finish_writeback(s.wb.key, ok, now);
                }
                let bytes = if ok { n * slot_bytes as u64 } else { 0 };
                node.xfer_writeback.end(n, bytes, if ok { 0 } else { n });
                node.metrics.writeback_blocks.add(if ok { "ok" } else { "error" }, n);
                node.metrics.writeback_bytes.fetch_add(bytes, Ordering::Relaxed);
                if !ok {
                    node.wb_failed.store(true, Ordering::Release);
                }
                drop(good);
                node.wb_inflight.fetch_sub(1, Ordering::AcqRel);
                node.wb_wake.notify();
            });
            match self.disks.device(dev) {
                // SAFETY: the index pins each host copy until
                // `finish_writeback`, so its published bytes stay immutable;
                // the staged tails live in `done`.
                Some(d) => unsafe { d.submit(class, ios, true, done) },
                None => done(Err(crate::disk::IoError::Offline(dev))),
            }
        }
    }

    /// The slot's last page with the header rewritten for the disk copy.
    fn stage_tail(&self, wb: &WriteBack) -> Option<AlignedBuf> {
        let c = self.host.class(wb.host.class)?;
        // SAFETY: the host copy is pinned for the write-back and published,
        // so nobody writes it.
        let slot = unsafe { self.host.slot(wb.host.class, wb.host.slot)? };
        let h = SlotHeader::decode(slot, self.schema.fingerprint).filter(|h| h.key == wb.key && h.data_len as u64 == c.data_bytes && h.crc.is_some())?;
        let mut tail = AlignedBuf::new(PAGE);
        tail.as_mut_slice().copy_from_slice(&slot[slot.len() - PAGE..]);
        SlotHeader { generation: wb.disk.generation, parent: wb.parent, ..h }.encode(tail.as_mut_slice());
        Some(tail)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kvpool_core::BlockKey;

    fn cand(hits: u32, depth: u32, usage: f32) -> WritebackCandidate {
        WritebackCandidate { key: BlockKey(1), parent: BlockKey::NONE, class: ClassId(0), hits, depth, host_usage: usage }
    }

    #[test]
    fn admits_hit_deep_or_pressured_blocks_only() {
        let p = WritebackPolicy { cfg: WritebackConfig { min_hits: 1, min_chain_blocks: 8, pressure_watermark: 0.75, batch_blocks: 1, inflight_batches: 1 } };
        assert_eq!(p.decide(&cand(1, 1, 0.1)), Some(Reason::Hit));
        assert_eq!(p.decide(&cand(0, 8, 0.1)), Some(Reason::Chain));
        assert_eq!(p.decide(&cand(0, 7, 0.75)), Some(Reason::Pressure));
        assert_eq!(p.decide(&cand(0, 7, 0.74)), None);
        let m = Metrics::default();
        assert!(!p.admit(&cand(0, 1, 0.0), &m));
        assert!(p.admit(&cand(3, 1, 0.0), &m));
        assert_eq!((m.writeback_candidates.load(Ordering::Relaxed), m.writeback_admitted.get("hit")), (2, 1));
    }
}
