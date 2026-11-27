//! Per-node concurrency policy and nonblocking resource reservations.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use anyhow::Result;
use clap::Args;

#[derive(Args, Clone, Debug)]
pub struct Concurrency {
    /// Concurrent remote fetch jobs, independent of the number of model requests.
    #[arg(long, default_value_t = 8)]
    pub fetch_workers: usize,
    /// Waiting fetch jobs in addition to the active workers.
    #[arg(long, default_value_t = 64)]
    pub fetch_queue_jobs: usize,
    /// Persistent acquire/read/release connections to each peer.
    #[arg(long, default_value_t = 8)]
    pub peer_connections: usize,
    /// Host slots reserved by remote fetches and disk promotions, in GiB.
    #[arg(long = "host-fill-gib", default_value_t = 16.0)]
    pub host_fill_reserved_gib: f64,
    /// Blocks transferred before a fetch yields to another queued job.
    #[arg(long, default_value_t = 1024)]
    pub fetch_chunk_blocks: usize,
    /// Independent io_uring submission threads per device.
    #[arg(long = "rings", default_value_t = 8)]
    pub io_rings_per_device: usize,
    /// Maximum outstanding I/O operations per ring.
    #[arg(long = "queue-depth", default_value_t = 32)]
    pub io_queue_depth: usize,
    /// Blocks in each background writeback batch.
    #[arg(long = "writeback-batch", default_value_t = 512)]
    pub writeback_batch_blocks: usize,
    /// Background writeback batches allowed to overlap.
    #[arg(long, default_value_t = 4)]
    pub writeback_inflight_batches: usize,
    /// Consecutive read jobs before a pending write gets a turn.
    #[arg(long, default_value_t = 8)]
    pub read_burst_jobs: usize,
}

impl Default for Concurrency {
    fn default() -> Self {
        Self {
            fetch_workers: 8, fetch_queue_jobs: 64, peer_connections: 8,
            host_fill_reserved_gib: 16.0, fetch_chunk_blocks: 1024,
            io_rings_per_device: 8, io_queue_depth: 32,
            writeback_batch_blocks: 512, writeback_inflight_batches: 4,
            read_burst_jobs: 8,
        }
    }
}

impl Concurrency {
    pub fn validate(&self, slot_bytes: usize) -> Result<()> {
        anyhow::ensure!(
            self.fetch_workers > 0 && self.fetch_queue_jobs > 0 && self.peer_connections > 0
                && self.fetch_chunk_blocks > 0 && self.io_rings_per_device > 0
                && self.writeback_batch_blocks > 0 && self.writeback_inflight_batches > 0
                && self.read_burst_jobs > 0,
            "concurrency counts must be positive"
        );
        anyhow::ensure!(self.fetch_workers.checked_add(self.fetch_queue_jobs).is_some(), "fetch job capacity overflow");
        anyhow::ensure!((1..=32768).contains(&self.io_queue_depth), "I/O queue depth must be 1..=32768");
        let bytes = self.host_fill_reserved_gib * (1u64 << 30) as f64;
        anyhow::ensure!(bytes.is_finite() && bytes >= slot_bytes as f64 && bytes < usize::MAX as f64, "host fill budget must hold at least one slot");
        Ok(())
    }

    pub fn fill_slots(&self, slot_bytes: usize, host_slots: u32) -> usize {
        ((self.host_fill_reserved_gib * (1u64 << 30) as f64 / slot_bytes as f64) as usize).min(host_slots as usize)
    }
}

pub(crate) struct Budget {
    pub limit: usize,
    used: AtomicUsize,
    peak: AtomicUsize,
}

impl Budget {
    pub fn new(limit: usize) -> Arc<Self> {
        Arc::new(Self { limit, used: AtomicUsize::new(0), peak: AtomicUsize::new(0) })
    }

    pub fn used(&self) -> usize { self.used.load(Ordering::Relaxed) }
    pub fn peak(&self) -> usize { self.peak.load(Ordering::Relaxed) }

    pub fn try_acquire(self: &Arc<Self>, amount: usize) -> Option<Permit> {
        self.used.fetch_update(Ordering::AcqRel, Ordering::Relaxed, |n| {
            n.checked_add(amount).filter(|&v| v <= self.limit)
        }).ok().map(|old| {
            self.peak.fetch_max(old + amount, Ordering::Relaxed);
            Permit { budget: self.clone(), amount }
        })
    }

    pub fn acquire_up_to(self: &Arc<Self>, max: usize) -> Permit {
        loop {
            let amount = self.limit.saturating_sub(self.used()).min(max);
            if let Some(p) = self.try_acquire(amount) { return p; }
        }
    }
}

/// A reservation owns resources until their asynchronous work has drained.
pub(crate) struct Permit {
    budget: Arc<Budget>,
    pub amount: usize,
}

impl Permit {
    pub fn shrink(&mut self, amount: usize) {
        assert!(amount <= self.amount);
        self.budget.used.fetch_sub(self.amount - amount, Ordering::AcqRel);
        self.amount = amount;
    }

    pub fn split(&mut self, amount: usize) -> Self {
        assert!(amount <= self.amount);
        self.amount -= amount;
        Self { budget: self.budget.clone(), amount }
    }
}

impl Drop for Permit {
    fn drop(&mut self) { self.budget.used.fetch_sub(self.amount, Ordering::AcqRel); }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_reservations_and_split_lifetimes_stay_within_budget() {
        let budget = Budget::new(8);
        std::thread::scope(|scope| {
            for _ in 0..16 {
                let budget = budget.clone();
                scope.spawn(move || {
                    for _ in 0..1000 {
                        if let Some(mut permit) = budget.try_acquire(2) {
                            let part = permit.split(1);
                            drop(permit);
                            assert!(budget.used() <= 8);
                            drop(part);
                        }
                    }
                });
            }
        });
        assert_eq!(budget.used(), 0);
        assert!(budget.peak() <= 8);
        let mut all = budget.acquire_up_to(20);
        assert_eq!(all.amount, 8);
        assert!(budget.try_acquire(1).is_none());
        all.shrink(3);
        assert_eq!(budget.used(), 3);
        drop(all);
        assert_eq!(budget.used(), 0);
    }
}
