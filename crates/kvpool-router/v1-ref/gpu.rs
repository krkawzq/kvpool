//! The router's estimate of the blocks a replica holds in its GPU prefix
//! cache: every block of every prompt that started there, least recently
//! used first out, bounded by the replica's GPU KV capacity.

use std::collections::{HashMap, VecDeque};

use kvpool_core::BlockKey;

use crate::keys::short;

#[derive(Debug, Clone, Copy)]
struct Entry {
    stamp: u64,
    /// When the block became resident (kept across refreshes).
    since: f64,
}

#[derive(Debug, Clone)]
pub struct GpuCache {
    capacity: usize,
    map: HashMap<u64, Entry>,
    /// Use order; entries whose stamp no longer matches the map are stale.
    order: VecDeque<(u64, u64)>,
    next: u64,
}

impl GpuCache {
    pub fn new(capacity_blocks: usize) -> Self {
        GpuCache { capacity: capacity_blocks.max(1), map: HashMap::new(), order: VecDeque::new(), next: 0 }
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn contains(&self, key: u64) -> bool {
        self.map.contains_key(&key)
    }

    pub fn since(&self, key: u64) -> Option<f64> {
        self.map.get(&key).map(|e| e.since)
    }

    /// Leading blocks of `keys` that are resident.
    pub fn leading_run(&self, keys: &[BlockKey]) -> usize {
        keys.iter().take_while(|k| self.map.contains_key(&short(**k))).count()
    }

    /// Marks a prompt's blocks as most recently used. The head of the chain
    /// is touched last, so a prompt's tail is evicted before its prefix, as
    /// vLLM's prefix cache does. Newly resident keys go to `added`, evicted
    /// ones to `evicted`.
    pub fn insert_chain(&mut self, keys: &[BlockKey], now: f64, added: &mut Vec<u64>, evicted: &mut Vec<u64>) {
        for k in keys.iter().rev() {
            let key = short(*k);
            let stamp = self.next;
            self.next += 1;
            match self.map.get_mut(&key) {
                Some(e) => e.stamp = stamp,
                None => {
                    self.map.insert(key, Entry { stamp, since: now });
                    added.push(key);
                }
            }
            self.order.push_back((key, stamp));
        }
        while self.map.len() > self.capacity {
            let Some((key, stamp)) = self.order.pop_front() else { break };
            if self.map.get(&key).is_some_and(|e| e.stamp == stamp) {
                self.map.remove(&key);
                evicted.push(key);
            }
        }
        if self.order.len() > 2 * self.map.len() + 1024 {
            self.compact();
        }
    }

    pub fn clear(&mut self, evicted: &mut Vec<u64>) {
        evicted.extend(self.map.keys().copied());
        self.map.clear();
        self.order.clear();
    }

    fn compact(&mut self) {
        let mut live: Vec<(u64, u64)> = self.map.iter().map(|(k, e)| (e.stamp, *k)).collect();
        live.sort_unstable();
        self.order = live.into_iter().map(|(stamp, k)| (k, stamp)).collect();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(r: std::ops::Range<u128>) -> Vec<BlockKey> {
        r.map(BlockKey).collect()
    }

    #[test]
    fn capacity_bounds_residency_and_prefixes_outlive_tails() {
        let mut gpu = GpuCache::new(4);
        let (mut added, mut evicted) = (Vec::new(), Vec::new());
        gpu.insert_chain(&keys(1..4), 1.0, &mut added, &mut evicted);
        assert_eq!(gpu.leading_run(&keys(1..5)), 3);
        assert_eq!(added.len(), 3);
        gpu.insert_chain(&keys(10..12), 2.0, &mut added, &mut evicted);
        assert_eq!(gpu.len(), 4);
        assert_eq!(evicted, vec![3], "the oldest prompt loses its tail first");
        assert_eq!(gpu.leading_run(&keys(1..4)), 2);
        assert_eq!(gpu.since(1), Some(1.0));

        evicted.clear();
        gpu.insert_chain(&keys(1..2), 3.0, &mut added, &mut evicted);
        assert_eq!(gpu.since(1), Some(1.0), "a refresh keeps the residency time");
        gpu.insert_chain(&keys(20..22), 4.0, &mut added, &mut evicted);
        assert!(gpu.contains(1), "a refreshed block is recent");
        assert!(!gpu.contains(2) && !gpu.contains(11), "the least recently used blocks went");
        assert_eq!(gpu.len(), 4);
    }

    #[test]
    fn stale_order_entries_are_compacted() {
        let mut gpu = GpuCache::new(8);
        let (mut added, mut evicted) = (Vec::new(), Vec::new());
        for i in 0..2000 {
            gpu.insert_chain(&keys(1..5), i as f64, &mut added, &mut evicted);
        }
        assert!(gpu.order.len() <= 2 * gpu.len() + 1024 + 4);
        assert!(evicted.is_empty());
        assert_eq!(gpu.leading_run(&keys(1..5)), 4);
    }
}
