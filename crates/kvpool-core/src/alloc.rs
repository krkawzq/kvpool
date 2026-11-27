//! Slot allocators with per-slot generations.
//!
//! The generation of a slot increases every time the slot is handed out, so
//! a location (slot, generation) names one specific use of a slot. Slot
//! headers carry the generation, which lets a reader reject data from a slot
//! that was reused.
//!
//! - [`SlotAllocator`]: one contiguous range, single-threaded (`&mut self`);
//! - [`PartitionedSlots`]: one slot space split into partitions (one or more
//!   per NUMA node for host slots, a single one for a slot file), shareable
//!   between threads: each partition has its own short-held lock, and
//!   generations and usage are atomics readable without any lock;
//! - [`ClassSlots`] / [`PoolSlots`]: the host and disk slot spaces of every
//!   slot class, with smooth weighted round-robin over a class's online
//!   devices.
//!
//! Partition locks are leaf locks: nothing else is acquired while one is
//! held, so callers may allocate or free while holding their own locks.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use parking_lot::Mutex;

use crate::index::{ClassConfig, DiskConfig, HostPartition, IndexConfig, IndexError};
use crate::types::ClassId;

#[derive(Debug)]
pub struct SlotAllocator {
    free: Vec<u32>,
    gens: Vec<u32>,
}

impl SlotAllocator {
    pub fn new(nslots: u32) -> Self {
        // Pop from the end, so low slot numbers are used first.
        SlotAllocator { free: (0..nslots).rev().collect(), gens: vec![0; nslots as usize] }
    }

    pub fn capacity(&self) -> u32 {
        self.gens.len() as u32
    }

    pub fn free(&self) -> u32 {
        self.free.len() as u32
    }

    pub fn used(&self) -> u32 {
        self.capacity() - self.free()
    }

    /// Returns a slot and its new generation.
    pub fn alloc(&mut self) -> Option<(u32, u32)> {
        let slot = self.free.pop()?;
        let g = &mut self.gens[slot as usize];
        *g = g.wrapping_add(1);
        Some((slot, *g))
    }

    pub fn release(&mut self, slot: u32) {
        debug_assert!(!self.free.contains(&slot), "double free of slot {slot}");
        self.free.push(slot);
    }

    pub fn generation(&self, slot: u32) -> u32 {
        self.gens[slot as usize]
    }

    /// Rebuilds the allocator after a recovery scan. `gens` holds the last
    /// generation seen in every slot header (0 when none), `in_use` the slots
    /// that hold a valid block.
    pub fn recovered(gens: Vec<u32>, in_use: &[bool]) -> Self {
        assert_eq!(gens.len(), in_use.len());
        let free = (0..gens.len() as u32).rev().filter(|&s| !in_use[s as usize]).collect();
        SlotAllocator { free, gens }
    }
}

struct Part {
    numa: u16,
    first: u32,
    nslots: u32,
    /// Free slots, popped from the end (lowest slot numbers first).
    free: Mutex<Vec<u32>>,
}

/// A slot space `0..capacity` split into partitions.
pub struct PartitionedSlots {
    /// Sorted by first slot; together they cover `0..capacity`.
    parts: Vec<Part>,
    gens: Box<[AtomicU32]>,
    used: AtomicU32,
    capacity: u32,
}

impl std::fmt::Debug for PartitionedSlots {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PartitionedSlots").field("capacity", &self.capacity).field("used", &self.used()).finish_non_exhaustive()
    }
}

impl PartitionedSlots {
    /// Partitions must cover `0..total` without overlap (in any order) and
    /// none may be empty.
    pub fn new(parts: &[HostPartition]) -> Result<Self, IndexError> {
        let mut sorted = parts.to_vec();
        sorted.sort_by_key(|p| p.first_slot);
        let mut next = 0u32;
        for p in &sorted {
            if p.nslots == 0 {
                return Err(IndexError::Invalid(format!("empty partition at slot {}", p.first_slot)));
            }
            if p.first_slot != next {
                return Err(IndexError::Invalid(format!("partitions leave a gap or overlap at slot {next}")));
            }
            next = p.first_slot.checked_add(p.nslots).ok_or_else(|| IndexError::Invalid("slot count overflows".into()))?;
        }
        Ok(PartitionedSlots {
            parts: sorted
                .iter()
                .map(|p| Part { numa: p.numa, first: p.first_slot, nslots: p.nslots, free: Mutex::new((p.first_slot..p.first_slot + p.nslots).rev().collect()) })
                .collect(),
            gens: (0..next).map(|_| AtomicU32::new(0)).collect(),
            used: AtomicU32::new(0),
            capacity: next,
        })
    }

    /// A single partition of `nslots` (a slot file).
    pub fn single(nslots: u32) -> Self {
        if nslots == 0 {
            return PartitionedSlots { parts: Vec::new(), gens: Box::new([]), used: AtomicU32::new(0), capacity: 0 };
        }
        Self::new(&[HostPartition { numa: 0, first_slot: 0, nslots }]).expect("one partition is valid")
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    pub fn used(&self) -> u32 {
        self.used.load(Ordering::Relaxed)
    }

    /// Fraction of slots in use, in [0, 1].
    pub fn usage(&self) -> f32 {
        self.used() as f32 / self.capacity.max(1) as f32
    }

    /// Hands out a free slot with its new generation, from a partition on
    /// `numa` first and from the others (in slot order) when those are full.
    pub fn alloc(&self, numa: Option<u16>) -> Option<(u32, u32)> {
        let preferred = self.parts.iter().filter(|p| Some(p.numa) == numa);
        let others = self.parts.iter().filter(|p| Some(p.numa) != numa);
        for p in preferred.chain(others) {
            let slot = p.free.lock().pop();
            if let Some(slot) = slot {
                self.used.fetch_add(1, Ordering::Relaxed);
                let g = self.gens[slot as usize].fetch_add(1, Ordering::Relaxed).wrapping_add(1);
                return Some((slot, g));
            }
        }
        None
    }

    pub fn release(&self, slot: u32) {
        let p = &self.parts[self.part_of(slot).expect("slot in range")];
        let mut free = p.free.lock();
        debug_assert!(free.len() < p.nslots as usize, "double free of slot {slot}");
        free.push(slot);
        drop(free);
        self.used.fetch_sub(1, Ordering::Relaxed);
    }

    /// Current generation of `slot` (the one its latest allocation returned).
    pub fn generation(&self, slot: u32) -> u32 {
        self.gens[slot as usize].load(Ordering::Relaxed)
    }

    pub fn numa_of(&self, slot: u32) -> Option<u16> {
        self.part_of(slot).map(|i| self.parts[i].numa)
    }

    /// `(numa, used, capacity)` per partition, in slot order.
    pub fn partition_usage(&self) -> Vec<(u16, u32, u32)> {
        self.parts.iter().map(|p| (p.numa, p.nslots - p.free.lock().len() as u32, p.nslots)).collect()
    }

    /// Resets the space after a recovery scan: `gens` is the last generation
    /// seen in every slot (0 when none), `in_use` the slots holding a valid
    /// block. Every slot must be free beforehand.
    pub fn restore(&self, gens: &[u32], in_use: &[bool]) -> Result<(), IndexError> {
        if gens.len() != self.capacity as usize || in_use.len() != self.capacity as usize {
            return Err(IndexError::Invalid("generation count differs from the slot count".into()));
        }
        if self.used() != 0 {
            return Err(IndexError::Invalid("recovery into a slot space already in use".into()));
        }
        for (g, &v) in self.gens.iter().zip(gens) {
            g.store(v, Ordering::Relaxed);
        }
        let mut used = 0;
        for p in &self.parts {
            let mut free = p.free.lock();
            *free = (p.first..p.first + p.nslots).rev().filter(|&s| !in_use[s as usize]).collect();
            used += p.nslots - free.len() as u32;
        }
        self.used.store(used, Ordering::Relaxed);
        Ok(())
    }

    fn part_of(&self, slot: u32) -> Option<usize> {
        let i = self.parts.partition_point(|p| p.first + p.nslots <= slot);
        (i < self.parts.len() && slot >= self.parts[i].first).then_some(i)
    }
}

/// One slot file of a class.
#[derive(Debug)]
pub struct DiskSlots {
    pub dev: u8,
    pub weight: u32,
    pub slots: PartitionedSlots,
    /// Offline devices are skipped by [`ClassSlots::disk_order`].
    pub online: AtomicBool,
}

impl DiskSlots {
    pub fn is_online(&self) -> bool {
        self.online.load(Ordering::Acquire)
    }
}

/// Host and disk slot spaces of one slot class.
#[derive(Debug)]
pub struct ClassSlots {
    pub id: ClassId,
    pub slot_bytes: u64,
    pub data_bytes: u64,
    pub host: PartitionedSlots,
    pub disks: Vec<DiskSlots>,
    credit: Mutex<Vec<i64>>,
}

impl ClassSlots {
    pub fn new(cfg: &ClassConfig) -> Result<Self, IndexError> {
        let host = PartitionedSlots::new(&cfg.host)?;
        let mut disks: Vec<DiskSlots> = Vec::with_capacity(cfg.disks.len());
        for &DiskConfig { dev, nslots, weight } in &cfg.disks {
            if disks.iter().any(|d| d.dev == dev) {
                return Err(IndexError::Invalid(format!("device {dev} listed twice in class {}", cfg.id)));
            }
            disks.push(DiskSlots { dev, weight: weight.max(1), slots: PartitionedSlots::single(nslots), online: AtomicBool::new(true) });
        }
        let credit = Mutex::new(vec![0; disks.len()]);
        Ok(ClassSlots { id: cfg.id, slot_bytes: cfg.slot_bytes, data_bytes: cfg.data_bytes, host, disks, credit })
    }

    pub fn disk_index(&self, dev: u8) -> Option<usize> {
        self.disks.iter().position(|d| d.dev == dev)
    }

    /// Whether any device of the class is online.
    pub fn has_online_disk(&self) -> bool {
        self.disks.iter().any(DiskSlots::is_online)
    }

    /// Order in which to try online devices for the next disk copy: the
    /// device smooth weighted round-robin picks first (so copies spread in
    /// weight ratio and a chain read back keeps every device equally busy),
    /// then the others in configuration order as fallbacks.
    pub fn disk_order(&self) -> Vec<usize> {
        let up: Vec<usize> = (0..self.disks.len()).filter(|&i| self.disks[i].is_online()).collect();
        if up.is_empty() {
            return Vec::new();
        }
        let mut credit = self.credit.lock();
        let total: i64 = up.iter().map(|&i| self.disks[i].weight as i64).sum();
        for &i in &up {
            credit[i] += self.disks[i].weight as i64;
        }
        let first = *up.iter().max_by_key(|&&i| (credit[i], std::cmp::Reverse(i))).expect("devices");
        credit[first] -= total;
        drop(credit);
        std::iter::once(first).chain(up.into_iter().filter(|&i| i != first)).collect()
    }
}

/// Slot spaces of every class of a node.
#[derive(Debug)]
pub struct PoolSlots {
    pub classes: Vec<ClassSlots>,
}

impl PoolSlots {
    pub fn new(cfg: &IndexConfig) -> Result<Self, IndexError> {
        let mut classes: Vec<ClassSlots> = Vec::with_capacity(cfg.classes.len());
        for c in &cfg.classes {
            if classes.iter().any(|x| x.id == c.id) {
                return Err(IndexError::Invalid(format!("class {} listed twice", c.id)));
            }
            classes.push(ClassSlots::new(c)?);
        }
        Ok(PoolSlots { classes })
    }

    /// Position and slots of class `id`.
    pub fn class(&self, id: ClassId) -> Option<(usize, &ClassSlots)> {
        self.classes.iter().enumerate().find(|(_, c)| c.id == id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parts() -> Vec<HostPartition> {
        vec![HostPartition { numa: 1, first_slot: 4, nslots: 4 }, HostPartition { numa: 0, first_slot: 0, nslots: 4 }]
    }

    #[test]
    fn generations_change_on_every_reuse() {
        let mut a = SlotAllocator::new(2);
        let (s, g) = a.alloc().unwrap();
        a.release(s);
        let (s2, g2) = a.alloc().unwrap();
        assert_eq!((s, s2), (0, 0));
        assert_ne!(g, g2);
        let p = PartitionedSlots::single(1);
        let (s, g) = p.alloc(None).unwrap();
        p.release(s);
        assert_ne!(p.alloc(None).unwrap().1, g);
    }

    #[test]
    fn partitions_prefer_the_requested_numa_and_fall_back() {
        let p = PartitionedSlots::new(&parts()).unwrap();
        assert_eq!(p.capacity(), 8);
        for _ in 0..4 {
            let (s, _) = p.alloc(Some(1)).unwrap();
            assert!((4..8).contains(&s));
            assert_eq!(p.numa_of(s), Some(1));
        }
        let (s, _) = p.alloc(Some(1)).unwrap();
        assert!(s < 4, "full NUMA 1 falls back to NUMA 0");
        assert_eq!(p.partition_usage(), vec![(0, 1, 4), (1, 4, 4)]);
        p.release(5);
        assert_eq!(p.used(), 4);
        assert_eq!(p.alloc(None).unwrap().0, 1, "no preference takes slot order");
    }

    #[test]
    fn invalid_partitions_are_rejected() {
        let gap = [HostPartition { numa: 0, first_slot: 0, nslots: 2 }, HostPartition { numa: 1, first_slot: 3, nslots: 2 }];
        assert!(PartitionedSlots::new(&gap).is_err());
        let overlap = [HostPartition { numa: 0, first_slot: 0, nslots: 3 }, HostPartition { numa: 1, first_slot: 2, nslots: 2 }];
        assert!(PartitionedSlots::new(&overlap).is_err());
    }

    #[test]
    fn restore_keeps_recovered_slots_and_their_generations() {
        let p = PartitionedSlots::single(4);
        p.restore(&[3, 0, 9, 1], &[true, false, true, false]).unwrap();
        assert_eq!(p.used(), 2);
        let (s, g) = p.alloc(None).unwrap();
        assert_eq!((s, g), (1, 1));
        let (s, g) = p.alloc(None).unwrap();
        assert_eq!((s, g), (3, 2), "a reused slot gets a generation newer than its header");
        assert!(p.alloc(None).is_none());
    }

    #[test]
    fn disks_are_chosen_in_weight_ratio() {
        let cfg = ClassConfig {
            id: ClassId(0),
            slot_bytes: 8192,
            data_bytes: 4096,
            host: vec![HostPartition { numa: 0, first_slot: 0, nslots: 4 }],
            disks: vec![DiskConfig { dev: 0, nslots: 100, weight: 1 }, DiskConfig { dev: 1, nslots: 100, weight: 3 }],
        };
        let c = ClassSlots::new(&cfg).unwrap();
        let mut n = [0; 2];
        for _ in 0..400 {
            let order = c.disk_order();
            assert_eq!(order.len(), 2);
            n[order[0]] += 1;
        }
        assert_eq!(n, [100, 300]);
        c.disks[1].online.store(false, Ordering::Release);
        assert!((0..10).all(|_| c.disk_order() == vec![0]), "offline devices are never chosen");
        c.disks[0].online.store(false, Ordering::Release);
        assert!(c.disk_order().is_empty() && !c.has_online_disk());
    }
}
