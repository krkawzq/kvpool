//! Time, the timer heap and the per-key wait table of the scheduling core.
//!
//! The core never reads a clock: every entry point takes `now`, so the
//! service and the simulator drive the same code. Timers are lazily
//! cancelled: each carries the generation of the object it refers to, and a
//! handler ignores a timer whose object has moved on. Pushing and popping are
//! O(log n); nothing scans all timers.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

/// Monotonic microseconds from an arbitrary origin.
pub type Time = u64;

pub const US: f64 = 1e6;

pub fn secs(s: f64) -> Time {
    if s <= 0.0 {
        0
    } else {
        (s * US).min(u64::MAX as f64 / 2.0) as Time
    }
}

pub fn to_secs(t: Time) -> f64 {
    t as f64 / US
}

/// `a - b` in seconds, negative when `a < b`.
pub fn diff_s(a: Time, b: Time) -> f64 {
    (a as f64 - b as f64) / US
}

/// Hasher for keys that are already hashes (block keys) or small ids. One
/// multiply mixes test keys such as consecutive integers; real keys are
/// XXH3 output and need nothing.
#[derive(Default, Clone, Copy)]
pub struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 = (self.0.rotate_left(8) ^ *b as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }

    fn write_u64(&mut self, v: u64) {
        let x = (v ^ (v >> 31)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        self.0 = x ^ (x >> 29);
    }

    fn write_u32(&mut self, v: u32) {
        self.write_u64(v as u64)
    }
}

pub type KeyMap<V> = HashMap<u64, V, BuildHasherDefault<KeyHasher>>;

pub fn key_map<V>() -> KeyMap<V> {
    HashMap::default()
}

/// Everything the core schedules.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Timer {
    /// A hold's deadline.
    Hold { hold: u32, gen: u32 },
    /// A placement that no report has shown yet stops counting as queued.
    Unseen { slot: u32, gen: u32 },
    /// A placement never finished is forgotten.
    InflightTtl { slot: u32, gen: u32 },
    /// Speculative GPU entries of a replica incarnation expire.
    GpuExpiry { replica: u32, inc: u64 },
    /// Once a second: resync retries, HA state, gauges.
    Housekeeping,
}

#[derive(Default)]
pub struct TimerHeap {
    heap: BinaryHeap<Reverse<(Time, u64, Timer)>>,
    seq: u64,
}

impl TimerHeap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, at: Time, t: Timer) {
        self.seq += 1;
        self.heap.push(Reverse((at, self.seq, t)));
    }

    pub fn next_at(&self) -> Option<Time> {
        self.heap.peek().map(|Reverse((at, _, _))| *at)
    }

    /// The earliest timer due at `now`, in (time, insertion) order.
    pub fn pop_due(&mut self, now: Time) -> Option<Timer> {
        match self.heap.peek() {
            Some(Reverse((at, _, _))) if *at <= now => self.heap.pop().map(|Reverse((_, _, t))| t),
            _ => None,
        }
    }

    pub fn len(&self) -> usize {
        self.heap.len()
    }

    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }
}

/// Holds waiting for a block key to change state (computed, published,
/// abandoned). Each hold waits on one key at a time.
#[derive(Default)]
pub struct WaitTable {
    map: KeyMap<Vec<(u32, u32)>>,
    len: usize,
}

impl WaitTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn add(&mut self, key: u64, hold: u32, gen: u32) {
        self.map.entry(key).or_default().push((hold, gen));
        self.len += 1;
    }

    pub fn remove(&mut self, key: u64, hold: u32, gen: u32) {
        if let Some(v) = self.map.get_mut(&key) {
            if let Some(i) = v.iter().position(|&w| w == (hold, gen)) {
                v.swap_remove(i);
                self.len -= 1;
            }
            if v.is_empty() {
                self.map.remove(&key);
            }
        }
    }

    /// Every hold waiting on `key`, which no longer waits on it.
    pub fn take(&mut self, key: u64) -> Option<Vec<(u32, u32)>> {
        if self.len == 0 {
            return None;
        }
        let v = self.map.remove(&key)?;
        self.len -= v.len();
        Some(v)
    }
}

/// A slab with per-slot generations, so timers and waiters that outlive an
/// object never touch its successor.
pub struct Slab<T> {
    items: Vec<(u32, Option<T>)>,
    free: Vec<u32>,
    live: usize,
}

impl<T> Default for Slab<T> {
    fn default() -> Self {
        Slab { items: Vec::new(), free: Vec::new(), live: 0 }
    }
}

impl<T> Slab<T> {
    pub fn insert(&mut self, value: T) -> (u32, u32) {
        self.live += 1;
        match self.free.pop() {
            Some(i) => {
                let e = &mut self.items[i as usize];
                e.0 = e.0.wrapping_add(1);
                e.1 = Some(value);
                (i, e.0)
            }
            None => {
                self.items.push((0, Some(value)));
                (self.items.len() as u32 - 1, 0)
            }
        }
    }

    pub fn get(&self, i: u32, gen: u32) -> Option<&T> {
        self.items.get(i as usize).filter(|e| e.0 == gen).and_then(|e| e.1.as_ref())
    }

    pub fn get_mut(&mut self, i: u32, gen: u32) -> Option<&mut T> {
        self.items.get_mut(i as usize).filter(|e| e.0 == gen).and_then(|e| e.1.as_mut())
    }

    /// The live object in slot `i`, whatever its generation.
    pub fn at(&self, i: u32) -> Option<&T> {
        self.items.get(i as usize).and_then(|e| e.1.as_ref())
    }

    pub fn at_mut(&mut self, i: u32) -> Option<&mut T> {
        self.items.get_mut(i as usize).and_then(|e| e.1.as_mut())
    }

    pub fn gen(&self, i: u32) -> u32 {
        self.items[i as usize].0
    }

    pub fn remove(&mut self, i: u32) -> Option<T> {
        let e = self.items.get_mut(i as usize)?;
        let v = e.1.take()?;
        self.free.push(i);
        self.live -= 1;
        Some(v)
    }

    pub fn len(&self) -> usize {
        self.live
    }

    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    pub fn capacity(&self) -> usize {
        self.items.len()
    }

    pub fn iter(&self) -> impl Iterator<Item = (u32, &T)> {
        self.items.iter().enumerate().filter_map(|(i, e)| e.1.as_ref().map(|v| (i as u32, v)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timers_pop_in_time_then_insertion_order() {
        let mut h = TimerHeap::new();
        h.push(20, Timer::Housekeeping);
        h.push(10, Timer::Hold { hold: 1, gen: 0 });
        h.push(10, Timer::Hold { hold: 0, gen: 0 });
        assert_eq!(h.next_at(), Some(10));
        assert_eq!(h.pop_due(9), None);
        assert_eq!(h.pop_due(15), Some(Timer::Hold { hold: 1, gen: 0 }));
        assert_eq!(h.pop_due(15), Some(Timer::Hold { hold: 0, gen: 0 }));
        assert_eq!(h.pop_due(15), None);
        assert_eq!(h.pop_due(20), Some(Timer::Housekeeping));
    }

    #[test]
    fn wait_table_and_slab_generations() {
        let mut w = WaitTable::new();
        w.add(7, 1, 0);
        w.add(7, 2, 0);
        w.remove(7, 1, 0);
        assert_eq!(w.len(), 1);
        assert_eq!(w.take(7), Some(vec![(2, 0)]));
        assert!(w.is_empty() && w.take(7).is_none());

        let mut s: Slab<&str> = Slab::default();
        let (a, ga) = s.insert("a");
        s.remove(a);
        let (b, gb) = s.insert("b");
        assert_eq!(a, b);
        assert_ne!(ga, gb);
        assert!(s.get(a, ga).is_none());
        assert_eq!(s.get(b, gb), Some(&"b"));
    }
}
