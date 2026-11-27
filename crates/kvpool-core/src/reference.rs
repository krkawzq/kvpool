//! Single-lock reference implementation of [`BlockIndex`], for tests only.
//!
//! It favours obviously-correct bookkeeping over speed: one mutex around
//! everything, linear scans for eviction candidates and snapshots. Package A's
//! sharded index must be observably equivalent on every operation (apart from
//! eviction choices among equally old candidates and `protected_fraction`,
//! which this implementation does not enforce), so it doubles as an oracle for
//! differential tests. Enabled by the `reference` feature or in this crate's
//! own tests.

use std::collections::{HashMap, HashSet, VecDeque};

use parking_lot::Mutex;

use crate::index::*;
use crate::key::{BlockKey, SHARDS};
use crate::types::{ClassId, LeaseId, ReservationId, SessionId};

/// Who owns a host copy being filled. A daemon fill (promotion or remote
/// pull) is named by the host slot it was handed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Filler {
    Daemon(SlotRef),
    Writer(SessionId, ReservationId),
    Ticket(u64),
}

/// An operation an earlier life of a revived entry has not finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stale {
    /// A fill and its host slot, which the filler owns until it reports.
    Fill(Filler, SlotRef),
    /// A promotion's pin (its host slot is deferred).
    Promotion(SlotRef),
    /// A write-back's pin on device `dev` (its slots are deferred); `None`
    /// when its disk copy had been dropped before the revival.
    Writeback(u8, Option<SlotRef>),
}

#[derive(Clone, Copy, Debug)]
struct HostCopy {
    slot: SlotRef,
    ready: bool,
}

#[derive(Clone, Copy, Debug)]
struct DiskCopy {
    dev: u8,
    slot: SlotRef,
    ready: bool,
    trusted: bool,
}

#[derive(Debug)]
struct Entry {
    parent: BlockKey,
    class: ClassId,
    host: Option<HostCopy>,
    disk: Option<DiskCopy>,
    filler: Option<Filler>,
    pins: u32,
    soft_until: NowMs,
    hits: u32,
    tick: u64,
    depth: u32,
    doomed: bool,
    /// A promotion holds a pin until `finish_promotion`.
    promoting: bool,
    /// A write-back holds a pin until `finish_writeback`.
    writing: bool,
    /// Slots of dropped copies that readers may still be reading, with the
    /// end of their quarantine (0 for none) once released.
    deferred: Vec<(Option<u8>, SlotRef, NowMs)>,
    stale: Vec<Stale>,
}

impl Entry {
    fn held(&self) -> bool {
        !self.doomed && (self.host.is_some_and(|h| h.ready) || self.disk.is_some_and(|d| d.ready))
    }

    /// Filling or holding a copy. Other entries only stay for their pins and
    /// are reused by the next fill of their key.
    fn live(&self) -> bool {
        !self.doomed && (self.host.is_some() || self.disk.is_some() || self.filler.is_some())
    }

    /// A writer still owns one of the entry's slots.
    fn owned(&self) -> bool {
        self.filler.is_some() || self.stale.iter().any(|x| matches!(x, Stale::Fill(..)))
    }

    fn take_stale(&mut self, pick: impl Fn(&Stale) -> bool) -> Option<Stale> {
        let i = self.stale.iter().position(pick)?;
        Some(self.stale.remove(i))
    }
}

struct Slots {
    free: Vec<Vec<u32>>,
    owner: Vec<usize>,
    numa: Vec<u16>,
    generation: Vec<u32>,
    capacity: u32,
    used: u32,
}

impl Slots {
    fn new(parts: &[(u16, u32, u32)]) -> Self {
        let capacity: u32 = parts.iter().map(|p| p.2).sum();
        let mut s = Slots {
            free: Vec::new(),
            owner: vec![0; capacity as usize],
            numa: Vec::new(),
            generation: vec![0; capacity as usize],
            capacity,
            used: 0,
        };
        for (i, &(numa, first, n)) in parts.iter().enumerate() {
            s.numa.push(numa);
            s.free.push((first..first + n).rev().collect());
            for slot in first..first + n {
                s.owner[slot as usize] = i;
            }
        }
        s
    }

    fn alloc(&mut self, numa: Option<u16>) -> Option<(u32, u32)> {
        let preferred = numa.and_then(|n| self.numa.iter().position(|&m| m == n));
        let order = preferred.into_iter().chain(0..self.free.len());
        for p in order {
            if let Some(slot) = self.free[p].pop() {
                self.used += 1;
                return Some((slot, self.generation[slot as usize]));
            }
        }
        None
    }

    fn take(&mut self, slot: u32) {
        let p = self.owner[slot as usize];
        if let Some(i) = self.free[p].iter().position(|&s| s == slot) {
            self.free[p].swap_remove(i);
            self.used += 1;
        }
    }

    fn release(&mut self, slot: u32) {
        self.generation[slot as usize] = self.generation[slot as usize].wrapping_add(1);
        self.free[self.owner[slot as usize]].push(slot);
        self.used -= 1;
    }
}

struct Class {
    host: Slots,
    disks: Vec<(DiskConfig, Slots)>,
    online: Vec<bool>,
    credit: Vec<i64>,
    retired: u32,
    quarantined: u32,
    /// Host copies, host last copies, disk copies, disk last copies.
    evicted: [u64; 4],
}

struct Lease {
    /// Pinned keys. Pins are dropped only by release, expiry or session
    /// close: a reader may still be copying a block whose lease was cut.
    keys: Vec<BlockKey>,
    /// Length of the prefix still usable; a failed fill or a damaged block
    /// cuts it without unpinning.
    valid: usize,
    expires_at: NowMs,
}

struct Reservation {
    keys: Vec<BlockKey>,
    expires_at: NowMs,
}

struct Inner {
    cfg: IndexConfig,
    entries: HashMap<BlockKey, Entry>,
    children: HashMap<BlockKey, HashSet<BlockKey>>,
    classes: HashMap<ClassId, Class>,
    leases: HashMap<(SessionId, LeaseId), Lease>,
    reservations: HashMap<(SessionId, ReservationId), Reservation>,
    next_ticket: u64,
    clock: u64,
    flips: Vec<VecDeque<Flip>>,
    seqs: Vec<u64>,
    overflowed: Vec<bool>,
    dirty: Vec<u16>,
    evicted_last: u64,
    evicted_host: u64,
    reclaimed: u64,
    /// Quarantined host slots and when they are freed.
    quarantine: Vec<(NowMs, SlotRef)>,
}

pub struct ReferenceIndex {
    inner: Mutex<Inner>,
    notify: Mutex<Option<FlipNotifier>>,
}

impl ReferenceIndex {
    pub fn new(cfg: IndexConfig) -> Self {
        let classes = cfg
            .classes
            .iter()
            .map(|c| {
                let host = Slots::new(&c.host.iter().map(|p| (p.numa, p.first_slot, p.nslots)).collect::<Vec<_>>());
                let disks = c.disks.iter().map(|d| (*d, Slots::new(&[(0, 0, d.nslots)]))).collect::<Vec<_>>();
                let credit = vec![0; disks.len()];
                let online = vec![true; disks.len()];
                (c.id, Class { host, disks, online, credit, retired: 0, quarantined: 0, evicted: [0; 4] })
            })
            .collect();
        let n = SHARDS as usize;
        ReferenceIndex {
            inner: Mutex::new(Inner {
                cfg,
                entries: HashMap::new(),
                children: HashMap::new(),
                classes,
                leases: HashMap::new(),
                reservations: HashMap::new(),
                next_ticket: 1,
                clock: 1,
                flips: (0..n).map(|_| VecDeque::new()).collect(),
                seqs: vec![0; n],
                overflowed: vec![false; n],
                dirty: Vec::new(),
                evicted_last: 0,
                evicted_host: 0,
                reclaimed: 0,
                quarantine: Vec::new(),
            }),
            notify: Mutex::new(None),
        }
    }

    fn with<R>(&self, f: impl FnOnce(&mut Inner) -> R) -> R {
        let (r, dirty) = {
            let mut g = self.inner.lock();
            let r = f(&mut g);
            (r, std::mem::take(&mut g.dirty))
        };
        if !dirty.is_empty() {
            if let Some(n) = self.notify.lock().as_ref() {
                let mut seen = HashSet::new();
                for s in dirty {
                    if seen.insert(s) {
                        n(s);
                    }
                }
            }
        }
        r
    }
}

impl Inner {
    fn ttl(&self, ttl_ms: u32) -> Result<u64, IndexError> {
        if ttl_ms == 0 {
            return Err(IndexError::Invalid("ttl must be positive".into()));
        }
        Ok(ttl_ms.min(self.cfg.max_ttl_ms) as u64)
    }

    fn ticks(&mut self, n: usize) -> u64 {
        let t = self.clock;
        self.clock += n.max(1) as u64;
        t
    }

    fn held(&self, key: &BlockKey) -> bool {
        self.entries.get(key).is_some_and(Entry::held)
    }

    fn has_held_child(&self, key: &BlockKey) -> bool {
        self.children.get(key).is_some_and(|c| c.iter().any(|k| self.held(k)))
    }

    fn flip(&mut self, key: BlockKey, parent: BlockKey, present: bool) {
        let s = key.shard() as usize;
        self.seqs[s] += 1;
        if self.flips[s].len() >= self.cfg.flip_backlog {
            self.flips[s].pop_front();
            self.overflowed[s] = true;
        }
        self.flips[s].push_back(Flip { key, parent, present, seq: self.seqs[s] });
        self.dirty.push(s as u16);
    }

    /// Applies `f` to an entry and emits a flip if its held state changed.
    fn mutate(&mut self, key: BlockKey, f: impl FnOnce(&mut Entry)) {
        let Some(e) = self.entries.get_mut(&key) else { return };
        let before = e.held();
        f(e);
        let (after, parent) = (e.held(), e.parent);
        if before != after {
            self.flip(key, parent, after);
        }
    }

    fn insert(&mut self, key: BlockKey, parent: BlockKey, class: ClassId, tick: u64) {
        let depth = self.entries.get(&parent).map_or(1, |p| p.depth + 1);
        self.entries.insert(
            key,
            Entry {
                parent,
                class,
                host: None,
                disk: None,
                filler: None,
                pins: 0,
                soft_until: 0,
                hits: 0,
                tick,
                depth,
                doomed: false,
                promoting: false,
                writing: false,
                deferred: Vec::new(),
                stale: Vec::new(),
            },
        );
        if parent != BlockKey::NONE {
            self.children.entry(parent).or_default().insert(key);
        }
    }

    /// Starts a new life of `key`: a fresh entry, or a dead one reused with
    /// its pins and deferred slots kept (pinned entries are never replaced).
    fn place(&mut self, key: BlockKey, parent: BlockKey, class: ClassId, tick: u64) {
        let Some(old) = self.entries.get(&key).map(|e| e.parent) else {
            self.insert(key, parent, class, tick);
            return;
        };
        if old != parent {
            if let Some(set) = self.children.get_mut(&old) {
                set.remove(&key);
                if set.is_empty() {
                    self.children.remove(&old);
                }
            }
            if parent != BlockKey::NONE {
                self.children.entry(parent).or_default().insert(key);
            }
        }
        let depth = self.entries.get(&parent).map_or(1, |p| p.depth + 1);
        self.mutate(key, |e| {
            let old = e.filler.take();
            if let Some(h) = e.host.take() {
                match old {
                    Some(f) if !e.promoting => e.stale.push(Stale::Fill(f, h.slot)),
                    _ => e.deferred.push((None, h.slot, 0)),
                }
                if e.promoting {
                    e.stale.push(Stale::Promotion(h.slot));
                }
            }
            if e.writing {
                let disk = e.disk.filter(|d| !d.ready);
                e.stale.push(Stale::Writeback(disk.map_or(0, |d| d.dev), disk.map(|d| d.slot)));
            }
            if let Some(d) = e.disk.take() {
                e.deferred.push((Some(d.dev), d.slot, 0));
            }
            e.promoting = false;
            e.writing = false;
            e.parent = parent;
            e.class = class;
            e.tick = tick;
            e.depth = depth;
            e.hits = 0;
            e.soft_until = 0;
            e.doomed = false;
            e.filler = None;
        });
    }

    fn live(&self, key: &BlockKey) -> bool {
        self.entries.get(key).is_some_and(Entry::live)
    }

    /// Frees a slot, or quarantines a host slot until `until` when non-zero.
    fn free_slot(&mut self, dev: Option<u8>, slot: SlotRef, until: NowMs) {
        let c = self.classes.get_mut(&slot.class).expect("class");
        match dev {
            None if until != 0 => {
                c.quarantined += 1;
                self.quarantine.push((until, slot));
            }
            None => c.host.release(slot.slot),
            Some(d) => {
                let i = c.disks.iter().position(|(cfg, _)| cfg.dev == d).expect("device");
                c.disks[i].1.release(slot.slot)
            }
        }
    }

    /// Removes an entry with no pins, freeing whatever copies it has.
    fn remove(&mut self, key: BlockKey) {
        let Some(e) = self.entries.get(&key) else { return };
        debug_assert_eq!(e.pins, 0);
        let was_held = e.held();
        let e = self.entries.remove(&key).unwrap();
        if was_held {
            self.flip(key, e.parent, false);
        }
        debug_assert!(!e.owned());
        if let Some(h) = e.host {
            self.free_slot(None, h.slot, 0);
        }
        if let Some(d) = e.disk {
            self.free_slot(Some(d.dev), d.slot, 0);
        }
        for (dev, s, until) in e.deferred {
            self.free_slot(dev, s, until);
        }
        if let Some(set) = self.children.get_mut(&e.parent) {
            set.remove(&key);
            if set.is_empty() {
                self.children.remove(&e.parent);
            }
        }
    }

    fn maybe_remove(&mut self, key: BlockKey) {
        if let Some(e) = self.entries.get(&key) {
            let empty = e.host.is_none() && e.disk.is_none();
            if e.pins == 0 && !e.owned() && (e.doomed || empty) {
                self.remove(key);
            } else if e.pins == 0 && !e.deferred.is_empty() {
                let deferred = std::mem::take(&mut self.entries.get_mut(&key).unwrap().deferred);
                for (dev, s, until) in deferred {
                    self.free_slot(dev, s, until);
                }
            }
        }
    }

    fn unpin(&mut self, key: BlockKey) {
        if let Some(e) = self.entries.get_mut(&key) {
            e.pins -= 1;
        }
        self.maybe_remove(key);
    }

    /// Leases whose usable prefix contains `key`.
    fn waiters(&self, key: BlockKey) -> Vec<(SessionId, LeaseId)> {
        let mut w: Vec<_> = self.leases.iter().filter(|(_, l)| l.keys[..l.valid].contains(&key)).map(|(id, _)| *id).collect();
        w.sort();
        w
    }

    /// Ends the usable prefix of every lease at `key`; pins stay.
    fn cut_leases(&mut self, key: BlockKey) -> Vec<(SessionId, LeaseId)> {
        let ids = self.waiters(key);
        for id in &ids {
            let lease = self.leases.get_mut(id).unwrap();
            lease.valid = lease.keys[..lease.valid].iter().position(|k| *k == key).unwrap();
        }
        ids
    }

    /// Makes `key` and its subtree invisible; frees what is not pinned.
    fn doom(&mut self, key: BlockKey) {
        let mut stack = vec![key];
        while let Some(k) = stack.pop() {
            let Some(e) = self.entries.get(&k) else { continue };
            if e.doomed {
                continue;
            }
            if k != key {
                self.reclaimed += 1;
            }
            self.mutate(k, |e| e.doomed = true);
            self.cut_leases(k);
            if let Some(c) = self.children.get(&k) {
                stack.extend(c.iter().copied());
            }
            self.maybe_remove(k);
        }
    }

    fn evictable_host(&self, key: &BlockKey, e: &Entry, now: NowMs) -> bool {
        e.host.is_some_and(|h| h.ready)
            && e.filler.is_none()
            && e.stale.is_empty()
            && e.pins == 0
            && e.soft_until <= now
            && !e.doomed
            && (e.disk.is_some_and(|d| d.ready) || !self.has_held_child(key))
    }

    fn evictable_disk(&self, key: &BlockKey, e: &Entry, now: NowMs) -> bool {
        e.disk.is_some_and(|d| d.ready)
            && e.stale.is_empty()
            && e.pins == 0
            && e.soft_until <= now
            && !e.doomed
            && (e.host.is_some_and(|h| h.ready) || !self.has_held_child(key))
    }

    /// Segmented LRU order: probation (fewer than two hits) first, oldest first.
    fn victim(&self, now: NowMs, ok: impl Fn(&BlockKey, &Entry) -> bool) -> Option<BlockKey> {
        let _ = now;
        self.entries.iter().filter(|(k, e)| ok(k, e)).min_by_key(|(k, e)| (e.hits >= 2, e.tick, **k)).map(|(k, _)| *k)
    }

    fn evict_host(&mut self, class: ClassId, now: NowMs) -> bool {
        let Some(key) = self.victim(now, |k, e| e.class == class && self.evictable_host(k, e, now)) else { return false };
        let last = !self.entries[&key].disk.is_some_and(|d| d.ready);
        self.classes.get_mut(&class).expect("class").evicted[last as usize] += 1;
        if last {
            self.evicted_last += 1;
            self.remove(key);
        } else {
            self.evicted_host += 1;
            let h = self.entries.get_mut(&key).unwrap().host.take().unwrap();
            self.free_slot(None, h.slot, 0);
        }
        true
    }

    fn evict_disk(&mut self, class: ClassId, dev: u8, now: NowMs) -> bool {
        let pick = self.victim(now, |k, e| e.class == class && e.disk.is_some_and(|d| d.dev == dev) && self.evictable_disk(k, e, now));
        let Some(key) = pick else { return false };
        let last = !self.entries[&key].host.is_some_and(|h| h.ready);
        self.classes.get_mut(&class).expect("class").evicted[2 + last as usize] += 1;
        if last {
            self.evicted_last += 1;
            self.remove(key);
        } else {
            let d = self.entries.get_mut(&key).unwrap().disk.take().unwrap();
            self.free_slot(Some(d.dev), d.slot, 0);
        }
        true
    }

    fn alloc_host(&mut self, class: ClassId, numa: Option<u16>, now: NowMs) -> Option<SlotRef> {
        loop {
            if let Some((slot, generation)) = self.classes.get_mut(&class)?.host.alloc(numa) {
                return Some(SlotRef { class, slot, generation });
            }
            if !self.evict_host(class, now) {
                return None;
            }
        }
    }

    fn alloc_disk(&mut self, class: ClassId, now: NowMs) -> Option<(u8, SlotRef)> {
        let c = self.classes.get_mut(&class)?;
        let up: Vec<usize> = (0..c.disks.len()).filter(|&i| c.online[i]).collect();
        if up.is_empty() {
            return None;
        }
        // Smooth weighted round-robin over online devices, then the others
        // as fallbacks.
        let total: i64 = up.iter().map(|&i| c.disks[i].0.weight.max(1) as i64).sum();
        for &i in &up {
            c.credit[i] += c.disks[i].0.weight.max(1) as i64;
        }
        let first = *up.iter().max_by_key(|&&i| (c.credit[i], std::cmp::Reverse(i))).unwrap();
        c.credit[first] -= total;
        for i in std::iter::once(first).chain(up.into_iter().filter(|&i| i != first)) {
            let dev = self.classes[&class].disks[i].0.dev;
            loop {
                let c = self.classes.get_mut(&class)?;
                if let Some((slot, generation)) = c.disks[i].1.alloc(None) {
                    return Some((dev, SlotRef { class, slot, generation }));
                }
                if !self.evict_disk(class, dev, now) {
                    break;
                }
            }
        }
        None
    }

    fn grant(&self, id: &(SessionId, LeaseId)) -> LeaseGrant {
        let l = &self.leases[id];
        let mut ready = Vec::new();
        for k in &l.keys[..l.valid] {
            match self.entries.get(k).and_then(|e| e.host) {
                Some(h) if h.ready => ready.push(h.slot),
                _ => break,
            }
        }
        let pending = (l.valid - ready.len()) as u32;
        LeaseGrant { ready, pending, expires_at: l.expires_at }
    }

    fn end_lease(&mut self, id: (SessionId, LeaseId)) {
        if let Some(l) = self.leases.remove(&id) {
            for k in l.keys {
                self.unpin(k);
            }
        }
    }

    /// Ends a reservation; its slots are quarantined until `until` when
    /// non-zero.
    fn end_reservation(&mut self, id: (SessionId, ReservationId), until: NowMs) -> bool {
        let Some(r) = self.reservations.remove(&id) else { return false };
        for k in r.keys {
            self.abandon_fill(k, Filler::Writer(id.0, id.1), until);
        }
        true
    }

    fn quarantine_until(&self, now: NowMs) -> NowMs {
        match self.cfg.quarantine_ms {
            0 => 0,
            q => now.saturating_add(q as u64).max(1),
        }
    }

    /// Frees a host copy that `filler` was filling (quarantined until
    /// `until` when non-zero), or the slot of a stale fill of `filler`.
    fn abandon_fill(&mut self, key: BlockKey, filler: Filler, until: NowMs) {
        let Some(e) = self.entries.get_mut(&key) else { return };
        if e.filler != Some(filler) {
            if let Some(Stale::Fill(_, slot)) = e.take_stale(|x| matches!(x, Stale::Fill(f, _) if *f == filler)) {
                self.free_slot(None, slot, until);
                self.maybe_remove(key);
            }
            return;
        }
        self.cut_leases(key);
        let Some(e) = self.entries.get_mut(&key) else { return };
        e.filler = None;
        if let Some(h) = e.host.take() {
            if e.pins == 0 {
                self.free_slot(None, h.slot, until);
            } else {
                e.deferred.push((None, h.slot, until));
            }
        }
        self.maybe_remove(key);
    }

    fn publish_fill(&mut self, key: BlockKey, filler: Filler, now: NowMs) -> FillOutcome {
        let Some(e) = self.entries.get(&key) else { return FillOutcome::default() };
        if e.filler != Some(filler) || e.doomed {
            self.abandon_fill(key, filler, 0);
            return FillOutcome::default();
        }
        let _ = now;
        self.mutate(key, |e| {
            e.filler = None;
            if let Some(h) = e.host.as_mut() {
                h.ready = true;
            }
        });
        FillOutcome { published: true, waiters: self.waiters(key) }
    }
}

impl BlockIndex for ReferenceIndex {
    fn scan(&self, keys: &[BlockKey]) -> Vec<Presence> {
        self.with(|g| {
            let mut out = Vec::new();
            for k in keys {
                let Some(e) = g.entries.get(k).filter(|e| !e.doomed) else { break };
                let p = match (e.host, e.disk) {
                    (Some(h), _) if h.ready => Presence::HostReady(h.slot),
                    (Some(_), _) => Presence::HostFilling,
                    (None, Some(d)) if d.ready => Presence::Disk { dev: d.dev },
                    _ => break,
                };
                out.push(p);
            }
            out
        })
    }

    fn held_prefix(&self, keys: &[BlockKey]) -> usize {
        self.with(|g| keys.iter().take_while(|k| g.held(k)).count())
    }

    fn begin_promotions(&self, keys: &[BlockKey], numa: Option<u16>, max: usize, now: NowMs) -> Vec<Promotion> {
        self.with(|g| {
            let mut out = Vec::new();
            for &key in keys {
                if out.len() >= max {
                    break;
                }
                let Some(e) = g.entries.get(&key).filter(|e| !e.doomed) else { break };
                if e.host.is_some() {
                    continue;
                }
                let Some(d) = e.disk.filter(|d| d.ready) else { break };
                let (class, verify) = (e.class, !d.trusted);
                let Some(host) = g.alloc_host(class, numa, now) else { break };
                let e = g.entries.get_mut(&key).unwrap();
                e.host = Some(HostCopy { slot: host, ready: false });
                e.filler = Some(Filler::Daemon(host));
                e.pins += 1;
                e.promoting = true;
                out.push(Promotion { key, dev: d.dev, disk: d.slot, host, verify });
            }
            out
        })
    }

    fn finish_promotion(&self, p: &Promotion, ok: bool, now: NowMs) -> FillOutcome {
        let key = p.key;
        self.with(|g| {
            let Some(e) = g.entries.get_mut(&key) else { return FillOutcome::default() };
            if e.take_stale(|x| *x == Stale::Promotion(p.host)).is_some() {
                g.unpin(key);
                return FillOutcome::default();
            }
            if !(e.promoting && e.host.is_some_and(|h| h.slot == p.host)) {
                return FillOutcome::default();
            }
            e.promoting = false;
            let filler = Filler::Daemon(p.host);
            let out = if ok {
                if let Some(d) = g.entries.get_mut(&key).unwrap().disk.as_mut() {
                    d.trusted = true;
                }
                g.publish_fill(key, filler, now)
            } else {
                let waiters = g.waiters(key);
                g.abandon_fill(key, filler, 0);
                g.mutate(key, |e| {
                    if let Some(d) = e.disk.take() {
                        e.deferred.push((Some(d.dev), d.slot, 0));
                    }
                });
                g.doom(key);
                FillOutcome { published: false, waiters }
            };
            g.unpin(key);
            out
        })
    }

    fn begin_fills(&self, class: ClassId, blocks: &[(BlockKey, BlockKey)], numa: Option<u16>, now: NowMs) -> Result<Vec<Option<SlotRef>>, IndexError> {
        self.with(|g| {
            if !g.classes.contains_key(&class) {
                return Err(IndexError::UnknownClass(class));
            }
            let base = g.ticks(blocks.len());
            let mut out = Vec::with_capacity(blocks.len());
            for (i, &(key, parent)) in blocks.iter().enumerate() {
                if g.live(&key) {
                    out.push(None);
                    continue;
                }
                let Some(slot) = g.alloc_host(class, numa, now) else {
                    out.push(None);
                    continue;
                };
                g.place(key, parent, class, base + (blocks.len() - 1 - i) as u64);
                let e = g.entries.get_mut(&key).unwrap();
                e.host = Some(HostCopy { slot, ready: false });
                e.filler = Some(Filler::Daemon(slot));
                out.push(Some(slot));
            }
            Ok(out)
        })
    }

    fn retire_fill(&self, key: BlockKey, slot: SlotRef, now: NowMs) -> FillOutcome {
        let _ = now;
        self.with(|g| {
            let Some(e) = g.entries.get_mut(&key) else { return FillOutcome::default() };
            if e.take_stale(|x| *x == Stale::Fill(Filler::Daemon(slot), slot)).is_some() {
                g.classes.get_mut(&slot.class).expect("class").retired += 1;
                g.maybe_remove(key);
                return FillOutcome::default();
            }
            if e.take_stale(|x| *x == Stale::Promotion(slot)).is_some() {
                // Its host slot waits among the deferred ones.
                if let Some(i) = e.deferred.iter().position(|d| d.0.is_none() && d.1 == slot) {
                    e.deferred.remove(i);
                    g.classes.get_mut(&slot.class).expect("class").retired += 1;
                }
                g.unpin(key);
                return FillOutcome::default();
            }
            if e.promoting && e.host.is_some_and(|h| h.slot == slot) {
                let waiters = g.waiters(key);
                g.cut_leases(key);
                let e = g.entries.get_mut(&key).unwrap();
                e.filler = None;
                e.promoting = false;
                e.host = None;
                if let Some(d) = e.disk.take() {
                    e.deferred.push((Some(d.dev), d.slot, 0));
                }
                g.classes.get_mut(&slot.class).expect("class").retired += 1;
                g.doom(key);
                g.unpin(key);
                return FillOutcome { published: false, waiters };
            }
            let fill = e.filler == Some(Filler::Daemon(slot)) && !e.promoting && e.host.is_some_and(|h| !h.ready);
            if !fill {
                return FillOutcome::default();
            }
            let waiters = g.cut_leases(key);
            let e = g.entries.get_mut(&key).unwrap();
            e.filler = None;
            // The slot leaves the entry without being released.
            e.host = None;
            let class = e.class;
            g.classes.get_mut(&class).expect("class").retired += 1;
            g.maybe_remove(key);
            FillOutcome { published: false, waiters }
        })
    }

    fn finish_fill(&self, key: BlockKey, slot: SlotRef, parent: BlockKey, ok: bool, now: NowMs) -> FillOutcome {
        self.with(|g| {
            let Some(e) = g.entries.get_mut(&key) else { return FillOutcome::default() };
            if e.take_stale(|x| *x == Stale::Fill(Filler::Daemon(slot), slot)).is_some() {
                g.free_slot(None, slot, 0);
                g.maybe_remove(key);
                return FillOutcome::default();
            }
            let filler = Filler::Daemon(slot);
            if e.filler != Some(filler) || e.promoting {
                return FillOutcome::default();
            }
            if !ok {
                let waiters = g.waiters(key);
                g.abandon_fill(key, filler, 0);
                return FillOutcome { published: false, waiters };
            }
            let old = g.entries[&key].parent;
            if old != parent {
                if let Some(set) = g.children.get_mut(&old) {
                    set.remove(&key);
                }
                if parent != BlockKey::NONE {
                    g.children.entry(parent).or_default().insert(key);
                }
                let depth = g.entries.get(&parent).map_or(1, |p| p.depth + 1);
                let e = g.entries.get_mut(&key).unwrap();
                e.parent = parent;
                e.depth = depth;
            }
            g.publish_fill(key, filler, now)
        })
    }

    fn acquire(&self, holder: SessionId, lease: LeaseId, keys: &[BlockKey], ttl_ms: u32, now: NowMs) -> Result<LeaseGrant, IndexError> {
        self.with(|g| {
            let ttl = g.ttl(ttl_ms)?;
            if g.leases.contains_key(&(holder, lease)) {
                return Err(IndexError::Duplicate);
            }
            let mut pinned = Vec::new();
            for &k in keys {
                match g.entries.get_mut(&k) {
                    Some(e) if !e.doomed && e.host.is_some() => {
                        e.pins += 1;
                        e.hits = e.hits.saturating_add(1);
                        pinned.push(k);
                    }
                    _ => break,
                }
            }
            if pinned.is_empty() {
                return Ok(LeaseGrant { ready: Vec::new(), pending: 0, expires_at: now + ttl });
            }
            let id = (holder, lease);
            let valid = pinned.len();
            g.leases.insert(id, Lease { keys: pinned, valid, expires_at: now + ttl });
            Ok(g.grant(&id))
        })
    }

    fn lease(&self, holder: SessionId, lease: LeaseId, now: NowMs) -> Result<LeaseGrant, IndexError> {
        self.with(|g| {
            let l = g.leases.get(&(holder, lease)).ok_or(IndexError::Gone)?;
            if l.expires_at <= now {
                return Err(IndexError::Expired);
            }
            Ok(g.grant(&(holder, lease)))
        })
    }

    fn extend_lease(&self, holder: SessionId, lease: LeaseId, ttl_ms: u32, now: NowMs) -> Result<NowMs, IndexError> {
        self.with(|g| {
            let ttl = g.ttl(ttl_ms)?;
            let l = g.leases.get_mut(&(holder, lease)).ok_or(IndexError::Gone)?;
            if l.expires_at <= now {
                return Err(IndexError::Expired);
            }
            l.expires_at = now + ttl;
            Ok(l.expires_at)
        })
    }

    fn release(&self, holder: SessionId, lease: LeaseId, from: u32, now: NowMs) -> Result<(), IndexError> {
        self.with(|g| {
            let id = (holder, lease);
            let l = g.leases.get_mut(&id).ok_or(IndexError::Gone)?;
            let expired = l.expires_at <= now;
            if from == 0 {
                g.end_lease(id);
            } else {
                let at = (from as usize).min(l.keys.len());
                l.valid = l.valid.min(at);
                let dropped: Vec<_> = l.keys.drain(at..).collect();
                for k in dropped {
                    g.unpin(k);
                }
            }
            if expired {
                Err(IndexError::Expired)
            } else {
                Ok(())
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn reserve(
        &self,
        holder: SessionId,
        reservation: ReservationId,
        class: ClassId,
        blocks: &[(BlockKey, BlockKey)],
        numa: Option<u16>,
        ttl_ms: u32,
        now: NowMs,
    ) -> Result<Vec<ReserveSlot>, IndexError> {
        self.with(|g| {
            let ttl = g.ttl(ttl_ms)?;
            if !g.classes.contains_key(&class) {
                return Err(IndexError::UnknownClass(class));
            }
            let id = (holder, reservation);
            if g.reservations.contains_key(&id) {
                return Err(IndexError::Duplicate);
            }
            let base = g.ticks(blocks.len());
            let mut out = Vec::with_capacity(blocks.len());
            let mut keys = Vec::new();
            for (i, &(key, parent)) in blocks.iter().enumerate() {
                if g.live(&key) || keys.contains(&key) {
                    out.push(ReserveSlot::Present);
                    continue;
                }
                let Some(slot) = g.alloc_host(class, numa, now) else {
                    out.push(ReserveSlot::Full);
                    continue;
                };
                g.place(key, parent, class, base + (blocks.len() - 1 - i) as u64);
                let e = g.entries.get_mut(&key).unwrap();
                e.host = Some(HostCopy { slot, ready: false });
                e.filler = Some(Filler::Writer(holder, reservation));
                keys.push(key);
                out.push(ReserveSlot::Reserved(slot));
            }
            g.reservations.insert(id, Reservation { keys, expires_at: now + ttl });
            Ok(out)
        })
    }

    fn take_reservation(&self, holder: SessionId, reservation: ReservationId, now: NowMs) -> Result<CommitTicket, IndexError> {
        self.with(|g| {
            let id = (holder, reservation);
            let r = g.reservations.get(&id).ok_or(IndexError::Gone)?;
            // The writer is committing: it is done with the slots.
            if r.expires_at <= now {
                g.end_reservation(id, 0);
                return Err(IndexError::Expired);
            }
            let r = g.reservations.remove(&id).unwrap();
            let ticket = g.next_ticket;
            g.next_ticket += 1;
            let mut items = Vec::new();
            for key in r.keys {
                let Some(e) = g.entries.get_mut(&key) else { continue };
                if e.filler != Some(Filler::Writer(holder, reservation)) {
                    // Filled again since: the old slot is settled here.
                    g.abandon_fill(key, Filler::Writer(holder, reservation), 0);
                    continue;
                }
                e.filler = Some(Filler::Ticket(ticket));
                items.push(CommitItem { key, parent: e.parent, slot: e.host.unwrap().slot });
            }
            Ok(CommitTicket { ticket, items })
        })
    }

    fn publish(&self, ticket: CommitTicket, ok: &[bool], now: NowMs) -> PublishOutcome {
        self.with(|g| {
            let mut published = Vec::new();
            let mut waiters = Vec::new();
            for (i, item) in ticket.items.iter().enumerate() {
                let filler = Filler::Ticket(ticket.ticket);
                if g.entries.get(&item.key).is_some_and(|e| e.filler == Some(filler)) {
                    waiters.extend(g.waiters(item.key));
                }
                if ok.get(i).copied().unwrap_or(false) {
                    if g.publish_fill(item.key, filler, now).published {
                        published.push(item.key);
                    }
                } else {
                    g.abandon_fill(item.key, filler, 0);
                }
            }
            waiters.sort();
            waiters.dedup();
            PublishOutcome { published, waiters }
        })
    }

    fn abort_reservation(&self, holder: SessionId, reservation: ReservationId) -> Result<(), IndexError> {
        self.with(|g| if g.end_reservation((holder, reservation), 0) { Ok(()) } else { Err(IndexError::Gone) })
    }

    fn touch(&self, keys: &[BlockKey], _now: NowMs) {
        self.with(|g| {
            let base = g.ticks(keys.len());
            let n = keys.len() as u64;
            for (i, k) in keys.iter().enumerate() {
                if let Some(e) = g.entries.get_mut(k) {
                    e.tick = base + (n - 1 - i as u64);
                    if e.held() {
                        e.hits = e.hits.saturating_add(1);
                    }
                }
            }
        })
    }

    fn pin_prefix(&self, keys: &[BlockKey], ttl_ms: u32, now: NowMs) -> usize {
        self.with(|g| {
            let Ok(ttl) = g.ttl(ttl_ms) else { return 0 };
            let mut n = 0;
            for k in keys {
                if let Some(e) = g.entries.get_mut(k).filter(|e| e.held()) {
                    e.soft_until = e.soft_until.max(now + ttl);
                    n += 1;
                }
            }
            n
        })
    }

    fn take_writebacks(&self, max: usize, admit: &mut dyn FnMut(&WritebackCandidate) -> bool, now: NowMs) -> Vec<WriteBack> {
        // Candidates are collected under the lock, offered with no lock held,
        // then allocated after re-checking each one.
        let candidates: Vec<WritebackCandidate> = self.with(|g| {
            let mut c: Vec<_> = g
                .entries
                .iter()
                .filter(|(_, e)| {
                    e.host.is_some_and(|h| h.ready) && e.disk.is_none() && e.filler.is_none() && !e.doomed && !e.writing && g.classes[&e.class].online.contains(&true)
                })
                .map(|(k, e)| {
                    let c = &g.classes[&e.class].host;
                    WritebackCandidate {
                        key: *k,
                        parent: e.parent,
                        class: e.class,
                        hits: e.hits,
                        depth: e.depth,
                        host_usage: c.used as f32 / c.capacity.max(1) as f32,
                    }
                })
                .collect();
            c.sort_by_key(|c| (g.entries[&c.key].tick, c.key));
            c
        });
        let mut admitted = Vec::new();
        for c in &candidates {
            if admitted.len() >= max {
                break;
            }
            if admit(c) {
                admitted.push(*c);
            }
        }
        self.with(|g| {
            let mut out = Vec::new();
            for c in admitted {
                let ok = g.entries.get(&c.key).is_some_and(|e| e.host.is_some_and(|h| h.ready) && e.disk.is_none() && e.filler.is_none() && !e.doomed && !e.writing);
                if !ok {
                    continue;
                }
                let Some((dev, disk)) = g.alloc_disk(c.class, now) else { break };
                let Some(e) = g.entries.get_mut(&c.key) else {
                    g.free_slot(Some(dev), disk, 0);
                    continue;
                };
                e.disk = Some(DiskCopy { dev, slot: disk, ready: false, trusted: true });
                e.pins += 1;
                e.writing = true;
                out.push(WriteBack { key: c.key, parent: e.parent, host: e.host.unwrap().slot, dev, disk });
            }
            out
        })
    }

    fn finish_writeback(&self, wb: &WriteBack, ok: bool, now: NowMs) {
        let _ = now;
        let key = wb.key;
        self.with(|g| {
            let Some(e) = g.entries.get_mut(&key) else { return };
            let mine = |d: &DiskCopy| d.dev == wb.dev && d.slot == wb.disk;
            if e.take_stale(|x| *x == Stale::Writeback(wb.dev, Some(wb.disk))).is_some() {
                g.unpin(key);
                return;
            }
            // While a write-back runs, the entry's disk copy is its own or
            // was dropped.
            if !(e.writing && e.disk.is_none_or(|d| mine(&d))) {
                if e.take_stale(|x| matches!(x, Stale::Writeback(_, None))).is_some() {
                    g.unpin(key);
                }
                return;
            }
            g.mutate(key, |e| {
                e.writing = false;
                // The disk copy may have been dropped meanwhile.
                if let Some(d) = e.disk.filter(|d| !d.ready) {
                    if ok {
                        e.disk = Some(DiskCopy { ready: true, ..d });
                    } else {
                        e.disk = None;
                        e.deferred.push((Some(d.dev), d.slot, 0));
                    }
                }
            });
            g.unpin(key);
        })
    }

    fn drop_copy(&self, key: BlockKey, tier: CopyTier, now: NowMs) -> usize {
        let _ = now;
        self.with(|g| {
            let Some(e) = g.entries.get(&key) else { return 0 };
            if e.doomed {
                return 0;
            }
            let other_ready = match tier {
                CopyTier::Host => e.disk.is_some_and(|d| d.ready),
                CopyTier::Disk => e.host.is_some_and(|h| h.ready),
            };
            if other_ready {
                if tier == CopyTier::Host && e.host.is_some_and(|h| h.ready) {
                    g.cut_leases(key);
                }
                let e = g.entries.get_mut(&key).unwrap();
                // A copy being filled belongs to its filler.
                let dropped = match tier {
                    CopyTier::Host => e.host.filter(|h| h.ready).map(|h| (None, h.slot)),
                    CopyTier::Disk => e.disk.map(|d| (Some(d.dev), d.slot)),
                };
                if let Some((dev, slot)) = dropped {
                    match tier {
                        CopyTier::Host => e.host = None,
                        CopyTier::Disk => e.disk = None,
                    }
                    e.deferred.push((dev, slot, 0));
                }
                g.maybe_remove(key);
                return 0;
            }
            let reclaimed_before = g.reclaimed;
            g.doom(key);
            1 + (g.reclaimed - reclaimed_before) as usize
        })
    }

    fn set_device_online(&self, class: ClassId, dev: u8, online: bool, now: NowMs) -> Result<usize, IndexError> {
        let _ = now;
        self.with(|g| {
            let c = g.classes.get_mut(&class).ok_or(IndexError::UnknownClass(class))?;
            let i = c.disks.iter().position(|(d, _)| d.dev == dev).ok_or_else(|| IndexError::Invalid(format!("no device {dev}")))?;
            let was = std::mem::replace(&mut c.online[i], online);
            if online || !was {
                return Ok(0);
            }
            let mut keys: Vec<BlockKey> = g.entries.iter().filter(|(_, e)| e.class == class && e.disk.is_some_and(|d| d.dev == dev)).map(|(k, _)| *k).collect();
            keys.sort();
            let reclaimed = g.reclaimed;
            let mut roots = 0;
            for k in keys {
                let Some(e) = g.entries.get(&k).filter(|e| !e.doomed) else { continue };
                if e.host.is_some_and(|h| h.ready) {
                    let e = g.entries.get_mut(&k).unwrap();
                    if let Some(d) = e.disk.take() {
                        e.deferred.push((Some(d.dev), d.slot, 0));
                    }
                    g.maybe_remove(k);
                } else {
                    roots += 1;
                    g.doom(k);
                }
            }
            Ok(roots + (g.reclaimed - reclaimed) as usize)
        })
    }

    fn recover(&self, class: ClassId, dev: u8, blocks: Vec<RecoveredBlock>, generations: Vec<u32>) -> Result<(), IndexError> {
        self.with(|g| {
            let c = g.classes.get_mut(&class).ok_or(IndexError::UnknownClass(class))?;
            let i = c.disks.iter().position(|(d, _)| d.dev == dev).ok_or_else(|| IndexError::Invalid(format!("no device {dev}")))?;
            let slots = &mut c.disks[i].1;
            if generations.len() != slots.generation.len() {
                return Err(IndexError::Invalid("generation count differs from the slot count".into()));
            }
            slots.generation = generations;
            for b in blocks {
                if b.slot >= g.classes[&class].disks[i].1.capacity {
                    return Err(IndexError::Invalid(format!("slot {} out of range", b.slot)));
                }
                if g.entries.contains_key(&b.key) {
                    continue;
                }
                g.classes.get_mut(&class).unwrap().disks[i].1.take(b.slot);
                let tick = g.ticks(1);
                g.insert(b.key, b.parent, class, tick);
                let slot = SlotRef { class, slot: b.slot, generation: b.generation };
                g.mutate(b.key, |e| e.disk = Some(DiskCopy { dev, slot, ready: true, trusted: false }));
            }
            Ok(())
        })
    }

    fn close_session(&self, holder: SessionId, now: NowMs) {
        self.with(|g| {
            let until = g.quarantine_until(now);
            let leases: Vec<_> = g.leases.keys().filter(|(s, _)| *s == holder).copied().collect();
            for id in leases {
                g.end_lease(id);
            }
            let res: Vec<_> = g.reservations.keys().filter(|(s, _)| *s == holder).copied().collect();
            for id in res {
                g.end_reservation(id, until);
            }
        })
    }

    fn tick(&self, now: NowMs) -> TickReport {
        self.with(|g| {
            let mut r = TickReport::default();
            let mut expired: Vec<_> = g.leases.iter().filter(|(_, l)| l.expires_at <= now).map(|(id, _)| *id).collect();
            expired.sort();
            for id in &expired {
                g.end_lease(*id);
            }
            r.expired_leases = expired;
            let mut expired: Vec<_> = g.reservations.iter().filter(|(_, x)| x.expires_at <= now).map(|(id, _)| *id).collect();
            expired.sort();
            let until = g.quarantine_until(now);
            for id in &expired {
                g.end_reservation(*id, until);
            }
            r.expired_reservations = expired;
            let (due, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut g.quarantine).into_iter().partition(|q| q.0 <= now);
            g.quarantine = keep;
            for (_, slot) in due {
                let c = g.classes.get_mut(&slot.class).expect("class");
                c.quarantined -= 1;
                c.host.release(slot.slot);
            }
            for e in g.entries.values_mut() {
                if e.soft_until != 0 && e.soft_until <= now {
                    e.soft_until = 0;
                    r.expired_soft_pins += 1;
                }
            }
            let (hi, lo) = (g.cfg.high_watermark as f64, g.cfg.low_watermark as f64);
            let classes: Vec<ClassId> = g.classes.keys().copied().collect();
            for class in classes {
                let c = &g.classes[&class].host;
                if c.used as f64 > hi * c.capacity as f64 {
                    while (g.classes[&class].host.used as f64) > lo * g.classes[&class].host.capacity as f64 {
                        if !g.evict_host(class, now) {
                            break;
                        }
                        r.evicted_host += 1;
                    }
                }
                let devs: Vec<u8> = g.classes[&class].disks.iter().map(|(d, _)| d.dev).collect();
                for (i, dev) in devs.into_iter().enumerate() {
                    let s = &g.classes[&class].disks[i].1;
                    if s.used as f64 > hi * s.capacity as f64 {
                        while (g.classes[&class].disks[i].1.used as f64) > lo * g.classes[&class].disks[i].1.capacity as f64 {
                            if !g.evict_disk(class, dev, now) {
                                break;
                            }
                            r.evicted_disk += 1;
                        }
                    }
                }
            }
            r
        })
    }

    fn take_flips(&self, shard: u16, max: usize, out: &mut Vec<Flip>) -> FlipBatch {
        self.with(|g| {
            let s = shard as usize % SHARDS as usize;
            let n = max.min(g.flips[s].len());
            out.extend(g.flips[s].drain(..n));
            let seq = if n > 0 { out.last().expect("flips taken").seq } else { g.flips[s].front().map_or(g.seqs[s], |f| f.seq - 1) };
            let overflowed = std::mem::take(&mut g.overflowed[s]);
            FlipBatch { seq, overflowed }
        })
    }

    fn shard_snapshot(&self, shard: u16) -> ShardSnapshot {
        self.with(|g| {
            let mut keys: Vec<BlockKey> = g.entries.iter().filter(|(k, e)| k.shard() == shard && e.held()).map(|(k, _)| *k).collect();
            keys.sort();
            ShardSnapshot { shard, seq: g.seqs[shard as usize % SHARDS as usize], keys }
        })
    }

    fn set_flip_notifier(&self, notify: FlipNotifier) {
        *self.notify.lock() = Some(notify);
    }

    fn stats(&self) -> IndexStats {
        self.with(|g| {
            let mut classes: Vec<ClassStats> = g
                .classes
                .iter()
                .map(|(id, c)| {
                    let mut numa: Vec<(u16, u32, u32)> = Vec::new();
                    for (p, free) in c.host.free.iter().enumerate() {
                        let cap = c.host.owner.iter().filter(|&&o| o == p).count() as u32;
                        numa.push((c.host.numa[p], cap - free.len() as u32, cap));
                    }
                    let mine = g.entries.values().filter(|e| e.class == *id);
                    let (mut filling, mut pinned, mut protected) = (0, 0, 0);
                    for e in mine {
                        if e.host.is_some_and(|h| !h.ready) {
                            filling += 1;
                        }
                        if e.host.is_some() && e.pins > 0 {
                            pinned += 1;
                        }
                        if e.host.is_some_and(|h| h.ready) && e.hits >= 2 {
                            protected += 1;
                        }
                    }
                    ClassStats {
                        class: *id,
                        host_capacity: c.host.capacity,
                        host_used: c.host.used,
                        host_numa: numa,
                        host_filling: filling,
                        host_pinned: pinned,
                        host_protected: protected,
                        disk_capacity: c.disks.iter().map(|(_, s)| s.capacity).sum(),
                        disk_used: c.disks.iter().map(|(_, s)| s.used).sum(),
                        disks: c.disks.iter().zip(&c.online).map(|((d, s), &online)| DiskUsage { dev: d.dev, capacity: s.capacity, used: s.used, online }).collect(),
                        retired_slots: c.retired,
                        quarantined_slots: c.quarantined,
                        evicted_host: Evictions { copies: c.evicted[0], last_copies: c.evicted[1] },
                        evicted_disk: Evictions { copies: c.evicted[2], last_copies: c.evicted[3] },
                    }
                })
                .collect();
            classes.sort_by_key(|c| c.class);
            IndexStats {
                blocks: g.entries.len() as u64,
                held: g.entries.values().filter(|e| e.held()).count() as u64,
                classes,
                leases: g.leases.len() as u64,
                reservations: g.reservations.len() as u64,
                soft_pins: g.entries.values().filter(|e| e.soft_until != 0).count() as u64,
                writeback_backlog: g
                    .entries
                    .values()
                    .filter(|e| e.host.is_some_and(|h| h.ready) && e.disk.is_none() && !g.classes[&e.class].disks.is_empty())
                    .count() as u64,
                lock_wait_ns: 0,
                evicted_last_copies: g.evicted_last,
                evicted_host_copies: g.evicted_host,
                subtree_reclaimed: g.reclaimed,
            }
        })
    }
}
