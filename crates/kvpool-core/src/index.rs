//! Placement state of one node's blocks.
//!
//! The index is pure bookkeeping: it hands out slots, tracks which copies of a
//! block exist (host pool, one slot file), pins blocks that are being read,
//! and decides write-back and eviction. The daemon performs the actual I/O and
//! reports completion back. Every block that reaches the host pool is written
//! back to disk in the background, so evicting from host never loses data
//! unless write-back falls behind.
//!
//! Recency is tracked per block. When a sequence of blocks is touched, the
//! tail of the sequence gets the oldest timestamp, so a prefix chain is
//! evicted from its end and never loses its head while its tail survives.

use std::collections::{BTreeSet, HashMap};

use crate::alloc::SlotAllocator;
use crate::BlockKey;

pub type SessionId = u64;

/// Owner of fills started by the daemon itself (disk promotions).
pub const DAEMON: SessionId = 0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyState {
    Filling,
    Ready,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Copy {
    pub slot: u32,
    pub generation: u32,
    pub state: CopyState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Tier {
    Host,
    Disk(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    Stored { key: BlockKey, parent: BlockKey, tier: Tier },
    Removed { key: BlockKey, tier: Tier },
}

#[derive(Debug)]
struct Entry {
    parent: BlockKey,
    host: Option<Copy>,
    disk: Option<(u8, Copy)>,
    pins: u64,
    /// Session that is filling the host copy, while it is `Filling`.
    filler: Option<SessionId>,
    /// The disk copy was written by this process (or has been verified since),
    /// so promotions need not checksum it. Copies found by a recovery scan
    /// may be torn by a crash and are checked once.
    disk_trusted: bool,
    /// FIFO ticket while this host copy is queued for write-back, or zero.
    writeback_ticket: u64,
    tick: u64,
}

impl Entry {
    fn ready(&self) -> bool {
        self.host.is_some_and(|c| c.state == CopyState::Ready) || self.disk.is_some_and(|(_, c)| c.state == CopyState::Ready)
    }
}

#[derive(Clone, Debug)]
pub struct IndexConfig {
    pub host_slots: u32,
    /// Slot count of each slot file, in device order.
    pub disk_slots: Vec<u32>,
    /// Relative read bandwidth of each device. Write-back spreads blocks in
    /// this ratio, so reading a sequence back keeps every device busy for the
    /// same time. Capacities should follow the same ratio, or the smaller
    /// device starts evicting first.
    pub disk_weights: Vec<u32>,
    /// Slots freed per eviction round, so eviction runs in short batches.
    pub evict_batch: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lookup {
    /// Leading blocks with a usable copy anywhere on this node.
    pub hits: usize,
    /// Leading blocks already in the host pool.
    pub host_hits: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadStep {
    /// Ready in the host pool.
    Host { slot: u32, generation: u32 },
    /// Read `disk_slot` of device `dev` into `host_slot`, then call
    /// `finish_promotion`. `verify` asks for a data checksum check.
    Promote { dev: u8, disk_slot: u32, disk_generation: u32, host_slot: u32, host_generation: u32, verify: bool },
    /// Another load is already bringing the block into the host pool.
    Wait,
    /// A copy exists, but host space or the promotion budget is busy. No pin was taken.
    Busy,
    /// Not on this node any more, or no host slot is free.
    Missing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WriteBack {
    pub key: BlockKey,
    pub parent: BlockKey,
    pub host_slot: u32,
    pub dev: u8,
    pub disk_slot: u32,
    pub disk_generation: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub blocks: usize,
    pub host_used: u32,
    pub host_capacity: u32,
    pub disk_used: u32,
    pub disk_capacity: u32,
    pub writeback_queue: usize,
}

pub struct Index {
    cfg: IndexConfig,
    entries: HashMap<BlockKey, Entry>,
    host: SlotAllocator,
    disks: Vec<SlotAllocator>,
    host_lru: BTreeSet<(u64, BlockKey)>,
    disk_lru: Vec<BTreeSet<(u64, BlockKey)>>,
    writeback: BTreeSet<(u64, BlockKey)>,
    /// Smooth weighted round-robin state over devices.
    disk_credit: Vec<i64>,
    pins: HashMap<SessionId, HashMap<BlockKey, u64>>,
    clock: u64,
    events: Vec<Event>,
}

impl Index {
    pub fn new(cfg: IndexConfig) -> Self {
        let disks = cfg.disk_slots.iter().map(|&n| SlotAllocator::new(n)).collect();
        Self::with_allocators(cfg, disks)
    }

    fn with_allocators(cfg: IndexConfig, disks: Vec<SlotAllocator>) -> Self {
        Index {
            host: SlotAllocator::new(cfg.host_slots),
            disk_lru: disks.iter().map(|_| BTreeSet::new()).collect(),
            disk_credit: vec![0; disks.len()],
            disks,
            cfg,
            entries: HashMap::new(),
            host_lru: BTreeSet::new(),
            writeback: BTreeSet::new(),
            pins: HashMap::new(),
            clock: 1,
            events: Vec::new(),
        }
    }

    /// Rebuilds the index from slot-file scans. `found[dev]` lists the valid
    /// blocks of that device as (slot, generation, key, parent); `gens[dev]`
    /// the generation in every slot header. Recovered blocks are older than
    /// anything stored afterwards, in slot order.
    pub fn recovered(cfg: IndexConfig, found: Vec<Vec<(u32, u32, BlockKey, BlockKey)>>, gens: Vec<Vec<u32>>) -> Self {
        let mut disks = Vec::new();
        let mut keep = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for (dev, blocks) in found.into_iter().enumerate() {
            let mut in_use = vec![false; cfg.disk_slots[dev] as usize];
            let mut kept = Vec::new();
            for b in blocks {
                if seen.insert(b.2) {
                    in_use[b.0 as usize] = true;
                    kept.push(b);
                }
            }
            disks.push(SlotAllocator::recovered(gens[dev].clone(), &in_use));
            keep.push(kept);
        }
        let mut idx = Self::with_allocators(cfg, disks);
        for (dev, blocks) in keep.into_iter().enumerate() {
            for (slot, generation, key, parent) in blocks {
                let tick = idx.next_tick(1);
                idx.disk_lru[dev].insert((tick, key));
                let disk = Some((dev as u8, Copy { slot, generation, state: CopyState::Ready }));
                idx.entries.insert(key, Entry { parent, host: None, disk, pins: 0, filler: None, disk_trusted: false, writeback_ticket: 0, tick });
            }
        }
        idx
    }

    pub fn lookup(&self, keys: &[BlockKey]) -> Lookup {
        let mut hits = 0;
        let mut host_hits = 0;
        let mut host_run = true;
        for k in keys {
            let Some(e) = self.entries.get(k) else { break };
            let host_ready = e.host.is_some_and(|c| c.state == CopyState::Ready);
            let promoting = e.host.is_some() && e.filler == Some(DAEMON);
            if !(e.ready() || promoting) {
                break;
            }
            hits += 1;
            host_run &= host_ready;
            if host_run {
                host_hits += 1;
            }
        }
        Lookup { hits, host_hits }
    }

    /// Leading blocks that have a finished copy (host or disk), ignoring
    /// fills still in flight.
    pub fn settled_prefix(&self, keys: &[BlockKey]) -> usize {
        keys.iter().take_while(|k| self.entries.get(k).is_some_and(Entry::ready)).count()
    }

    /// Whether a block has a finished copy (host or disk) on this node.
    pub fn present(&self, key: BlockKey) -> bool {
        self.entries.get(&key).is_some_and(Entry::ready)
    }

    /// Every block with a finished copy on this node.
    pub fn present_keys(&self) -> Vec<BlockKey> {
        self.entries.iter().filter(|(_, e)| e.ready()).map(|(k, _)| *k).collect()
    }

    /// Marks a sequence of blocks as just used, tail first.
    pub fn touch(&mut self, keys: &[BlockKey]) {
        let base = self.next_tick(keys.len() as u64);
        let n = keys.len() as u64;
        for (i, k) in keys.iter().enumerate() {
            self.set_tick(*k, base + (n - 1 - i as u64));
        }
    }

    /// Reserves host slots for blocks that are not on this node yet. Blocks
    /// already present, or arriving when the pool is full, get `None`.
    pub fn begin_store(&mut self, session: SessionId, blocks: &[(BlockKey, BlockKey)]) -> Vec<Option<(u32, u32)>> {
        let tick = self.next_tick(blocks.len() as u64);
        let mut out = Vec::with_capacity(blocks.len());
        for (i, &(key, parent)) in blocks.iter().enumerate() {
            if self.entries.contains_key(&key) {
                out.push(None);
                continue;
            }
            let Some((slot, generation)) = self.alloc_host() else {
                out.push(None);
                continue;
            };
            // Same tail-first order as `touch`.
            let t = tick + (blocks.len() - 1 - i) as u64;
            self.host_lru.insert((t, key));
            let host = Some(Copy { slot, generation, state: CopyState::Filling });
            self.entries.insert(key, Entry { parent, host, disk: None, pins: 0, filler: Some(session), disk_trusted: false, writeback_ticket: 0, tick: t });
            self.pin(session, key);
            out.push(Some((slot, generation)));
        }
        out
    }

    /// Publishes (or abandons) blocks reserved by `begin_store`.
    pub fn finish_store(&mut self, session: SessionId, keys: &[BlockKey], ok: bool) {
        for &key in keys {
            let ticket = self.next_tick(1);
            let Some(e) = self.entries.get_mut(&key) else { continue };
            if e.filler != Some(session) {
                continue;
            }
            e.filler = None;
            if ok {
                if let Some(h) = e.host.as_mut() {
                    h.state = CopyState::Ready;
                }
                self.events.push(Event::Stored { key, parent: e.parent, tier: Tier::Host });
                if !self.disks.is_empty() {
                    e.writeback_ticket = ticket;
                    self.writeback.insert((ticket, key));
                }
                self.unpin(session, key);
            } else {
                self.unpin(session, key);
                self.drop_host(key, false);
            }
        }
    }

    /// Publishes a remote fill with its holder's canonical chain metadata.
    /// A lookup may start in the middle of a prefix, so its first parent is
    /// unknown until the fetched slot header has been verified.
    pub fn finish_fetch(&mut self, key: BlockKey, parent: BlockKey) {
        let Some(e) = self.entries.get_mut(&key) else { return };
        if e.filler != Some(DAEMON) || e.disk.is_some() {
            return;
        }
        e.parent = parent;
        self.finish_store(DAEMON, &[key], true);
    }

    /// Pins every block for `session` and says how to get each one into the
    /// host pool. A block that turns out `Missing` is not pinned.
    pub fn begin_load(&mut self, session: SessionId, keys: &[BlockKey]) -> Vec<LoadStep> {
        self.begin_load_limited(session, keys, usize::MAX)
    }

    /// Limits new promotions without changing the availability of disk copies.
    pub fn begin_load_limited(&mut self, session: SessionId, keys: &[BlockKey], mut promotions: usize) -> Vec<LoadStep> {
        let mut steps = Vec::with_capacity(keys.len());
        for &key in keys {
            let Some(e) = self.entries.get(&key) else {
                steps.push(LoadStep::Missing);
                continue;
            };
            let step = match (e.host, e.disk) {
                (Some(h), _) if h.state == CopyState::Ready => LoadStep::Host { slot: h.slot, generation: h.generation },
                (Some(_), _) if e.filler == Some(DAEMON) => LoadStep::Wait,
                (None, Some((_, d))) if d.state == CopyState::Ready && promotions == 0 => LoadStep::Busy,
                (None, Some((dev, d))) if d.state == CopyState::Ready => match self.alloc_host() {
                    Some((host_slot, host_generation)) => {
                        let e = self.entries.get_mut(&key).expect("entry");
                        e.host = Some(Copy { slot: host_slot, generation: host_generation, state: CopyState::Filling });
                        e.filler = Some(DAEMON);
                        let (tick, verify) = (e.tick, !e.disk_trusted);
                        self.host_lru.insert((tick, key));
                        self.pin(DAEMON, key);
                        promotions -= 1;
                        LoadStep::Promote { dev, disk_slot: d.slot, disk_generation: d.generation, host_slot, host_generation, verify }
                    }
                    None => LoadStep::Busy,
                },
                _ => LoadStep::Missing,
            };
            if !matches!(step, LoadStep::Missing | LoadStep::Busy) {
                self.pin(session, key);
            }
            steps.push(step);
        }
        steps
    }

    /// Completes a disk → host promotion. A failed read means the disk copy is
    /// unusable, so both copies are dropped.
    pub fn finish_promotion(&mut self, key: BlockKey, ok: bool) {
        let Some(e) = self.entries.get_mut(&key) else { return };
        if e.filler != Some(DAEMON) {
            return;
        }
        e.filler = None;
        if ok {
            if let Some(h) = e.host.as_mut() {
                h.state = CopyState::Ready;
            }
            e.disk_trusted = true;
            self.events.push(Event::Stored { key, parent: e.parent, tier: Tier::Host });
            self.unpin(DAEMON, key);
        } else {
            self.unpin(DAEMON, key);
            self.drop_disk(key);
            self.drop_host(key, false);
        }
    }

    /// Current host copy of a block, once it is ready.
    pub fn host_ready(&self, key: BlockKey) -> Option<(u32, u32)> {
        let h = self.entries.get(&key)?.host?;
        (h.state == CopyState::Ready).then_some((h.slot, h.generation))
    }

    /// A ready slot is usable only while this session owns a read pin.
    pub fn pinned_host(&self, session: SessionId, key: BlockKey) -> Option<(u32, u32)> {
        self.pins.get(&session)?.get(&key)?;
        self.host_ready(key)
    }

    /// Whether `session` pins `key` while the daemon is still filling its host
    /// copy (disk promotion or remote pull). A pinned block that is neither
    /// ready nor filling lost its copies and will never become ready.
    pub fn fill_pending(&self, session: SessionId, key: BlockKey) -> bool {
        self.pins.get(&session).is_some_and(|p| p.contains_key(&key))
            && self.entries.get(&key).is_some_and(|e| e.filler == Some(DAEMON) && e.host.is_some_and(|h| h.state == CopyState::Filling))
    }

    pub fn session_has_pins(&self, session: SessionId) -> bool {
        self.pins.contains_key(&session)
    }

    /// Host slot that `session` reserved for `key` and has not published yet.
    pub fn filling_host_slot(&self, session: SessionId, key: BlockKey) -> Option<(u32, u32)> {
        let e = self.entries.get(&key)?;
        let h = e.host?;
        (e.filler == Some(session) && h.state == CopyState::Filling).then_some((h.slot, h.generation))
    }

    /// Gives a commit exclusive ownership while it scans bytes outside the index lock.
    /// Closing the submitting session cannot recycle these slots.
    pub fn begin_commit(&mut self, session: SessionId, commit: SessionId, keys: &[BlockKey]) -> Vec<(BlockKey, BlockKey, u32, u32)> {
        let mut owned = Vec::new();
        for &key in keys {
            let Some((slot, generation)) = self.filling_host_slot(session, key) else { continue };
            let entry = self.entries.get_mut(&key).expect("reserved entry");
            owned.push((key, entry.parent, slot, generation));
            entry.filler = Some(commit);
            self.pin(commit, key);
            self.unpin(session, key);
        }
        owned
    }

    /// Number of distinct new stores; existing or filling copies need no new slot.
    pub fn missing_stores(&self, blocks: &[(BlockKey, BlockKey)]) -> usize {
        blocks.iter().map(|b| b.0).filter(|k| !self.entries.contains_key(k)).collect::<std::collections::HashSet<_>>().len()
    }

    pub fn end_load(&mut self, session: SessionId, keys: &[BlockKey]) {
        for &k in keys {
            // A release RPC cannot abandon a writer's reservation.
            if self.entries.get(&k).is_none_or(|e| e.filler != Some(session)) {
                self.unpin(session, k);
            }
        }
    }

    /// Drops every pin of a session and abandons its unfinished stores.
    pub fn close_session(&mut self, session: SessionId) {
        let Some(pins) = self.pins.remove(&session) else { return };
        for (key, n) in pins {
            let Some(e) = self.entries.get_mut(&key) else { continue };
            e.pins -= n;
            if e.filler == Some(session) {
                e.filler = None;
                self.drop_host(key, false);
            } else if e.pins == 0 && e.host.is_none() && e.disk.is_none() {
                self.entries.remove(&key);
            }
        }
    }

    /// Next blocks to copy from host to disk; each is pinned until `finish_writeback`.
    pub fn take_writebacks(&mut self, max: usize) -> Vec<WriteBack> {
        let mut out = Vec::new();
        while out.len() < max {
            let Some((ticket, key)) = self.writeback.pop_first() else { break };
            let Some(e) = self.entries.get(&key) else { continue };
            let Some(h) = e.host else { continue };
            if h.state != CopyState::Ready || e.disk.is_some() {
                continue;
            }
            let Some((dev, disk_slot, disk_generation)) = self.alloc_disk() else {
                self.writeback.insert((ticket, key));
                break;
            };
            let e = self.entries.get_mut(&key).expect("entry");
            e.writeback_ticket = 0;
            e.disk = Some((dev, Copy { slot: disk_slot, generation: disk_generation, state: CopyState::Filling }));
            let (tick, parent) = (e.tick, e.parent);
            self.disk_lru[dev as usize].insert((tick, key));
            self.pin(DAEMON, key);
            out.push(WriteBack { key, parent, host_slot: h.slot, dev, disk_slot, disk_generation });
        }
        out
    }

    pub fn finish_writeback(&mut self, key: BlockKey, ok: bool) {
        self.unpin(DAEMON, key);
        let Some(e) = self.entries.get_mut(&key) else { return };
        let Some((dev, d)) = e.disk.as_mut() else { return };
        if d.state != CopyState::Filling {
            return;
        }
        if ok {
            d.state = CopyState::Ready;
            e.disk_trusted = true;
            let tier = Tier::Disk(*dev);
            self.events.push(Event::Stored { key, parent: e.parent, tier });
        } else {
            self.drop_disk(key);
            // Keep a live host copy eligible for retry after a transient device failure.
            let ticket = self.next_tick(1);
            if let Some(e) = self.entries.get_mut(&key) {
                if e.host.is_some_and(|h| h.state == CopyState::Ready) {
                    e.writeback_ticket = ticket;
                    self.writeback.insert((ticket, key));
                }
            }
        }
    }

    pub fn parent(&self, key: BlockKey) -> Option<BlockKey> {
        self.entries.get(&key).map(|e| e.parent)
    }

    pub fn take_events(&mut self) -> Vec<Event> {
        std::mem::take(&mut self.events)
    }

    pub fn stats(&self) -> Stats {
        Stats {
            blocks: self.entries.len(),
            host_used: self.host.used(),
            host_capacity: self.host.capacity(),
            disk_used: self.disks.iter().map(|d| d.used()).sum(),
            disk_capacity: self.disks.iter().map(|d| d.capacity()).sum(),
            writeback_queue: self.writeback.len(),
        }
    }

    fn next_tick(&mut self, n: u64) -> u64 {
        let t = self.clock;
        self.clock += n.max(1);
        t
    }

    fn set_tick(&mut self, key: BlockKey, tick: u64) {
        let Some(e) = self.entries.get_mut(&key) else { return };
        let old = e.tick;
        e.tick = tick;
        if e.host.is_some() {
            self.host_lru.remove(&(old, key));
            self.host_lru.insert((tick, key));
        }
        if let Some((dev, _)) = e.disk {
            let lru = &mut self.disk_lru[dev as usize];
            lru.remove(&(old, key));
            lru.insert((tick, key));
        }
    }

    fn pin(&mut self, session: SessionId, key: BlockKey) {
        if let Some(e) = self.entries.get_mut(&key) {
            let held = self.pins.entry(session).or_default().entry(key).or_default();
            let total = e.pins.checked_add(1).expect("block pin count overflow");
            let per_session = held.checked_add(1).expect("session pin count overflow");
            e.pins = total;
            *held = per_session;
        }
    }

    fn unpin(&mut self, session: SessionId, key: BlockKey) {
        let Some(held) = self.pins.get_mut(&session) else { return };
        let Some(n) = held.get_mut(&key) else { return };
        *n -= 1;
        if *n == 0 {
            held.remove(&key);
            if held.is_empty() {
                self.pins.remove(&session);
            }
        }
        if let Some(e) = self.entries.get_mut(&key) {
            e.pins -= 1;
            if e.pins == 0 && e.host.is_none() && e.disk.is_none() {
                self.entries.remove(&key);
            }
        }
    }

    fn alloc_host(&mut self) -> Option<(u32, u32)> {
        if self.host.free() == 0 {
            self.evict_host(self.cfg.evict_batch.max(1) as usize);
        }
        self.host.alloc()
    }

    /// Frees up to `n` host slots, oldest first. Blocks already on disk go
    /// first; blocks whose write-back has not finished are dropped only if
    /// nothing else can be freed.
    fn evict_host(&mut self, n: usize) {
        let scan = 8 * n + 1024;
        for require_disk in [true, false] {
            let victims: Vec<BlockKey> = self
                .host_lru
                .iter()
                .take(scan)
                .filter(|(_, k)| {
                    let e = &self.entries[k];
                    let host_ready = e.host.is_some_and(|c| c.state == CopyState::Ready);
                    let on_disk = e.disk.is_some_and(|(_, c)| c.state == CopyState::Ready);
                    e.pins == 0 && host_ready && (on_disk || !require_disk)
                })
                .map(|(_, k)| *k)
                .take(n)
                .collect();
            let freed = victims.len();
            for k in victims {
                self.drop_host(k, true);
            }
            if freed > 0 {
                return;
            }
        }
    }

    fn alloc_disk(&mut self) -> Option<(u8, u32, u32)> {
        if self.disks.is_empty() {
            return None;
        }
        let total: i64 = self.cfg.disk_weights.iter().map(|&w| w.max(1) as i64).sum();
        for (c, &w) in self.disk_credit.iter_mut().zip(&self.cfg.disk_weights) {
            *c += w.max(1) as i64;
        }
        let dev = (0..self.disks.len()).max_by_key(|&d| (self.disk_credit[d], std::cmp::Reverse(d)))?;
        self.disk_credit[dev] -= total;
        // A full device makes room by dropping its own oldest blocks.
        if self.disks[dev].free() == 0 {
            self.evict_disk(dev, self.cfg.evict_batch.max(1) as usize);
        }
        if let Some((slot, generation)) = self.disks[dev].alloc() {
            return Some((dev as u8, slot, generation));
        }
        // Pins can temporarily make the preferred device unavailable. Keep
        // its weighted turn accounted for, but use another device if possible.
        let mut alternatives: Vec<usize> = (0..self.disks.len()).filter(|&d| d != dev).collect();
        alternatives.sort_by_key(|&d| (std::cmp::Reverse(self.disk_credit[d]), d));
        for d in alternatives {
            if self.disks[d].free() == 0 {
                self.evict_disk(d, self.cfg.evict_batch.max(1) as usize);
            }
            if let Some((slot, generation)) = self.disks[d].alloc() {
                return Some((d as u8, slot, generation));
            }
        }
        None
    }

    fn evict_disk(&mut self, dev: usize, n: usize) {
        let scan = 8 * n + 1024;
        let victims: Vec<BlockKey> = self.disk_lru[dev]
            .iter()
            .take(scan)
            .filter(|(_, k)| {
                let e = &self.entries[k];
                e.pins == 0 && e.disk.is_some_and(|(_, c)| c.state == CopyState::Ready)
            })
            .map(|(_, k)| *k)
            .take(n)
            .collect();
        for k in victims {
            self.drop_disk(k);
        }
    }

    /// Releases the host copy; removes the block when no copy is left.
    fn drop_host(&mut self, key: BlockKey, announce: bool) {
        let Some(e) = self.entries.get_mut(&key) else { return };
        let Some(h) = e.host.take() else { return };
        if e.writeback_ticket != 0 {
            self.writeback.remove(&(e.writeback_ticket, key));
            e.writeback_ticket = 0;
        }
        self.host_lru.remove(&(e.tick, key));
        self.host.release(h.slot);
        if announce || h.state == CopyState::Ready {
            self.events.push(Event::Removed { key, tier: Tier::Host });
        }
        if e.disk.is_none() && e.pins == 0 {
            self.entries.remove(&key);
        }
    }

    fn drop_disk(&mut self, key: BlockKey) {
        let Some(e) = self.entries.get_mut(&key) else { return };
        let Some((dev, d)) = e.disk.take() else { return };
        e.disk_trusted = false;
        self.disk_lru[dev as usize].remove(&(e.tick, key));
        self.disks[dev as usize].release(d.slot);
        if d.state == CopyState::Ready {
            self.events.push(Event::Removed { key, tier: Tier::Disk(dev) });
        }
        if e.host.is_none() && e.pins == 0 {
            self.entries.remove(&key);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(range: std::ops::Range<u128>) -> Vec<BlockKey> {
        range.map(BlockKey).collect()
    }

    fn chain(ks: &[BlockKey]) -> Vec<(BlockKey, BlockKey)> {
        ks.iter().enumerate().map(|(i, &k)| (k, if i == 0 { BlockKey::NONE } else { ks[i - 1] })).collect()
    }

    fn index(host: u32, disk: u32) -> Index {
        Index::new(IndexConfig { host_slots: host, disk_slots: vec![disk], disk_weights: vec![1], evict_batch: 1 })
    }

    fn store(idx: &mut Index, ks: &[BlockKey]) {
        let slots = idx.begin_store(1, &chain(ks));
        assert!(slots.iter().all(Option::is_some));
        idx.finish_store(1, ks, true);
    }

    fn write_back_all(idx: &mut Index) {
        for wb in idx.take_writebacks(usize::MAX) {
            idx.finish_writeback(wb.key, true);
        }
    }

    #[test]
    fn stored_blocks_are_hits_only_after_publish() {
        let mut idx = index(8, 8);
        let ks = keys(1..4);
        idx.begin_store(1, &chain(&ks));
        assert_eq!(idx.lookup(&ks).hits, 0, "a block being written is not readable");
        idx.finish_store(1, &ks, true);
        assert_eq!(idx.lookup(&ks), Lookup { hits: 3, host_hits: 3 });
        assert_eq!(idx.lookup(&keys(2..4)).hits, 2);
        assert!(idx.begin_store(1, &chain(&ks)).iter().all(Option::is_none), "already present");
    }

    #[test]
    fn host_eviction_takes_chain_tails_first_and_keeps_disk_copies() {
        let mut idx = index(4, 16);
        let a = keys(1..5);
        store(&mut idx, &a);
        write_back_all(&mut idx);
        let b = keys(10..12);
        store(&mut idx, &b);
        // Two host slots were freed from the end of chain `a`.
        assert_eq!(idx.lookup(&a), Lookup { hits: 4, host_hits: 2 });
        assert!(idx.host_ready(a[0]).is_some() && idx.host_ready(a[1]).is_some());
        assert!(idx.host_ready(a[3]).is_none());
    }

    #[test]
    fn pinned_blocks_are_not_evicted() {
        let mut idx = index(2, 4);
        let a = keys(1..3);
        store(&mut idx, &a);
        write_back_all(&mut idx);
        let steps = idx.begin_load(7, &a);
        assert!(steps.iter().all(|s| matches!(s, LoadStep::Host { .. })));
        assert!(idx.begin_store(1, &chain(&keys(10..11)))[0].is_none(), "no unpinned slot to free");
        idx.end_load(7, &a);
        assert!(idx.begin_store(1, &chain(&keys(10..11)))[0].is_some());
    }

    #[test]
    fn commit_ownership_survives_submitter_disconnect_until_publish_or_abort() {
        let mut idx = index(1, 4);
        let key = BlockKey(1);
        let slot = idx.begin_store(7, &[(key, BlockKey::NONE)])[0].unwrap();
        assert_eq!(idx.begin_commit(7, 99, &[key, key]), vec![(key, BlockKey::NONE, slot.0, slot.1)]);
        idx.close_session(7);
        assert!(idx.begin_store(8, &[(BlockKey(2), BlockKey::NONE)])[0].is_none());
        assert_eq!(idx.filling_host_slot(99, key), Some(slot));
        idx.finish_store(99, &[key], true);
        assert_eq!(idx.host_ready(key), Some(slot));
        assert!(!idx.session_has_pins(99));

        let mut idx = index(1, 4);
        idx.begin_store(7, &[(key, BlockKey::NONE)]);
        idx.begin_commit(7, 99, &[key]);
        idx.close_session(7);
        idx.finish_store(99, &[key], false);
        assert_eq!(idx.stats().host_used, 0);
        assert!(idx.begin_store(8, &[(BlockKey(2), BlockKey::NONE)])[0].is_some());
    }

    #[test]
    fn a_promotion_budget_defers_existing_disk_data_without_pins_or_false_misses() {
        let mut idx = index(2, 8);
        let original = keys(1..3);
        store(&mut idx, &original);
        write_back_all(&mut idx);
        store(&mut idx, &keys(10..12));
        assert_eq!(idx.begin_load_limited(5, &original, 0), vec![LoadStep::Busy; 2]);
        assert!(!idx.session_has_pins(5));
        assert_eq!(idx.lookup(&original).hits, 2);
        let steps = idx.begin_load_limited(5, &original, 1);
        assert!(matches!(steps[0], LoadStep::Promote { .. }));
        assert_eq!(steps[1], LoadStep::Busy);
        idx.finish_promotion(original[0], true);
        idx.end_load(5, &original[..1]);
        assert!(matches!(idx.begin_load_limited(5, &original[1..], 1)[0], LoadStep::Promote { .. }));
    }

    #[test]
    fn disk_only_blocks_are_promoted_once() {
        let mut idx = index(2, 8);
        let a = keys(1..3);
        store(&mut idx, &a);
        write_back_all(&mut idx);
        store(&mut idx, &keys(10..12));
        assert_eq!(idx.lookup(&a), Lookup { hits: 2, host_hits: 0 });
        let first = idx.begin_load(5, &a[..1]);
        assert!(matches!(first[0], LoadStep::Promote { dev: 0, verify: false, .. }), "own write-back is trusted");
        assert_eq!(idx.begin_load(6, &a[..1]), vec![LoadStep::Wait], "second reader waits for the same promotion");
        idx.finish_promotion(a[0], true);
        assert!(idx.host_ready(a[0]).is_some());
        idx.end_load(5, &a[..1]);
        idx.end_load(6, &a[..1]);
    }

    #[test]
    fn a_failed_promotion_is_no_longer_pending_for_its_readers() {
        let mut idx = index(2, 8);
        let a = keys(1..2);
        store(&mut idx, &a);
        write_back_all(&mut idx);
        store(&mut idx, &keys(10..12));
        assert!(matches!(idx.begin_load(5, &a)[0], LoadStep::Promote { .. }));
        assert!(idx.fill_pending(5, a[0]));
        assert!(!idx.fill_pending(6, a[0]), "only pinning sessions wait");
        idx.finish_promotion(a[0], false);
        assert!(!idx.fill_pending(5, a[0]), "a dropped copy must not look pending forever");
        assert!(idx.pinned_host(5, a[0]).is_none());
        idx.end_load(5, &a);
        assert_eq!(idx.lookup(&a).hits, 0);
    }

    #[test]
    fn closing_a_session_releases_pins_and_abandons_its_stores() {
        let mut idx = index(4, 4);
        let a = keys(1..3);
        idx.begin_store(3, &chain(&a));
        idx.close_session(3);
        assert_eq!(idx.lookup(&a).hits, 0);
        assert_eq!(idx.stats().host_used, 0);
        assert!(idx.take_events().is_empty(), "unpublished blocks were never announced");
    }

    #[test]
    fn full_disk_evicts_its_oldest_unpinned_block() {
        let mut idx = index(8, 2);
        store(&mut idx, &keys(1..3));
        write_back_all(&mut idx);
        store(&mut idx, &keys(10..11));
        write_back_all(&mut idx);
        let ev = idx.take_events();
        assert!(ev.contains(&Event::Removed { key: BlockKey(2), tier: Tier::Disk(0) }), "{ev:?}");
        assert_eq!(idx.stats().disk_used, 2);
        assert_eq!(idx.lookup(&keys(1..3)), Lookup { hits: 2, host_hits: 2 }, "host copies remain");
    }

    #[test]
    fn write_back_spreads_blocks_by_device_weight() {
        let cfg = IndexConfig { host_slots: 64, disk_slots: vec![64, 64], disk_weights: vec![1, 2], evict_batch: 1 };
        let mut idx = Index::new(cfg);
        store(&mut idx, &keys(1..31));
        let per_dev = idx.take_writebacks(usize::MAX).iter().fold([0; 2], |mut n, w| {
            n[w.dev as usize] += 1;
            n
        });
        assert_eq!(per_dev, [10, 20]);
    }

    #[test]
    fn recovery_keeps_one_copy_per_key() {
        let cfg = IndexConfig { host_slots: 4, disk_slots: vec![4, 4], disk_weights: vec![1, 1], evict_batch: 1 };
        let found = vec![vec![(0, 3, BlockKey(1), BlockKey::NONE), (2, 5, BlockKey(2), BlockKey(1))], vec![(1, 2, BlockKey(2), BlockKey(1))]];
        let gens = vec![vec![3, 0, 5, 0], vec![0, 2, 0, 0]];
        let mut idx = Index::recovered(cfg, found, gens);
        assert_eq!(idx.lookup(&keys(1..3)).hits, 2);
        assert_eq!(idx.stats().disk_used, 2);
        assert!(matches!(idx.begin_load(1, &keys(1..2))[0], LoadStep::Promote { dev: 0, disk_slot: 0, verify: true, .. }));
    }

    #[test]
    fn slots_require_the_calling_sessions_pin() {
        let mut idx = index(1, 2);
        let ks = keys(1..2);
        store(&mut idx, &ks);
        idx.begin_load(7, &ks);
        assert!(idx.pinned_host(7, ks[0]).is_some());
        assert!(idx.pinned_host(8, ks[0]).is_none());
        idx.end_load(7, &ks);
        assert!(idx.pinned_host(7, ks[0]).is_none());
    }

    #[test]
    fn release_does_not_discard_a_writers_reservation() {
        let mut idx = index(1, 1);
        let ks = keys(1..2);
        idx.begin_store(7, &chain(&ks));
        idx.end_load(7, &ks);
        idx.close_session(7);
        assert_eq!(idx.stats().host_used, 0);
        assert!(idx.begin_store(8, &chain(&ks))[0].is_some());
    }

    #[test]
    fn failed_fills_with_waiters_can_be_stored_again_after_release() {
        for disconnect in [false, true] {
            let mut idx = index(1, 2);
            let ks = keys(1..2);
            idx.begin_store(DAEMON, &chain(&ks));
            assert_eq!(idx.begin_load(7, &ks), vec![LoadStep::Wait]);
            idx.finish_store(DAEMON, &ks, false);
            assert!(idx.pinned_host(7, ks[0]).is_none());
            if disconnect {
                idx.close_session(7)
            } else {
                idx.end_load(7, &ks)
            }
            assert_eq!(idx.stats().blocks, 0);
            assert!(idx.begin_store(8, &chain(&ks))[0].is_some());
        }
    }

    #[test]
    fn writeback_only_keeps_live_dirty_slots_and_preserves_publish_order() {
        let mut idx = index(3, 1);
        store(&mut idx, &keys(1..4));
        idx.touch(&keys(1..4));
        let first = idx.take_writebacks(1);
        assert_eq!(first[0].key, BlockKey(1));
        // Pin the only disk slot while newly committed blocks replace host tails.
        store(&mut idx, &keys(4..6));
        assert!(idx.take_writebacks(1).is_empty());
        assert_eq!(idx.stats().writeback_queue, 2);
        idx.finish_writeback(first[0].key, true);
        assert_eq!(idx.take_writebacks(1)[0].key, BlockKey(4));
        assert_eq!(idx.stats().writeback_queue, 1);

        let mut host_only = Index::new(IndexConfig { host_slots: 2, disk_slots: vec![], disk_weights: vec![], evict_batch: 1 });
        store(&mut host_only, &keys(10..12));
        store(&mut host_only, &keys(12..14));
        assert_eq!(host_only.stats().writeback_queue, 0);
        assert_eq!(host_only.stats().blocks, 2);
    }

    #[test]
    fn remote_suffix_publication_preserves_the_holders_parent() {
        let mut idx = index(2, 2);
        let key = BlockKey(50);
        let parent = BlockKey(49);
        idx.begin_store(DAEMON, &[(key, BlockKey::NONE)]);
        assert_eq!(idx.begin_load(7, &[key]), vec![LoadStep::Wait]);
        idx.finish_fetch(key, parent);
        assert_eq!(idx.parent(key), Some(parent));
        assert!(idx.pinned_host(7, key).is_some());
        assert_eq!(idx.take_events(), vec![Event::Stored { key, parent, tier: Tier::Host }]);
        let written = idx.take_writebacks(1);
        assert_eq!(written[0].parent, parent);
        idx.finish_writeback(key, true);
        assert_eq!(idx.take_events(), vec![Event::Stored { key, parent, tier: Tier::Disk(0) }]);
        idx.end_load(7, &[key]);

        let other = BlockKey(60);
        idx.begin_store(8, &[(other, BlockKey::NONE)]);
        idx.finish_fetch(other, BlockKey(59));
        assert!(idx.host_ready(other).is_none(), "a fetch completion cannot publish another session's write");
        assert_eq!(idx.parent(other), Some(BlockKey::NONE));
        idx.close_session(8);
    }

    #[test]
    fn writeback_uses_an_available_device_while_the_preferred_one_is_pinned() {
        let mut idx = Index::new(IndexConfig { host_slots: 4, disk_slots: vec![1, 1], disk_weights: vec![1000, 1], evict_batch: 1 });
        store(&mut idx, &[BlockKey(1)]);
        let first = idx.take_writebacks(1)[0];
        assert_eq!(first.dev, 0);
        store(&mut idx, &[BlockKey(2)]);
        let second = idx.take_writebacks(1);
        assert_eq!(second.len(), 1, "a pinned preferred device must not block a free device");
        assert_eq!(second[0].dev, 1);
        store(&mut idx, &[BlockKey(3)]);
        assert!(idx.take_writebacks(1).is_empty(), "both in-flight disk slots stay reserved");
        idx.finish_writeback(first.key, true);
        let third = idx.take_writebacks(1);
        assert_eq!(third[0].key, BlockKey(3));
        assert_eq!(third[0].dev, 0);
        idx.finish_writeback(second[0].key, true);
        idx.finish_writeback(third[0].key, true);
        assert_eq!(idx.lookup(&keys(1..4)).hits, 3);
    }

    #[test]
    fn failed_writebacks_keep_readable_host_data_and_retry_without_stale_work() {
        for retry_succeeds in [true, false] {
            let mut idx = index(1, 2);
            let key = BlockKey(1);
            store(&mut idx, &[key]);
            idx.begin_load(7, &[key]);
            let first = idx.take_writebacks(1)[0];
            idx.finish_writeback(key, false);
            assert!(idx.pinned_host(7, key).is_some());
            assert_eq!(idx.stats().disk_used, 0);
            assert_eq!(idx.stats().writeback_queue, 1);
            let retry = idx.take_writebacks(1)[0];
            assert_eq!(retry.key, key);
            assert_ne!(retry.disk_generation, first.disk_generation);
            idx.finish_writeback(key, retry_succeeds);
            idx.end_load(7, &[key]);
            if retry_succeeds {
                assert_eq!(idx.stats().disk_used, 1);
                assert_eq!(idx.stats().writeback_queue, 0);
            } else {
                store(&mut idx, &[BlockKey(2)]);
                let next = idx.take_writebacks(1);
                assert_eq!(next.len(), 1);
                assert_eq!(next[0].key, BlockKey(2), "eviction removes the failed block's pending retry");
            }
        }
    }
}
