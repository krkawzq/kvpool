//! The daemon's node state: index, host pool, slot-file devices, background
//! write-back and disk promotions.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use kvpool_core::header::SlotHeader;
use kvpool_core::hostpool::HostPool;
use kvpool_core::index::{Event, Index, IndexConfig, LoadStep, SessionId, Tier, DAEMON};
use kvpool_core::slotfile::{SlotFile, SlotIo};
use kvpool_core::{AlignedBuf, BlockKey, PAGE};
use parking_lot::{Condvar, Mutex};
use tracing::{info, warn};

use crate::dir::{Delta, Directory};
use crate::io::Device;
use crate::net::Net;
use crate::proto::{EventMsg, Stats};

pub struct DiskSpec {
    pub path: PathBuf,
    pub slots: u32,
    /// Relative read bandwidth, used to spread write-back across devices.
    pub weight: u32,
}

pub struct NodeConfig {
    pub fingerprint: u64,
    pub data_len: usize,
    pub slot_bytes: usize,
    pub host_slots: u32,
    pub disks: Vec<DiskSpec>,
    pub rings: usize,
    pub queue_depth: usize,
    pub evict_batch: u32,
    pub writeback_batch: usize,
    /// Check data checksums of recovered blocks on their first promotion.
    pub verify_crc: bool,
    /// Zero-fill new slot files once at creation.
    pub prezero: bool,
    /// Events kept for `take_events` before the oldest are dropped.
    pub event_backlog: usize,
    pub node_name: String,
    /// UCX devices used for cross-node transfers, one rail each; empty
    /// disables RDMA.
    pub rails: Vec<String>,
    /// Peer daemons (`host:port`) whose blocks this node may pull on a miss.
    pub peers: Vec<String>,
}

#[derive(Default)]
struct Counters {
    promoted: AtomicU64,
    promote_failures: AtomicU64,
    written_back: AtomicU64,
    writeback_failures: AtomicU64,
    fetched: AtomicU64,
    fetch_failures: AtomicU64,
    auto_fetches: AtomicU64,
}

const FETCH_WORKERS: usize = 4;
const FETCH_QUEUE: usize = 32;

struct Fetch {
    peer: String,
    peer_idx: Option<usize>,
    wanted: Vec<(BlockKey, u32)>,
}

pub struct Node {
    pub cfg: NodeConfig,
    index: Mutex<Index>,
    /// Signalled when promotions finish or write-back work appears.
    changed: Condvar,
    pub host: Arc<HostPool>,
    pub net: Option<Net>,
    dir: Option<Arc<Directory>>,
    subscribers: Mutex<Vec<crossbeam_channel::Sender<Arc<Delta>>>>,
    devices: Vec<Device>,
    fetches: crossbeam_channel::Sender<Fetch>,
    events: Mutex<std::collections::VecDeque<Event>>,
    counters: Counters,
    next_session: AtomicU64,
}

impl Node {
    pub fn open(cfg: NodeConfig) -> Result<Arc<Node>> {
        anyhow::ensure!(
            cfg.data_len > 0
                && cfg.data_len <= u32::MAX as usize
                && cfg.data_len.checked_add(kvpool_core::header::HEADER_BYTES).is_some_and(|n| n <= cfg.slot_bytes),
            "data bytes must fit in the slot before its header"
        );
        anyhow::ensure!(cfg.peers.len() <= 64 && cfg.disks.len() <= u8::MAX as usize, "too many peers or disks");
        anyhow::ensure!(cfg.writeback_batch > 0 && cfg.rings > 0 && cfg.queue_depth > 0, "batch size, rings and queue depth must be positive");
        let started = Instant::now();
        let threads = std::thread::available_parallelism().map_or(8, |n| n.get().min(32));
        let host = Arc::new(HostPool::create("kvpool-host", cfg.slot_bytes, cfg.host_slots, threads).context("create host pool")?);
        info!(secs = started.elapsed().as_secs_f64(), threads, "host pool faulted in");
        info!(gib = host.len() as f64 / (1u64 << 30) as f64, slots = cfg.host_slots, "host pool ready");
        let net = if cfg.rails.is_empty() { None } else { Some(Net::new(&cfg.node_name, &cfg.rails, host.clone())?) };
        let mut files = Vec::new();
        for d in &cfg.disks {
            let f = SlotFile::open(&d.path, cfg.slot_bytes, d.slots, cfg.rings, cfg.queue_depth, cfg.prezero)
                .with_context(|| format!("open slot file {}", d.path.display()))?;
            files.push(f);
        }
        let started = Instant::now();
        let (found, gens) = scan(&files, cfg.fingerprint, cfg.data_len)?;
        let recovered: usize = found.iter().map(Vec::len).sum();
        let icfg = IndexConfig {
            host_slots: cfg.host_slots,
            disk_slots: cfg.disks.iter().map(|d| d.slots).collect(),
            disk_weights: cfg.disks.iter().map(|d| d.weight).collect(),
            evict_batch: cfg.evict_batch,
        };
        let index = Index::recovered(icfg, found, gens);
        info!(blocks = recovered, secs = started.elapsed().as_secs_f64(), "recovered slot files");
        let devices = files.into_iter().enumerate().map(|(i, f)| Device::start(f, i)).collect();
        let (fetches, fetch_rx) = crossbeam_channel::bounded::<Fetch>(FETCH_QUEUE);
        let cfg_peers = cfg.peers.clone();
        let node = Arc::new(Node {
            cfg,
            index: Mutex::new(index),
            changed: Condvar::new(),
            host,
            net,
            dir: (!cfg_peers.is_empty()).then(|| Directory::new(cfg_peers)),
            subscribers: Mutex::new(Vec::new()),
            devices,
            fetches,
            events: Mutex::new(Default::default()),
            counters: Counters::default(),
            next_session: AtomicU64::new(DAEMON + 1),
        });
        let n = Arc::downgrade(&node);
        std::thread::Builder::new().name("writeback".into()).spawn(move || Self::writeback_loop(n))?;
        if node.net.is_some() {
            for i in 0..FETCH_WORKERS {
                let n = Arc::downgrade(&node);
                let rx = fetch_rx.clone();
                std::thread::Builder::new().name(format!("fetch-{i}")).spawn(move || {
                    while let Ok(job) = rx.recv() {
                        let Some(node) = n.upgrade() else { break };
                        node.finish_fetch(&job.peer, job.peer_idx, job.wanted);
                    }
                })?;
            }
        }
        if let Some(d) = &node.dir {
            d.start(node.cfg.node_name.clone())?;
        }
        Ok(node)
    }

    pub fn new_session(&self) -> SessionId {
        self.next_session.fetch_add(1, Ordering::Relaxed)
    }

    pub fn close_session(&self, s: SessionId) {
        let mut idx = self.index.lock();
        idx.close_session(s);
        self.collect_events(&mut idx);
    }

    pub fn session_has_pins(&self, session: SessionId) -> bool {
        self.index.lock().session_has_pins(session)
    }

    /// Leading blocks available on this node (including pulls in flight)
    /// and leading blocks already in the host pool. A run that is missing
    /// here but held by a peer is pulled from that peer and counted as
    /// available, so the caller treats it like a disk promotion.
    pub fn lookup(self: &Arc<Self>, keys: &[BlockKey]) -> (u32, u32) {
        let l = self.index.lock().lookup(keys);
        if l.hits < keys.len() && self.net.is_some() {
            if let Some(dir) = &self.dir {
                if let Some((peer, run)) = dir.best_run(&keys[l.hits..]) {
                    let blocks: Vec<(BlockKey, BlockKey)> =
                        (l.hits..l.hits + run).map(|i| (keys[i], if i == 0 { BlockKey::NONE } else { keys[i - 1] })).collect();
                    if self.fetch_from(peer, &blocks).is_ok_and(|n| n > 0) {
                        self.counters.auto_fetches.fetch_add(1, Ordering::Relaxed);
                        let l = self.index.lock().lookup(keys);
                        return (l.hits as u32, l.host_hits as u32);
                    }
                }
            }
        }
        (l.hits as u32, l.host_hits as u32)
    }

    fn fetch_from(self: &Arc<Self>, peer: usize, blocks: &[(BlockKey, BlockKey)]) -> Result<u32> {
        let addr = self.dir.as_ref().expect("directory").peers[peer].clone();
        self.start_fetch(&addr, Some(peer), blocks)
    }

    /// This node's present blocks and a channel of later presence changes,
    /// taken atomically so no change is missed or reported twice.
    pub fn subscribe(&self) -> (Vec<BlockKey>, crossbeam_channel::Receiver<Arc<Delta>>) {
        let idx = self.index.lock();
        let (tx, rx) = crossbeam_channel::bounded(128);
        self.subscribers.lock().push(tx);
        (idx.present_keys(), rx)
    }

    pub fn touch(&self, keys: &[BlockKey]) {
        self.index.lock().touch(keys);
    }

    /// Pins the blocks and starts promotions for disk-only ones; returns the
    /// host slots that are ready now.
    pub fn acquire(self: &Arc<Self>, s: SessionId, keys: &[BlockKey]) -> (Vec<i64>, u32) {
        let mut promotions: HashMap<u8, Vec<Promotion>> = HashMap::new();
        let mut slots = Vec::with_capacity(keys.len());
        {
            let mut idx = self.index.lock();
            idx.touch(keys);
            for (k, step) in keys.iter().zip(idx.begin_load(s, keys)) {
                match step {
                    LoadStep::Host { slot, .. } => slots.push(slot as i64),
                    LoadStep::Promote { dev, disk_slot, disk_generation, host_slot, verify, .. } => {
                        promotions.entry(dev).or_default().push(Promotion {
                            key: *k,
                            disk_slot,
                            disk_generation,
                            host_slot,
                            verify: verify && self.cfg.verify_crc,
                        });
                        slots.push(-1);
                    }
                    LoadStep::Wait | LoadStep::Missing => slots.push(-1),
                }
            }
            self.collect_events(&mut idx);
        }
        for (dev, items) in promotions {
            self.promote(dev, items);
        }
        let ready = slots.iter().take_while(|&&s| s >= 0).count() as u32;
        (slots, ready)
    }

    pub fn poll(&self, session: SessionId, keys: &[BlockKey]) -> (Vec<i64>, u32) {
        let idx = self.index.lock();
        let slots: Vec<i64> = keys.iter().map(|k| idx.pinned_host(session, *k).map_or(-1, |(s, _)| s as i64)).collect();
        let ready = slots.iter().take_while(|&&s| s >= 0).count() as u32;
        (slots, ready)
    }

    /// Waits until the leading `keys` are in the host pool or `timeout` passes.
    pub fn wait_ready(&self, keys: &[BlockKey], timeout: Duration) -> u32 {
        let deadline = Instant::now() + timeout;
        let mut idx = self.index.lock();
        loop {
            let ready = keys.iter().take_while(|k| idx.host_ready(**k).is_some()).count() as u32;
            if ready as usize == keys.len() || self.changed.wait_until(&mut idx, deadline).timed_out() {
                return ready;
            }
        }
    }

    /// Waits until the leading `keys` have a finished copy on this node (in
    /// host or on disk) or `timeout` passes.
    pub fn wait_present(&self, keys: &[BlockKey], timeout: Duration) -> u32 {
        let deadline = Instant::now() + timeout;
        let mut idx = self.index.lock();
        loop {
            let ready = idx.settled_prefix(keys) as u32;
            if ready as usize == keys.len() || self.changed.wait_until(&mut idx, deadline).timed_out() {
                return ready;
            }
        }
    }

    pub fn release(&self, s: SessionId, keys: &[BlockKey]) {
        self.index.lock().end_load(s, keys);
    }

    pub fn store(&self, s: SessionId, blocks: &[(BlockKey, BlockKey)]) -> (Vec<i64>, u32) {
        let mut idx = self.index.lock();
        let slots: Vec<i64> = idx.begin_store(s, blocks).into_iter().map(|o| o.map_or(-1, |(slot, _)| slot as i64)).collect();
        self.collect_events(&mut idx);
        let ready = slots.iter().take_while(|&&s| s >= 0).count() as u32;
        (slots, ready)
    }

    /// Publishes stored blocks with an immutable checksum-bearing header.
    pub fn commit(&self, s: SessionId, keys: &[BlockKey], ok: bool) {
        let mut idx = self.index.lock();
        if ok {
            for &k in keys {
                let (Some(slot), Some(parent)) = (idx.filling_host_slot(s, k), idx.parent(k)) else { continue };
                let hdr = SlotHeader {
                    fingerprint: self.cfg.fingerprint,
                    key: k,
                    parent,
                    generation: slot.1,
                    data_len: self.cfg.data_len as u32,
                    // A control disconnect can end a remote lease while RDMA is
                    // still draining. Receivers must detect a torn slot snapshot.
                    crc: Some(crc32fast::hash(&unsafe { self.host.slot(slot.0) }[..self.cfg.data_len])),
                };
                // The session filled this slot and is done with it; nobody else touches it yet.
                hdr.encode(unsafe { self.host.slot_mut(slot.0) });
            }
        }
        idx.finish_store(s, keys, ok);
        self.collect_events(&mut idx);
        drop(idx);
        self.changed.notify_all();
    }

    /// Starts copying the blocks this node lacks from the peer daemon at
    /// `peer`. They are reserved as daemon fills right away, so lookups count
    /// them as pending hits and loads wait for them. Returns the number of
    /// blocks started.
    pub fn fetch(self: &Arc<Self>, peer: &str, blocks: &[(BlockKey, BlockKey)]) -> Result<u32> {
        self.start_fetch(peer, None, blocks)
    }

    fn start_fetch(self: &Arc<Self>, peer: &str, peer_idx: Option<usize>, blocks: &[(BlockKey, BlockKey)]) -> Result<u32> {
        anyhow::ensure!(self.net.is_some(), "this daemon has no RDMA rails");
        if self.fetches.is_full() {
            return Ok(0);
        }
        let wanted: Vec<(BlockKey, u32)> = {
            let mut idx = self.index.lock();
            let slots = idx.begin_store(DAEMON, blocks);
            self.collect_events(&mut idx);
            blocks.iter().zip(slots).filter_map(|(b, s)| s.map(|(slot, _)| (b.0, slot))).collect()
        };
        if wanted.is_empty() {
            return Ok(0);
        }
        let started = wanted.len() as u32;
        if let Err(e) = self.fetches.try_send(Fetch { peer: peer.to_string(), peer_idx, wanted }) {
            let rollback: Vec<_> = e.into_inner().wanted.iter().map(|b| b.0).collect();
            let mut idx = self.index.lock();
            idx.finish_store(DAEMON, &rollback, false);
            self.collect_events(&mut idx);
            self.changed.notify_all();
            return Ok(0);
        }
        Ok(started)
    }

    fn finish_fetch(&self, peer: &str, peer_idx: Option<usize>, wanted: Vec<(BlockKey, u32)>) {
        let net = self.net.as_ref().expect("fetch requires rails");
        // Every destination remains an exclusively owned daemon fill until pull returns.
        let arrived = match unsafe { net.pull(peer, &self.host, &wanted) } {
            Ok(a) => a,
            Err(e) => {
                warn!(peer, error = %e, "fetch failed");
                vec![false; wanted.len()]
            }
        };
        let (mut good, mut bad) = (Vec::new(), Vec::new());
        for (&(key, slot), &came) in wanted.iter().zip(&arrived) {
            // The slot was filled for this fetch only; check that it holds the block we asked for.
            let bytes = unsafe { self.host.slot(slot) };
            let holds = came
                && SlotHeader::decode(bytes, self.cfg.fingerprint)
                    .is_some_and(|h| h.key == key && h.data_len as usize == self.cfg.data_len && h.data_matches(bytes));
            if holds {
                good.push(key)
            } else {
                bad.push(key)
            }
        }
        let mut idx = self.index.lock();
        idx.finish_store(DAEMON, &good, true);
        idx.finish_store(DAEMON, &bad, false);
        self.collect_events(&mut idx);
        drop(idx);
        if !bad.is_empty() {
            if let (Some(dir), Some(i)) = (&self.dir, peer_idx) {
                dir.note_failure(i);
            }
        }
        self.counters.fetched.fetch_add(good.len() as u64, Ordering::Relaxed);
        self.counters.fetch_failures.fetch_add(bad.len() as u64, Ordering::Relaxed);
        self.changed.notify_all();
    }

    pub fn stats(&self) -> Stats {
        let s = self.index.lock().stats();
        Stats {
            blocks: s.blocks as u64,
            host_used: s.host_used,
            host_capacity: s.host_capacity,
            disk_used: s.disk_used,
            disk_capacity: s.disk_capacity,
            writeback_queue: s.writeback_queue as u64,
            promoted_blocks: self.counters.promoted.load(Ordering::Relaxed),
            promote_failures: self.counters.promote_failures.load(Ordering::Relaxed),
            written_back_blocks: self.counters.written_back.load(Ordering::Relaxed),
            writeback_failures: self.counters.writeback_failures.load(Ordering::Relaxed),
            fetched_blocks: self.counters.fetched.load(Ordering::Relaxed),
            fetch_failures: self.counters.fetch_failures.load(Ordering::Relaxed),
            directory_entries: self.dir.as_ref().map_or(0, |d| d.entries() as u64),
            auto_fetches: self.counters.auto_fetches.load(Ordering::Relaxed),
        }
    }

    pub fn take_events(&self) -> Vec<EventMsg> {
        let evs: Vec<Event> = self.events.lock().drain(..).collect();
        evs.into_iter()
            .map(|e| {
                let (stored, key, parent, tier) = match e {
                    Event::Stored { key, parent, tier } => (true, key, parent, tier),
                    Event::Removed { key, tier } => (false, key, BlockKey::NONE, tier),
                };
                let (tier, dev) = match tier {
                    Tier::Host => ("host", 0),
                    Tier::Disk(d) => ("disk", d),
                };
                EventMsg { stored, tier: tier.into(), dev, key: key.0.to_le_bytes().to_vec(), parent: parent.0.to_le_bytes().to_vec() }
            })
            .collect()
    }

    fn collect_events(&self, idx: &mut Index) {
        let new = idx.take_events();
        if new.is_empty() {
            return;
        }
        self.publish_presence(idx, &new);
        let mut q = self.events.lock();
        q.extend(new);
        while q.len() > self.cfg.event_backlog {
            q.pop_front();
        }
    }

    /// Reads blocks from one device into their host slots in parts of at most
    /// `PROMOTE_PART` blocks. Each part checks and publishes its own blocks as
    /// soon as it completes, so checksumming one part overlaps reading the
    /// next on the device's other rings.
    /// Turns tier events into presence changes for subscribers: a block is
    /// present while any finished copy exists. Runs under the index lock, so
    /// subscribers see changes in order.
    fn publish_presence(&self, idx: &Index, events: &[Event]) {
        let mut subs = self.subscribers.lock();
        if subs.is_empty() {
            return;
        }
        let mut d = Delta::default();
        let mut seen = std::collections::HashSet::new();
        for e in events {
            let (Event::Stored { key, .. } | Event::Removed { key, .. }) = *e;
            if seen.insert(key) {
                if idx.present(key) {
                    d.present.push(key)
                } else {
                    d.absent.push(key)
                }
            }
        }
        if d.present.is_empty() && d.absent.is_empty() {
            return;
        }
        let d = Arc::new(d);
        // Slow subscribers reconnect for a snapshot rather than growing memory
        // without bound or blocking storage under the index lock.
        subs.retain(|tx| tx.try_send(d.clone()).is_ok());
    }

    fn promote(self: &Arc<Self>, dev: u8, items: Vec<Promotion>) {
        const PROMOTE_PART: usize = 128;
        let device = &self.devices[dev as usize];
        let per = items.len().div_ceil(device.file.rings()).clamp(1, PROMOTE_PART);
        for part in items.chunks(per) {
            let part = part.to_vec();
            let ios = part.iter().map(|p| SlotIo::whole(p.disk_slot, self.host.slot_ptr(p.host_slot), self.cfg.slot_bytes)).collect();
            let node = self.clone();
            // The promotion's daemon pin owns these buffers until the callback.
            unsafe {
                device.submit_part(
                    ios,
                    false,
                    Box::new(move |res| {
                        if let Err(e) = &res {
                            warn!(dev, error = %e, "promotion read failed");
                        }
                        let ok: Vec<bool> = part.iter().map(|p| res.is_ok() && node.slot_holds(p)).collect();
                        let mut idx = node.index.lock();
                        for (p, &good) in part.iter().zip(&ok) {
                            idx.finish_promotion(p.key, good);
                        }
                        node.collect_events(&mut idx);
                        drop(idx);
                        let good = ok.iter().filter(|&&g| g).count() as u64;
                        node.counters.promoted.fetch_add(good, Ordering::Relaxed);
                        node.counters.promote_failures.fetch_add(ok.len() as u64 - good, Ordering::Relaxed);
                        node.changed.notify_all();
                    }),
                )
            };
        }
    }

    /// Whether a host slot that was just filled from disk holds the block.
    fn slot_holds(&self, p: &Promotion) -> bool {
        // The slot is being filled for this promotion only; no one else reads or writes it.
        let slot = unsafe { self.host.slot(p.host_slot) };
        match SlotHeader::decode(slot, self.cfg.fingerprint) {
            Some(h) if h.key == p.key && h.generation == p.disk_generation && h.data_len as usize == self.cfg.data_len => !p.verify || h.data_matches(slot),
            _ => false,
        }
    }

    fn writeback_loop(weak: Weak<Self>) {
        while let Some(node) = weak.upgrade() {
            let batch = {
                let mut idx = node.index.lock();
                let b = idx.take_writebacks(node.cfg.writeback_batch);
                if b.is_empty() {
                    node.changed.wait_for(&mut idx, Duration::from_millis(20));
                    continue;
                }
                b
            };
            let mut by_dev: HashMap<u8, Vec<_>> = HashMap::new();
            for wb in batch {
                // Published host bytes stay immutable even while peers RDMA-read them.
                // Only the last page needs staging for the disk generation and checksum.
                let slot = unsafe { node.host.slot(wb.host_slot) };
                let mut tail = AlignedBuf::new(PAGE);
                tail.as_mut_slice().copy_from_slice(&slot[slot.len() - PAGE..]);
                let hdr = SlotHeader {
                    fingerprint: node.cfg.fingerprint,
                    key: wb.key,
                    parent: wb.parent,
                    generation: wb.disk_generation,
                    data_len: node.cfg.data_len as u32,
                    crc: SlotHeader::decode(slot, node.cfg.fingerprint).and_then(|h| h.crc),
                };
                hdr.encode(tail.as_mut_slice());
                by_dev.entry(wb.dev).or_default().push((wb, tail));
            }
            let (tx, rx) = crossbeam_channel::bounded(by_dev.len());
            let parts = by_dev.len();
            for (dev, staged) in by_dev {
                let mut ios = Vec::with_capacity(staged.len() * 2);
                let tail_at = node.cfg.slot_bytes - PAGE;
                for (w, tail) in &staged {
                    if tail_at > 0 {
                        ios.push(SlotIo { slot: w.disk_slot, offset: 0, buf: node.host.slot_ptr(w.host_slot), len: tail_at });
                    }
                    ios.push(SlotIo { slot: w.disk_slot, offset: tail_at, buf: tail.as_ptr(), len: PAGE });
                }
                let tx = tx.clone();
                // Capturing staging buffers keeps them alive until every I/O completes.
                unsafe { node.devices[dev as usize].submit(ios, true, Box::new(move |res| tx.send((staged, res)).expect("writeback receiver"))) };
            }
            for _ in 0..parts {
                let (wbs, res) = rx.recv().expect("writeback result");
                if let Err(e) = &res {
                    warn!(error = %e, "write-back failed");
                }
                let mut idx = node.index.lock();
                for (w, _) in &wbs {
                    idx.finish_writeback(w.key, res.is_ok());
                }
                node.collect_events(&mut idx);
                let c = if res.is_ok() { &node.counters.written_back } else { &node.counters.writeback_failures };
                c.fetch_add(wbs.len() as u64, Ordering::Relaxed);
                node.changed.notify_all();
            }
        }
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        if let Some(dir) = &self.dir {
            dir.shutdown();
        }
    }
}

#[derive(Clone, Copy)]
struct Promotion {
    key: BlockKey,
    disk_slot: u32,
    disk_generation: u32,
    host_slot: u32,
    verify: bool,
}

type RecoveredBlock = (u32, u32, BlockKey, BlockKey);
type Found = Vec<Vec<RecoveredBlock>>;

/// Reads the last page of every slot and returns the valid blocks and the
/// generation found in each slot header. Devices are scanned at the same
/// time, and each device's slot range is split across its rings.
fn scan(files: &[SlotFile], fingerprint: u64, data_len: usize) -> Result<(Found, Vec<Vec<u32>>)> {
    std::thread::scope(|s| {
        let devices: Vec<_> = files
            .iter()
            .map(|f| {
                s.spawn(move || -> Result<(Vec<RecoveredBlock>, Vec<u32>)> {
                    let n = f.nslots() as usize;
                    let per = n.div_ceil(f.rings()).max(1);
                    let parts: Vec<_> = (0..f.rings())
                        .map(|ring| {
                            let range = (ring * per).min(n)..((ring + 1) * per).min(n);
                            s.spawn(move || scan_range(f, ring, range, fingerprint, data_len))
                        })
                        .collect();
                    let mut blocks = Vec::new();
                    let mut gens = vec![0u32; n];
                    for p in parts {
                        let (b, g) = p.join().expect("scan thread panicked")?;
                        for &(slot, generation) in &g {
                            gens[slot as usize] = generation;
                        }
                        blocks.extend(b);
                    }
                    Ok((blocks, gens))
                })
            })
            .collect();
        let mut found = Vec::new();
        let mut gens = Vec::new();
        for d in devices {
            let (b, g) = d.join().expect("scan thread panicked")?;
            found.push(b);
            gens.push(g);
        }
        Ok((found, gens))
    })
}

/// Valid blocks in `range` of one slot file, and (slot, generation) of every
/// decodable header there.
#[allow(clippy::type_complexity)]
fn scan_range(
    f: &SlotFile,
    ring: usize,
    range: std::ops::Range<usize>,
    fingerprint: u64,
    data_len: usize,
) -> Result<(Vec<(u32, u32, BlockKey, BlockKey)>, Vec<(u32, u32)>)> {
    const BATCH: usize = 4096;
    let buf = AlignedBuf::new(BATCH * PAGE);
    let tail = f.slot_bytes() - PAGE;
    let mut blocks = Vec::new();
    let mut gens = Vec::new();
    for start in range.clone().step_by(BATCH) {
        let end = (start + BATCH).min(range.end);
        let ios: Vec<SlotIo> =
            (start..end).map(|s| SlotIo { slot: s as u32, offset: tail, buf: unsafe { buf.as_ptr().add((s - start) * PAGE) }, len: PAGE }).collect();
        // This thread owns the disjoint buffers through completion.
        unsafe { f.read(ring, &ios) }.with_context(|| format!("scan {}", f.path().display()))?;
        for io in &ios {
            let page = unsafe { std::slice::from_raw_parts(io.buf, PAGE) };
            // Generations are kept for every decodable header, so slot reuse
            // never repeats a generation that may still be named elsewhere.
            if let Some(h) = SlotHeader::decode(page, fingerprint) {
                gens.push((io.slot, h.generation));
                if h.data_len as usize == data_len && h.crc.is_some() {
                    blocks.push((io.slot, h.generation, h.key, h.parent));
                }
            }
        }
    }
    Ok((blocks, gens))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn test_config(path: &std::path::Path) -> NodeConfig {
        NodeConfig {
            fingerprint: 42,
            data_len: 2 * PAGE - kvpool_core::header::HEADER_BYTES - 17,
            slot_bytes: 2 * PAGE,
            host_slots: 2,
            disks: vec![DiskSpec { path: path.join("slots.bin"), slots: 4, weight: 1 }],
            rings: 2,
            queue_depth: 2,
            evict_batch: 1,
            writeback_batch: 4,
            verify_crc: true,
            prezero: false,
            event_backlog: 32,
            node_name: "safety-test".into(),
            rails: vec![],
            peers: vec![],
        }
    }

    pub(crate) fn test_node(path: &std::path::Path) -> Arc<Node> {
        Node::open(test_config(path)).unwrap()
    }

    #[test]
    fn writeback_keeps_published_host_bytes_immutable_and_persists_valid_data() {
        let dir = tempfile::tempdir().unwrap();
        let n = test_node(dir.path());
        let key = BlockKey(1);
        let (slots, _) = n.store(7, &[(key, BlockKey::NONE)]);
        let slot = slots[0] as u32;
        unsafe { n.host.slot_mut(slot).fill(0x5a) };
        let mut expected = vec![0x5a; n.cfg.slot_bytes];
        SlotHeader {
            fingerprint: 42,
            key,
            parent: BlockKey::NONE,
            generation: 1,
            data_len: n.cfg.data_len as u32,
            crc: Some(crc32fast::hash(&expected[..n.cfg.data_len])),
        }
        .encode(&mut expected);
        n.commit(7, &[key], true);
        let mut idx = n.index.lock();
        let deadline = Instant::now() + Duration::from_secs(5);
        while n.counters.written_back.load(Ordering::Relaxed) < 1 {
            assert!(!n.changed.wait_until(&mut idx, deadline).timed_out());
        }
        assert_eq!(n.counters.writeback_failures.load(Ordering::Relaxed), 0);
        assert_eq!(unsafe { n.host.slot(slot) }, expected.as_slice());
        drop(idx);
        assert_eq!(n.poll(8, &[key]), (vec![-1], 0));
        let mut buf = AlignedBuf::new(n.cfg.slot_bytes);
        unsafe { n.devices[0].file.read(0, &[SlotIo::whole(0, buf.as_ptr(), n.cfg.slot_bytes)]) }.unwrap();
        let disk = SlotHeader::decode(buf.as_slice(), 42).unwrap();
        assert!(disk.data_matches(buf.as_slice()));
        assert_eq!(&buf.as_slice()[..n.cfg.data_len], &expected[..n.cfg.data_len]);
        buf.as_mut_slice()[n.cfg.data_len - 1] ^= 1;
        assert!(!disk.data_matches(buf.as_slice()));
    }

    #[test]
    fn recovery_ignores_headers_without_matching_length_and_checksum() {
        let dir = tempfile::tempdir().unwrap();
        let file = SlotFile::open(&dir.path().join("slots.bin"), PAGE, 3, 1, 2, false).unwrap();
        let mut buf = AlignedBuf::new(PAGE);
        for (slot, data_len, crc) in [(0, 32, Some(0)), (1, 31, Some(0)), (2, 32, None)] {
            SlotHeader { fingerprint: 42, key: BlockKey(slot as u128 + 1), parent: BlockKey::NONE, generation: 7, data_len, crc }.encode(buf.as_mut_slice());
            unsafe { file.write(0, &[SlotIo::whole(slot, buf.as_ptr(), PAGE)]) }.unwrap();
        }
        let (found, gens) = scan(&[file], 42, 32).unwrap();
        assert_eq!(found, vec![vec![(0, 7, BlockKey(1), BlockKey::NONE)]]);
        assert_eq!(gens, vec![vec![7, 7, 7]]);
    }

    #[test]
    fn dropping_a_node_closes_followers_and_releases_host_and_disk_resources() {
        use crate::proto::{read_frame, write_frame, Reply, Request};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let (tx, rx) = crossbeam_channel::bounded(2);
        let follower = std::thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            conn.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            assert!(matches!(read_frame::<Request, _>(&mut conn).unwrap(), Some(Request::Subscribe { .. })));
            write_frame(&mut conn, &Reply::DirDelta { present: vec![], absent: vec![], snapshot_done: true }, None).unwrap();
            tx.send(()).unwrap();
            assert!(read_frame::<Request, _>(&mut conn).unwrap().is_none());
            tx.send(()).unwrap();
        });
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = test_config(dir.path());
        cfg.peers.push(addr);
        let node = Node::open(cfg).unwrap();
        rx.recv_timeout(Duration::from_secs(3)).unwrap();
        let weak = Arc::downgrade(&node);
        let host = Arc::downgrade(&node.host);
        let file = Arc::downgrade(&node.devices[0].file);
        drop(node);
        rx.recv_timeout(Duration::from_secs(3)).unwrap();
        follower.join().unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        while weak.strong_count() != 0 || host.strong_count() != 0 || file.strong_count() != 0 {
            assert!(Instant::now() < deadline, "background worker retained node resources");
            std::thread::yield_now();
        }
        assert!(SlotFile::open(&dir.path().join("slots.bin"), 2 * PAGE, 4, 1, 2, false).is_ok());
    }
}
