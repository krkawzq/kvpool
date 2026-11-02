//! The daemon's node state: index, host pool, slot-file devices, background
//! write-back and disk promotions.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use kvpool_core::header::SlotHeader;
use kvpool_core::hostpool::HostPool;
use kvpool_core::index::{Event, Index, IndexConfig, LoadStep, SessionId, Tier, DAEMON};
use kvpool_core::slotfile::{SlotFile, SlotIo};
use kvpool_core::{AlignedBuf, BlockKey, PAGE};
use parking_lot::{Condvar, Mutex};
use tracing::{info, warn};

use crate::io::Device;
use crate::dir::{Delta, Directory};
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

pub struct Node {
    pub cfg: NodeConfig,
    index: Mutex<Index>,
    /// Signalled when promotions finish or write-back work appears.
    changed: Condvar,
    pub host: HostPool,
    pub net: Option<Net>,
    dir: Option<Arc<Directory>>,
    subscribers: Mutex<Vec<crossbeam_channel::Sender<Arc<Delta>>>>,
    devices: Vec<Device>,
    events: Mutex<std::collections::VecDeque<Event>>,
    counters: Counters,
    next_session: AtomicU64,
}

impl Node {
    pub fn open(cfg: NodeConfig) -> Result<Arc<Node>> {
        let started = Instant::now();
        let threads = std::thread::available_parallelism().map_or(8, |n| n.get().min(32));
        let host = HostPool::create("kvpool-host", cfg.slot_bytes, cfg.host_slots, threads).context("create host pool")?;
        info!(secs = started.elapsed().as_secs_f64(), threads, "host pool faulted in");
        info!(gib = host.len() as f64 / (1u64 << 30) as f64, slots = cfg.host_slots, "host pool ready");
        let net = if cfg.rails.is_empty() { None } else { Some(Net::new(&cfg.node_name, &cfg.rails, &host)?) };
        let mut files = Vec::new();
        for d in &cfg.disks {
            let f = SlotFile::open(&d.path, cfg.slot_bytes, d.slots, cfg.rings, cfg.queue_depth)
                .with_context(|| format!("open slot file {}", d.path.display()))?;
            files.push(f);
        }
        let started = Instant::now();
        let (found, gens) = scan(&files, cfg.fingerprint)?;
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
            events: Mutex::new(Default::default()),
            counters: Counters::default(),
            next_session: AtomicU64::new(DAEMON + 1),
        });
        let n = node.clone();
        std::thread::Builder::new().name("writeback".into()).spawn(move || n.writeback_loop())?;
        if let Some(d) = &node.dir {
            d.start(node.cfg.node_name.clone());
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

    /// Leading blocks available on this node (including pulls in flight)
    /// and leading blocks already in the host pool. A run that is missing
    /// here but held by a peer is pulled from that peer and counted as
    /// available, so the caller treats it like a disk promotion.
    pub fn lookup(self: &Arc<Self>, keys: &[BlockKey]) -> (u32, u32) {
        let l = self.index.lock().lookup(keys);
        if l.hits < keys.len() && self.net.is_some() {
            if let Some(dir) = &self.dir {
                if let Some((peer, run)) = dir.best_run(&keys[l.hits..]) {
                    let blocks: Vec<(BlockKey, BlockKey)> = (l.hits..l.hits + run)
                        .map(|i| (keys[i], if i == 0 { BlockKey::NONE } else { keys[i - 1] }))
                        .collect();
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
        let (tx, rx) = crossbeam_channel::unbounded();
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
                    LoadStep::Promote { dev, disk_slot, host_slot, verify, .. } => {
                        promotions.entry(dev).or_default().push(Promotion { key: *k, disk_slot, host_slot, verify: verify && self.cfg.verify_crc });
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

    pub fn poll(&self, keys: &[BlockKey]) -> (Vec<i64>, u32) {
        let idx = self.index.lock();
        let slots: Vec<i64> = keys.iter().map(|k| idx.host_ready(*k).map_or(-1, |(s, _)| s as i64)).collect();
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

    /// Publishes stored blocks. Their headers are written without a checksum;
    /// write-back adds it.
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
                    crc: None,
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
        let node = self.clone();
        let peer = peer.to_string();
        std::thread::Builder::new().name("fetch".into()).spawn(move || node.finish_fetch(&peer, peer_idx, wanted))?;
        Ok(started)
    }

    fn finish_fetch(&self, peer: &str, peer_idx: Option<usize>, wanted: Vec<(BlockKey, u32)>) {
        let net = self.net.as_ref().expect("fetch requires rails");
        let arrived = match net.pull(peer, &self.host, &wanted) {
            Ok(a) => a,
            Err(e) => {
                warn!(peer, error = %e, "fetch failed");
                vec![false; wanted.len()]
            }
        };
        let (mut good, mut bad) = (Vec::new(), Vec::new());
        for (&(key, slot), &came) in wanted.iter().zip(&arrived) {
            // The slot was filled for this fetch only; check that it holds the block we asked for.
            let holds = came && SlotHeader::decode(unsafe { self.host.slot(slot) }, self.cfg.fingerprint).is_some_and(|h| h.key == key);
            if holds { good.push(key) } else { bad.push(key) }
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
        for e in events {
            match *e {
                Event::Stored { key, .. } => d.present.push(key),
                Event::Removed { key, .. } if !idx.present(key) => d.absent.push(key),
                Event::Removed { .. } => {}
            }
        }
        if d.present.is_empty() && d.absent.is_empty() {
            return;
        }
        let d = Arc::new(d);
        subs.retain(|tx| tx.send(d.clone()).is_ok());
    }

    fn promote(self: &Arc<Self>, dev: u8, items: Vec<Promotion>) {
        const PROMOTE_PART: usize = 128;
        let device = &self.devices[dev as usize];
        let per = items.len().div_ceil(device.file.rings()).clamp(1, PROMOTE_PART);
        for part in items.chunks(per) {
            let part = part.to_vec();
            let ios = part.iter().map(|p| SlotIo::whole(p.disk_slot, self.host.slot_ptr(p.host_slot), self.cfg.slot_bytes)).collect();
            let node = self.clone();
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
            );
        }
    }

    /// Whether a host slot that was just filled from disk holds the block.
    fn slot_holds(&self, p: &Promotion) -> bool {
        // The slot is being filled for this promotion only; no one else reads or writes it.
        let slot = unsafe { self.host.slot(p.host_slot) };
        match SlotHeader::decode(slot, self.cfg.fingerprint) {
            Some(h) if h.key == p.key && h.data_len as usize == self.cfg.data_len => !p.verify || h.data_matches(slot),
            _ => false,
        }
    }

    fn writeback_loop(self: Arc<Self>) {
        loop {
            let batch = {
                let mut idx = self.index.lock();
                let b = idx.take_writebacks(self.cfg.writeback_batch);
                if b.is_empty() {
                    self.changed.wait_for(&mut idx, Duration::from_millis(20));
                    continue;
                }
                b
            };
            let mut by_dev: HashMap<u8, Vec<_>> = HashMap::new();
            for wb in batch {
                // Ready host slots are immutable, and write-back pins them.
                let slot = unsafe { self.host.slot_mut(wb.host_slot) };
                let hdr = SlotHeader {
                    fingerprint: self.cfg.fingerprint,
                    key: wb.key,
                    parent: wb.parent,
                    generation: wb.disk_generation,
                    data_len: self.cfg.data_len as u32,
                    crc: Some(crc32fast::hash(&slot[..self.cfg.data_len])),
                };
                hdr.encode(slot);
                by_dev.entry(wb.dev).or_default().push(wb);
            }
            let (tx, rx) = crossbeam_channel::bounded(by_dev.len());
            let parts = by_dev.len();
            for (dev, wbs) in by_dev {
                let ios = wbs.iter().map(|w| SlotIo::whole(w.disk_slot, self.host.slot_ptr(w.host_slot), self.cfg.slot_bytes)).collect();
                let tx = tx.clone();
                self.devices[dev as usize].submit(ios, true, Box::new(move |res| tx.send((wbs, res)).expect("writeback receiver")));
            }
            for _ in 0..parts {
                let (wbs, res) = rx.recv().expect("writeback result");
                if let Err(e) = &res {
                    warn!(error = %e, "write-back failed");
                }
                let mut idx = self.index.lock();
                for w in &wbs {
                    idx.finish_writeback(w.key, res.is_ok());
                }
                self.collect_events(&mut idx);
                let c = if res.is_ok() { &self.counters.written_back } else { &self.counters.writeback_failures };
                c.fetch_add(wbs.len() as u64, Ordering::Relaxed);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Promotion {
    key: BlockKey,
    disk_slot: u32,
    host_slot: u32,
    verify: bool,
}

type Found = Vec<Vec<(u32, u32, BlockKey, BlockKey)>>;

/// Reads the last page of every slot and returns the valid blocks and the
/// generation found in each slot header. Devices are scanned at the same
/// time, and each device's slot range is split across its rings.
fn scan(files: &[SlotFile], fingerprint: u64) -> Result<(Found, Vec<Vec<u32>>)> {
    std::thread::scope(|s| {
        let devices: Vec<_> = files
            .iter()
            .map(|f| {
                s.spawn(move || -> Result<(Vec<(u32, u32, BlockKey, BlockKey)>, Vec<u32>)> {
                    let n = f.nslots() as usize;
                    let per = n.div_ceil(f.rings()).max(1);
                    let parts: Vec<_> = (0..f.rings())
                        .map(|ring| {
                            let range = (ring * per).min(n)..((ring + 1) * per).min(n);
                            s.spawn(move || scan_range(f, ring, range, fingerprint))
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
fn scan_range(f: &SlotFile, ring: usize, range: std::ops::Range<usize>, fingerprint: u64) -> Result<(Vec<(u32, u32, BlockKey, BlockKey)>, Vec<(u32, u32)>)> {
    const BATCH: usize = 4096;
    let buf = AlignedBuf::new(BATCH * PAGE);
    let tail = f.slot_bytes() - PAGE;
    let mut blocks = Vec::new();
    let mut gens = Vec::new();
    for start in range.clone().step_by(BATCH) {
        let end = (start + BATCH).min(range.end);
        let ios: Vec<SlotIo> = (start..end)
            .map(|s| SlotIo { slot: s as u32, offset: tail, buf: unsafe { buf.as_ptr().add((s - start) * PAGE) }, len: PAGE })
            .collect();
        f.read(ring, &ios).with_context(|| format!("scan {}", f.path().display()))?;
        for io in &ios {
            let page = unsafe { std::slice::from_raw_parts(io.buf, PAGE) };
            // Generations are kept for every decodable header, so slot reuse
            // never repeats a generation that may still be named elsewhere.
            if let Some(h) = SlotHeader::decode(page, fingerprint) {
                gens.push((io.slot, h.generation));
                blocks.push((io.slot, h.generation, h.key, h.parent));
            }
        }
    }
    Ok((blocks, gens))
}
