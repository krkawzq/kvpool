//! The daemon's node state: index, host pool, slot-file devices, background
//! write-back and disk promotions.

use std::collections::{HashMap, VecDeque};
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
use crate::concurrency::{Budget, Concurrency, Permit};
use crate::io::Device;
use crate::net::Net;
use crate::proto::{EventMsg, LoadReport, Replica, Reply, Stats};
use crate::telemetry::{unix_ms, Load, Telemetry};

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
    pub concurrency: Concurrency,
    pub evict_batch: u32,
    /// Check data checksums of recovered blocks on their first promotion.
    pub verify_crc: bool,
    /// Zero-fill new slot files once at creation.
    pub prezero: bool,
    /// Allocate the host pool at startup instead of when a worker first asks.
    pub prefault_host: bool,
    /// Register RDMA rails at startup instead of on the first request.
    pub rails_at_start: bool,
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
    /// Bytes read from peers' host pools by pulls.
    rdma_rx_bytes: AtomicU64,
    /// Bytes of ready slots granted to peers' pulls, which read them.
    rdma_tx_bytes: AtomicU64,
    fetch_active: AtomicU64,
    fetch_queue_full: AtomicU64,
    fill_budget_stalls: AtomicU64,
    acquire_busy: AtomicU64,
    fetch_chunks: AtomicU64,
    fetch_queue_wait_ns: AtomicU64,
}

/// Acquire/poll slot value: pinned, and the daemon is still filling the host copy.
pub const SLOT_PENDING: i64 = -1;
/// Acquire/poll slot value: no usable copy and no pin; the caller must recompute.
pub const SLOT_GONE: i64 = -2;
/// A usable copy is known, but no slot or work budget was reserved. Retry acquire.
pub const SLOT_BUSY: i64 = -3;

struct Fetch {
    peer: String,
    peer_idx: Option<usize>,
    wanted: VecDeque<(BlockKey, u32)>,
    fill: Permit,
    _job: Permit,
    queued_at: Instant,
}

struct WritebackRetry {
    at: Instant,
    delay: Duration,
}

struct WritebackBatch {
    remaining: std::sync::atomic::AtomicUsize,
    failed: std::sync::atomic::AtomicBool,
    permit: Mutex<Option<Permit>>,
}

struct CommitLease<'a> {
    node: &'a Node,
    session: SessionId,
    keys: &'a [BlockKey],
}

impl Drop for CommitLease<'_> {
    fn drop(&mut self) {
        let mut idx = self.node.index.lock();
        idx.finish_store(self.session, self.keys, false);
        self.node.collect_events(&mut idx);
        drop(idx);
        self.node.changed.notify_all();
    }
}

pub struct Node {
    pub cfg: NodeConfig,
    index: Mutex<Index>,
    /// Signalled when promotions finish or write-back work appears.
    changed: Condvar,
    pub host: Arc<HostPool>,
    /// Completed once every host pool page is allocated (see `populate_host`).
    populated: std::sync::Once,
    /// RDMA rails, set up in the background on first use (see `start_rails`).
    pub net: std::sync::OnceLock<Net>,
    rails_started: std::sync::atomic::AtomicBool,
    dir: Option<Arc<Directory>>,
    subscribers: Mutex<Vec<crossbeam_channel::Sender<Arc<Delta>>>>,
    devices: Vec<Device>,
    fetches: crossbeam_channel::Sender<Fetch>,
    fetch_jobs: Arc<Budget>,
    fills: Arc<Budget>,
    writeback_jobs: Arc<Budget>,
    writeback_retry: Mutex<WritebackRetry>,
    events: Mutex<std::collections::VecDeque<Event>>,
    telemetry: Mutex<Telemetry>,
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
        cfg.concurrency.validate(cfg.slot_bytes)?;
        anyhow::ensure!(
            cfg.host_slots > 0 && cfg.slot_bytes % PAGE == 0 && cfg.slot_bytes.checked_mul(cfg.host_slots as usize).is_some_and(|n| n <= isize::MAX as usize),
            "invalid host pool geometry"
        );
        let mut files = Vec::new();
        for d in &cfg.disks {
            let f = SlotFile::open(&d.path, cfg.slot_bytes, d.slots, cfg.concurrency.io_rings_per_device, cfg.concurrency.io_queue_depth, cfg.prezero)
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
        let host = Arc::new(HostPool::create("kvpool-host", cfg.slot_bytes, cfg.host_slots, None).context("create host pool")?);
        info!(
            gib = host.len() as f64 / (1u64 << 30) as f64,
            slots = cfg.host_slots,
            segments = host.fds().len(),
            shmem_huge_pages = kvpool_core::hostpool::shmem_huge_policy().as_deref().unwrap_or("unknown"),
            "host pool ready"
        );
        let devices = files.into_iter().enumerate().map(|(i, f)| Device::start(f, i, cfg.concurrency.read_burst_jobs)).collect();
        // Admission counts active jobs too, so a sliced job always has room to requeue.
        let fetch_capacity = cfg.concurrency.fetch_workers + cfg.concurrency.fetch_queue_jobs;
        let (fetches, fetch_rx) = crossbeam_channel::bounded::<Fetch>(fetch_capacity);
        let fetch_jobs = Budget::new(fetch_capacity);
        let fills = Budget::new(cfg.concurrency.fill_slots(cfg.slot_bytes, cfg.host_slots));
        let writeback_jobs = Budget::new(cfg.concurrency.writeback_inflight_batches);
        let cfg_peers = cfg.peers.clone();
        let node = Arc::new(Node {
            cfg,
            index: Mutex::new(index),
            changed: Condvar::new(),
            host,
            populated: std::sync::Once::new(),
            net: std::sync::OnceLock::new(),
            rails_started: std::sync::atomic::AtomicBool::new(false),
            dir: (!cfg_peers.is_empty()).then(|| Directory::new(cfg_peers)),
            subscribers: Mutex::new(Vec::new()),
            devices,
            fetches,
            fetch_jobs,
            fills,
            writeback_jobs,
            writeback_retry: Mutex::new(WritebackRetry { at: Instant::now(), delay: Duration::from_millis(20) }),
            events: Mutex::new(Default::default()),
            telemetry: Mutex::new(Telemetry::default()),
            counters: Counters::default(),
            next_session: AtomicU64::new(DAEMON + 1),
        });
        let n = Arc::downgrade(&node);
        std::thread::Builder::new().name("writeback".into()).spawn(move || Self::writeback_loop(n))?;
        if node.cfg.prefault_host {
            node.populate_host();
        }
        if node.cfg.rails_at_start {
            node.start_rails();
        }
        if !node.cfg.rails.is_empty() {
            for i in 0..node.cfg.concurrency.fetch_workers {
                let n = Arc::downgrade(&node);
                let rx = fetch_rx.clone();
                std::thread::Builder::new().name(format!("fetch-{i}")).spawn(move || {
                    while let Ok(mut job) = rx.recv() {
                        let Some(node) = n.upgrade() else { break };
                        node.counters.fetch_queue_wait_ns.fetch_add(job.queued_at.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        node.counters.fetch_chunks.fetch_add(1, Ordering::Relaxed);
                        let count = job.wanted.len().min(node.cfg.concurrency.fetch_chunk_blocks);
                        let part = job.wanted.drain(..count).collect();
                        node.counters.fetch_active.fetch_add(1, Ordering::Relaxed);
                        node.finish_fetch(&job.peer, job.peer_idx, part);
                        node.counters.fetch_active.fetch_sub(1, Ordering::Relaxed);
                        job.fill.shrink(job.wanted.len());
                        node.changed.notify_all();
                        if !job.wanted.is_empty() {
                            // The job still owns its admission slot and reserved fills.
                            job.queued_at = Instant::now();
                            node.fetches.try_send(job).unwrap_or_else(|_| unreachable!("admitted fetch has queue capacity"));
                        }
                    }
                })?;
            }
        }
        if let Some(d) = &node.dir {
            d.start(node.cfg.node_name.clone())?;
        }
        Ok(node)
    }

    /// Allocates every host pool page, once, with one thread per segment at a
    /// time. Replica workers ask for this right before they pin the pool,
    /// after loading their weights, so the page cache serves the weight load
    /// and pinning only has to lock pages that already exist. Concurrent
    /// callers wait for the first one to finish.
    pub fn populate_host(&self) {
        self.populated.call_once(|| {
            let started = Instant::now();
            let threads = std::thread::available_parallelism().map_or(8, |n| n.get().min(32));
            self.host.prefault(threads);
            info!(
                gib = self.host.len() as f64 / (1u64 << 30) as f64,
                threads,
                secs = started.elapsed().as_secs_f64(),
                huge_mapped_gib = kvpool_core::hostpool::shmem_huge_mapped_bytes().map_or(0.0, |b| b as f64 / (1u64 << 30) as f64),
                "host pool allocated"
            );
        });
    }

    /// Registers the host pool with every RDMA rail on a background thread,
    /// once. Registration pins the whole pool, so it waits for the first real
    /// request: by then the local replicas have loaded their weights and the
    /// page cache is no longer needed. Until it finishes, cross-node pulls are
    /// skipped (local misses stay misses) and peers are told to retry.
    pub fn start_rails(self: &Arc<Self>) {
        // Checked on every lookup; read first so the hot path never writes the shared flag.
        if self.cfg.rails.is_empty() || self.rails_started.load(Ordering::Acquire) || self.rails_started.swap(true, Ordering::AcqRel) {
            return;
        }
        let node = Arc::downgrade(self);
        let spawned = std::thread::Builder::new().name("rails".into()).spawn(move || {
            let Some(node) = node.upgrade() else { return };
            // Registration faults missing pages one rail at a time; allocating first is far faster.
            node.populate_host();
            match Net::new(&node.cfg.node_name, &node.cfg.rails, node.host.clone(), node.cfg.concurrency.peer_connections, node.cfg.concurrency.fetch_workers) {
                Ok(net) => {
                    let _ = node.net.set(net);
                }
                Err(e) => warn!(error = %e, "RDMA rails unavailable; cross-node pulls disabled"),
            }
        });
        if let Err(e) = spawned {
            warn!(error = %e, "could not start RDMA setup");
        }
    }

    pub fn new_session(&self) -> SessionId {
        self.next_session.fetch_add(1, Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn use_test_tcp(self: &Arc<Self>, rails: usize) {
        self.rails_started.store(true, Ordering::Release);
        assert!(self.net.set(Net::tcp_for_test(&self.cfg.node_name, self.host.clone(), rails,
                                             self.cfg.concurrency.peer_connections, self.cfg.concurrency.fetch_workers)).is_ok());
    }

    pub fn close_session(&self, s: SessionId) {
        let mut idx = self.index.lock();
        idx.close_session(s);
        self.collect_events(&mut idx);
        drop(idx);
        self.telemetry.lock().close_session(s);
    }

    /// Registers a replica served by this node for as long as `s` is open.
    pub fn register_replica(&self, s: SessionId, replica: Replica) -> Result<()> {
        info!(session = s, engine_id = replica.engine_id, instance_id = replica.instance_id, dp_rank = replica.dp_rank, "replica registered");
        self.telemetry.lock().register(s, replica)
    }

    /// Keeps a replica's latest load, stamped with its arrival time, for
    /// telemetry subscribers. Called once per scheduler step per replica.
    pub fn report_load(&self, s: SessionId, mut report: LoadReport) -> Result<()> {
        report.at_ms = unix_ms();
        self.telemetry.lock().report(s, report)
    }

    pub fn watch_telemetry(&self) -> crossbeam_channel::Receiver<()> {
        self.telemetry.lock().watch()
    }

    pub fn replicas_version(&self) -> u64 {
        self.telemetry.lock().replicas_version()
    }

    pub fn replicas(&self) -> (u64, Vec<Replica>) {
        self.telemetry.lock().replicas()
    }

    pub fn loads(&self) -> Vec<Load> {
        self.telemetry.lock().loads()
    }

    /// Cumulative transfer counters and host pool occupancy.
    pub fn node_stats(&self) -> Reply {
        let s = self.index.lock().stats();
        let slot = self.cfg.slot_bytes as u64;
        Reply::NodeStats {
            node: self.cfg.node_name.clone(),
            at_ms: unix_ms(),
            rdma_rx_bytes: self.counters.rdma_rx_bytes.load(Ordering::Relaxed),
            rdma_tx_bytes: self.counters.rdma_tx_bytes.load(Ordering::Relaxed),
            promoted_bytes: self.counters.promoted.load(Ordering::Relaxed) * slot,
            host_slots: s.host_capacity,
            host_free: s.host_capacity.saturating_sub(s.host_used),
        }
    }

    /// Counts slots granted to a peer's pull, which reads each one whole.
    pub fn note_remote_read(&self, slots: usize) {
        self.counters.rdma_tx_bytes.fetch_add(slots as u64 * self.cfg.slot_bytes as u64, Ordering::Relaxed);
    }

    pub fn session_has_pins(&self, session: SessionId) -> bool {
        self.index.lock().session_has_pins(session)
    }

    /// Leading blocks available on this node (including pulls in flight)
    /// and leading blocks already in the host pool. A run that is missing
    /// here but held by a peer is pulled from that peer and counted as
    /// available, so the caller treats it like a disk promotion.
    pub fn lookup(self: &Arc<Self>, keys: &[BlockKey]) -> (u32, u32) {
        self.start_rails();
        let l = self.index.lock().lookup(keys);
        if l.hits < keys.len() && self.net.get().is_some() {
            if let Some(dir) = &self.dir {
                if let Some((peer, run)) = dir.best_run(&keys[l.hits..]) {
                    let blocks: Vec<(BlockKey, BlockKey)> =
                        (l.hits..l.hits + run).map(|i| (keys[i], if i == 0 { BlockKey::NONE } else { keys[i - 1] })).collect();
                    if let Ok(started) = self.fetch_from(peer, &blocks) {
                        if started > 0 { self.counters.auto_fetches.fetch_add(1, Ordering::Relaxed); }
                        // Availability is independent of work admission. Acquire can return
                        // BUSY until queue space or the fill budget becomes available.
                        return ((l.hits + run) as u32, l.host_hits as u32);
                    }
                }
            }
        }
        (l.hits as u32, l.host_hits as u32)
    }

    /// Starts bringing `keys` to this node for a replica that will look them
    /// up next: promotions of blocks held here only on disk, then pulls of
    /// each source's `from..to` range of `keys` for blocks absent here.
    /// Promotions and pulls are daemon fills, so nothing is pinned for the
    /// caller; a later lookup counts them as hits and an acquire waits for
    /// them, exactly as for the pulls a lookup starts itself. Sources must
    /// be configured peers, spelled as in `peers`. Returns the blocks
    /// promoted and pulled.
    pub fn gather(self: &Arc<Self>, keys: &[BlockKey], parents: &[BlockKey], sources: &[(String, u32, u32)]) -> Result<(u32, u32)> {
        anyhow::ensure!(keys.len() == parents.len(), "keys and parents differ in length");
        let mut pulls = Vec::with_capacity(sources.len());
        for (peer, from, to) in sources {
            let (from, to) = (*from as usize, *to as usize);
            anyhow::ensure!(from <= to && to <= keys.len(), "source range {from}..{to} of {peer} is outside the {} keys", keys.len());
            // Pulled bytes are published to every replica, so only trusted daemons may supply them.
            let i = self.cfg.peers.iter().position(|p| p == peer).with_context(|| format!("{peer} is not a configured peer"))?;
            if from < to {
                pulls.push((i, from..to));
            }
        }
        self.start_rails();
        let promoting = self.promote_disk_only(keys);
        let mut pulling = 0;
        if self.net.get().is_some() {
            for (i, range) in pulls {
                let blocks: Vec<(BlockKey, BlockKey)> = range.map(|j| (keys[j], parents[j])).collect();
                pulling += self.fetch_from(i, &blocks)?;
            }
        }
        Ok((promoting, pulling))
    }

    /// Starts promotions of the listed blocks that are only on disk and
    /// marks all of them recently used, so the host copies a replica is
    /// about to load are the last to be evicted. Returns the promotions.
    fn promote_disk_only(self: &Arc<Self>, keys: &[BlockKey]) -> u32 {
        let mut promotions: HashMap<u8, Vec<Promotion>> = HashMap::new();
        let mut fill = self.fills.acquire_up_to(keys.len());
        let mut started = 0;
        {
            let mut idx = self.index.lock();
            idx.touch(keys);
            // `begin_load` pins for its caller; a throwaway session takes those
            // pins and drops them at once, while each promotion keeps its own
            // daemon pin until it finishes.
            let s = self.new_session();
            for (k, step) in keys.iter().zip(idx.begin_load_limited(s, keys, fill.amount)) {
                if let LoadStep::Promote { dev, disk_slot, disk_generation, host_slot, verify, .. } = step {
                    promotions.entry(dev).or_default().push(Promotion {
                        key: *k,
                        disk_slot,
                        disk_generation,
                        host_slot,
                        verify: verify && self.cfg.verify_crc,
                    });
                    started += 1;
                }
            }
            idx.end_load(s, keys);
            self.collect_events(&mut idx);
        }
        fill.shrink(started as usize);
        for (dev, items) in promotions {
            let permit = fill.split(items.len());
            self.promote(dev, items, permit);
        }
        started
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
    /// host slots that are ready now, `SLOT_PENDING` for pinned blocks still
    /// being filled and `SLOT_GONE` for blocks that are not on this node.
    pub fn acquire(self: &Arc<Self>, s: SessionId, keys: &[BlockKey]) -> (Vec<i64>, u32) {
        if self.dir.is_some() { self.lookup(keys); }
        let remote = if self.net.get().is_some() { self.dir.as_ref().map(|d| d.known(keys)) } else { None };
        let mut promotions: HashMap<u8, Vec<Promotion>> = HashMap::new();
        let mut slots = Vec::with_capacity(keys.len());
        let mut fill = self.fills.acquire_up_to(keys.len());
        {
            let mut idx = self.index.lock();
            idx.touch(keys);
            for (i, (k, step)) in keys.iter().zip(idx.begin_load_limited(s, keys, fill.amount)).enumerate() {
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
                        slots.push(SLOT_PENDING);
                    }
                    LoadStep::Wait => slots.push(SLOT_PENDING),
                    LoadStep::Busy => slots.push(SLOT_BUSY),
                    LoadStep::Missing => slots.push(if remote.as_ref().is_some_and(|r| r[i]) { SLOT_BUSY } else { SLOT_GONE }),
                }
            }
            self.collect_events(&mut idx);
        }
        let count: usize = promotions.values().map(Vec::len).sum();
        fill.shrink(count);
        let busy = slots.iter().filter(|&&s| s == SLOT_BUSY).count();
        self.counters.acquire_busy.fetch_add(busy as u64, Ordering::Relaxed);
        if busy > 0 && self.fills.used() == self.fills.limit {
            self.counters.fill_budget_stalls.fetch_add(1, Ordering::Relaxed);
        }
        for (dev, items) in promotions {
            let permit = fill.split(items.len());
            self.promote(dev, items, permit);
        }
        let ready = slots.iter().take_while(|&&s| s >= 0).count() as u32;
        (slots, ready)
    }

    pub fn poll(&self, session: SessionId, keys: &[BlockKey]) -> (Vec<i64>, u32) {
        let idx = self.index.lock();
        let slots: Vec<i64> = keys
            .iter()
            .map(|&k| match idx.pinned_host(session, k) {
                Some((s, _)) => s as i64,
                None if idx.fill_pending(session, k) => SLOT_PENDING,
                None => SLOT_GONE,
            })
            .collect();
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
        let commit = self.new_session();
        let owned = self.index.lock().begin_commit(s, commit, keys);
        let owned_keys: Vec<_> = owned.iter().map(|b| b.0).collect();
        // The commit's private session retains exclusive filling ownership
        // even if the submitting control session disconnects during hashing.
        let _lease = CommitLease { node: self, session: commit, keys: &owned_keys };
        if ok {
            for &(k, parent, slot, generation) in &owned {
                let hdr = SlotHeader {
                    fingerprint: self.cfg.fingerprint,
                    key: k,
                    parent,
                    generation,
                    data_len: self.cfg.data_len as u32,
                    // A control disconnect can end a remote lease while RDMA is
                    // still draining. Receivers must detect a torn slot snapshot.
                    crc: Some(crc32fast::hash(&unsafe { self.host.slot(slot) }[..self.cfg.data_len])),
                };
                // The session filled this slot and is done with it; nobody else touches it yet.
                hdr.encode(unsafe { self.host.slot_mut(slot) });
            }
        }
        let mut idx = self.index.lock();
        idx.finish_store(commit, &owned_keys, ok);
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
        anyhow::ensure!(self.net.get().is_some(), "RDMA rails are not ready on this daemon");
        let Some(job) = self.fetch_jobs.try_acquire(1) else {
            self.counters.fetch_queue_full.fetch_add(1, Ordering::Relaxed);
            return Ok(0);
        };
        let (wanted, mut fill) = {
            let mut idx = self.index.lock();
            let needed = idx.missing_stores(blocks);
            let Some(fill) = self.fills.try_acquire(needed) else {
                self.counters.fill_budget_stalls.fetch_add(1, Ordering::Relaxed);
                return Ok(0);
            };
            let slots = idx.begin_store(DAEMON, blocks);
            self.collect_events(&mut idx);
            let wanted: VecDeque<_> = blocks.iter().zip(slots).filter_map(|(b, s)| s.map(|(slot, _)| (b.0, slot))).collect();
            (wanted, fill)
        };
        fill.shrink(wanted.len());
        if wanted.is_empty() {
            return Ok(0);
        }
        let started = wanted.len() as u32;
        if let Err(e) = self.fetches.try_send(Fetch { peer: peer.to_string(), peer_idx, wanted, fill, _job: job, queued_at: Instant::now() }) {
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
        let Some(net) = self.net.get() else {
            // Rails were requested when the job was queued; they cannot have gone away.
            unreachable!("fetch queued without RDMA rails");
        };
        // Every destination remains an exclusively owned daemon fill until pull returns.
        let arrived = match unsafe { net.pull(peer, &self.host, &wanted) } {
            Ok(a) => a,
            Err(e) => {
                warn!(peer, error = %e, "fetch failed");
                vec![false; wanted.len()]
            }
        };
        let read = arrived.iter().filter(|&&came| came).count() as u64;
        self.counters.rdma_rx_bytes.fetch_add(read * self.cfg.slot_bytes as u64, Ordering::Relaxed);
        let (mut good, mut bad) = (Vec::new(), Vec::new());
        for (&(key, slot), &came) in wanted.iter().zip(&arrived) {
            // The slot was filled for this fetch only; check that it holds the block we asked for.
            let bytes = unsafe { self.host.slot(slot) };
            let header = came
                .then(|| SlotHeader::decode(bytes, self.cfg.fingerprint))
                .flatten()
                .filter(|h| h.key == key && h.data_len as usize == self.cfg.data_len && h.data_matches(bytes));
            if let Some(header) = header {
                good.push((key, header.parent))
            } else {
                bad.push(key)
            }
        }
        let mut idx = self.index.lock();
        for &(key, parent) in &good {
            idx.finish_fetch(key, parent);
        }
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
            rdma_rx_bytes: self.counters.rdma_rx_bytes.load(Ordering::Relaxed),
            rdma_tx_bytes: self.counters.rdma_tx_bytes.load(Ordering::Relaxed),
            fetch_active: self.counters.fetch_active.load(Ordering::Relaxed),
            fetch_queue_jobs: self.fetches.len() as u64,
            fetch_jobs_peak: self.fetch_jobs.peak() as u64,
            fetch_queue_full: self.counters.fetch_queue_full.load(Ordering::Relaxed),
            fetch_chunks: self.counters.fetch_chunks.load(Ordering::Relaxed),
            fetch_queue_wait_ns: self.counters.fetch_queue_wait_ns.load(Ordering::Relaxed),
            host_fill_reserved_bytes: self.fills.used() as u64 * self.cfg.slot_bytes as u64,
            host_fill_limit_bytes: self.fills.limit as u64 * self.cfg.slot_bytes as u64,
            host_fill_peak_bytes: self.fills.peak() as u64 * self.cfg.slot_bytes as u64,
            fill_budget_stalls: self.counters.fill_budget_stalls.load(Ordering::Relaxed),
            acquire_busy: self.counters.acquire_busy.load(Ordering::Relaxed),
            writeback_inflight_batches: self.writeback_jobs.used() as u64,
            writeback_batches_peak: self.writeback_jobs.peak() as u64,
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

    fn promote(self: &Arc<Self>, dev: u8, items: Vec<Promotion>, mut fill: Permit) {
        const PROMOTE_PART: usize = 128;
        let device = &self.devices[dev as usize];
        let per = items.len().div_ceil(device.file.rings()).clamp(1, PROMOTE_PART);
        for part in items.chunks(per) {
            let part = part.to_vec();
            let permit = fill.split(part.len());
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
                        drop(permit);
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
            let mut idx = node.index.lock();
            if node.writeback_retry.lock().at > Instant::now() {
                node.changed.wait_for(&mut idx, Duration::from_millis(20));
                continue;
            }
            let Some(permit) = node.writeback_jobs.try_acquire(1) else {
                node.changed.wait_for(&mut idx, Duration::from_millis(20));
                continue;
            };
            let batch = idx.take_writebacks(node.cfg.concurrency.writeback_batch_blocks);
            if batch.is_empty() {
                drop(permit);
                node.changed.wait_for(&mut idx, Duration::from_millis(20));
                continue;
            }
            drop(idx);
            node.submit_writeback(batch, permit);
        }
    }

    fn submit_writeback(self: &Arc<Self>, batch: Vec<kvpool_core::index::WriteBack>, permit: Permit) {
        let mut by_dev: HashMap<u8, Vec<_>> = HashMap::new();
        for wb in batch {
            // Published host bytes remain immutable while readers hold them.
            let slot = unsafe { self.host.slot(wb.host_slot) };
            let mut tail = AlignedBuf::new(PAGE);
            tail.as_mut_slice().copy_from_slice(&slot[slot.len() - PAGE..]);
            SlotHeader {
                fingerprint: self.cfg.fingerprint,
                key: wb.key,
                parent: wb.parent,
                generation: wb.disk_generation,
                data_len: self.cfg.data_len as u32,
                crc: SlotHeader::decode(slot, self.cfg.fingerprint).and_then(|h| h.crc),
            }.encode(tail.as_mut_slice());
            by_dev.entry(wb.dev).or_default().push((wb, tail));
        }
        let completion = Arc::new(WritebackBatch {
            remaining: std::sync::atomic::AtomicUsize::new(by_dev.len()),
            failed: std::sync::atomic::AtomicBool::new(false),
            permit: Mutex::new(Some(permit)),
        });
        for (dev, staged) in by_dev {
            let tail_at = self.cfg.slot_bytes - PAGE;
            let mut ios = Vec::with_capacity(staged.len() * 2);
            for (w, tail) in &staged {
                if tail_at > 0 {
                    ios.push(SlotIo { slot: w.disk_slot, offset: 0, buf: self.host.slot_ptr(w.host_slot), len: tail_at });
                }
                ios.push(SlotIo { slot: w.disk_slot, offset: tail_at, buf: tail.as_ptr(), len: PAGE });
            }
            let node = self.clone();
            let completion = completion.clone();
            // The callback owns both the host pin and staged tail until every ring drains.
            unsafe {
                self.devices[dev as usize].submit(ios, true, Box::new(move |res| {
                    let mut idx = node.index.lock();
                    for (wb, _) in &staged {
                        idx.finish_writeback(wb.key, res.is_ok());
                    }
                    node.collect_events(&mut idx);
                    drop(idx);
                    let counter = if res.is_ok() { &node.counters.written_back } else { &node.counters.writeback_failures };
                    counter.fetch_add(staged.len() as u64, Ordering::Relaxed);
                    if res.is_err() { completion.failed.store(true, Ordering::Release); }
                    if completion.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                        let mut retry = node.writeback_retry.lock();
                        if completion.failed.load(Ordering::Acquire) {
                            if retry.delay == Duration::from_millis(20) {
                                warn!("write-back failed; retrying retained host copies");
                            }
                            retry.at = Instant::now() + retry.delay;
                            retry.delay = (retry.delay * 2).min(Duration::from_secs(1));
                        } else if retry.at <= Instant::now() {
                            if retry.delay != Duration::from_millis(20) { info!("write-back recovered"); }
                            retry.delay = Duration::from_millis(20);
                        }
                        drop(retry);
                        completion.permit.lock().take();
                    }
                    node.changed.notify_all();
                }));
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
                    if f.created() {
                        return Ok((Vec::new(), vec![0; n]));
                    }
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

    pub(crate) fn test_config(path: &std::path::Path) -> NodeConfig {
        NodeConfig {
            fingerprint: 42,
            data_len: 2 * PAGE - kvpool_core::header::HEADER_BYTES - 17,
            slot_bytes: 2 * PAGE,
            host_slots: 2,
            disks: vec![DiskSpec { path: path.join("slots.bin"), slots: 4, weight: 1 }],
            concurrency: Concurrency { io_rings_per_device: 2, io_queue_depth: 2, writeback_batch_blocks: 4, ..Concurrency::default() },
            evict_batch: 1,
            verify_crc: true,
            prezero: false,
            prefault_host: true,
            rails_at_start: true,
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
    fn writeback_pipeline_is_bounded_and_refills_after_device_completion() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = test_config(dir.path());
        cfg.host_slots = 8;
        cfg.disks[0].slots = 16;
        cfg.concurrency.io_rings_per_device = 1;
        cfg.concurrency.writeback_batch_blocks = 1;
        cfg.concurrency.writeback_inflight_batches = 4;
        let node = Node::open(cfg).unwrap();
        let (started, blocked) = crossbeam_channel::bounded(1);
        let (release, released) = crossbeam_channel::bounded(1);
        unsafe {
            node.devices[0].submit_part(vec![], true, Box::new(move |_| {
                started.send(()).unwrap();
                released.recv_timeout(Duration::from_secs(5)).unwrap();
            }));
        }
        blocked.recv_timeout(Duration::from_secs(5)).unwrap();
        let keys: Vec<_> = (1..=8).map(BlockKey).collect();
        node.store(7, &keys.iter().map(|&k| (k, BlockKey::NONE)).collect::<Vec<_>>());
        node.commit(7, &keys, true);
        let deadline = Instant::now() + Duration::from_secs(5);
        while node.stats().writeback_inflight_batches < 4 {
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert_eq!(node.stats().writeback_batches_peak, 4);
        assert_eq!(node.stats().written_back_blocks, 0);
        release.send(()).unwrap();
        wait_written_back(&node, 8);
        assert_eq!(node.stats().writeback_failures, 0);
        assert!(node.stats().writeback_batches_peak <= 4);
    }

    #[test]
    fn exhausted_fill_budget_keeps_disk_hits_retryable_and_releases_after_io() {
        let dir = tempfile::tempdir().unwrap();
        let node = test_node(dir.path());
        let keys: Vec<_> = (1..=3).map(BlockKey).collect();
        for (i, &key) in keys.iter().enumerate() {
            node.store(7, &[(key, BlockKey::NONE)]);
            node.commit(7, &[key], true);
            wait_written_back(&node, i as u64 + 1);
        }
        let all = node.fills.try_acquire(node.fills.limit).unwrap();
        assert_eq!(node.lookup(&keys[..1]).0, 1);
        assert_eq!(node.acquire(8, &keys[..1]), (vec![SLOT_BUSY], 0));
        assert!(!node.session_has_pins(8));
        drop(all);
        assert_ne!(node.acquire(8, &keys[..1]).0[0], SLOT_GONE);
        assert_eq!(node.wait_ready(&keys[..1], Duration::from_secs(5)), 1);
        assert!(node.poll(8, &keys[..1]).0[0] >= 0);
        node.release(8, &keys[..1]);
        let deadline = Instant::now() + Duration::from_secs(5);
        while node.fills.used() != 0 {
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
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
        assert_eq!(n.poll(8, &[key]), (vec![SLOT_GONE], 0), "an unpinned block is not pending for another session");
        let mut buf = AlignedBuf::new(n.cfg.slot_bytes);
        unsafe { n.devices[0].file.read(0, &[SlotIo::whole(0, buf.as_ptr(), n.cfg.slot_bytes)]) }.unwrap();
        let disk = SlotHeader::decode(buf.as_slice(), 42).unwrap();
        assert!(disk.data_matches(buf.as_slice()));
        assert_eq!(&buf.as_slice()[..n.cfg.data_len], &expected[..n.cfg.data_len]);
        buf.as_mut_slice()[n.cfg.data_len - 1] ^= 1;
        assert!(!disk.data_matches(buf.as_slice()));
    }

    fn wait_written_back(n: &Node, blocks: u64) {
        let mut idx = n.index.lock();
        let deadline = Instant::now() + Duration::from_secs(5);
        while n.counters.written_back.load(Ordering::Relaxed) < blocks {
            assert!(!n.changed.wait_until(&mut idx, deadline).timed_out(), "write-back did not finish");
        }
    }

    #[test]
    fn gather_promotes_disk_only_blocks_without_pinning_them_for_anyone() {
        let dir = tempfile::tempdir().unwrap();
        let n = test_node(dir.path());
        let keys: Vec<BlockKey> = (1..=3).map(BlockKey).collect();
        // Two host slots: storing the third block evicts the first, which
        // stays on disk only.
        for (i, &k) in keys.iter().enumerate() {
            n.store(7, &[(k, BlockKey::NONE)]);
            n.commit(7, &[k], true);
            wait_written_back(&n, i as u64 + 1);
        }
        assert_eq!(n.index.lock().lookup(&keys[..1]).host_hits, 0, "the first block was evicted from host");

        let next_session = n.new_session() + 1;
        assert_eq!(n.gather(&keys[..1], &[BlockKey::NONE], &[]).unwrap(), (1, 0));
        assert_eq!(n.lookup(&keys[..1]).0, 1, "a promotion in flight counts as a hit");
        assert_eq!(n.wait_ready(&keys[..1], Duration::from_secs(5)), 1);
        assert!(!n.session_has_pins(next_session), "gather keeps no pins of its own");
        assert!(!n.session_has_pins(DAEMON), "the finished promotion released its daemon pin");
        // The replica's acquire finds the block ready; a repeated gather does nothing.
        assert_eq!(n.acquire(8, &keys[..1]).1, 1);
        assert_eq!(n.gather(&keys[..1], &[BlockKey::NONE], &[]).unwrap(), (0, 0));
        n.release(8, &keys[..1]);
        // The promotion's counter is bumped right after it publishes the block.
        let deadline = Instant::now() + Duration::from_secs(5);
        while n.counters.promoted.load(Ordering::Relaxed) < 1 {
            assert!(Instant::now() < deadline, "promotion was not counted");
            std::thread::yield_now();
        }
        let Reply::NodeStats { promoted_bytes, rdma_rx_bytes, .. } = n.node_stats() else { unreachable!() };
        assert_eq!((promoted_bytes, rdma_rx_bytes), (n.cfg.slot_bytes as u64, 0));

        assert!(n.gather(&keys[..1], &[], &[]).is_err(), "parents must match keys");
        assert!(n.gather(&keys[..1], &[BlockKey::NONE], &[("127.0.0.1:1".into(), 0, 1)]).is_err(), "unconfigured peer");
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
        // Recovery opens an existing file; a newly allocated handle may skip its empty scan.
        drop(file);
        let reopened = SlotFile::open(&dir.path().join("slots.bin"), PAGE, 3, 1, 2, false).unwrap();
        let (found, gens) = scan(&[reopened], 42, 32).unwrap();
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
