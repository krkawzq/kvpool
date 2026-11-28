//! Network plane (package C2): RDMA rails with the host pool registered once
//! per rail, peer metadata loaded once per connection and pooled descriptor
//! lists, striped pulls with source read leases and post-read verification,
//! failure isolation per key/run, rail and peer, and the peer request
//! handlers.
//!
//! Components, all started by [`start`]:
//!
//! - [`rails`]: one worker per RDMA device ([`nixl`] with the `nixl`
//!   feature, [`loopback`] for in-process tests);
//! - [`peer`]: the source side of pulls (`net_hello`, `peer_acquire`,
//!   `peer_release`, lease TTLs);
//! - [`pull`]: the puller (admission, fills, striped reads, verification);
//! - [`crate::dir`]: the directory of peers' blocks and peer health;
//! - [`crate::publish`]: this node's subscription streams.
//!
//! Rail names in [`NetConfig::rails`]: `loopback...` selects the in-process
//! backend; anything else is a UCX device for NIXL (`ucx` lets UCX pick,
//! e.g. TCP on hosts without RDMA NICs; `mlx5_N` pins one NIC) and needs
//! the `nixl` feature.
//!
//! The node starts the plane with [`start_plane`] and keeps the concrete
//! [`NetPlane`] for its labelled metrics ([`NetPlane::metrics`], exported
//! on `/metrics` and in the stats reply); [`start`] is the same plane behind
//! the `RemotePlane` interface only.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

#[cfg(feature = "nixl")]
use anyhow::Context;
use parking_lot::{Condvar, Mutex};

use kvpool_core::{BlockKey, SessionId};
use kvpool_proto::peer::RailInfo;
use kvpool_proto::stream::{Resync, Subscribe};
use kvpool_proto::{DaemonRequest, DaemonResponse, WireError};

use crate::dir::{Directory, PeerHealth};
use crate::iface::{LocalPool, NetStats, PullRequest, PullStarted, RemotePlane, RemoteRun, StreamSink, SubscriptionId};
use crate::publish::{Publisher, RESET_REASONS};

pub(crate) mod conn;
pub mod loopback;
pub mod nixl;
pub mod peer;
pub mod pull;
pub mod rails;
pub(crate) mod stats;
#[cfg(test)]
mod tests;

#[derive(Clone, Debug)]
pub struct NetConfig {
    /// UCX devices, one rail each; empty disables RDMA.
    pub rails: Vec<String>,
    /// Peer daemons' peer ports (`host:port`).
    pub peers: Vec<String>,
    /// Control connections per peer for pulls.
    pub peer_connections: usize,
    /// Outstanding RDMA requests per rail.
    pub queue_depth: usize,
    /// TTL requested by pulls and the maximum TTL granted by this source.
    pub read_lease_ttl_ms: u32,
    /// Peer back-off after transport failures: initial and cap.
    pub peer_backoff_ms: (u32, u32),
    /// Frames queued on a subscriber's connection before its deltas stop
    /// and its shards are reset once it drains.
    pub subscriber_backlog: usize,
    /// Fraction of pulls recorded under `kvpool::trace`; 0 disables.
    pub trace_sample: f64,
    /// How long a pull keeps acquiring the keys its source reports as
    /// promoting from disk (`PeerGrant.promoting`), from the job's start.
    pub fill_deadline_ms: u32,
    /// Maximum wait for explicit rail teardown. Zero skips the wait.
    pub dereg_timeout_ms: u32,
}

impl Default for NetConfig {
    fn default() -> Self {
        Self {
            rails: Vec::new(),
            peers: Vec::new(),
            peer_connections: 0,
            queue_depth: 0,
            read_lease_ttl_ms: 0,
            peer_backoff_ms: (0, 0),
            subscriber_backlog: 0,
            trace_sample: 0.0,
            fill_deadline_ms: 0,
            dereg_timeout_ms: DEFAULT_DEREG_TIMEOUT_MS,
        }
    }
}

pub(crate) const DEFAULT_DEREG_TIMEOUT_MS: u32 = 600_000;
/// Zero fields of a `NetConfig` take these values.
const DEFAULT_PEER_CONNECTIONS: usize = 4;
const DEFAULT_QUEUE_DEPTH: usize = 64;
const DEFAULT_LEASE_TTL_MS: u32 = 5_000;
const DEFAULT_BACKOFF_MS: (u32, u32) = (100, 5_000);
const DEFAULT_SUBSCRIBER_BACKLOG: usize = 4_096;
const DEFAULT_FILL_DEADLINE_MS: u32 = 2_000;
/// Upper bound of a read lease the source grants.
const MAX_LEASE_TTL_MS: u32 = 60_000;

fn normalized(mut cfg: NetConfig) -> NetConfig {
    if cfg.peer_connections == 0 {
        cfg.peer_connections = DEFAULT_PEER_CONNECTIONS;
    }
    if cfg.queue_depth == 0 {
        cfg.queue_depth = DEFAULT_QUEUE_DEPTH;
    }
    if cfg.read_lease_ttl_ms == 0 {
        cfg.read_lease_ttl_ms = DEFAULT_LEASE_TTL_MS;
    }
    if cfg.peer_backoff_ms.0 == 0 {
        cfg.peer_backoff_ms.0 = DEFAULT_BACKOFF_MS.0;
    }
    if cfg.peer_backoff_ms.1 < cfg.peer_backoff_ms.0 {
        cfg.peer_backoff_ms.1 = DEFAULT_BACKOFF_MS.1.max(cfg.peer_backoff_ms.0);
    }
    if cfg.subscriber_backlog == 0 {
        cfg.subscriber_backlog = DEFAULT_SUBSCRIBER_BACKLOG;
    }
    if cfg.fill_deadline_ms == 0 {
        cfg.fill_deadline_ms = DEFAULT_FILL_DEADLINE_MS;
    }
    cfg
}

/// Starts the network plane over `local`. Called once by C1's `Node`.
pub fn start(local: Arc<dyn LocalPool>, cfg: NetConfig) -> anyhow::Result<Arc<dyn RemotePlane>> {
    let plane: Arc<dyn RemotePlane> = start_plane(local, cfg)?;
    Ok(plane)
}

/// Joins a worker unless the caller is that worker (the last reference to
/// a component can be dropped on one of its own threads).
pub(crate) fn join(h: std::thread::JoinHandle<()>) {
    if h.thread().id() != std::thread::current().id() {
        let _ = h.join();
    }
}

/// [`start`], returning the concrete plane (for [`NetPlane::metrics`]).
pub fn start_plane(local: Arc<dyn LocalPool>, cfg: NetConfig) -> anyhow::Result<Arc<NetPlane>> {
    let cfg = normalized(cfg);
    let node = local.node_name().to_string();
    let mut backends = backends(&local, &cfg.rails);
    register(&local, &mut backends);
    let mut rail_info = Vec::with_capacity(backends.len());
    for (i, rail) in backends.iter_mut().enumerate() {
        let metadata = if rail.dead {
            Vec::new()
        } else {
            match rail.backend.metadata() {
                Ok(m) => m,
                Err(e) => {
                    tracing::warn!(rail = rail.backend.device(), index = i, error = %format!("{e:#}"), "rail has no metadata; it stays down");
                    rail.dead = true;
                    Vec::new()
                }
            }
        };
        rail_info.push(RailInfo { device: rail.backend.device().to_string(), metadata });
    }
    let rails = Arc::new(rails::RailSet::start(backends, cfg.queue_depth)?);
    if rails.len() != 0 && rails.up_count() == 0 {
        anyhow::bail!("no RDMA rail of {:?} came up", cfg.rails);
    }
    let counters = Arc::new(stats::NetCounters::default());
    let health = Arc::new(PeerHealth::new(cfg.peer_backoff_ms.0, cfg.peer_backoff_ms.1));
    let source = peer::Source::new(local.clone(), rail_info, counters.clone(), cfg.read_lease_ttl_ms.min(MAX_LEASE_TTL_MS));
    let workers = (cfg.peer_connections * cfg.peers.len().max(1)).clamp(2, 64);
    let settings = pull::PullSettings {
        node: node.clone(),
        conns_per_peer: cfg.peer_connections,
        lease_ttl_ms: cfg.read_lease_ttl_ms,
        workers,
        queue_jobs: workers * 8,
        rail_backoff_ms: cfg.peer_backoff_ms,
        fill_deadline_ms: cfg.fill_deadline_ms,
        trace_every: crate::config::sample_every(cfg.trace_sample),
    };
    let puller = match pull::Puller::start(local.clone(), rails.clone(), health.clone(), counters.clone(), settings) {
        Ok(puller) => puller,
        Err(e) => {
            rails.shutdown(None);
            return Err(e);
        }
    };
    let dir = Directory::new(&node, &cfg.peers, health.clone());
    let plane = Arc::new_cyclic(|weak: &Weak<NetPlane>| {
        let w = weak.clone();
        let publisher = Publisher::new(local.clone(), cfg.subscriber_backlog, Box::new(move || w.upgrade().map(|p| p.net_stats()).unwrap_or_default()));
        NetPlane {
            local: local.clone(),
            rails,
            source,
            puller,
            dir,
            publisher,
            counters,
            dereg_timeout: Duration::from_millis(cfg.dereg_timeout_ms.into()),
            draining: AtomicBool::new(false),
            stopped: AtomicBool::new(false),
            maint: (Mutex::new(()), Condvar::new()),
            maint_thread: Mutex::new(None),
        }
    });
    plane.publisher.start()?;
    plane.dir.start()?;
    let weak = Arc::downgrade(&plane);
    let h = std::thread::Builder::new().name("kvpool-net-maint".into()).spawn(move || maintenance(weak))?;
    *plane.maint_thread.lock() = Some(h);
    tracing::info!(node, rails = plane.rails.len(), peers = cfg.peers.len(), "network plane started");
    Ok(plane)
}

/// One backend per configured rail, with whether it failed to open. A rail
/// that cannot be opened is logged and left down (a [`rails::DeadRail`]);
/// the daemon runs on the others.
fn backends(local: &Arc<dyn LocalPool>, names: &[String]) -> Vec<rails::RailRegistration> {
    let mut out = Vec::with_capacity(names.len());
    for (i, dev) in names.iter().enumerate() {
        match open_rail(local, i, dev) {
            Ok(backend) => out.push(rails::RailRegistration::new(backend, local.clone(), false)),
            Err(e) => {
                tracing::warn!(rail = dev.as_str(), index = i, error = %format!("{e:#}"), "rail did not come up; it stays down");
                out.push(rails::RailRegistration::new(Box::new(rails::DeadRail { device: dev.clone() }), local.clone(), true));
            }
        }
    }
    out
}

fn open_rail(local: &Arc<dyn LocalPool>, i: usize, dev: &str) -> anyhow::Result<Box<dyn rails::RailBackend>> {
    let node = local.node_name();
    if dev.starts_with("loopback") {
        anyhow::ensure!(!loopback::faults(node, i).fail_init.load(Ordering::Relaxed), "injected device failure");
        return Ok(Box::new(loopback::Loopback::with_pool(node, i, dev, Some(local.clone()))));
    }
    #[cfg(feature = "nixl")]
    {
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let name = format!("{node}-{}-{stamp}-r{i}", std::process::id());
        Ok(Box::new(nixl::NixlRail::new(&name, dev).with_context(|| format!("NIXL agent on {dev}"))?))
    }
    #[cfg(not(feature = "nixl"))]
    anyhow::bail!("rail {dev} needs kvpool-node built with the `nixl` feature")
}

/// Registers every host segment on every rail that came up, rails in
/// parallel (pinning a large pool per NIC takes seconds). A rail whose
/// registration fails is left down.
fn register(local: &Arc<dyn LocalPool>, backends: &mut [rails::RailRegistration]) {
    if backends.iter().all(|r| r.dead) {
        return;
    }
    let segments = local.host_segments();
    let t = Instant::now();
    let results: Vec<_> = std::thread::scope(|s| {
        let handles: Vec<_> = backends
            .iter_mut()
            .enumerate()
            .map(|(i, rail)| {
                if rail.dead {
                    return Ok(None);
                }
                let segments = &segments;
                std::thread::Builder::new().name(format!("kvpool-register-{i}")).spawn_scoped(s, move || rail.register(segments)).map(Some)
            })
            .collect();
        handles.into_iter().map(|h| match h? {
            Some(h) => h.join().unwrap_or_else(|_| Err(anyhow::anyhow!("rail registration panicked"))),
            None => Ok(()),
        }).collect()
    });
    for (i, (rail, result)) in backends.iter_mut().zip(results).enumerate() {
        if let Err(e) = result {
            tracing::warn!(rail = rail.backend.device(), index = i, error = %format!("{e:#}"), "rail registration failed; it stays down");
            rail.dead = true;
        }
    }
    tracing::info!(rails = backends.iter().filter(|r| !r.dead).count(), segments = segments.len(), secs = t.elapsed().as_secs_f64(), "host pool registered on the rails");
}

fn maintenance(plane: Weak<NetPlane>) {
    loop {
        let Some(p) = plane.upgrade() else { return };
        if p.stopped.load(Ordering::Acquire) {
            return;
        }
        p.source.sweep();
        let mut g = p.maint.0.lock();
        if !p.stopped.load(Ordering::Acquire) {
            p.maint.1.wait_for(&mut g, Duration::from_millis(100));
        }
    }
}

/// The running network plane.
pub struct NetPlane {
    local: Arc<dyn LocalPool>,
    rails: Arc<rails::RailSet>,
    source: peer::Source,
    puller: Arc<pull::Puller>,
    dir: Arc<Directory>,
    publisher: Arc<Publisher>,
    counters: Arc<stats::NetCounters>,
    dereg_timeout: Duration,
    draining: AtomicBool,
    stopped: AtomicBool,
    maint: (Mutex<()>, Condvar),
    maint_thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl NetPlane {
    fn rails_up(&self) -> Vec<bool> {
        let links: Vec<_> = self.puller.links().into_iter().filter(|l| l.info().is_some()).collect();
        self.rails.iter().map(|r| r.up() && (links.is_empty() || links.iter().any(|l| !l.rail_disabled(r.index)))).collect()
    }

    /// Peer addresses known to the plane: configured ones and any a pull
    /// was asked to use, with whether each is usable.
    fn peers_up(&self) -> Vec<(String, bool)> {
        let mut out: Vec<(String, bool)> = Vec::new();
        let health = self.dir.health();
        for (addr, _, active, _) in self.dir.peers() {
            let linked = self.puller.links().iter().any(|l| l.addr == addr && l.info().is_some());
            out.push((addr.clone(), health.usable(&addr) && (active || linked)));
        }
        for l in self.puller.links() {
            if !out.iter().any(|(a, _)| *a == l.addr) {
                out.push((l.addr.clone(), health.usable(&l.addr) && l.info().is_some()));
            }
        }
        out
    }

    /// Every network-plane metric under its registry name
    /// (`docs/metrics.md`); labels besides `node` are in the name.
    pub fn metrics(&self) -> Vec<(String, f64)> {
        let mut out = Vec::new();
        self.counters.export(&mut out);
        for (r, up) in self.rails.iter().zip(self.rails_up()) {
            let labels = format!("index=\"{}\",rail=\"{}\"", r.index, r.device());
            out.push((stats::with_labels("kvpool_daemon_rail_up", &labels), up as u8 as f64));
            r.export_registration_metrics(&labels, &mut out);
        }
        let health = self.dir.health();
        for (addr, up) in self.peers_up() {
            out.push((format!("kvpool_daemon_peer_up{{peer=\"{addr}\"}}"), up as u8 as f64));
            out.push((format!("kvpool_daemon_peer_backoff_seconds{{peer=\"{addr}\"}}"), health.backoff(&addr).as_secs_f64()));
        }
        for l in self.puller.links() {
            let labels = format!("peer=\"{}\"", l.addr);
            out.push((format!("kvpool_daemon_rdma_pull_bytes_total{{{labels}}}"), l.bytes.load(Ordering::Relaxed) as f64));
            l.pull_seconds.export("kvpool_daemon_rdma_pull_seconds", &labels, &mut out);
        }
        for (addr, _, _, resyncs) in self.dir.peers() {
            out.push((format!("kvpool_daemon_dir_resyncs_total{{peer=\"{addr}\"}}"), resyncs as f64));
        }
        let ps = &self.publisher.stats;
        out.push(("kvpool_daemon_dir_flips_total".into(), ps.flips.load(Ordering::Relaxed) as f64));
        out.push(("kvpool_daemon_dir_subscribers".into(), self.publisher.subscribers() as f64));
        for (i, reason) in RESET_REASONS.iter().enumerate() {
            out.push((format!("kvpool_daemon_dir_resets_total{{reason=\"{reason}\"}}"), ps.resets[i].load(Ordering::Relaxed) as f64));
        }
        if let Some(h) = &ps.snapshot_lock {
            h.export("kvpool_daemon_dir_snapshot_lock_seconds", "", &mut out);
        }
        out.push(("kvpool_daemon_directory_entries".into(), self.dir.entries() as f64));
        out.push(("kvpool_daemon_peer_read_leases".into(), self.source.live_leases() as f64));
        out
    }

    /// The directory of peers' blocks.
    pub fn directory(&self) -> &Arc<Directory> {
        &self.dir
    }
}

impl RemotePlane for NetPlane {
    fn locate(&self, keys: &[BlockKey], from: usize) -> Option<RemoteRun> {
        if self.rails.up_count() == 0 {
            return None;
        }
        self.dir.locate(keys, from)
    }

    fn start_pull(&self, req: PullRequest) -> Result<PullStarted, WireError> {
        if self.draining.load(Ordering::Acquire) {
            return Ok(PullStarted::default());
        }
        self.puller.start_pull(req)
    }

    fn handle_peer(&self, session: SessionId, req: DaemonRequest) -> DaemonResponse {
        self.source.handle(session, req)
    }

    fn subscribe(&self, session: SessionId, sub: Subscribe, sink: Arc<dyn StreamSink>) -> Result<SubscriptionId, WireError> {
        self.publisher.subscribe(session, sub, sink)
    }

    fn resync(&self, id: SubscriptionId, req: Resync) -> Result<(), WireError> {
        self.publisher.resync(id, req.shard)
    }

    fn unsubscribe(&self, id: SubscriptionId) {
        self.publisher.unsubscribe(id)
    }

    fn close_session(&self, session: SessionId) {
        self.source.close_session(session);
        self.publisher.close_session(session);
    }

    fn net_stats(&self) -> NetStats {
        let rails_up = self.rails_up();
        let peers = self.peers_up();
        NetStats {
            pull: self.counters.pull_stat(),
            granted_bytes: self.counters.granted_bytes.load(Ordering::Relaxed),
            read_bytes: self.counters.read_bytes.load(Ordering::Relaxed),
            rails_up: rails_up.iter().filter(|&&u| u).count() as u32,
            rails_total: self.rails.len() as u32,
            peers_up: peers.iter().filter(|p| p.1).count() as u32,
            peers_total: peers.len() as u32,
            directory_entries: self.dir.entries(),
        }
    }

    fn shutdown(&self) {
        self.shutdown_with_status();
    }

    fn begin_draining(&self) {
        self.source.stop_granting();
        self.draining.store(true, Ordering::Release);
    }

    fn wait_peer_reads(&self) {
        self.source.wait_peer_reads();
    }

    fn shutdown_with_status(&self) -> usize {
        if self.stopped.swap(true, Ordering::AcqRel) {
            return 0;
        }
        self.begin_draining();
        self.wait_peer_reads();
        {
            let _g = self.maint.0.lock();
            self.maint.1.notify_all();
        }
        if let Some(h) = self.maint_thread.lock().take() {
            join(h);
        }
        self.dir.shutdown();
        self.publisher.shutdown();
        self.puller.shutdown();
        let remaining = self.rails.shutdown(Some(self.dereg_timeout));
        tracing::info!(node = self.local.node_name(), "network plane stopped");
        remaining
    }
}

impl Drop for NetPlane {
    fn drop(&mut self) {
        self.shutdown();
    }
}
