//! Daemon configuration: schema, slot classes, NUMA partitions, disks,
//! write-back policy, limits, listen addresses and the network-plane config
//! (package C1).
//!
//! Slot classes are derived from the schema: every cacheable group's
//! `bytes_per_block` is a class's data size, and groups with the same data
//! size share a class. Host and disk capacity are split so that every group
//! gets the same number of slots (a chain stores one block per group at
//! every position), and each class's host slots are split over the NUMA
//! nodes by weight.

use std::path::PathBuf;

use anyhow::{bail, ensure, Context, Result};
use clap::{Parser, ValueEnum};
use kvpool_core::header::slot_bytes_for;
use kvpool_core::index::HostPartition;
use kvpool_core::{ClassId, IndexConfig, Schema};
use kvpool_proto::hello::Limits;

use crate::net::{NetConfig, DEFAULT_DEREG_TIMEOUT_MS};

/// Huge page policy of the host pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HugeTlb {
    /// 4 KiB pages (transparent huge pages where the kernel allows them).
    Off,
    /// `MFD_HUGETLB` with the largest configured size that has enough free
    /// pages for the whole pool, else 4 KiB pages.
    Auto,
    /// `MFD_HUGETLB` with this page size; startup fails without free pages.
    Size(usize),
}

impl std::str::FromStr for HugeTlb {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "off" => Ok(HugeTlb::Off),
            "auto" => Ok(HugeTlb::Auto),
            "2m" | "2M" => Ok(HugeTlb::Size(2 << 20)),
            "1g" | "1G" => Ok(HugeTlb::Size(1 << 30)),
            _ => Err(format!("hugetlb must be off, auto, 2m or 1g, not {s:?}")),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum NumaPolicy {
    #[default]
    Bind,
    Preferred,
}

#[derive(Clone, Debug)]
pub struct HostConfig {
    /// Host pool bytes over all classes and NUMA nodes.
    pub bytes: u64,
    /// `(numa node, weight)`; slots are split in this ratio.
    pub numa: Vec<(u16, u32)>,
    pub hugetlb: HugeTlb,
    /// Touch every page at startup instead of at the first populating worker.
    pub prefault: bool,
    /// Apply a NUMA memory policy to each host partition.
    pub mbind: bool,
    pub numa_policy: NumaPolicy,
}

impl HostConfig {
    pub(crate) fn memory_policy(&self) -> Option<NumaPolicy> {
        self.mbind.then_some(self.numa_policy)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum AdmissionMode {
    #[default]
    Enforce,
    Warn,
    Off,
}

#[derive(Clone, Copy, Debug)]
pub struct AdmissionConfig {
    pub mode: AdmissionMode,
    pub host_reserve_bytes: u64,
    pub pin_overhead_permille: u32,
}

impl Default for AdmissionConfig {
    fn default() -> Self {
        Self { mode: AdmissionMode::Enforce, host_reserve_bytes: 32 << 30, pin_overhead_permille: 4 }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DiskSpec {
    /// Directory holding this device's slot files (one per class).
    pub dir: PathBuf,
    pub bytes: u64,
    /// Relative read bandwidth.
    pub weight: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct IoConfig {
    pub rings_per_device: usize,
    pub queue_depth: usize,
    /// Consecutive read jobs a ring serves before it takes a queued write.
    pub read_burst: usize,
    /// Register host segments as io_uring fixed buffers once the host pool
    /// is populated.
    pub fixed_buffers: bool,
    /// Largest host pool registered as fixed buffers. The kernel keeps a
    /// descriptor per 4 KiB page of every registration, for every ring, so
    /// larger pools use plain O_DIRECT transfers.
    pub fixed_buffer_max_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct WritebackConfig {
    /// A block read at least this often is written back.
    pub min_hits: u32,
    /// A block this deep in its chain is written back.
    pub min_chain_blocks: u32,
    /// Above this host usage every candidate is written back.
    pub pressure_watermark: f32,
    pub batch_blocks: usize,
    pub inflight_batches: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct PromoteConfig {
    /// Promotions (blocks) in flight; beyond it promotions are refused.
    pub inflight_blocks: usize,
    /// Below this host usage every promotion is admitted.
    pub free_watermark: f32,
    /// Above `free_watermark`, a block needs this many recent requests.
    pub min_frequency: u8,
    /// Frequency sketch width (counters per row).
    pub sketch_width: usize,
}

pub struct NodeConfig {
    pub node_name: String,
    pub schema: kvpool_core::Schema,
    /// Watermarks, TTL bound and flip backlog; classes are filled in from
    /// the schema and the capacity settings at startup.
    pub index: kvpool_core::IndexConfig,
    pub socket: std::path::PathBuf,
    /// TCP port for peers, routers and tools; empty disables it.
    pub peer_listen: String,
    /// Prometheus `/metrics`; empty disables it.
    pub metrics_listen: String,
    pub net: NetConfig,
    pub host: HostConfig,
    pub admission: AdmissionConfig,
    pub disks: Vec<DiskSpec>,
    pub io: IoConfig,
    pub writeback: WritebackConfig,
    pub promote: PromoteConfig,
    pub limits: Limits,
    /// Remote fill budget in blocks (`LocalPool::admit_fill`).
    pub fill_inflight_blocks: usize,
    /// Check data checksums of recovered disk blocks on first promotion.
    pub verify_recovered: bool,
    /// A `query_ready` is sent at the latest this long after the query.
    pub query_notify_timeout_ms: u32,
    /// Hosts besides the configured peers that may use the TCP port.
    pub trusted_hosts: Vec<String>,
    pub allow_any_host: bool,
    /// Threads serving non-batch requests.
    pub server_threads: usize,
    /// Fraction of promotions and pulls recorded under `kvpool::trace`.
    pub trace_sample: f64,
    /// On SIGTERM, how long in-flight write-backs, promotions and pulls may
    /// take to finish before the daemon exits anyway.
    pub shutdown_timeout_ms: u32,
}

/// One event in this many is sampled for a rate in [0, 1]; 0 disables.
pub fn sample_every(rate: f64) -> u64 {
    if rate.is_finite() && rate > 0.0 {
        (1.0 / rate.min(1.0)).round() as u64
    } else {
        0
    }
}

impl NodeConfig {
    pub fn from_args() -> anyhow::Result<Self> {
        Args::parse().into_config()
    }

    /// A small single-class configuration for tests and tools.
    pub fn for_schema(schema: Schema, socket: PathBuf, host_bytes: u64) -> Self {
        NodeConfig {
            node_name: "node".into(),
            schema,
            index: IndexConfig::default(),
            socket,
            peer_listen: String::new(),
            metrics_listen: String::new(),
            net: NetConfig::default(),
            host: HostConfig { bytes: host_bytes, numa: vec![(0, 1)], hugetlb: HugeTlb::Off, prefault: false, mbind: false, numa_policy: NumaPolicy::Bind },
            admission: AdmissionConfig { mode: AdmissionMode::Off, ..AdmissionConfig::default() },
            disks: Vec::new(),
            io: IoConfig { rings_per_device: 2, queue_depth: 64, read_burst: 16, fixed_buffers: true, fixed_buffer_max_bytes: 64 << 30 },
            writeback: WritebackConfig { min_hits: 1, min_chain_blocks: 8, pressure_watermark: 0.75, batch_blocks: 256, inflight_batches: 4 },
            promote: PromoteConfig { inflight_blocks: 8192, free_watermark: 0.80, min_frequency: 2, sketch_width: 1 << 16 },
            limits: Limits::default(),
            fill_inflight_blocks: 1 << 16,
            verify_recovered: true,
            query_notify_timeout_ms: 10_000,
            trusted_hosts: Vec::new(),
            allow_any_host: false,
            server_threads: 4,
            trace_sample: 0.01,
            shutdown_timeout_ms: 10_000,
        }
    }

    pub fn validate(&self) -> Result<()> {
        self.schema.validate().map_err(|e| anyhow::anyhow!("{e}"))?;
        ensure!(!self.node_name.is_empty(), "node name must not be empty");
        ensure!(self.host.bytes > 0, "host pool size must be positive");
        ensure!(!self.host.numa.is_empty() && self.host.numa.iter().all(|n| n.1 > 0), "every NUMA node needs a positive weight");
        ensure!(self.disks.len() <= u8::MAX as usize, "at most 255 disks");
        ensure!(self.disks.iter().all(|d| d.weight > 0 && d.bytes > 0), "disks need a positive size and weight");
        ensure!(self.io.rings_per_device > 0 && self.io.queue_depth > 0 && self.io.queue_depth <= 4096, "invalid I/O ring settings");
        ensure!(self.io.read_burst > 0, "read burst must be positive");
        let wb = &self.writeback;
        ensure!(wb.batch_blocks > 0 && wb.inflight_batches > 0, "write-back batches must be positive");
        ensure!((0.0..=1.0).contains(&wb.pressure_watermark), "pressure watermark must be in [0, 1]");
        ensure!((0.0..=1.0).contains(&self.promote.free_watermark), "promotion watermark must be in [0, 1]");
        ensure!(self.promote.inflight_blocks > 0 && self.promote.sketch_width >= 64, "invalid promotion settings");
        ensure!(self.fill_inflight_blocks > 0, "fill budget must be positive");
        ensure!(self.limits.max_inflight > 0 && self.limits.max_batch_ops > 0 && self.limits.max_keys_per_op > 0, "limits must be positive");
        ensure!(self.index.low_watermark <= self.index.high_watermark, "low watermark above high watermark");
        ensure!((0.0..=1.0).contains(&self.trace_sample), "trace sample rate must be in [0, 1]");
        Ok(())
    }
}

/// One slot class as planned from the schema and the capacity settings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClassPlan {
    pub id: ClassId,
    pub data_bytes: u64,
    pub slot_bytes: u64,
    pub groups: Vec<u32>,
    pub host: Vec<HostPartition>,
    /// Slots on each configured disk, in disk order.
    pub disk_slots: Vec<u32>,
}

impl ClassPlan {
    pub fn host_slots(&self) -> u32 {
        self.host.iter().map(|p| p.nslots).sum()
    }
}

/// Plans the slot classes. Partition sizes are multiples of `align_slots`
/// (except where a partition is smaller than that), so segments can start
/// on huge page boundaries.
pub fn plan_classes(schema: &Schema, host: &HostConfig, disks: &[DiskSpec], align_slots: u32) -> Result<Vec<ClassPlan>> {
    let mut classes: Vec<ClassPlan> = Vec::new();
    for g in schema.groups.iter().filter(|g| g.cacheable) {
        ensure!(g.bytes_per_block <= u32::MAX as u64, "group {}: bytes_per_block exceeds a slot header's range", g.id);
        match classes.iter_mut().find(|c| c.data_bytes == g.bytes_per_block) {
            Some(c) => c.groups.push(g.id),
            None => {
                ensure!(classes.len() < u16::MAX as usize, "too many slot classes");
                classes.push(ClassPlan {
                    id: ClassId(classes.len() as u16),
                    data_bytes: g.bytes_per_block,
                    slot_bytes: slot_bytes_for(g.bytes_per_block as usize) as u64,
                    groups: vec![g.id],
                    host: Vec::new(),
                    disk_slots: Vec::new(),
                })
            }
        }
    }
    ensure!(!classes.is_empty(), "the schema has no cacheable group");
    // Bytes of one slot for every group: capacity / this = slots per group.
    let per_position: u64 = classes.iter().map(|c| c.slot_bytes * c.groups.len() as u64).sum();
    let per_group_host = host.bytes / per_position;
    ensure!(per_group_host >= 1, "host pool of {} bytes holds no slot", host.bytes);
    let weights: u64 = host.numa.iter().map(|n| n.1 as u64).sum();
    for c in &mut classes {
        let total = per_group_host.saturating_mul(c.groups.len() as u64);
        ensure!(total <= u32::MAX as u64, "class {}: more than u32::MAX host slots", c.id);
        let total = total as u32;
        let mut first = 0u32;
        for (i, &(numa, w)) in host.numa.iter().enumerate() {
            let n = if i + 1 == host.numa.len() {
                total - first
            } else {
                let share = (total as u64 * w as u64 / weights) as u32;
                let aligned = share / align_slots.max(1) * align_slots.max(1);
                if aligned == 0 {
                    share
                } else {
                    aligned
                }
            };
            if n > 0 {
                c.host.push(HostPartition { numa, first_slot: first, nslots: n });
            }
            first += n;
        }
        for d in disks {
            let n = (d.bytes / per_position).saturating_mul(c.groups.len() as u64);
            ensure!(n >= 1, "disk {} of {} bytes holds no slot of class {}", d.dir.display(), d.bytes, c.id);
            ensure!(n <= u32::MAX as u64, "disk {}: more than u32::MAX slots", d.dir.display());
            c.disk_slots.push(n as u32);
        }
    }
    Ok(classes)
}

/// NUMA nodes with memory, from sysfs; `[0]` when unknown.
pub fn numa_nodes() -> Vec<u16> {
    for f in ["/sys/devices/system/node/has_memory", "/sys/devices/system/node/online"] {
        if let Ok(s) = std::fs::read_to_string(f) {
            if let Some(v) = parse_cpu_list(s.trim()) {
                if !v.is_empty() {
                    return v;
                }
            }
        }
    }
    vec![0]
}

/// Parses a sysfs list such as `0-2,4`.
pub fn parse_cpu_list(s: &str) -> Option<Vec<u16>> {
    let mut out = Vec::new();
    for part in s.split(',').filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => {
                let (a, b): (u16, u16) = (a.parse().ok()?, b.parse().ok()?);
                out.extend(a..=b);
            }
            None => out.push(part.parse().ok()?),
        }
    }
    Some(out)
}

/// Command line of `kvpool-node`.
#[derive(Parser, Debug)]
#[command(name = "kvpool-node", version, about = "kvpool node daemon")]
pub struct Args {
    /// Unix socket for scheduler and worker sessions.
    #[arg(long)]
    pub socket: PathBuf,
    /// Schema JSON file (`kvpool_core::Schema`).
    #[arg(long)]
    pub schema: PathBuf,
    /// Node name; defaults to the short host name.
    #[arg(long)]
    pub node_name: Option<String>,
    /// Host pool size in GiB over all slot classes.
    #[arg(long)]
    pub host_gib: f64,
    /// NUMA nodes of the host pool as `NODE[:WEIGHT]`, comma separated;
    /// `auto` uses every node with memory, weight 1.
    #[arg(long, default_value = "auto")]
    pub numa: String,
    /// Memory policy for each host partition.
    #[arg(long, value_enum, default_value = "bind")]
    pub numa_policy: NumaPolicy,
    /// Do not bind host pages to their NUMA node.
    #[arg(long)]
    pub no_mbind: bool,
    /// Huge pages for the host pool: off, auto, 2m or 1g.
    #[arg(long, default_value = "auto")]
    pub hugetlb: HugeTlb,
    /// Allocate every host page at startup.
    #[arg(long)]
    pub prefault_host: bool,
    /// Check available host and cgroup memory before mapping the pool.
    #[arg(long, value_enum, default_value = "enforce")]
    pub admission: AdmissionMode,
    /// Memory to leave available for the host and other processes, in GiB.
    #[arg(long, default_value_t = 32.0)]
    pub host_reserve_gib: f64,
    /// Estimated host pin overhead per rail, in thousandths of the pool size.
    #[arg(long, default_value_t = 4)]
    pub pin_overhead_permille: u32,
    /// Slot file directory as `DIR:GIB[:WEIGHT]`; repeat per device.
    #[arg(long = "disk")]
    pub disks: Vec<String>,
    #[arg(long, default_value_t = 4)]
    pub io_rings: usize,
    #[arg(long, default_value_t = 64)]
    pub io_queue_depth: usize,
    #[arg(long, default_value_t = 16)]
    pub io_read_burst: usize,
    /// Do not register host memory as io_uring fixed buffers.
    #[arg(long)]
    pub no_fixed_buffers: bool,
    /// Register fixed buffers only for host pools up to this size.
    #[arg(long, default_value_t = 64.0)]
    pub fixed_buffer_max_gib: f64,
    /// Skip data checksums of recovered blocks (headers are always checked).
    #[arg(long)]
    pub no_verify_crc: bool,
    #[arg(long, default_value_t = 1)]
    pub writeback_min_hits: u32,
    #[arg(long, default_value_t = 8)]
    pub writeback_min_chain_blocks: u32,
    #[arg(long, default_value_t = 0.75)]
    pub writeback_pressure_watermark: f32,
    #[arg(long, default_value_t = 256)]
    pub writeback_batch: usize,
    #[arg(long, default_value_t = 4)]
    pub writeback_inflight: usize,
    #[arg(long, default_value_t = 8192)]
    pub promote_inflight: usize,
    #[arg(long, default_value_t = 0.80)]
    pub promote_free_watermark: f32,
    #[arg(long, default_value_t = 2)]
    pub promote_min_frequency: u8,
    #[arg(long, default_value_t = 65536)]
    pub fill_inflight_blocks: usize,
    #[arg(long, default_value_t = 0.90)]
    pub high_watermark: f32,
    #[arg(long, default_value_t = 0.85)]
    pub low_watermark: f32,
    #[arg(long, default_value_t = 0.8)]
    pub protected_fraction: f32,
    #[arg(long, default_value_t = 600_000)]
    pub max_ttl_ms: u32,
    #[arg(long, default_value_t = 65536)]
    pub flip_backlog: usize,
    /// How long the slots of a reservation abandoned without a commit (TTL
    /// expiry, session close) stay out of use, since a worker may still be
    /// copying into them; must exceed the longest store a worker may take.
    #[arg(long, default_value_t = 30_000)]
    pub quarantine_ms: u32,
    #[arg(long, default_value_t = 256)]
    pub max_inflight: u32,
    #[arg(long, default_value_t = 10_000)]
    pub query_notify_timeout_ms: u32,
    /// TCP address for peers, routers and tools (e.g. `0.0.0.0:7701`).
    #[arg(long)]
    pub peer_listen: Option<String>,
    /// Prometheus `/metrics` address (e.g. `0.0.0.0:9701`).
    #[arg(long)]
    pub metrics_listen: Option<String>,
    /// UCX devices, one RDMA rail each.
    #[arg(long, value_delimiter = ',')]
    pub rails: Vec<String>,
    /// Peer daemons' peer ports (`host:port`).
    #[arg(long, value_delimiter = ',')]
    pub peers: Vec<String>,
    /// Further hosts (routers, tools) allowed on the TCP port.
    #[arg(long, value_delimiter = ',')]
    pub trusted_hosts: Vec<String>,
    /// Accept TCP connections from any address.
    #[arg(long)]
    pub allow_any_host: bool,
    #[arg(long, default_value_t = 4)]
    pub peer_connections: usize,
    #[arg(long, default_value_t = 64)]
    pub rdma_queue_depth: usize,
    #[arg(long, default_value_t = 5_000)]
    pub read_lease_ttl_ms: u32,
    #[arg(long, default_value_t = 100)]
    pub peer_backoff_min_ms: u32,
    #[arg(long, default_value_t = 10_000)]
    pub peer_backoff_max_ms: u32,
    #[arg(long, default_value_t = 4096)]
    pub subscriber_backlog: usize,
    /// How long a pull keeps re-acquiring blocks its source is promoting
    /// from disk before they fail.
    #[arg(long, default_value_t = 2_000)]
    pub fill_deadline_ms: u32,
    #[arg(long, default_value_t = 8)]
    pub server_threads: usize,
    /// Fraction of pulls and promotions logged under the `kvpool::trace`
    /// target (as one JSON object per record); 0 disables.
    #[arg(long, default_value_t = 0.01)]
    pub trace_sample: f64,
    /// On SIGTERM or SIGINT, the longest wait for in-flight transfers.
    #[arg(long, default_value_t = 10_000)]
    pub shutdown_timeout_ms: u32,
    /// Maximum wait in milliseconds for rail teardown after transfers drain (0 skips the wait).
    #[arg(long, default_value_t = DEFAULT_DEREG_TIMEOUT_MS)]
    pub dereg_timeout_ms: u32,
}

fn gib(x: f64) -> Result<u64> {
    let b = x * (1u64 << 30) as f64;
    ensure!(b.is_finite() && b >= 1.0, "size {x} GiB is not positive");
    Ok(b as u64)
}

/// Parses `DIR:GIB[:WEIGHT]`.
pub fn parse_disk(s: &str) -> Result<DiskSpec> {
    // The directory may itself contain ':'; the numeric fields are the last ones.
    let parts: Vec<&str> = s.split(':').collect();
    let n = parts.len();
    let (dir, size, weight) = if n >= 3 && parts[n - 2].parse::<f64>().is_ok() && parts[n - 1].parse::<u32>().is_ok() {
        (parts[..n - 2].join(":"), parts[n - 2], parts[n - 1].parse::<u32>()?)
    } else if n >= 2 && parts[n - 1].parse::<f64>().is_ok() {
        (parts[..n - 1].join(":"), parts[n - 1], 1)
    } else {
        bail!("--disk expects DIR:GIB[:WEIGHT], got {s:?}");
    };
    ensure!(!dir.is_empty(), "--disk needs a directory");
    Ok(DiskSpec { dir: dir.into(), bytes: gib(size.parse().context("disk size")?)?, weight })
}

/// Parses `auto` or `NODE[:WEIGHT],...`.
pub fn parse_numa(s: &str) -> Result<Vec<(u16, u32)>> {
    if s == "auto" {
        return Ok(numa_nodes().into_iter().map(|n| (n, 1)).collect());
    }
    let mut out = Vec::new();
    for part in s.split(',').filter(|p| !p.is_empty()) {
        let (n, w) = part.split_once(':').unwrap_or((part, "1"));
        let n: u16 = n.parse().with_context(|| format!("NUMA node {n:?}"))?;
        ensure!(!out.iter().any(|x: &(u16, u32)| x.0 == n), "NUMA node {n} listed twice");
        out.push((n, w.parse().with_context(|| format!("NUMA weight {w:?}"))?));
    }
    ensure!(!out.is_empty(), "no NUMA node given");
    Ok(out)
}

impl Args {
    pub fn into_config(self) -> Result<NodeConfig> {
        let text = std::fs::read_to_string(&self.schema).with_context(|| format!("read schema {}", self.schema.display()))?;
        let schema: Schema = serde_json::from_str(&text).with_context(|| format!("parse schema {}", self.schema.display()))?;
        let mut cfg = NodeConfig::for_schema(schema, self.socket.clone(), gib(self.host_gib)?);
        cfg.node_name = self.node_name.clone().unwrap_or_else(hostname);
        cfg.host.numa = parse_numa(&self.numa)?;
        cfg.host.mbind = !self.no_mbind;
        cfg.host.numa_policy = self.numa_policy;
        cfg.host.hugetlb = self.hugetlb;
        cfg.host.prefault = self.prefault_host;
        let reserve = self.host_reserve_gib * (1u64 << 30) as f64;
        ensure!((0.0..u64::MAX as f64).contains(&reserve), "--host-reserve-gib must be nonnegative and fit in bytes");
        cfg.admission = AdmissionConfig { mode: self.admission, host_reserve_bytes: reserve as u64, pin_overhead_permille: self.pin_overhead_permille };
        cfg.disks = self.disks.iter().map(|d| parse_disk(d)).collect::<Result<_>>()?;
        cfg.io = IoConfig {
            rings_per_device: self.io_rings,
            queue_depth: self.io_queue_depth,
            read_burst: self.io_read_burst,
            fixed_buffers: !self.no_fixed_buffers,
            fixed_buffer_max_bytes: (self.fixed_buffer_max_gib.max(0.0) * (1u64 << 30) as f64) as u64,
        };
        cfg.verify_recovered = !self.no_verify_crc;
        cfg.writeback = WritebackConfig {
            min_hits: self.writeback_min_hits,
            min_chain_blocks: self.writeback_min_chain_blocks,
            pressure_watermark: self.writeback_pressure_watermark,
            batch_blocks: self.writeback_batch,
            inflight_batches: self.writeback_inflight,
        };
        cfg.promote.inflight_blocks = self.promote_inflight;
        cfg.promote.free_watermark = self.promote_free_watermark;
        cfg.promote.min_frequency = self.promote_min_frequency;
        cfg.fill_inflight_blocks = self.fill_inflight_blocks;
        cfg.index = IndexConfig {
            classes: Vec::new(),
            high_watermark: self.high_watermark,
            low_watermark: self.low_watermark,
            protected_fraction: self.protected_fraction,
            max_ttl_ms: self.max_ttl_ms,
            flip_backlog: self.flip_backlog,
            quarantine_ms: self.quarantine_ms,
        };
        cfg.limits.max_ttl_ms = self.max_ttl_ms;
        cfg.limits.max_inflight = self.max_inflight;
        cfg.query_notify_timeout_ms = self.query_notify_timeout_ms;
        cfg.peer_listen = self.peer_listen.clone().unwrap_or_default();
        cfg.metrics_listen = self.metrics_listen.clone().unwrap_or_default();
        cfg.trusted_hosts = self.trusted_hosts.clone();
        cfg.allow_any_host = self.allow_any_host;
        cfg.server_threads = self.server_threads.max(1);
        cfg.trace_sample = self.trace_sample;
        cfg.shutdown_timeout_ms = self.shutdown_timeout_ms;
        cfg.net = NetConfig {
            rails: self.rails.clone(),
            peers: self.peers.clone(),
            peer_connections: self.peer_connections,
            queue_depth: self.rdma_queue_depth,
            read_lease_ttl_ms: self.read_lease_ttl_ms,
            peer_backoff_ms: (self.peer_backoff_min_ms, self.peer_backoff_max_ms),
            subscriber_backlog: self.subscriber_backlog,
            trace_sample: self.trace_sample,
            fill_deadline_ms: self.fill_deadline_ms,
            dereg_timeout_ms: self.dereg_timeout_ms,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

pub fn hostname() -> String {
    let mut buf = [0u8; 256];
    // SAFETY: the buffer is valid for its length.
    let rc = unsafe { libc::gethostname(buf.as_mut_ptr() as *mut libc::c_char, buf.len()) };
    if rc != 0 {
        return "kvpool".into();
    }
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).split('.').next().filter(|s| !s.is_empty()).unwrap_or("kvpool").to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use kvpool_core::{GroupKind, GroupSpec, Replication};

    pub(crate) fn group(id: u32, bytes: u64) -> GroupSpec {
        GroupSpec { id, kind: GroupKind::Full, bytes_per_block: bytes, replication: Replication::Replicated { ranks: 1 }, cacheable: true, block_tokens: None }
    }

    fn schema(groups: Vec<GroupSpec>) -> Schema {
        Schema { name: "t".into(), fingerprint: 1, block_tokens: 16, min_useful_hit_tokens: 0, groups }
    }

    #[test]
    fn groups_of_equal_size_share_a_class_and_get_equal_slot_counts() {
        let s = schema(vec![group(0, 4000), group(1, 10_000), group(2, 4000), GroupSpec { cacheable: false, ..group(3, 77) }]);
        let host = HostConfig { bytes: 1 << 30, numa: vec![(0, 1), (1, 3)], hugetlb: HugeTlb::Off, prefault: false, mbind: false, numa_policy: NumaPolicy::Bind };
        let disks = vec![DiskSpec { dir: "/a".into(), bytes: 2 << 30, weight: 1 }];
        let c = plan_classes(&s, &host, &disks, 512).unwrap();
        assert_eq!(c.len(), 2);
        assert_eq!((c[0].groups.clone(), c[0].slot_bytes), (vec![0, 2], 8192));
        assert_eq!((c[1].groups.clone(), c[1].slot_bytes), (vec![1], 12288));
        assert_eq!(c[0].host_slots(), 2 * c[1].host_slots(), "two groups, twice the slots");
        assert!(c[0].host_slots() as u64 * 8192 + c[1].host_slots() as u64 * 12288 <= 1 << 30);
        let p = &c[0].host;
        assert_eq!((p[0].numa, p[0].first_slot, p[1].numa, p[1].first_slot), (0, 0, 1, p[0].nslots));
        assert_eq!(p[0].nslots % 512, 0, "partitions start on huge page boundaries");
        assert!((p[1].nslots as f64 / p[0].nslots as f64 - 3.0).abs() < 0.1);
        assert_eq!(c[0].disk_slots[0], 2 * c[1].disk_slots[0]);
        assert!(plan_classes(&schema(vec![GroupSpec { cacheable: false, ..group(0, 1) }]), &host, &disks, 1).is_err());
    }

    #[test]
    fn command_line_lists_parse() {
        assert_eq!(parse_cpu_list("0-2,4"), Some(vec![0, 1, 2, 4]));
        assert_eq!(parse_numa("0:2,1").unwrap(), vec![(0, 2), (1, 1)]);
        assert!(parse_numa("0,0").is_err());
        let d = parse_disk("/nvme/kv:100:3").unwrap();
        assert_eq!((d.dir, d.bytes, d.weight), ("/nvme/kv".into(), 100 << 30, 3));
        let d = parse_disk("/nvme/kv:0.5").unwrap();
        assert_eq!((d.bytes, d.weight), (1 << 29, 1));
        assert!(parse_disk("/nvme/kv").is_err());
        assert_eq!("2m".parse::<HugeTlb>(), Ok(HugeTlb::Size(2 << 20)));
        assert_eq!((sample_every(0.01), sample_every(1.0), sample_every(0.0), sample_every(f64::NAN)), (100, 1, 0, 0));
    }
}
