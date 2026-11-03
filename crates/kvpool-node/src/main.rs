//! kvpool-node: per-node KV block pool daemon.
//!
//! Owns the node's shared host pool and its preallocated slot files, serves
//! local replicas over a Unix socket, writes every published block back to
//! disk in the background and promotes disk blocks on demand.

use std::path::PathBuf;

use anyhow::{bail, Result};
use clap::Parser;
use kvpool_core::header::slot_bytes_for;

use kvpool_node::node::{DiskSpec, Node, NodeConfig};
use kvpool_node::server;

#[derive(Parser, Debug)]
#[command(version, about)]
struct Args {
    /// Control socket path.
    #[arg(long)]
    socket: PathBuf,
    /// Model/layout fingerprint (hex). Blocks with another fingerprint are ignored.
    #[arg(long, value_parser = parse_hex)]
    fingerprint: u64,
    /// Bytes of KV data per block (DeepSeek V4.1 fp8, TP4, single copy: 116928).
    #[arg(long)]
    data_bytes: usize,
    /// Host pool size in GiB.
    #[arg(long)]
    host_gib: f64,
    /// Slot file as PATH:GIB[:WEIGHT]; repeat for each device. WEIGHT is the
    /// device's relative read bandwidth (default 1).
    #[arg(long = "disk")]
    disks: Vec<String>,
    /// io_uring rings (threads) per device.
    #[arg(long, default_value_t = 4)]
    rings: usize,
    #[arg(long, default_value_t = 32)]
    queue_depth: usize,
    #[arg(long, default_value_t = 256)]
    evict_batch: u32,
    #[arg(long, default_value_t = 256)]
    writeback_batch: usize,
    /// Address for peer daemons (cross-node pulls), e.g. 0.0.0.0:7701.
    #[arg(long)]
    listen: Option<String>,
    /// Comma-separated UCX devices, one RDMA rail each (e.g. mlx5_0:1,...,mlx5_7:1).
    #[arg(long, value_delimiter = ',')]
    rails: Vec<String>,
    /// Comma-separated trusted peer daemon addresses (their --listen). Their
    /// IPs may connect to this daemon; local misses can pull their blocks.
    #[arg(long, value_delimiter = ',')]
    peers: Vec<String>,
    /// Node name used for NIXL agents; defaults to the host name.
    #[arg(long)]
    node_name: Option<String>,
    /// Zero-fill new slot files once (slower start, cheaper first writes).
    #[arg(long)]
    prezero: bool,
    /// Allocate the whole host pool at startup. By default it is allocated
    /// when the first replica worker connects to pin it, which is after the
    /// replica loaded its weights, so the load keeps the page cache.
    #[arg(long)]
    prefault_host: bool,
    /// Register RDMA rails at startup instead of on the first request.
    #[arg(long)]
    rails_at_start: bool,
    /// Skip data checksums of recovered blocks (headers are always checked).
    #[arg(long)]
    no_verify_crc: bool,
}

fn parse_hex(s: &str) -> Result<u64> {
    Ok(u64::from_str_radix(s.trim_start_matches("0x"), 16)?)
}

fn main() -> Result<()> {
    tracing_subscriber::fmt().with_env_filter(tracing_subscriber::EnvFilter::try_from_env("KVPOOL_LOG").unwrap_or_else(|_| "info".into())).init();
    let a = Args::parse();
    anyhow::ensure!(a.data_bytes > 0 && a.data_bytes <= u32::MAX as usize, "--data-bytes must fit a positive u32");
    let slot_bytes = slot_bytes_for(a.data_bytes);
    let slots_in = |gib: f64| -> Result<u32> {
        let slots = (gib * (1u64 << 30) as f64 / slot_bytes as f64).floor();
        anyhow::ensure!(slots.is_finite() && slots >= 1.0 && slots <= u32::MAX as f64, "pool size must hold 1..=u32::MAX slots");
        Ok(slots as u32)
    };
    let mut disks = Vec::new();
    for d in &a.disks {
        let mut parts = d.split(':');
        let (Some(path), Some(gib)) = (parts.next(), parts.next()) else { bail!("--disk expects PATH:GIB[:WEIGHT]") };
        let weight = parts.next().map(str::parse).transpose()?.unwrap_or(1);
        anyhow::ensure!(parts.next().is_none(), "--disk expects PATH:GIB[:WEIGHT]");
        disks.push(DiskSpec { path: path.into(), slots: slots_in(gib.parse()?)?, weight });
    }
    if disks.len() > u8::MAX as usize {
        bail!("too many disks");
    }
    let cfg = NodeConfig {
        fingerprint: a.fingerprint,
        data_len: a.data_bytes,
        slot_bytes,
        host_slots: slots_in(a.host_gib)?,
        disks,
        rings: a.rings,
        queue_depth: a.queue_depth,
        evict_batch: a.evict_batch,
        writeback_batch: a.writeback_batch,
        verify_crc: !a.no_verify_crc,
        prezero: a.prezero,
        prefault_host: a.prefault_host,
        rails_at_start: a.rails_at_start,
        event_backlog: 1 << 20,
        node_name: a.node_name.clone().unwrap_or_else(hostname),
        rails: a.rails.clone(),
        peers: a.peers.clone(),
    };
    let node = Node::open(cfg)?;
    if let Some(addr) = &a.listen {
        server::serve_peers(node.clone(), addr)?;
    }
    server::serve(node, &a.socket)
}

fn hostname() -> String {
    let mut buf = [0u8; 256];
    let rc = unsafe { libc::gethostname(buf.as_mut_ptr() as *mut libc::c_char, buf.len()) };
    if rc != 0 {
        return "kvpool".into();
    }
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).split('.').next().unwrap_or("kvpool").to_string()
}
