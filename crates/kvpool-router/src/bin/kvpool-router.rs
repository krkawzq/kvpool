//! kvpool-router: places every request of a deployment by estimated time to
//! first token over the kvpool cache topology.
//!
//! The router subscribes to every daemon's peer port (directory, replicas,
//! loads, GPU events, node statistics), serves frontends on a Unix socket
//! and/or a TCP port, and exposes Prometheus metrics. Run two instances on
//! different nodes for high availability; both subscribe, and the one the
//! frontends talk to is active.

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Parser;
use kvpool_core::Schema;
use kvpool_proto::hello::Limits;
use kvpool_router::{Config, Policy, Service, ServiceConfig};
use tracing::info;

#[derive(Parser, Debug)]
#[command(version, about)]
struct Args {
    /// Unix socket for frontends ("" to disable).
    #[arg(long, default_value = "/tmp/kvpool-router.sock")]
    socket: String,
    /// TCP address for frontends, e.g. 0.0.0.0:7710.
    #[arg(long)]
    tcp: Option<String>,
    /// Prometheus endpoint, e.g. 0.0.0.0:9465.
    #[arg(long)]
    metrics: Option<String>,
    /// Comma-separated daemon peer ports: ADDR, or ADDR=PEER_ADDR when the
    /// router reaches a daemon at another address than its peers do (e.g.
    /// 127.0.0.1:7701=10.102.210.17:7701 for the local node).
    #[arg(long, value_delimiter = ',', required = true)]
    daemons: Vec<String>,
    /// Schema served (JSON of `kvpool_core::Schema`), repeatable.
    #[arg(long = "schema", required = true)]
    schemas: Vec<PathBuf>,
    /// Name this router subscribes and answers hello under.
    #[arg(long, default_value = "kvpool-router")]
    name: String,
    /// Label this instance as the standby (metrics only; activity follows traffic).
    #[arg(long)]
    standby: bool,
    /// ttft, longest-prefix or load-only.
    #[arg(long, default_value = "ttft")]
    policy: Policy,
    /// Do not send gather plans.
    #[arg(long)]
    no_gather: bool,
    /// Never hold requests for prefixes in flight or being published.
    #[arg(long)]
    no_holds: bool,
    /// Prefill prior, ms per 1K new tokens at no context.
    #[arg(long, default_value_t = 26.8)]
    prefill_ms_per_ktok: f64,
    /// Host-to-GPU prior, ms per 1K cached tokens.
    #[arg(long, default_value_t = 0.06)]
    h2d_ms_per_ktok: f64,
    /// Cost of tokens already in the replica's GPU, ms per 1K.
    #[arg(long, default_value_t = 0.1)]
    gpu_ms_per_ktok: f64,
    /// Disk-to-host prior, GB/s.
    #[arg(long, default_value_t = 6.0)]
    disk_gbps: f64,
    /// Rate of a single cross-node pull on idle links, GB/s.
    #[arg(long, default_value_t = 36.0)]
    pull_gbps: f64,
    /// RDMA capacity per node and direction, GB/s.
    #[arg(long, default_value_t = 200.0)]
    nic_gbps: f64,
    /// Decode term: seconds per million KV tokens a replica decodes.
    #[arg(long, default_value_t = 0.25)]
    decode_s_per_mtok: f64,
    /// Fixed time per queued request besides its prefill.
    #[arg(long, default_value_t = 0.138)]
    request_overhead_s: f64,
    /// A remote extension must save at least this much over recomputing.
    #[arg(long, default_value_t = 5.0)]
    recompute_threshold_ms: f64,
    /// A hold may cost this much over recomputing the prefix in flight.
    #[arg(long, default_value_t = 1.0)]
    hold_slack_s: f64,
    #[arg(long, default_value_t = 30.0)]
    max_hold_s: f64,
    /// First token to blocks visible in the node's directory.
    #[arg(long, default_value_t = 1.0)]
    publish_delay_s: f64,
    /// After a request completes, its prompt counts as GPU resident on a
    /// replica that reports GPU events for this long, until the replica's
    /// own events confirm it.
    #[arg(long, default_value_t = 2000.0)]
    gpu_visibility_ms: f64,
    /// GPU capacity of replicas that register without one, in blocks.
    #[arg(long, default_value_t = 140_625)]
    default_gpu_capacity_blocks: u64,
    /// Fraction of routes written as `kvpool::trace` records.
    #[arg(long, default_value_t = 0.01)]
    trace_sample: f64,
    /// Route requests one frontend connection may have outstanding.
    #[arg(long, default_value_t = 4096)]
    max_inflight: u32,
}

fn load_schema(p: &PathBuf) -> Result<Schema> {
    let s: Schema = serde_json::from_slice(&std::fs::read(p).with_context(|| format!("read {}", p.display()))?).with_context(|| format!("parse {}", p.display()))?;
    s.validate().map_err(|e| anyhow::anyhow!("{}: {e}", p.display()))?;
    Ok(s)
}

fn main() -> Result<()> {
    tracing_subscriber::fmt().with_env_filter(tracing_subscriber::EnvFilter::try_from_env("KVPOOL_LOG").unwrap_or_else(|_| "info".into())).init();
    let a = Args::parse();
    anyhow::ensure!(a.pull_gbps > 0.0 && a.nic_gbps > 0.0 && a.disk_gbps > 0.0, "bandwidths must be positive");
    anyhow::ensure!(a.prefill_ms_per_ktok > 0.0 && a.h2d_ms_per_ktok > 0.0, "rates must be positive");
    anyhow::ensure!(a.gpu_visibility_ms >= 0.0, "--gpu-visibility-ms must not be negative");
    let schemas = a.schemas.iter().map(load_schema).collect::<Result<Vec<_>>>()?;
    let mut daemons = Vec::new();
    for d in &a.daemons {
        let (addr, peer) = d.split_once('=').unwrap_or((d.as_str(), d.as_str()));
        anyhow::ensure!(!addr.is_empty() && !peer.is_empty(), "--daemons expects ADDR or ADDR=PEER_ADDR");
        daemons.push((addr.to_string(), peer.to_string()));
    }
    let router = Config {
        name: a.name.clone(),
        standby: a.standby,
        policy: a.policy,
        gather: !a.no_gather,
        holds: !a.no_holds,
        prefill_s_per_token: a.prefill_ms_per_ktok / 1e6,
        h2d_s_per_ktok: a.h2d_ms_per_ktok / 1000.0,
        gpu_s_per_ktok: a.gpu_ms_per_ktok / 1000.0,
        disk_bytes_per_s: a.disk_gbps * 1e9,
        pull_bytes_per_s: a.pull_gbps * 1e9,
        nic_bytes_per_s: a.nic_gbps * 1e9,
        decode_s_per_mtok: a.decode_s_per_mtok,
        request_overhead_s: a.request_overhead_s,
        recompute_threshold_s: a.recompute_threshold_ms / 1000.0,
        hold_slack_s: a.hold_slack_s,
        max_hold_s: a.max_hold_s,
        publish_delay_s: a.publish_delay_s,
        gpu_visibility_s: a.gpu_visibility_ms / 1000.0,
        default_gpu_capacity_blocks: a.default_gpu_capacity_blocks,
        trace_sample: a.trace_sample,
        ..Config::default()
    };
    info!(
        name = a.name,
        policy = %router.policy,
        daemons = daemons.len(),
        schemas = ?schemas.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(),
        role = if a.standby { "standby" } else { "primary" },
        "starting"
    );
    let limits = Limits { max_inflight: a.max_inflight, ..Limits::default() };
    let svc = Service::start(ServiceConfig {
        router,
        schemas,
        daemons,
        unix: (!a.socket.is_empty()).then(|| PathBuf::from(&a.socket)),
        tcp: a.tcp.clone(),
        metrics: a.metrics.clone(),
        limits,
    })?;
    svc.wait();
    Ok(())
}
