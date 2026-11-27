//! kvpool-node: the per-node daemon. Serves scheduler and worker sessions on
//! a Unix socket, peers, routers and tools on a TCP port, and Prometheus
//! metrics on its own port.

use anyhow::Result;
use kvpool_node::config::NodeConfig;
use kvpool_node::node::{Node, OpenOptions};

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_env("KVPOOL_LOG").unwrap_or_else(|_| "info".into()))
        .init();
    let cfg = NodeConfig::from_args()?;
    let node = Node::open(cfg, OpenOptions::default())?;
    kvpool_node::server::start(node)?.wait();
    Ok(())
}
