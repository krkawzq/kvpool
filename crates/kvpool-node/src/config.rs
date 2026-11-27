//! Daemon configuration: schema, slot classes, NUMA partitions, disks,
//! write-back policy, limits, listen addresses and the network-plane config
//! (package C1).

use crate::net::NetConfig;

pub struct NodeConfig {
    pub node_name: String,
    pub schema: kvpool_core::Schema,
    pub index: kvpool_core::IndexConfig,
    pub socket: std::path::PathBuf,
    pub peer_listen: String,
    pub metrics_listen: String,
    pub net: NetConfig,
}

impl NodeConfig {
    pub fn from_args() -> anyhow::Result<Self> {
        todo!("package C1")
    }
}
