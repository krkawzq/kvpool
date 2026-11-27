//! `kvpool-node`: parses the daemon configuration and runs it (package C1).

fn main() -> anyhow::Result<()> {
    let _ = kvpool_node::config::NodeConfig::from_args();
    todo!("package C1")
}
