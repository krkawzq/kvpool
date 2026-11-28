//! kvpool-node: the per-node daemon. Serves scheduler and worker sessions on
//! a Unix socket, peers, routers and tools on a TCP port, and Prometheus
//! metrics on its own port.
//!
//! SIGTERM or SIGINT stops it gracefully: close admission, wait for peer
//! read leases, close the peer sessions, drain local work and then
//! deregister the RDMA rails. A second signal exits at once.

use std::io::{self, Write};
use std::time::{Duration, Instant};

use anyhow::Result;
use kvpool_node::config::NodeConfig;
use kvpool_node::node::{Node, OpenOptions};
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;

fn main() -> Result<()> {
    let cfg = NodeConfig::from_args()?;
    let mut filter = EnvFilter::try_from_env("KVPOOL_LOG").unwrap_or_else(|_| "info".into());
    if cfg.trace_sample > 0.0 {
        filter = filter.add_directive("kvpool::trace=info".parse()?);
    }
    tracing_subscriber::fmt().with_env_filter(filter).init();
    // Blocked before any thread starts, so every thread inherits the mask
    // and only `wait_for_signal` receives them.
    let signals = block_signals();
    let node = Node::open(cfg, OpenOptions::default())?;
    let server = kvpool_node::server::start(node.clone())?;
    let sig = wait_for_signal(&signals);
    std::thread::spawn(move || {
        let again = wait_for_signal(&signals);
        warn!(signal = again, "second signal: exiting at once");
        std::process::exit(1);
    });
    let t = Instant::now();
    info!(signal = sig, "stopping: draining connections");
    server.shutdown();
    let timeout = Duration::from_millis(node.config().shutdown_timeout_ms as u64);
    if !node.drain(timeout) {
        warn!("in-flight transfers did not finish before the shutdown timeout");
    }
    let remaining = node.shutdown_with_status();
    if remaining > 0 {
        warn!(remaining, secs = t.elapsed().as_secs_f64(), "exiting without process destructors while rail workers are still running");
        let _ = io::stdout().flush();
        let _ = io::stderr().flush();
        // SAFETY: terminate the process without racing C/C++ destructors
        // against synchronous backend calls that are still running.
        unsafe { libc::_exit(0) }
    }
    info!(secs = t.elapsed().as_secs_f64(), "stopped");
    // Keep the host mappings alive until process exit so the kernel can
    // reclaim them with the address space in one teardown.
    std::mem::forget(node.host().clone());
    Ok(())
}

fn block_signals() -> libc::sigset_t {
    // SAFETY: plain signal-set manipulation on a local set.
    unsafe {
        let mut set: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        libc::sigaddset(&mut set, libc::SIGTERM);
        libc::sigaddset(&mut set, libc::SIGINT);
        libc::pthread_sigmask(libc::SIG_BLOCK, &set, std::ptr::null_mut());
        set
    }
}

fn wait_for_signal(set: &libc::sigset_t) -> i32 {
    loop {
        let mut sig = 0;
        // SAFETY: `set` is an initialized signal set.
        if unsafe { libc::sigwait(set, &mut sig) } == 0 {
            return sig;
        }
    }
}
