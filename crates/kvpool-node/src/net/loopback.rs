//! In-process rail backend: "RDMA reads" are memory copies between agents
//! of the same process. It runs the complete pull flow (metadata exchange,
//! registration checks, striping, completion polling) without NIXL, and
//! carries fault switches so tests can inject rail-level failures.
//!
//! Selected by rail names starting with `loopback` in `NetConfig::rails`.
//! Agents are found through a process-wide registry, so both nodes of a
//! pull must live in the same process.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, Weak};

use anyhow::{bail, ensure, Context};
use parking_lot::Mutex;

use super::rails::{RailBackend, ReadOp, RemoteId, Xfer};

/// Fault switches of one rail of one node.
#[derive(Default)]
pub struct Faults {
    /// `post` fails.
    pub fail_post: AtomicBool,
    /// Requests never complete (the rail worker times them out).
    pub stall: AtomicBool,
    /// Completed requests report an error.
    pub fail_completion: AtomicBool,
    /// `release` fails (the rail is poisoned).
    pub fail_release: AtomicBool,
    /// `connect` (loading a peer's metadata) fails.
    pub fail_connect: AtomicBool,
    /// Opening the rail's device at start-up fails.
    pub fail_init: AtomicBool,
    /// The next `n` reads flip one data byte of their destination.
    pub corrupt_next: AtomicU32,
    /// `post` sleeps this long first (a slow transfer).
    pub delay_ms: AtomicU64,
    /// Reads performed.
    pub reads: AtomicU64,
    #[cfg(test)]
    pub registrations: Mutex<Vec<(usize, usize)>>,
    #[cfg(test)]
    pub deregistrations: Mutex<Vec<(usize, usize)>>,
    #[cfg(test)]
    pub before_deregister: Mutex<Option<Box<dyn FnOnce() + Send>>>,
    #[cfg(test)]
    pub fail_next_deregister: AtomicBool,
}

type FaultMap = Mutex<HashMap<(String, usize), Arc<Faults>>>;

fn faults_registry() -> &'static FaultMap {
    static R: OnceLock<FaultMap> = OnceLock::new();
    R.get_or_init(Default::default)
}

/// The fault switches of rail `rail` of node `node` (created on first use).
pub fn faults(node: &str, rail: usize) -> Arc<Faults> {
    faults_registry().lock().entry((node.to_string(), rail)).or_default().clone()
}

struct Agent {
    regions: Mutex<Vec<(u64, u64)>>,
}

impl Agent {
    fn covers(&self, addr: u64, len: u64) -> bool {
        let Some(end) = addr.checked_add(len) else { return false };
        self.regions.lock().iter().any(|&(base, n)| addr >= base && end <= base + n)
    }
}

fn agents() -> &'static Mutex<HashMap<String, Weak<Agent>>> {
    static R: OnceLock<Mutex<HashMap<String, Weak<Agent>>>> = OnceLock::new();
    R.get_or_init(Default::default)
}

pub struct Loopback {
    device: String,
    name: String,
    agent: Arc<Agent>,
    faults: Arc<Faults>,
}

impl Loopback {
    pub fn new(node: &str, rail: usize, device: &str) -> Loopback {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let name = format!("{node}/{device}/{rail}/{}", NEXT.fetch_add(1, Ordering::Relaxed));
        let agent = Arc::new(Agent { regions: Mutex::new(Vec::new()) });
        agents().lock().insert(name.clone(), Arc::downgrade(&agent));
        Loopback { device: device.to_string(), name, agent, faults: faults(node, rail) }
    }
}

impl Drop for Loopback {
    fn drop(&mut self) {
        agents().lock().remove(&self.name);
    }
}

impl RailBackend for Loopback {
    fn device(&self) -> &str {
        &self.device
    }

    unsafe fn register(&self, base: *mut u8, len: usize) -> anyhow::Result<()> {
        ensure!(!base.is_null() && len > 0, "empty region");
        self.agent.regions.lock().push((base as u64, len as u64));
        #[cfg(test)]
        self.faults.registrations.lock().push((base as usize, len));
        Ok(())
    }

    unsafe fn deregister(&self, base: *mut u8, len: usize) -> anyhow::Result<()> {
        #[cfg(test)]
        {
            self.faults.deregistrations.lock().push((base as usize, len));
            if let Some(before) = self.faults.before_deregister.lock().take() {
                before();
            }
            ensure!(!self.faults.fail_next_deregister.swap(false, Ordering::Relaxed), "injected deregistration failure");
        }
        let mut regions = self.agent.regions.lock();
        let Some(i) = regions.iter().position(|r| *r == (base as u64, len as u64)) else {
            bail!("region {base:p}+{len} is not registered");
        };
        regions.swap_remove(i);
        Ok(())
    }

    fn metadata(&self) -> anyhow::Result<Vec<u8>> {
        Ok(self.name.as_bytes().to_vec())
    }

    fn connect(&self, metadata: &[u8]) -> anyhow::Result<RemoteId> {
        if self.faults.fail_connect.load(Ordering::Relaxed) {
            bail!("injected connect failure");
        }
        let name = std::str::from_utf8(metadata).context("loopback metadata is not a name")?;
        ensure!(agents().lock().get(name).is_some_and(|w| w.strong_count() > 0), "no loopback agent {name} in this process");
        Ok(Arc::from(name))
    }

    fn disconnect(&self, _remote: &RemoteId) {}

    unsafe fn post(&self, remote: &RemoteId, ops: &[ReadOp]) -> anyhow::Result<Box<dyn Xfer>> {
        if self.faults.fail_post.load(Ordering::Relaxed) {
            bail!("injected post failure");
        }
        let peer = agents().lock().get(&**remote).and_then(Weak::upgrade).with_context(|| format!("loopback agent {remote} is gone"))?;
        for op in ops {
            ensure!(peer.covers(op.remote, op.len), "remote range {:#x}+{} is not registered by {remote}", op.remote, op.len);
            ensure!(self.agent.covers(op.local, op.len), "local range {:#x}+{} is not registered", op.local, op.len);
        }
        let delay = self.faults.delay_ms.load(Ordering::Relaxed);
        if delay > 0 {
            std::thread::sleep(std::time::Duration::from_millis(delay));
        }
        let stall = self.faults.stall.load(Ordering::Relaxed);
        if !stall {
            for op in ops {
                // SAFETY: both ranges lie in registered regions of live agents
                // of this process; the caller owns the destination exclusively
                // and the source is pinned by a read lease.
                unsafe { std::ptr::copy_nonoverlapping(op.remote as *const u8, op.local as *mut u8, op.len as usize) };
                if op.len > 0 && self.faults.corrupt_next.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1)).is_ok() {
                    // SAFETY: as above; the first byte is in the destination.
                    unsafe { *(op.local as *mut u8) ^= 0xff };
                }
                self.faults.reads.fetch_add(1, Ordering::Relaxed);
            }
        }
        Ok(Box::new(LoopbackXfer { done: !stall, fail: self.faults.fail_completion.load(Ordering::Relaxed), faults: self.faults.clone() }))
    }
}

struct LoopbackXfer {
    done: bool,
    fail: bool,
    faults: Arc<Faults>,
}

impl Xfer for LoopbackXfer {
    fn poll(&mut self) -> anyhow::Result<bool> {
        if self.fail {
            bail!("injected completion failure");
        }
        Ok(self.done)
    }

    fn release(self: Box<Self>) -> anyhow::Result<()> {
        if self.faults.fail_release.load(Ordering::Relaxed) {
            std::mem::forget(self);
            bail!("injected release failure");
        }
        Ok(())
    }
}
