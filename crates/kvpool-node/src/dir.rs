//! Replica of the cluster-wide block directory, kept by every daemon.
//!
//! Each daemon subscribes to every peer and receives, first, every block the
//! peer holds and then a stream of presence changes ("has a usable copy" /
//! "has none"). A lookup that misses locally consults this replica and pulls
//! the missing run from the peer that holds most of it, so replicas never
//! recompute a prefix that exists anywhere in the cluster and routing does
//! not need to know where caches live. When a subscription drops (peer gone
//! or restarted) all of that peer's entries are forgotten; a wrong entry only
//! costs a failed pull, never wrong data, because pulls verify block headers.

use std::collections::HashMap;
use std::net::{Shutdown, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use kvpool_core::BlockKey;
use parking_lot::{Condvar, Mutex};
use tracing::{info, warn};

use crate::proto::{decode_keys, read_frame, write_frame, Reply, Request};

/// Presence changes of one node, as published to subscribers.
#[derive(Debug, Default, Clone)]
pub struct Delta {
    pub present: Vec<BlockKey>,
    pub absent: Vec<BlockKey>,
}

pub struct Directory {
    pub peers: Vec<String>,
    /// Bit i set: peer i holds the block.
    holders: Mutex<HashMap<BlockKey, u64>>,
    /// Peers whose last pull failed are skipped until this instant.
    backoff: Mutex<Vec<Option<Instant>>>,
    stopped: AtomicBool,
    connections: Mutex<Vec<Option<TcpStream>>>,
    changed: Condvar,
}

impl Directory {
    pub fn new(peers: Vec<String>) -> Arc<Directory> {
        assert!(peers.len() <= 64, "at most 64 peers");
        let n = peers.len();
        Arc::new(Directory {
            peers,
            holders: Mutex::new(HashMap::new()),
            backoff: Mutex::new(vec![None; n]),
            stopped: AtomicBool::new(false),
            connections: Mutex::new((0..n).map(|_| None).collect()),
            changed: Condvar::new(),
        })
    }

    pub fn entries(&self) -> usize {
        self.holders.lock().len()
    }

    fn apply(&self, peer: usize, present: &[BlockKey], absent: &[BlockKey]) {
        let bit = 1u64 << peer;
        let mut h = self.holders.lock();
        for k in present {
            *h.entry(*k).or_default() |= bit;
        }
        for k in absent {
            if let Some(m) = h.get_mut(k) {
                *m &= !bit;
                if *m == 0 {
                    h.remove(k);
                }
            }
        }
    }

    fn forget_peer(&self, peer: usize) {
        let bit = 1u64 << peer;
        self.holders.lock().retain(|_, m| {
            *m &= !bit;
            *m != 0
        });
    }

    pub fn note_failure(&self, peer: usize) {
        self.backoff.lock()[peer] = Some(Instant::now() + Duration::from_secs(5));
    }

    /// The usable peer holding the longest run of `keys` from the start, and
    /// the run length.
    pub fn best_run(&self, keys: &[BlockKey]) -> Option<(usize, usize)> {
        let now = Instant::now();
        let usable: u64 = self.backoff.lock().iter().enumerate().filter(|(_, b)| b.is_none_or(|t| t <= now)).fold(0, |m, (i, _)| m | 1 << i);
        let h = self.holders.lock();
        let mut alive = h.get(keys.first()?).copied().unwrap_or(0) & usable;
        if alive == 0 {
            return None;
        }
        let mut run = 1;
        // Narrow the candidate set while at least one peer still holds the run.
        for k in &keys[1..] {
            let next = alive & h.get(k).copied().unwrap_or(0);
            if next == 0 {
                break;
            }
            alive = next;
            run += 1;
        }
        Some((alive.trailing_zeros() as usize, run))
    }

    /// Keeps a subscription to every peer, reconnecting forever.
    pub fn start(self: &Arc<Self>, node: String) -> Result<()> {
        for i in 0..self.peers.len() {
            let dir = self.clone();
            let node = node.clone();
            let launched = std::thread::Builder::new().name(format!("dir-{i}")).spawn(move || {
                // Report the first failure of an outage only; retries are quiet.
                let mut reported = false;
                while !dir.stopped.load(Ordering::Acquire) {
                    let result = dir.follow(i, &node, &mut reported);
                    dir.connections.lock()[i] = None;
                    if dir.stopped.load(Ordering::Acquire) {
                        break;
                    }
                    match result {
                        Err(e) if !reported => {
                            warn!(peer = dir.peers[i], error = %e, "directory subscription lost; retrying every second");
                            reported = true;
                        }
                        Err(_) => {}
                        Ok(()) => reported = false,
                    }
                    dir.forget_peer(i);
                    let mut connections = dir.connections.lock();
                    if dir.stopped.load(Ordering::Acquire) {
                        break;
                    }
                    dir.changed.wait_for(&mut connections, Duration::from_secs(1));
                }
            });
            if let Err(e) = launched {
                self.shutdown();
                return Err(e.into());
            }
        }
        Ok(())
    }

    /// Wakes followers blocked in a subscription read or reconnect backoff.
    pub fn shutdown(&self) {
        let connections = self.connections.lock();
        self.stopped.store(true, Ordering::Release);
        for conn in connections.iter().flatten() {
            let _ = conn.shutdown(Shutdown::Both);
        }
        self.changed.notify_all();
    }

    fn connected(&self, i: usize) {
        self.backoff.lock()[i] = None;
    }

    fn follow(&self, i: usize, node: &str, reported: &mut bool) -> Result<()> {
        let mut conn = crate::net::connect_peer(&self.peers[i])?;
        {
            let mut connections = self.connections.lock();
            anyhow::ensure!(!self.stopped.load(Ordering::Acquire), "directory is stopped");
            connections[i] = Some(conn.try_clone()?);
        }
        write_frame(&mut conn, &Request::Subscribe { node: node.to_string() }, None)?;
        let mut first = true;
        loop {
            match read_frame::<Reply, _>(&mut conn)? {
                Some(Reply::DirDelta { present, absent, snapshot_done }) => {
                    self.apply(i, &decode_keys(&present)?, &decode_keys(&absent)?);
                    if snapshot_done && first {
                        first = false;
                        *reported = false;
                        self.connected(i);
                        info!(peer = self.peers[i], entries = self.entries(), "directory snapshot received");
                    }
                }
                Some(Reply::Error { message }) => bail!("peer refused subscription: {message}"),
                Some(r) => bail!("unexpected directory frame {r:?}"),
                None => bail!("peer closed the subscription"),
            }
        }
    }
}
