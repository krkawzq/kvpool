//! Cross-node block transfer: one NIXL agent per rail, each registering the
//! whole host pool, and a control connection per peer daemon.
//!
//! A pull pins the blocks on the holder (its `acquire`, which also promotes
//! disk-only blocks), reads them RDMA host-to-host striped over all rails,
//! and releases them. Pins live on the control connection, so a requester
//! that dies releases them by disconnecting.

use std::collections::HashMap;
use std::net::TcpStream;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use kvpool_core::hostpool::HostPool;
use kvpool_core::BlockKey;
use parking_lot::Mutex;
use tracing::info;

use crate::nixl::Agent;
use crate::proto::{encode_keys, read_frame, write_frame, Reply, Request};

pub struct Net {
    pub node: String,
    agents: Vec<Agent>,
    peers: Mutex<HashMap<String, Arc<Peer>>>,
}

/// Control connections per peer, so concurrent pulls do not queue behind
/// each other's pin round trips.
const CONNS_PER_PEER: usize = 4;

pub struct Peer {
    conns: Vec<Mutex<TcpStream>>,
    next: std::sync::atomic::AtomicUsize,
    /// Remote agent name for each local rail.
    remote_agents: Vec<String>,
    base: u64,
    slot_bytes: u64,
    nslots: u32,
}

impl Net {
    /// `rails` are UCX device names such as `mlx5_0:1`, one agent each.
    pub fn new(node: &str, rails: &[String], host: &HostPool) -> Result<Net> {
        let started = Instant::now();
        // Registration pins and maps the whole pool per NIC; the rails do it in parallel.
        let (base, len) = (host.base() as usize, host.len());
        let agents = std::thread::scope(|s| {
            let handles: Vec<_> = rails
                .iter()
                .enumerate()
                .map(|(i, dev)| {
                    s.spawn(move || -> Result<Agent> {
                        let a = Agent::new(&format!("{node}-r{i}"), dev).with_context(|| format!("NIXL agent on {dev}"))?;
                        a.register_dram(base as *mut u8, len).with_context(|| format!("register host pool on {dev}"))?;
                        Ok(a)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("rail setup panicked")).collect::<Result<Vec<_>>>()
        })?;
        info!(rails = agents.len(), secs = started.elapsed().as_secs_f64(), "RDMA rails ready");
        Ok(Net { node: node.to_string(), agents, peers: Mutex::new(HashMap::new()) })
    }

    pub fn hello(&self, host: &HostPool) -> Result<Reply> {
        let rails = self.agents.iter().map(|a| a.local_metadata().map(serde_bytes::ByteBuf::from)).collect::<Result<_>>()?;
        Ok(Reply::NetHello { node: self.node.clone(), rails, base: host.base() as u64, slot_bytes: host.slot_bytes() as u64, nslots: host.nslots() })
    }

    fn peer(&self, addr: &str) -> Result<Arc<Peer>> {
        if let Some(p) = self.peers.lock().get(addr) {
            return Ok(p.clone());
        }
        let mut conn = TcpStream::connect(addr).with_context(|| format!("connect to peer {addr}"))?;
        conn.set_nodelay(true)?;
        write_frame(&mut conn, &Request::NetHello { node: self.node.clone() }, None)?;
        let Some(Reply::NetHello { node, rails, base, slot_bytes, nslots }) = read_frame(&mut conn)? else { bail!("peer {addr} sent no net_hello") };
        let n = rails.len().min(self.agents.len());
        if n == 0 {
            bail!("peer {addr} ({node}) has no RDMA rails");
        }
        let mut remote_agents = Vec::with_capacity(n);
        for (agent, md) in self.agents.iter().zip(&rails) {
            remote_agents.push(agent.load_remote(md)?);
        }
        let mut conns = vec![Mutex::new(conn)];
        for _ in 1..CONNS_PER_PEER {
            let c = TcpStream::connect(addr).with_context(|| format!("connect to peer {addr}"))?;
            c.set_nodelay(true)?;
            conns.push(Mutex::new(c));
        }
        info!(peer = addr, node, rails = n, "connected to peer");
        let p = Arc::new(Peer { conns, next: Default::default(), remote_agents, base, slot_bytes, nslots });
        self.peers.lock().insert(addr.to_string(), p.clone());
        Ok(p)
    }

    fn forget(&self, addr: &str) {
        self.peers.lock().remove(addr);
    }

    /// Copies `blocks` (key, local host slot) from the peer at `addr` into
    /// local slots of `host`. Returns which blocks arrived. Blocks the peer
    /// no longer holds are reported as missing, not as errors.
    pub fn pull(&self, addr: &str, host: &HostPool, blocks: &[(BlockKey, u32)]) -> Result<Vec<bool>> {
        let res = self.pull_once(addr, host, blocks);
        if res.is_err() {
            // A broken connection or agent state is rebuilt on the next pull.
            self.forget(addr);
        }
        res
    }

    fn pull_once(&self, addr: &str, host: &HostPool, blocks: &[(BlockKey, u32)]) -> Result<Vec<bool>> {
        let peer = self.peer(addr)?;
        if peer.slot_bytes != host.slot_bytes() as u64 {
            bail!("peer {addr} uses {} byte slots, this node {}", peer.slot_bytes, host.slot_bytes());
        }
        let keys: Vec<BlockKey> = blocks.iter().map(|b| b.0).collect();
        let t0 = Instant::now();
        // Take an idle connection if there is one, else wait on the next in turn.
        let mut conn = match peer.conns.iter().find_map(|c| c.try_lock()) {
            Some(c) => c,
            None => peer.conns[peer.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % peer.conns.len()].lock(),
        };
        write_frame(&mut *conn, &Request::Acquire { keys: encode_keys(&keys), wait_ms: 5_000 }, None)?;
        let remote = match read_frame(&mut *conn)? {
            Some(Reply::Slots { slots, .. }) => slots,
            Some(Reply::Error { message }) => bail!("peer {addr}: {message}"),
            r => bail!("peer {addr}: unexpected reply {r:?}"),
        };
        let t1 = Instant::now();
        let result = self.read_striped(&peer, host, blocks, &remote);
        let t2 = Instant::now();
        write_frame(&mut *conn, &Request::Release { keys: encode_keys(&keys) }, None)?;
        match read_frame::<Reply, _>(&mut *conn)? {
            Some(Reply::Ok) => {}
            r => bail!("peer {addr}: release answered {r:?}"),
        }
        let ms = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1e3;
        info!(peer = addr, blocks = blocks.len(), acquire_ms = ms(t0, t1), rdma_ms = ms(t1, t2), release_ms = ms(t2, Instant::now()), "pulled");
        result
    }

    fn read_striped(&self, peer: &Peer, host: &HostPool, blocks: &[(BlockKey, u32)], remote: &[i64]) -> Result<Vec<bool>> {
        let rails = peer.remote_agents.len();
        let slot = host.slot_bytes();
        let mut per_rail: Vec<Vec<(usize, usize)>> = vec![Vec::new(); rails];
        let mut present = vec![false; blocks.len()];
        let mut n = 0;
        for (i, (&(_, local), &r)) in blocks.iter().zip(remote).enumerate() {
            if r < 0 || r as u32 >= peer.nslots {
                continue;
            }
            present[i] = true;
            let raddr = peer.base as usize + r as usize * slot;
            per_rail[n % rails].push((raddr, host.slot_ptr(local) as usize));
            n += 1;
        }
        // Creating a request validates every descriptor, so each rail builds,
        // posts and waits for its own request on its own thread.
        let deadline = Instant::now() + Duration::from_secs(10);
        std::thread::scope(|scope| {
            let handles: Vec<_> = per_rail
                .iter()
                .enumerate()
                .filter(|(_, pairs)| !pairs.is_empty())
                .map(|(r, pairs)| {
                    let agent = &self.agents[r];
                    let peer_agent = &peer.remote_agents[r];
                    scope.spawn(move || -> Result<()> {
                        let x = agent.read(peer_agent, pairs, slot)?;
                        while !x.done()? {
                            if Instant::now() > deadline {
                                bail!("RDMA read on rail {r} timed out");
                            }
                            std::hint::spin_loop();
                        }
                        Ok(())
                    })
                })
                .collect();
            handles.into_iter().try_for_each(|h| h.join().expect("rail thread panicked"))
        })?;
        Ok(present)
    }
}
