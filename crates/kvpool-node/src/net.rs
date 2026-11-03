//! Cross-node block transfer: one NIXL agent per rail, each registering the
//! whole host pool, and a control connection per peer daemon.
//!
//! A pull pins the blocks on the holder (its `acquire`, which also promotes
//! disk-only blocks), reads them RDMA host-to-host striped over all rails,
//! and releases them. Pins live on the control connection, so a requester
//! that dies releases them by disconnecting.

use std::collections::HashMap;
use std::net::{TcpStream, ToSocketAddrs};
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
    peers: Mutex<HashMap<String, PeerState>>,
    // Registered memory outlives every agent, including failed setup and teardown.
    _host: Arc<HostPool>,
}

type PeerState = Arc<Mutex<Option<Arc<Peer>>>>;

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
    pub fn new(node: &str, rails: &[String], host: Arc<HostPool>) -> Result<Net> {
        let started = Instant::now();
        // Registration pins and maps the whole pool per NIC; the rails do it in parallel.
        let (base, len) = (host.base() as usize, host.len());
        let epoch = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
        let agents = std::thread::scope(|s| {
            let handles: Vec<_> = rails
                .iter()
                .enumerate()
                .map(|(i, dev)| {
                    s.spawn(move || -> Result<Agent> {
                        let a = Agent::new(&format!("{node}-{}-{epoch}-r{i}", std::process::id()), dev).with_context(|| format!("NIXL agent on {dev}"))?;
                        unsafe { a.register_dram(base as *mut u8, len) }.with_context(|| format!("register host pool on {dev}"))?;
                        Ok(a)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("rail setup panicked")).collect::<Result<Vec<_>>>()
        })?;
        info!(rails = agents.len(), secs = started.elapsed().as_secs_f64(), "RDMA rails ready");
        Ok(Net { node: node.to_string(), agents, peers: Mutex::new(HashMap::new()), _host: host })
    }

    pub fn hello(&self, host: &HostPool) -> Result<Reply> {
        let rails = self.agents.iter().map(|a| a.local_metadata().map(serde_bytes::ByteBuf::from)).collect::<Result<_>>()?;
        Ok(Reply::NetHello { node: self.node.clone(), rails, base: host.base() as u64, slot_bytes: host.slot_bytes() as u64, nslots: host.nslots() })
    }

    fn peer(&self, addr: &str) -> Result<Arc<Peer>> {
        // Dialling a failed peer must not hold the cache lock for healthy peers.
        let state = self.peers.lock().entry(addr.to_string()).or_default().clone();
        let mut cached = state.lock();
        if let Some(p) = cached.as_ref() {
            return Ok(p.clone());
        }
        let mut conn = connect_peer(addr)?;
        write_frame(&mut conn, &Request::NetHello { node: self.node.clone() }, None)?;
        let Some(Reply::NetHello { node, rails, base, slot_bytes, nslots }) = read_frame(&mut conn)? else { bail!("peer {addr} sent no net_hello") };
        anyhow::ensure!(
            slot_bytes > 0 && nslots > 0 && slot_bytes.checked_mul(nslots as u64).and_then(|n| base.checked_add(n)).is_some_and(|end| end <= usize::MAX as u64),
            "peer {addr} sent invalid pool geometry"
        );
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
            let c = connect_peer(addr)?;
            conns.push(Mutex::new(c));
        }
        info!(peer = addr, node, rails = n, "connected to peer");
        let p = Arc::new(Peer { conns, next: Default::default(), remote_agents, base, slot_bytes, nslots });
        *cached = Some(p.clone());
        Ok(p)
    }

    fn forget(&self, addr: &str, failed: &Arc<Peer>) {
        let state = self.peers.lock().get(addr).cloned();
        if let Some(state) = state {
            let mut cached = state.lock();
            if cached.as_ref().is_some_and(|p| Arc::ptr_eq(p, failed)) {
                *cached = None;
            }
        }
    }

    /// Copies `blocks` (key, local host slot) from the peer at `addr` into
    /// local slots of `host`. Returns which blocks arrived. Blocks the peer
    /// no longer holds are reported as missing, not as errors.
    /// # Safety
    /// Local slots must belong to this registered pool and remain exclusively
    /// reserved for this transfer until the call returns.
    pub unsafe fn pull(&self, addr: &str, host: &HostPool, blocks: &[(BlockKey, u32)]) -> Result<Vec<bool>> {
        anyhow::ensure!(std::ptr::eq(host, self._host.as_ref()), "pull destination is not the registered pool");
        let peer = self.peer(addr)?;
        let res = self.pull_once(addr, &peer, host, blocks);
        if res.is_err() {
            // A broken connection or agent state is rebuilt on the next pull.
            self.forget(addr, &peer);
        }
        res
    }

    fn pull_once(&self, addr: &str, peer: &Peer, host: &HostPool, blocks: &[(BlockKey, u32)]) -> Result<Vec<bool>> {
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
        let result = self.read_striped(peer, host, blocks, &remote);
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
        anyhow::ensure!(remote.len() == blocks.len(), "peer returned the wrong slot count");
        let slot = host.slot_bytes();
        let mut per_rail: Vec<Vec<(usize, usize)>> = vec![Vec::new(); rails];
        let mut present = vec![false; blocks.len()];
        let mut n = 0;
        for (i, (&(_, local), &r)) in blocks.iter().zip(remote).enumerate() {
            // Still filling after the acquire wait, or no longer held: not pulled this time.
            if r == crate::node::SLOT_PENDING || r == crate::node::SLOT_GONE {
                continue;
            }
            anyhow::ensure!(r >= 0 && r < peer.nslots as i64, "peer returned invalid slot {r}");
            anyhow::ensure!(local < host.nslots(), "invalid local slot {local}");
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
                        // Local fills are exclusively reserved and remote slots remain pinned
                        // on this control connection until all rail requests are released.
                        let x = unsafe { agent.read(peer_agent, pairs, slot) }?;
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

/// Bounded control-plane waits keep failed peers from holding fills forever.
pub(crate) fn connect_peer(addr: &str) -> Result<TcpStream> {
    let mut last = std::io::Error::other("peer address resolved to no endpoints");
    for endpoint in addr.to_socket_addrs()? {
        match TcpStream::connect_timeout(&endpoint, Duration::from_secs(5)) {
            Ok(c) => {
                c.set_nodelay(true)?;
                c.set_read_timeout(Some(Duration::from_secs(15)))?;
                c.set_write_timeout(Some(Duration::from_secs(5)))?;
                return Ok(c);
            }
            Err(e) => last = e,
        }
    }
    Err(last).with_context(|| format!("connect to peer {addr}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use kvpool_core::PAGE;

    #[test]
    fn late_failure_cannot_forget_a_replacement_peer_or_block_other_peers() {
        let host = Arc::new(HostPool::create("peer-cache", PAGE, 1, Some(1)).unwrap());
        let net = Net { node: "test".into(), agents: vec![], peers: Mutex::new(HashMap::new()), _host: host };
        let make_peer = || Arc::new(Peer { conns: vec![], next: Default::default(), remote_agents: vec![], base: 0, slot_bytes: PAGE as u64, nslots: 1 });
        let failed = make_peer();
        let replacement = make_peer();
        let pending: PeerState = Default::default();
        net.peers.lock().insert("pending".into(), pending.clone());
        net.peers.lock().insert("ready".into(), Arc::new(Mutex::new(Some(replacement.clone()))));
        let _dial = pending.lock();
        assert!(Arc::ptr_eq(&net.peer("ready").unwrap(), &replacement));
        net.forget("ready", &failed);
        assert!(Arc::ptr_eq(&net.peer("ready").unwrap(), &replacement));
        net.forget("ready", &replacement);
        assert!(net.peers.lock()["ready"].lock().is_none());
    }

    #[test]
    fn malformed_remote_slots_never_reach_rdma() {
        let host = Arc::new(HostPool::create("bad-slots", PAGE, 1, Some(1)).unwrap());
        let net = Net { node: "test".into(), agents: vec![], peers: Mutex::new(HashMap::new()), _host: host.clone() };
        let peer = Peer { conns: vec![], next: Default::default(), remote_agents: vec!["remote".into()], base: 0, slot_bytes: PAGE as u64, nslots: 1 };
        for slot in [-3, 1, (1i64 << 32), i64::MAX] {
            assert!(net.read_striped(&peer, &host, &[(BlockKey(1), 0)], &[slot]).is_err());
        }
        assert!(net.read_striped(&peer, &host, &[(BlockKey(1), 0)], &[]).is_err());
        assert!(net.read_striped(&peer, &host, &[(BlockKey(1), 1)], &[0]).is_err());
        for absent in [crate::node::SLOT_PENDING, crate::node::SLOT_GONE] {
            assert_eq!(net.read_striped(&peer, &host, &[(BlockKey(1), 0)], &[absent]).unwrap(), vec![false]);
        }
    }

    #[test]
    #[ignore = "requires a UCX mlx5_0 RDMA device"]
    fn registered_pool_lives_through_transfer_and_agent_teardown() {
        let source = Arc::new(HostPool::create("rdma-source", PAGE, 1, Some(1)).unwrap());
        let target = Arc::new(HostPool::create("rdma-target", PAGE, 1, Some(1)).unwrap());
        unsafe { source.slot_mut(0).fill(0x63) };
        let alive = Arc::downgrade(&source);
        let sender = Net::new("safety-source", &["mlx5_0".into()], source.clone()).unwrap();
        let receiver = Net::new("safety-target", &["mlx5_0".into()], target.clone()).unwrap();
        let remote = receiver.agents[0].load_remote(&sender.agents[0].local_metadata().unwrap()).unwrap();
        let pairs = [(source.base() as usize, target.base() as usize)];
        let transfer = unsafe { receiver.agents[0].read(&remote, &pairs, PAGE) }.unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !transfer.done().unwrap() {
            assert!(Instant::now() < deadline, "RDMA test transfer timed out");
            std::thread::yield_now();
        }
        drop(transfer);
        assert!(unsafe { target.slot(0) }.iter().all(|&b| b == 0x63));
        // Exercise release of a posted request without first polling it.
        let transfer = unsafe { receiver.agents[0].read(&remote, &pairs, PAGE) }.unwrap();
        drop(transfer);
        drop(receiver);
        drop(source);
        assert!(alive.upgrade().is_some());
        drop(sender);
        assert!(alive.upgrade().is_none());
    }
}
