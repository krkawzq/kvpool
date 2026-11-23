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
    agents: Vec<Arc<Agent>>,
    workers: Vec<RailWorker>,
    peer_connections: usize,
    peers: Mutex<HashMap<String, PeerState>>,
    // Registered memory outlives every agent, including failed setup and teardown.
    _host: Arc<HostPool>,
}

type PeerState = Arc<Mutex<Option<Arc<Peer>>>>;

struct RailJob {
    remote: String,
    pairs: Vec<(usize, usize)>,
    slot_bytes: usize,
    deadline: Instant,
    done: crossbeam_channel::Sender<Result<()>>,
}

struct RailWorker {
    jobs: Option<crossbeam_channel::Sender<RailJob>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for RailWorker {
    fn drop(&mut self) {
        self.jobs.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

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
    pub fn new(node: &str, rails: &[String], host: Arc<HostPool>, peer_connections: usize, queue_depth: usize) -> Result<Net> {
        anyhow::ensure!(peer_connections > 0 && queue_depth > 0, "peer connections and rail queue depth must be positive");
        let started = Instant::now();
        // Registration pins and maps the whole pool per NIC; the rails do it in parallel.
        let (base, len) = (host.base() as usize, host.len());
        let epoch = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
        let agents = std::thread::scope(|s| {
            let handles: Vec<_> = rails
                .iter()
                .enumerate()
                .map(|(i, dev)| {
                    s.spawn(move || -> Result<Arc<Agent>> {
                        let a = Agent::new(&format!("{node}-{}-{epoch}-r{i}", std::process::id()), dev).with_context(|| format!("NIXL agent on {dev}"))?;
                        unsafe { a.register_dram(base as *mut u8, len) }.with_context(|| format!("register host pool on {dev}"))?;
                        Ok(Arc::new(a))
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("rail setup panicked")).collect::<Result<Vec<_>>>()
        })?;
        info!(rails = agents.len(), secs = started.elapsed().as_secs_f64(), "RDMA rails ready");
        Self::from_agents(node, agents, host, peer_connections, queue_depth)
    }

    fn from_agents(node: &str, agents: Vec<Arc<Agent>>, host: Arc<HostPool>, peer_connections: usize, queue_depth: usize) -> Result<Self> {
        let mut workers = Vec::new();
        for (i, agent) in agents.iter().enumerate() {
            let (tx, rx) = crossbeam_channel::bounded(queue_depth);
            let (agent, host) = (agent.clone(), host.clone());
            let thread = std::thread::Builder::new().name(format!("rdma-{i}")).spawn(move || serve_rail(agent, host, rx))?;
            workers.push(RailWorker { jobs: Some(tx), thread: Some(thread) });
        }
        Ok(Net { node: node.to_string(), agents, workers, peer_connections, peers: Mutex::new(HashMap::new()), _host: host })
    }

    #[cfg(test)]
    pub(crate) fn tcp_for_test(node: &str, host: Arc<HostPool>, rails: usize, connections: usize, queue: usize) -> Self {
        let epoch = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let agents = (0..rails).map(|i| {
            let agent = Agent::tcp_for_test(&format!("{node}-{}-{epoch}-{i}", std::process::id())).unwrap();
            unsafe { agent.register_dram(host.base(), host.len()) }.unwrap();
            Arc::new(agent)
        }).collect();
        Self::from_agents(node, agents, host, connections, queue).unwrap()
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
        for _ in 1..self.peer_connections {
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
            if matches!(r, crate::node::SLOT_PENDING | crate::node::SLOT_GONE | crate::node::SLOT_BUSY) {
                continue;
            }
            anyhow::ensure!(r >= 0 && r < peer.nslots as i64, "peer returned invalid slot {r}");
            anyhow::ensure!(local < host.nslots(), "invalid local slot {local}");
            present[i] = true;
            let raddr = peer.base as usize + r as usize * slot;
            per_rail[n % rails].push((raddr, host.slot_ptr(local) as usize));
            n += 1;
        }
        // Each rail has one permanent submit/completion thread. Multiple pulls
        // overlap on it without multiplying polling threads by fetch concurrency.
        let deadline = Instant::now() + Duration::from_secs(10);
        let (done, completed) = crossbeam_channel::unbounded();
        let mut submitted = 0;
        let mut first_error = None;
        for (r, pairs) in per_rail.into_iter().enumerate().filter(|(_, p)| !p.is_empty()) {
            let job = RailJob { remote: peer.remote_agents[r].clone(), pairs, slot_bytes: slot, deadline, done: done.clone() };
            match self.workers[r].jobs.as_ref().expect("live rail").send(job) {
                Ok(()) => submitted += 1,
                Err(_) => { first_error = Some(anyhow::anyhow!("RDMA rail {r} is unavailable")); }
            }
        }
        drop(done);
        // A failed rail must not release source pins or destination slots before
        // every other submitted rail has drained its DMA and released its request.
        for _ in 0..submitted {
            let result = completed.recv().unwrap_or_else(|_| Err(anyhow::anyhow!("RDMA completion worker exited")));
            if let Err(error) = result {
                if first_error.is_none() { first_error = Some(error); }
            }
        }
        if let Some(error) = first_error { return Err(error); }
        Ok(present)
    }
}

fn serve_rail(agent: Arc<Agent>, host: Arc<HostPool>, jobs: crossbeam_channel::Receiver<RailJob>) {
    struct Active<'a> {
        transfer: crate::nixl::Xfer<'a>,
        deadline: Instant,
        done: crossbeam_channel::Sender<Result<()>>,
    }
    let mut active = Vec::<Active<'_>>::new();
    let mut open = true;
    while open || !active.is_empty() {
        let incoming = if active.is_empty() {
            jobs.recv().map_err(|_| crossbeam_channel::RecvTimeoutError::Disconnected)
        } else if open {
            jobs.recv_timeout(Duration::from_micros(50))
        } else {
            std::thread::sleep(Duration::from_micros(50));
            Err(crossbeam_channel::RecvTimeoutError::Timeout)
        };
        let mut next = match incoming {
            Ok(job) => Some(job),
            Err(crossbeam_channel::RecvTimeoutError::Disconnected) => { open = false; None }
            Err(crossbeam_channel::RecvTimeoutError::Timeout) => None,
        };
        loop {
            if let Some(job) = next.take() {
                // The caller retains registered destination fills and source read
                // leases until the completion is sent after Xfer has been dropped.
                match unsafe { agent.read(&job.remote, &job.pairs, job.slot_bytes) } {
                    Ok(transfer) => active.push(Active { transfer, deadline: job.deadline, done: job.done }),
                    Err(error) => { let _ = job.done.send(Err(error)); }
                }
            }
            match jobs.try_recv() {
                Ok(job) => next = Some(job),
                Err(crossbeam_channel::TryRecvError::Empty) => break,
                Err(crossbeam_channel::TryRecvError::Disconnected) => { open = false; break; }
            }
        }
        let mut i = 0;
        while i < active.len() {
            let result = match active[i].transfer.done() {
                Ok(false) if Instant::now() < active[i].deadline => { i += 1; continue; }
                Ok(false) => Err(anyhow::anyhow!("RDMA read timed out")),
                Ok(true) => Ok(()),
                Err(error) => Err(error),
            };
            let task = active.swap_remove(i);
            drop(task.transfer);
            let _ = task.done.send(result);
        }
    }
    drop(active);
    drop(agent);
    drop(host);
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
        let net = Net { node: "test".into(), agents: vec![], workers: vec![], peer_connections: 8, peers: Mutex::new(HashMap::new()), _host: host };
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
        let net = Net { node: "test".into(), agents: vec![], workers: vec![], peer_connections: 8, peers: Mutex::new(HashMap::new()), _host: host.clone() };
        let peer = Peer { conns: vec![], next: Default::default(), remote_agents: vec!["remote".into()], base: 0, slot_bytes: PAGE as u64, nslots: 1 };
        for slot in [-4, 1, (1i64 << 32), i64::MAX] {
            assert!(net.read_striped(&peer, &host, &[(BlockKey(1), 0)], &[slot]).is_err());
        }
        assert!(net.read_striped(&peer, &host, &[(BlockKey(1), 0)], &[]).is_err());
        assert!(net.read_striped(&peer, &host, &[(BlockKey(1), 1)], &[0]).is_err());
        for absent in [crate::node::SLOT_PENDING, crate::node::SLOT_GONE, crate::node::SLOT_BUSY] {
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
        let sender = Net::new("safety-source", &["mlx5_0".into()], source.clone(), 8, 8).unwrap();
        let receiver = Net::new("safety-target", &["mlx5_0".into()], target.clone(), 8, 8).unwrap();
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

    #[test]
    fn native_ucx_multiplexes_concurrent_rail_requests_and_drains_a_failed_pull() {
        let source = Arc::new(HostPool::create("mux-source", PAGE, 128, Some(128)).unwrap());
        let target = Arc::new(HostPool::create("mux-target", PAGE, 128, Some(128)).unwrap());
        for i in 0..128u32 { unsafe { source.slot_mut(i).fill(i as u8) }; }
        let sender = Net::tcp_for_test("mux-source", source.clone(), 8, 8, 8);
        let receiver = Net::tcp_for_test("mux-target", target.clone(), 8, 8, 8);
        let remote_agents = receiver.agents.iter().zip(&sender.agents)
            .map(|(a, b)| a.load_remote(&b.local_metadata().unwrap()).unwrap()).collect();
        let mut peer = Peer { conns: vec![], next: Default::default(), remote_agents,
                              base: source.base() as u64, slot_bytes: PAGE as u64, nslots: 128 };
        std::thread::scope(|scope| {
            for batch in 0..8u32 {
                let (receiver, target, peer) = (&receiver, &target, &peer);
                scope.spawn(move || {
                    let slots: Vec<_> = (batch * 16..(batch + 1) * 16).collect();
                    let blocks: Vec<_> = slots.iter().map(|&i| (BlockKey(i as u128 + 1), i)).collect();
                    let remote: Vec<_> = slots.iter().map(|&i| i as i64).collect();
                    assert_eq!(receiver.read_striped(peer, target, &blocks, &remote).unwrap(), vec![true; 16]);
                });
            }
        });
        for i in 0..128u32 { assert!(unsafe { target.slot(i) }.iter().all(|&b| b == i as u8)); }
        let correct = peer.remote_agents[3].clone();
        peer.remote_agents[3] = "missing-test-agent".into();
        let blocks: Vec<_> = (0..8).map(|i| (BlockKey(i as u128 + 1), i)).collect();
        let remote: Vec<_> = (0..8).map(i64::from).collect();
        assert!(receiver.read_striped(&peer, &target, &blocks, &remote).is_err());
        peer.remote_agents[3] = correct;
        assert!(receiver.read_striped(&peer, &target, &blocks, &remote).is_ok());
    }
}
