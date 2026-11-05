//! The router's view of the cluster: which node holds which block (the
//! daemons' directory streams), which replica holds which block on its GPU
//! (the router's own record), the registered replicas with their latest load
//! report, and the RDMA traffic of every node.

use std::collections::{HashMap, VecDeque};

use kvpool_core::BlockKey;

use crate::config::Config;
use crate::gpu::GpuCache;
use crate::wire::{NodeCounters, ReplicaInfo};

pub type NodeId = usize;
pub type ReplicaId = usize;

/// Holder sets are 64-bit masks.
pub const MAX_NODES: usize = 64;
pub const MAX_REPLICAS: usize = 64;

/// RDMA traffic of one node, from its counters and from the transfers the
/// router started that the counters may not show yet.
#[derive(Debug, Default, Clone)]
pub struct Link {
    pub rx_rate: f64,
    pub tx_rate: f64,
    last: Option<(f64, u64, u64)>,
    booked: VecDeque<(f64, f64, f64)>,
}

impl Link {
    fn observe(&mut self, now: f64, rx_total: u64, tx_total: u64) {
        if let Some((t, rx, tx)) = self.last {
            let dt = now - t;
            if rx_total < rx || tx_total < tx {
                // The daemon restarted its counters.
                self.rx_rate = 0.0;
                self.tx_rate = 0.0;
            } else if dt > 0.05 {
                self.rx_rate = (rx_total - rx) as f64 / dt;
                self.tx_rate = (tx_total - tx) as f64 / dt;
            } else {
                return;
            }
        }
        self.last = Some((now, rx_total, tx_total));
    }

    fn book(&mut self, now: f64, window: f64, rx: f64, tx: f64) {
        while self.booked.front().is_some_and(|b| b.0 < now - window) {
            self.booked.pop_front();
        }
        self.booked.push_back((now, rx, tx));
    }

    fn booked(&self, now: f64, window: f64) -> (f64, f64) {
        self.booked.iter().filter(|b| b.0 >= now - window).fold((0.0, 0.0), |(rx, tx), b| (rx + b.1, tx + b.2))
    }

    /// Current receive and transmit load in bytes per second.
    pub fn load(&self, now: f64, window: f64) -> (f64, f64) {
        let (rx, tx) = self.booked(now, window);
        (self.rx_rate.max(rx / window), self.tx_rate.max(tx / window))
    }
}

#[derive(Debug, Clone)]
pub struct Node {
    /// Address the router connects to.
    pub addr: String,
    /// Address other daemons reach this one at (gather sources).
    pub peer_addr: String,
    pub up: bool,
    pub snapshot_done: bool,
    pub blocks: u64,
    pub link: Link,
    pub counters: Option<NodeCounters>,
}

/// Summary of a replica's latest report, reconciled with the router's own
/// bookings.
#[derive(Debug, Clone, Default)]
pub struct Report {
    /// Router time of arrival.
    pub at: f64,
    /// Prefill tokens left in the waiting and prefilling queues.
    pub work_tokens: f64,
    pub waiting: usize,
    pub prefilling: usize,
    pub decoding: u32,
    pub decoding_kv_tokens: u64,
    pub kv_usage: f32,
    pub step_ms: f32,
}

#[derive(Debug, Clone)]
pub struct Replica {
    pub info: ReplicaInfo,
    pub node: NodeId,
    pub registered: bool,
    pub gpu: GpuCache,
    pub prefill_tok_s: f64,
    pub report: Option<Report>,
    pub last_seq: u64,
    /// Router slots of the requests placed here and not finished.
    pub inflight: Vec<usize>,
}

pub struct ClusterView {
    pub nodes: Vec<Node>,
    pub replicas: Vec<Replica>,
    /// Directory key -> nodes holding a usable copy.
    directory: HashMap<u64, u64>,
    /// Directory key -> replicas holding it on GPU (router estimate).
    gpu_holders: HashMap<u64, u64>,
    by_engine: HashMap<String, ReplicaId>,
    by_instance: HashMap<u64, Vec<ReplicaId>>,
    block_tokens: u64,
    default_gpu_kv_tokens: u64,
    default_prefill_tok_s: f64,
}

impl ClusterView {
    /// `nodes`: (address to connect to, address peers use) per daemon.
    pub fn new(nodes: Vec<(String, String)>, cfg: &Config) -> Self {
        assert!(nodes.len() <= MAX_NODES, "at most {MAX_NODES} nodes");
        ClusterView {
            nodes: nodes
                .into_iter()
                .map(|(addr, peer_addr)| Node { addr, peer_addr, up: false, snapshot_done: false, blocks: 0, link: Link::default(), counters: None })
                .collect(),
            replicas: Vec::new(),
            directory: HashMap::new(),
            gpu_holders: HashMap::new(),
            by_engine: HashMap::new(),
            by_instance: HashMap::new(),
            block_tokens: cfg.block_tokens.max(1) as u64,
            default_gpu_kv_tokens: cfg.default_gpu_kv_tokens,
            default_prefill_tok_s: cfg.default_prefill_tok_s,
        }
    }

    pub fn holders(&self, key: u64) -> u64 {
        self.directory.get(&key).copied().unwrap_or(0)
    }

    pub fn gpu_mask(&self, key: u64) -> u64 {
        self.gpu_holders.get(&key).copied().unwrap_or(0)
    }

    pub fn directory_len(&self) -> usize {
        self.directory.len()
    }

    pub fn replica_by_engine(&self, engine_id: &str) -> Option<ReplicaId> {
        self.by_engine.get(engine_id).copied()
    }

    /// Registered replicas (every dp rank) of a Dynamo instance.
    pub fn replicas_of_instance(&self, instance_id: u64) -> &[ReplicaId] {
        self.by_instance.get(&instance_id).map_or(&[], |v| v.as_slice())
    }

    /// Applies one `dir_delta` frame: additions first, then removals, which
    /// is how the daemon splits a batch.
    pub fn apply_dir(&mut self, node: NodeId, present: &[u64], absent: &[u64], snapshot_done: bool) {
        let bit = 1u64 << node;
        let n = &mut self.nodes[node];
        n.up = true;
        n.snapshot_done |= snapshot_done;
        for k in present {
            let m = self.directory.entry(*k).or_default();
            if *m & bit == 0 {
                *m |= bit;
                n.blocks += 1;
            }
        }
        for k in absent {
            if let Some(m) = self.directory.get_mut(k) {
                if *m & bit != 0 {
                    *m &= !bit;
                    n.blocks -= 1;
                }
                if *m == 0 {
                    self.directory.remove(k);
                }
            }
        }
    }

    /// A subscription ended: the node's directory and traffic are unknown
    /// until it streams again.
    pub fn node_down(&mut self, node: NodeId) -> Vec<ReplicaId> {
        let bit = 1u64 << node;
        self.directory.retain(|_, m| {
            *m &= !bit;
            *m != 0
        });
        let n = &mut self.nodes[node];
        n.up = false;
        n.snapshot_done = false;
        n.blocks = 0;
        n.link = Link::default();
        n.counters = None;
        self.set_replicas(node, &[])
    }

    pub fn node_counters(&mut self, node: NodeId, c: &NodeCounters, now: f64) {
        let n = &mut self.nodes[node];
        n.link.observe(now, c.rdma_rx_bytes, c.rdma_tx_bytes);
        n.counters = Some(c.clone());
    }

    /// Records a transfer the router started.
    pub fn book_transfer(&mut self, now: f64, window: f64, dst: NodeId, srcs: &[(NodeId, f64)]) {
        let total: f64 = srcs.iter().map(|s| s.1).sum();
        self.nodes[dst].link.book(now, window, total, 0.0);
        for &(s, bytes) in srcs {
            self.nodes[s].link.book(now, window, 0.0, bytes);
        }
    }

    /// Free receive and transmit bandwidth of a node, never below
    /// `min_link_fraction` of capacity.
    pub fn link_headroom(&self, node: NodeId, now: f64, cfg: &Config) -> (f64, f64) {
        let (rx, tx) = self.nodes[node].link.load(now, cfg.link_window_s);
        let floor = cfg.nic_bytes_per_s * cfg.min_link_fraction;
        ((cfg.nic_bytes_per_s - rx).max(floor), (cfg.nic_bytes_per_s - tx).max(floor))
    }

    /// Replaces a node's registered replicas. A replica that comes back with
    /// another instance id (or on another node) restarted: its GPU estimate
    /// and report are dropped.
    pub fn set_replicas(&mut self, node: NodeId, list: &[ReplicaInfo]) -> Vec<ReplicaId> {
        let mut retired = Vec::new();
        for r in self.replicas.iter_mut().filter(|r| r.node == node) {
            r.registered = false;
        }
        for info in list {
            let tokens = if info.gpu_kv_tokens > 0 { info.gpu_kv_tokens } else { self.default_gpu_kv_tokens };
            let capacity = (tokens / self.block_tokens).max(1) as usize;
            match self.by_engine.get(&info.engine_id).copied() {
                Some(r) => {
                    let restarted = {
                        let rep = &self.replicas[r];
                        rep.node != node || rep.info.instance_id != info.instance_id || rep.info.dp_rank != info.dp_rank
                    };
                    if restarted || self.replicas[r].gpu.capacity() != capacity {
                        self.clear_gpu(r);
                        self.replicas[r].gpu = GpuCache::new(capacity);
                    }
                    let rep = &mut self.replicas[r];
                    if restarted {
                        retired.push(r);
                        rep.report = None;
                        rep.last_seq = 0;
                        rep.prefill_tok_s = self.default_prefill_tok_s;
                    }
                    rep.node = node;
                    rep.info = info.clone();
                    rep.registered = true;
                }
                None => {
                    assert!(self.replicas.len() < MAX_REPLICAS, "at most {MAX_REPLICAS} replicas");
                    self.by_engine.insert(info.engine_id.clone(), self.replicas.len());
                    self.replicas.push(Replica {
                        info: info.clone(),
                        node,
                        registered: true,
                        gpu: GpuCache::new(capacity),
                        prefill_tok_s: self.default_prefill_tok_s,
                        report: None,
                        last_seq: 0,
                        inflight: Vec::new(),
                    });
                }
            }
        }
        let removed: Vec<_> = self.replicas.iter().enumerate().filter(|(_, r)| r.node == node && !r.registered).map(|(r, _)| r).collect();
        for r in removed {
            self.clear_gpu(r);
            let rep = &mut self.replicas[r];
            rep.report = None;
            rep.last_seq = 0;
            rep.prefill_tok_s = self.default_prefill_tok_s;
            retired.push(r);
        }
        self.by_instance.clear();
        for (r, rep) in self.replicas.iter().enumerate().filter(|(_, rep)| rep.registered) {
            self.by_instance.entry(rep.info.instance_id).or_default().push(r);
        }
        retired.sort_unstable();
        retired.dedup();
        retired
    }

    /// Records a prompt as resident on a replica's GPU.
    pub fn gpu_insert(&mut self, r: ReplicaId, keys: &[BlockKey], now: f64) {
        let (mut added, mut evicted) = (Vec::new(), Vec::new());
        self.replicas[r].gpu.insert_chain(keys, now, &mut added, &mut evicted);
        let bit = 1u64 << r;
        for k in added {
            *self.gpu_holders.entry(k).or_default() |= bit;
        }
        self.drop_gpu_holder(r, &evicted);
    }

    fn clear_gpu(&mut self, r: ReplicaId) {
        let mut evicted = Vec::new();
        self.replicas[r].gpu.clear(&mut evicted);
        self.drop_gpu_holder(r, &evicted);
    }

    fn drop_gpu_holder(&mut self, r: ReplicaId, keys: &[u64]) {
        let bit = 1u64 << r;
        for k in keys {
            if let Some(m) = self.gpu_holders.get_mut(k) {
                *m &= !bit;
                if *m == 0 {
                    self.gpu_holders.remove(k);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(engine: &str, instance: u64) -> ReplicaInfo {
        ReplicaInfo { engine_id: engine.into(), instance_id: instance, dp_rank: 0, endpoint: String::new(), gpu_kv_tokens: 64 * 100 }
    }

    #[test]
    fn directory_follows_deltas_and_forgets_lost_nodes() {
        let cfg = Config::default();
        let mut v = ClusterView::new(vec![("a".into(), "a".into()), ("b".into(), "b".into())], &cfg);
        v.apply_dir(0, &[1, 2, 3], &[], true);
        v.apply_dir(1, &[2, 3], &[], true);
        v.apply_dir(0, &[], &[3], false);
        assert_eq!((v.holders(1), v.holders(2), v.holders(3)), (0b01, 0b11, 0b10));
        assert_eq!((v.nodes[0].blocks, v.nodes[1].blocks), (2, 2));
        v.node_down(1);
        assert_eq!((v.holders(2), v.holders(3)), (0b01, 0));
        assert!(!v.nodes[1].snapshot_done);
    }

    #[test]
    fn restarted_replicas_lose_their_gpu_estimate() {
        let cfg = Config::default();
        let mut v = ClusterView::new(vec![("a".into(), "a".into())], &cfg);
        v.set_replicas(0, &[info("e0", 10), info("e1", 11)]);
        assert_eq!(v.replicas_of_instance(11), &[1]);
        v.gpu_insert(0, &[BlockKey(5)], 0.0);
        assert_eq!(v.gpu_mask(5), 1);
        v.set_replicas(0, &[info("e0", 10)]);
        assert!(!v.replicas[1].registered);
        assert!(v.replicas_of_instance(11).is_empty());
        assert_eq!(v.gpu_mask(5), 1, "re-registration under the same instance keeps the cache");
        v.set_replicas(0, &[info("e0", 12)]);
        assert_eq!(v.gpu_mask(5), 0);
        assert_eq!(v.replicas_of_instance(12), &[0]);
    }

    #[test]
    fn link_load_counts_counters_and_bookings() {
        let cfg = Config::default();
        let mut v = ClusterView::new(vec![("a".into(), "a".into()), ("b".into(), "b".into())], &cfg);
        let c = |rx: u64| NodeCounters { rdma_rx_bytes: rx, ..Default::default() };
        v.node_counters(0, &c(0), 0.0);
        v.node_counters(0, &c(150_000_000_000), 1.0);
        let (rx_free, tx_free) = v.link_headroom(0, 1.0, &cfg);
        assert!((rx_free - 50e9).abs() < 1.0 && tx_free == cfg.nic_bytes_per_s);
        v.book_transfer(1.0, 1.0, 1, &[(0, 30e9)]);
        assert!((v.link_headroom(0, 1.0, &cfg).1 - 170e9).abs() < 1.0);
        assert!((v.link_headroom(1, 1.0, &cfg).0 - 170e9).abs() < 1.0);
        assert_eq!(v.link_headroom(1, 2.5, &cfg).0, cfg.nic_bytes_per_s, "bookings age out");
        v.book_transfer(3.0, 1.0, 1, &[(0, 1e12)]);
        assert_eq!(v.link_headroom(1, 3.0, &cfg).0, cfg.nic_bytes_per_s * cfg.min_link_fraction);
    }
}
