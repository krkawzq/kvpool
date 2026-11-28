//! Simulated clusters for tests and `kvpool-router-sim`.
//!
//! [`Harness`] drives one [`Router`] core with simulated time and feeds it
//! exactly the protocol messages daemons send (hello replies, directory
//! snapshots and deltas with per-shard sequences, replica lists, load
//! reports, GPU events, node statistics), so the scenarios exercise the
//! same paths as the service. Every fed frame is logged, so a second router
//! can be rebuilt from the log (high availability: state is only what the
//! subscriptions carry).
//!
//! Scenarios (each returns an [`Outcome`] with its measurements, or the
//! first failed check):
//! - [`restarts`]: replicas re-register over and over (and names come and
//!   go) while requests are routed, started and finished;
//! - [`multimodal`]: `tokens` input with per-block extra hashes, and
//!   `cacheable = false`;
//! - [`scale`]: many replicas and nodes, a deep directory, 1000 requests in
//!   flight; route latency quantiles;
//! - [`gpu_gap`]: a lost GPU event frame, `gpu_resync`, snapshot recovery;
//! - [`expiry`]: hold deadlines, extension by a progressing predecessor,
//!   placements no report shows;
//! - [`failover`]: a standby rebuilt from the subscription log decides like
//!   the primary; activity moves with the traffic, and so do gathers;
//! - [`agentic`]: a closed-loop cluster model (FIFO prefill per replica,
//!   GPU LRU, pools with publication delay, RDMA pulls) under a synthetic
//!   multi-turn long-context trace, comparing policies.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::time::Instant;

use anyhow::{ensure, Result};
use kvpool_core::{
    BlockExtra, BlockKey, ClassId, GpuEvent, GroupKind, GroupSpec, KeyList, LoadReport, PoolEpoch, QueuedRequest, ReplicaGeneration, ReplicaName, ReplicaSpec, Replication, Schema,
    SessionId, TransferCounters, SHARDS,
};
use kvpool_proto::front::{Held, LookupReply, LookupRequest, Outcome as Lifecycle, RouteInput, RouteRequest, Routed, TokenList};
use kvpool_proto::hello::{HelloReply, Limits, ServerKind, PROTO_MAJOR, PROTO_MINOR};
use kvpool_proto::stream::{ClassUsage, DirDelta, DirSnapshot, Gather, GpuEvents, Heartbeat, NodeStats, ReplicaState, Replicas, XferStat};
use kvpool_proto::{DaemonRequest, DaemonResponse, FrontResponse, WireError};

use crate::config::{Config, Policy};
use crate::placement::{Origin, Output, Router};
use crate::timers::{diff_s, secs, Time};
use crate::view::NodeId;

pub const FP: u64 = 0xd5f4_1a64;
pub const BLOCK_TOKENS: u32 = 64;
pub const BLOCK_BYTES: u64 = 116_928;

/// The deployment's schema: one cacheable full-attention group 8.
pub fn test_schema() -> Schema {
    Schema {
        name: "dsv41-flash-tp4".into(),
        fingerprint: FP,
        block_tokens: BLOCK_TOKENS,
        min_useful_hit_tokens: 192,
        groups: vec![GroupSpec {
            id: 8,
            kind: GroupKind::Full,
            bytes_per_block: BLOCK_BYTES,
            replication: Replication::Replicated { ranks: 4 },
            cacheable: true,
            block_tokens: None,
        }],
    }
}

pub fn name(s: &str) -> ReplicaName {
    ReplicaName::new(s).expect("valid replica name")
}

pub fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Key of a block with content `content` after `parent`: a stand-in for the
/// key rule with the same chaining (equal prefixes, equal keys).
pub fn key_of(parent: BlockKey, content: u64) -> BlockKey {
    let lo = mix64(parent.0 as u64 ^ mix64(content));
    let hi = mix64(lo ^ (parent.0 >> 64) as u64 ^ 0x5bd1_e995);
    BlockKey((((hi as u128) << 64) | lo as u128).max(1))
}

/// `n` chained keys of a sequence identified by `base`; a shorter chain of
/// the same base is a prefix of a longer one.
pub fn chain(base: u64, n: usize) -> Vec<BlockKey> {
    extend(&[], base, 0, n)
}

/// `keys` extended by `n` blocks of sequence `base` starting at block `from`.
pub fn extend(keys: &[BlockKey], base: u64, from: usize, n: usize) -> Vec<BlockKey> {
    let mut out = keys.to_vec();
    let mut p = keys.last().copied().unwrap_or(BlockKey::NONE);
    for i in from..from + n {
        p = key_of(p, mix64(base) ^ i as u64);
        out.push(p);
    }
    out
}

/// Deterministic generator (SplitMix64).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix64(self.0)
    }

    pub fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n.max(1) as u64) as usize
    }

    pub fn exp(&mut self, mean: f64) -> f64 {
        -mean * (1.0 - self.f64()).max(1e-12).ln()
    }
}

/// What the harness fed the router, for replay into another router.
#[derive(Clone)]
pub enum Feed {
    Up(HelloReply),
    Down,
    Frame(DaemonResponse),
}

pub struct Harness {
    pub router: Router,
    pub now: Time,
    pub out: Vec<Output>,
    pub log: Vec<(Time, NodeId, Feed)>,
    pub schema: Schema,
    pub replicas: Vec<Vec<ReplicaState>>,
    seqs: Vec<Vec<u64>>,
    gpu_seq: HashMap<ReplicaName, u64>,
    load_seq: HashMap<ReplicaName, u64>,
    gpu_capacity_blocks: u64,
    next_req: u64,
}

pub fn node_name(n: usize) -> String {
    format!("n{n}")
}

pub fn hello_reply(node: usize) -> HelloReply {
    HelloReply {
        proto_major: PROTO_MAJOR,
        proto_minor: PROTO_MINOR,
        server: ServerKind::Daemon,
        server_name: format!("kvpool-node@{}", node_name(node)),
        node: node_name(node),
        session: SessionId(1),
        pool: None,
        limits: Limits::default(),
        active: false,
    }
}

impl Harness {
    pub fn new(cfg: Config, nodes: usize, per_node: usize) -> Self {
        Self::with(cfg, test_schema(), nodes, per_node, 9_000_000 / BLOCK_TOKENS as u64)
    }

    pub fn with(cfg: Config, schema: Schema, nodes: usize, per_node: usize, gpu_capacity_blocks: u64) -> Self {
        let addrs = (0..nodes).map(|i| (format!("{}:7701", node_name(i)), format!("10.0.0.{i}:7701"))).collect();
        let router = Router::new(cfg, vec![schema.clone()], addrs, 0);
        let mut h = Harness {
            router,
            now: 0,
            out: Vec::new(),
            log: Vec::new(),
            schema,
            replicas: vec![Vec::new(); nodes],
            seqs: vec![vec![0; SHARDS as usize]; nodes],
            gpu_seq: HashMap::new(),
            load_seq: HashMap::new(),
            gpu_capacity_blocks,
            next_req: 0,
        };
        for n in 0..nodes {
            let list: Vec<ReplicaState> = (0..per_node).map(|j| h.state(n, &format!("{}/r{j}", node_name(n)), 1, true)).collect();
            h.replicas[n] = list;
            h.up(n);
        }
        h
    }

    pub fn rname(node: usize, j: usize) -> ReplicaName {
        name(&format!("{}/r{j}", node_name(node)))
    }

    fn state(&self, node: usize, n: &str, generation: u64, attached: bool) -> ReplicaState {
        let mut attrs = std::collections::BTreeMap::new();
        attrs.insert("dynamo.instance_id".into(), format!("{}", mix64(generation ^ n.len() as u64) % 1_000_000));
        ReplicaState {
            spec: ReplicaSpec { name: name(n), node: node_name(node), schema_fp: self.schema.fingerprint, gpu_capacity_blocks: self.gpu_capacity_blocks, attrs },
            generation: ReplicaGeneration(generation),
            attached,
            since_ms: 0,
        }
    }

    pub fn collect(&mut self) -> Vec<Output> {
        let o = self.router.take_output();
        self.out.extend(o.iter().cloned());
        o
    }

    pub fn take(&mut self) -> Vec<Output> {
        std::mem::take(&mut self.out)
    }

    pub fn feed(&mut self, node: usize, resp: DaemonResponse) -> Vec<Output> {
        self.log.push((self.now, node as NodeId, Feed::Frame(resp.clone())));
        self.router.daemon_frame(self.now, node as NodeId, resp);
        self.collect()
    }

    /// The subscription to `node` comes up: hello, empty snapshots of every
    /// shard, its replicas.
    pub fn up(&mut self, node: usize) {
        let r = hello_reply(node);
        self.log.push((self.now, node as NodeId, Feed::Up(r.clone())));
        self.router.daemon_up(self.now, node as NodeId, &r);
        self.seqs[node] = vec![0; SHARDS as usize];
        for s in 0..SHARDS {
            self.feed(node, DaemonResponse::DirSnapshot(DirSnapshot { shard: s, seq: 0, keys: KeyList::default(), last: true }));
        }
        self.send_replicas(node);
        self.feed(node, DaemonResponse::SnapshotsDone);
    }

    pub fn down(&mut self, node: usize) {
        self.log.push((self.now, node as NodeId, Feed::Down));
        self.router.daemon_down(self.now, node as NodeId);
        self.collect();
    }

    pub fn send_replicas(&mut self, node: usize) -> Vec<Output> {
        let rs = Replicas { node: node_name(node), replicas: self.replicas[node].clone() };
        self.feed(node, DaemonResponse::Replicas(rs))
    }

    fn find(&self, n: &ReplicaName) -> Option<(usize, usize)> {
        self.replicas.iter().enumerate().find_map(|(node, l)| l.iter().position(|s| &s.spec.name == n).map(|j| (node, j)))
    }

    /// The replica's scheduler registers again (generation + 1).
    pub fn reregister(&mut self, n: &ReplicaName, attached: bool) -> Vec<Output> {
        let (node, j) = self.find(n).expect("known replica");
        let st = &mut self.replicas[node][j];
        st.generation = ReplicaGeneration(st.generation.0 + 1);
        st.attached = attached;
        self.gpu_seq.remove(n);
        self.load_seq.remove(n);
        self.send_replicas(node)
    }

    pub fn set_attached(&mut self, n: &ReplicaName, attached: bool) -> Vec<Output> {
        let (node, j) = self.find(n).expect("known replica");
        self.replicas[node][j].attached = attached;
        self.send_replicas(node)
    }

    pub fn add_replica(&mut self, node: usize, n: &str) -> Vec<Output> {
        let st = self.state(node, n, 1, true);
        self.replicas[node].push(st);
        self.send_replicas(node)
    }

    pub fn remove_replica(&mut self, n: &ReplicaName) -> Vec<Output> {
        let (node, j) = self.find(n).expect("known replica");
        self.replicas[node].remove(j);
        self.send_replicas(node)
    }

    pub fn generation(&self, n: &ReplicaName) -> u64 {
        self.find(n).map_or(0, |(node, j)| self.replicas[node][j].generation.0)
    }

    fn by_shard(keys: &[BlockKey]) -> Vec<Vec<BlockKey>> {
        let mut v = vec![Vec::new(); SHARDS as usize];
        for k in keys {
            v[k.shard() as usize].push(*k);
        }
        v
    }

    /// The node now holds `keys` (one delta per touched shard).
    pub fn publish(&mut self, node: usize, keys: &[BlockKey]) -> Vec<Output> {
        self.flip(node, keys, true)
    }

    pub fn unpublish(&mut self, node: usize, keys: &[BlockKey]) -> Vec<Output> {
        self.flip(node, keys, false)
    }

    fn flip(&mut self, node: usize, keys: &[BlockKey], present: bool) -> Vec<Output> {
        let mut out = Vec::new();
        for (s, ks) in Self::by_shard(keys).into_iter().enumerate() {
            if ks.is_empty() {
                continue;
            }
            let base = self.seqs[node][s];
            self.seqs[node][s] += 1;
            let (p, a) = if present { (KeyList(ks), KeyList::default()) } else { (KeyList::default(), KeyList(ks)) };
            out.extend(self.feed(node, DaemonResponse::DirDelta(DirDelta { shard: s as u16, base_seq: base, seq: base + 1, present: p, absent: a })));
        }
        out
    }

    /// A delta frame of `shard` is lost on the way (the daemon's sequence moves on).
    pub fn lose_delta(&mut self, node: usize, shard: usize) {
        self.seqs[node][shard] += 1;
    }

    pub fn shard_seq(&self, node: usize, shard: usize) -> u64 {
        self.seqs[node][shard]
    }

    pub fn heartbeat(&mut self, node: usize) -> Vec<Output> {
        let hb = Heartbeat { node: node_name(node), epoch: PoolEpoch(1), at_ms: diff_s(self.now, 0) as u64 * 1000, seqs: self.seqs[node].clone() };
        self.feed(node, DaemonResponse::Heartbeat(hb))
    }

    /// A full snapshot of one shard of `node` holding `keys`.
    pub fn snapshot(&mut self, node: usize, shard: u16, keys: &[BlockKey]) -> Vec<Output> {
        let seq = self.seqs[node][shard as usize];
        let ks: Vec<BlockKey> = keys.iter().copied().filter(|k| k.shard() == shard).collect();
        self.feed(node, DaemonResponse::DirSnapshot(DirSnapshot { shard, seq, keys: KeyList(ks), last: true }))
    }

    pub fn gpu_events(&mut self, n: &ReplicaName, events: Vec<GpuEvent>) -> Vec<Output> {
        let (node, _) = self.find(n).expect("known replica");
        let seq = self.gpu_seq.entry(n.clone()).or_insert(0);
        *seq += 1;
        let seq = *seq;
        let ev = GpuEvents { replica: n.clone(), generation: ReplicaGeneration(self.generation(n)), seq, events };
        self.feed(node, DaemonResponse::GpuEvents(ev))
    }

    /// A GPU events frame of `n` is lost.
    pub fn lose_gpu_frame(&mut self, n: &ReplicaName) {
        *self.gpu_seq.entry(n.clone()).or_insert(0) += 1;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn report(&mut self, n: &ReplicaName, waiting: Vec<QueuedRequest>, prefilling: Vec<QueuedRequest>, decoding: u32, decoding_kv: u64, step: (u32, f32), transfer: TransferCounters) -> Vec<Output> {
        let (node, _) = self.find(n).expect("known replica");
        let seq = self.load_seq.entry(n.clone()).or_insert(0);
        *seq += 1;
        let load = LoadReport {
            replica: n.clone(),
            seq: *seq,
            at_ms: self.now / 1000,
            waiting,
            prefilling,
            decoding,
            decoding_kv_tokens: decoding_kv,
            kv_usage: 0.0,
            step_tokens: step.0,
            step_ms: step.1,
            step_prefill_tokens: step.0,
            transfer,
        };
        self.feed(node, DaemonResponse::ReplicaLoad(load))
    }

    /// `node_stats` with one slot class of `host_slots`, `host_used` in use.
    pub fn host_usage(&mut self, node: usize, host_slots: u32, host_used: u32) -> Vec<Output> {
        let classes = vec![ClassUsage { class: ClassId(0), host_slots, host_free: host_slots - host_used, disk_slots: 1 << 20, disk_free: 1 << 19 }];
        let s = NodeStats { node: node_name(node), epoch: PoolEpoch(1), at_ms: self.now / 1000, rails_up: 8, rails_total: 8, classes, ..Default::default() };
        self.feed(node, DaemonResponse::NodeStats(s))
    }

    pub fn node_stats(&mut self, node: usize, pull: XferStat, read_bytes: u64) -> Vec<Output> {
        let s = NodeStats { node: node_name(node), epoch: PoolEpoch(1), at_ms: self.now / 1000, rdma_pull: pull, rdma_read_bytes: read_bytes, rails_up: 8, rails_total: 8, ..Default::default() };
        self.feed(node, DaemonResponse::NodeStats(s))
    }

    /// Moves time forward by `s` seconds, firing every timer at its time.
    pub fn advance(&mut self, s: f64) -> Vec<Output> {
        let target = self.now + secs(s);
        self.run_until(target)
    }

    pub fn run_until(&mut self, target: Time) -> Vec<Output> {
        let mut out = Vec::new();
        while let Some(d) = self.router.next_deadline().filter(|&d| d <= target) {
            self.now = self.now.max(d);
            self.router.tick(self.now);
            out.extend(self.collect());
        }
        self.now = self.now.max(target);
        out
    }

    pub fn origin(&mut self) -> Origin {
        self.next_req += 1;
        Origin { conn: 1, req_id: self.next_req }
    }

    pub fn request(id: &str, keys: Vec<BlockKey>, prompt_tokens: u32) -> RouteRequest {
        RouteRequest {
            id: id.into(),
            schema: "dsv41-flash-tp4".into(),
            tenant: Vec::new(),
            adapter: None,
            input: RouteInput::Keys { group: 8, keys: KeyList(keys) },
            prompt_tokens,
            extra_block_hashes: Vec::new(),
            cacheable: true,
            candidates: Vec::new(),
            session: None,
        }
    }

    /// Routes `keys` with a prompt of their blocks plus 10 tokens.
    pub fn route(&mut self, id: &str, keys: Vec<BlockKey>) -> Vec<Output> {
        let p = keys.len() as u32 * BLOCK_TOKENS + 10;
        self.route_req(Self::request(id, keys, p))
    }

    pub fn route_req(&mut self, req: RouteRequest) -> Vec<Output> {
        let o = self.origin();
        self.router.route(self.now, o, req, None);
        self.collect()
    }

    /// Looks up `keys` with a prompt of `prompt_tokens`.
    pub fn lookup(&mut self, keys: Vec<BlockKey>, prompt_tokens: u32) -> Result<LookupReply, WireError> {
        let req = LookupRequest {
            schema: "dsv41-flash-tp4".into(),
            tenant: Vec::new(),
            adapter: None,
            input: RouteInput::Keys { group: 8, keys: KeyList(keys) },
            prompt_tokens,
            extra_block_hashes: Vec::new(),
            candidates: Vec::new(),
        };
        self.router.lookup(self.now, req, None)
    }

    pub fn started(&mut self, id: &str) -> Vec<Output> {
        self.router.started(self.now, None, id);
        self.collect()
    }

    pub fn finished(&mut self, id: &str) -> Vec<Output> {
        self.finished_as(id, Lifecycle::Completed)
    }

    pub fn finished_as(&mut self, id: &str, outcome: Lifecycle) -> Vec<Output> {
        self.router.finished(self.now, None, id, outcome);
        self.collect()
    }
}

/// Feeds a subscription log into another router.
pub fn replay(router: &mut Router, log: &[(Time, NodeId, Feed)]) {
    for (t, node, f) in log {
        match f {
            Feed::Up(r) => router.daemon_up(*t, *node, r),
            Feed::Down => router.daemon_down(*t, *node),
            Feed::Frame(resp) => router.daemon_frame(*t, *node, resp.clone()),
        }
    }
}

pub fn routed_of(outs: &[Output]) -> Vec<Routed> {
    outs.iter()
        .filter_map(|o| match o {
            Output::Front { msg: FrontResponse::Routed(r), .. } => Some(r.clone()),
            _ => None,
        })
        .collect()
}

pub fn held_of(outs: &[Output]) -> Vec<Held> {
    outs.iter()
        .filter_map(|o| match o {
            Output::Front { msg: FrontResponse::Held(h), more: true, .. } => Some(h.clone()),
            _ => None,
        })
        .collect()
}

pub fn errors_of(outs: &[Output]) -> Vec<WireError> {
    outs.iter()
        .filter_map(|o| match o {
            Output::Front { msg: FrontResponse::Error(e), .. } => Some(e.clone()),
            _ => None,
        })
        .collect()
}

pub fn gathers_of(outs: &[Output]) -> Vec<(NodeId, Gather)> {
    outs.iter()
        .filter_map(|o| match o {
            Output::Daemon { node, req: DaemonRequest::Gather(g) } => Some((*node, g.clone())),
            _ => None,
        })
        .collect()
}

pub fn daemon_reqs(outs: &[Output]) -> Vec<(NodeId, DaemonRequest)> {
    outs.iter()
        .filter_map(|o| match o {
            Output::Daemon { node, req } => Some((*node, req.clone())),
            _ => None,
        })
        .collect()
}

pub fn one_routed(outs: &[Output]) -> Result<Routed> {
    let r = routed_of(outs);
    ensure!(r.len() == 1, "expected one routed reply, got {} in {outs:?}", r.len());
    Ok(r.into_iter().next().unwrap())
}

/// Result of a scenario.
#[derive(Clone, Debug)]
pub struct Outcome {
    pub name: String,
    pub lines: Vec<String>,
}

fn quantile(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    let i = ((q * v.len() as f64).ceil() as usize).clamp(1, v.len()) - 1;
    v[i]
}

fn mean(v: &[f64]) -> f64 {
    if v.is_empty() {
        0.0
    } else {
        v.iter().sum::<f64>() / v.len() as f64
    }
}

// ---------------------------------------------------------------------------

/// Replica re-registrations: `n` restarts of four names, plus a name that
/// comes and goes every 10 restarts, while requests run.
pub fn restarts(n: usize) -> Result<Outcome> {
    let mut h = Harness::new(Config::default(), 2, 2);
    let names: Vec<ReplicaName> = (0..2).flat_map(|node| (0..2).map(move |j| Harness::rname(node, j))).collect();
    let mut extra: Option<ReplicaName> = None;
    let mut routed = 0;
    for i in 0..n {
        h.advance(0.01);
        let base = (i % 7) as u64;
        let id = format!("q{i}");
        let o = h.route(&id, chain(base, 20 + i % 5));
        routed += routed_of(&o).len();
        if i % 2 == 0 {
            h.started(&id);
        }
        if i % 3 == 0 {
            h.finished(&id);
        }
        let victim = names[i % names.len()].clone();
        let old_gen = h.generation(&victim);
        // A frame of the old generation arriving late is ignored.
        h.reregister(&victim, i % 4 != 1);
        let stale = GpuEvents { replica: victim.clone(), generation: ReplicaGeneration(old_gen), seq: 99, events: vec![GpuEvent::Stored { group: 8, parent: BlockKey::NONE, keys: KeyList(chain(1000, 4)) }] };
        let node = if victim.as_str().starts_with("n0/") { 0 } else { 1 };
        h.feed(node, DaemonResponse::GpuEvents(stale));
        h.gpu_events(&victim, vec![GpuEvent::Snapshot { group: 8, keys: KeyList(chain(base, 10)) }]);
        h.report(&victim, vec![QueuedRequest(format!("q{i}-x"), 1000, 0)], vec![], 0, 0, (0, 0.0), TransferCounters::default());
        if i % 10 == 0 {
            if let Some(e) = extra.take() {
                h.remove_replica(&e);
            }
            let e = name(&format!("n0/x{i}"));
            h.add_replica(0, e.as_str());
            extra = Some(e);
        }
    }
    let r = &h.router;
    let slots = r.view.replica_slots();
    ensure!(r.view.replica_count() == 5, "replicas {}", r.view.replica_count());
    ensure!(slots <= 6, "replica slots grow: {slots}");
    ensure!(r.counters.reregistrations == n as u64, "reregistrations {}", r.counters.reregistrations);
    for nm in &names {
        let id = r.view.by_name(nm).expect("registered");
        ensure!(r.view.rep(id).generation.0 == h.generation(nm), "generation of {nm}");
    }
    let stats = r.stats(h.now);
    let g = stats.counters.get(&format!("kvpool_router_replica_generation{{replica=\"{}\"}}", names[0])).copied().unwrap_or(0.0);
    ensure!(g as u64 == h.generation(&names[0]), "generation gauge {g}");
    // No booking of a retired generation survives.
    let live: usize = r.view.replica_ids().map(|id| r.view.rep(id).bookings.len()).sum();
    ensure!(live == r.inflight(), "bookings {live} != inflight {}", r.inflight());
    ensure!(r.inflight() <= 16, "inflight {}", r.inflight());
    Ok(Outcome {
        name: "restarts".into(),
        lines: vec![format!(
            "{n} re-registrations, {routed} routed, {} replica slots for {} names seen, {} inflight, gpu index {} keys",
            slots,
            names.len() + n / 10 + 1,
            r.inflight(),
            r.view.gpu_index_len()
        )],
    })
}

/// Multimodal requests (`tokens` input with extra hashes) and `cacheable = false`.
pub fn multimodal() -> Result<Outcome> {
    let mut h = Harness::new(Config::default(), 1, 2);
    let schema = h.schema.clone();
    let tokens: Vec<u32> = (0..2048u32).map(|i| (i * 7919 + 13) % 129_280).collect();
    let image = |hash: u128| vec![BlockExtra { block: 2, hash }, BlockExtra { block: 3, hash }];
    let req = |id: &str, extras: Vec<BlockExtra>, cacheable: bool| RouteRequest {
        id: id.into(),
        schema: schema.name.clone(),
        tenant: b"tenant-a".to_vec(),
        adapter: None,
        input: RouteInput::Tokens { tokens: TokenList(tokens.clone()) },
        prompt_tokens: 0,
        extra_block_hashes: extras,
        cacheable,
        candidates: Vec::new(),
        session: Some("s1".into()),
    };
    let a = one_routed(&h.route_req(req("a", image(0xaaaa), true)))?;
    let expect = schema.keys(8, b"tenant-a", None, &tokens, &image(0xaaaa)).unwrap();
    ensure!(a.keys.as_ref().map(|k| k.0.clone()) == Some(expect.clone()), "tokens input returns the core key rule's keys");
    ensure!(a.prompt_tokens == 2048 && a.cached.total() == 0, "{a:?}");
    // While `a` computes, the same image waits for it, another image does not.
    ensure!(held_of(&h.route_req(req("b", image(0xaaaa), true))).len() == 1, "same content is held");
    let c = h.route_req(req("c", image(0xbbbb), true));
    ensure!(held_of(&c).is_empty(), "a different image shares only the text before it: {c:?}");
    // cacheable = false: no matching, no hold, no gather, no keys.
    let d = one_routed(&h.route_req(req("d", image(0xaaaa), false)))?;
    ensure!(d.cached.total() == 0 && d.keys.is_none() && !d.gathering && d.prompt_tokens == 2048, "{d:?}");
    let mut o = h.started("a");
    o.extend(h.publish(0, &expect));
    o.extend(h.advance(0.01));
    let b = one_routed(&o)?;
    ensure!(b.id == "b" && b.cached.total() == 2048, "the same image reuses everything: {b:?}");
    let e = one_routed(&h.route_req(req("e", image(0xcccc), true)))?;
    ensure!(e.cached.total() == 128, "two text blocks before the image: {e:?}");
    // A cacheable request is not held on a cacheable = false one.
    h.finished("d");
    let _ = one_routed(&h.route_req(req("f", vec![BlockExtra { block: 0, hash: 7 }], false)))?;
    let g = h.route_req(req("g", vec![BlockExtra { block: 0, hash: 7 }], true));
    ensure!(held_of(&g).is_empty() && routed_of(&g).len() == 1, "{g:?}");
    Ok(Outcome { name: "multimodal".into(), lines: vec![format!("extra hashes key blocks 2..4; text prefix reused ({} tokens); cacheable=false placed by load", e.cached.total())] })
}

/// Route latency with `replicas` replicas on `nodes` nodes, `inflight`
/// requests in flight and a directory of `families` prefixes.
pub fn scale(nodes: usize, replicas: usize, inflight: usize, routes: usize, families: usize) -> Result<(Outcome, f64)> {
    let per_node = replicas.div_ceil(nodes);
    let mut h = Harness::new(Config { trace_sample: 0.0, ..Config::default() }, nodes, per_node);
    let mut rng = Rng::new(7);
    let fam_blocks = 512;
    let fams: Vec<Vec<BlockKey>> = (0..families).map(|f| chain(10_000 + f as u64, fam_blocks)).collect();
    for (f, keys) in fams.iter().enumerate() {
        h.publish(f % nodes, keys);
        h.publish((f * 7 + 3) % nodes, &keys[..fam_blocks / 2]);
    }
    let names: Vec<ReplicaName> = (0..nodes).flat_map(|n| (0..per_node).map(move |j| Harness::rname(n, j))).collect();
    for (i, n) in names.iter().enumerate() {
        let f = &fams[i % families];
        h.gpu_events(n, vec![GpuEvent::Snapshot { group: 8, keys: KeyList(f[..fam_blocks / 4].to_vec()) }]);
    }
    let mut live: VecDeque<String> = VecDeque::new();
    let mut lat = Vec::with_capacity(routes);
    let warm = inflight.min(routes / 2);
    for i in 0..routes + warm {
        h.advance(0.0005);
        let f = (rng.below(families) * rng.below(families)) / families.max(1);
        let take = 128 + rng.below(fam_blocks - 128);
        let keys = extend(&fams[f][..take], 900_000 + i as u64, take, 32);
        let id = format!("r{i}");
        let req = Harness::request(&id, keys, ((take + 32) as u32) * BLOCK_TOKENS + 17);
        let o = h.origin();
        let t0 = Instant::now();
        h.router.route(h.now, o, req, None);
        let dt = t0.elapsed().as_secs_f64();
        h.router.take_output();
        if i >= warm {
            lat.push(dt);
        }
        live.push_back(id.clone());
        if i % 3 == 0 {
            h.router.started(h.now, None, &id);
        }
        while live.len() > inflight {
            let old = live.pop_front().unwrap();
            h.router.finished(h.now, None, &old, Lifecycle::Completed);
        }
        if i % 200 == 0 {
            for n in names.iter().take(16) {
                h.report(n, vec![], vec![], 1, 10_000, (0, 0.0), TransferCounters::default());
            }
        }
        h.router.take_output();
    }
    let r = &h.router;
    ensure!(r.inflight() + r.held() >= inflight.min(routes) * 9 / 10, "inflight {} held {}", r.inflight(), r.held());
    let (p50, p99, max) = (quantile(&mut lat.clone(), 0.5), quantile(&mut lat.clone(), 0.99), lat.iter().cloned().fold(0.0, f64::max));
    let line = format!(
        "{} replicas / {nodes} nodes, {} in flight ({} held), directory {} keys, gpu index {} keys: route p50 {:.1} us, p99 {:.1} us, max {:.1} us over {} routes",
        names.len(),
        r.inflight(),
        r.held(),
        r.view.directory_len(),
        r.view.gpu_index_len(),
        p50 * 1e6,
        p99 * 1e6,
        max * 1e6,
        lat.len()
    );
    Ok((Outcome { name: "scale".into(), lines: vec![line] }, p99))
}

/// A lost GPU event frame: the view turns suspect, the router asks for a
/// snapshot (and asks again until one comes), the snapshot replaces the view.
pub fn gpu_gap() -> Result<Outcome> {
    let mut h = Harness::new(Config::default(), 1, 2);
    let r0 = Harness::rname(0, 0);
    let (a, b, c) = (chain(1, 8), chain(2, 8), chain(3, 8));
    let o = h.gpu_events(&r0, vec![GpuEvent::Snapshot { group: 8, keys: KeyList(a.clone()) }]);
    ensure!(daemon_reqs(&o).is_empty(), "a snapshot first frame needs no resync");
    h.gpu_events(&r0, vec![GpuEvent::Stored { group: 8, parent: BlockKey::NONE, keys: KeyList(b.clone()) }]);
    let before = one_routed(&h.route("x", a.clone()))?;
    ensure!(before.replica.name == r0 && before.cached.gpu == 512, "{before:?}");
    h.finished("x");
    h.lose_gpu_frame(&r0);
    let o = h.gpu_events(&r0, vec![GpuEvent::Stored { group: 8, parent: BlockKey::NONE, keys: KeyList(c.clone()) }]);
    let reqs = daemon_reqs(&o);
    ensure!(matches!(reqs.as_slice(), [(0, DaemonRequest::GpuResync(g))] if g.replica == r0), "gpu_resync on the gap: {reqs:?}");
    let id = h.router.view.by_name(&r0).unwrap();
    ensure!(h.router.view.rep(id).gpu.suspect && h.router.view.rep(id).gpu.contains(c[0].short()), "suspect, later events applied");
    let during = one_routed(&h.route("y", a.clone()))?;
    ensure!(during.replica.name == r0 && during.est_ttft_ms > before.est_ttft_ms, "suspect entries priced as speculative: {} vs {}", during.est_ttft_ms, before.est_ttft_ms);
    h.finished("y");
    // No snapshot: asked again after the retry interval.
    let o = h.advance(h.router.cfg.gpu_resync_retry_s + 1.1);
    ensure!(daemon_reqs(&o).iter().any(|(_, r)| matches!(r, DaemonRequest::GpuResync(_))), "resync retried");
    h.gpu_events(&r0, vec![GpuEvent::Snapshot { group: 8, keys: KeyList([a.clone(), c.clone()].concat()) }]);
    let rep = h.router.view.rep(id);
    ensure!(!rep.gpu.suspect && !rep.gpu.contains(b[0].short()) && rep.gpu.contains(c[0].short()), "snapshot replaced the view");
    let gaps = h.router.stats(h.now).counters[&format!("kvpool_router_gpu_event_gaps_total{{replica=\"{r0}\"}}")];
    ensure!(gaps == 1.0, "gap counted once: {gaps}");
    let after = one_routed(&h.route("z", b.clone()))?;
    ensure!(after.cached.gpu == 0, "evicted blocks are gone: {after:?}");
    Ok(Outcome { name: "gpu_gap".into(), lines: vec![format!("gap -> suspect (est {:.1} -> {:.1} ms) -> gpu_resync (retried) -> snapshot", before.est_ttft_ms, during.est_ttft_ms)] })
}

/// Hold deadlines, extension by a progressing predecessor, and placements
/// that no report shows.
pub fn expiry() -> Result<Outcome> {
    let mut lines = Vec::new();
    // 1. The predecessor never starts and nothing reports: the hold expires.
    let mut h = Harness::new(Config::default(), 1, 2);
    let k = chain(5, 200);
    one_routed(&h.route("q", k[..150].to_vec()))?;
    let held = held_of(&h.route("r", k.clone()));
    ensure!(held.len() == 1, "held on the in-flight prefix");
    let until = held[0].until_ms as f64 / 1000.0;
    ensure!(routed_of(&h.advance(until - 0.05)).is_empty(), "not before the deadline");
    let r = one_routed(&h.advance(0.1))?;
    ensure!(r.id == "r" && r.cached.total() == 0 && h.router.counters.hold_expired == 1, "{r:?}");
    lines.push(format!("hold expired after {} ms, computed itself", r.held_ms));

    // 2. A predecessor the reports show prefilling keeps the hold.
    let mut h = Harness::new(Config::default(), 1, 2);
    let q = one_routed(&h.route("q", k[..150].to_vec()))?;
    let held = held_of(&h.route("r", k.clone()));
    let until = held[0].until_ms as f64 / 1000.0;
    h.advance(until - 0.2);
    h.report(&q.replica.name, vec![], vec![QueuedRequest("q-0".into(), 150 * 64 + 10, 4096)], 0, 0, (0, 0.0), TransferCounters::default());
    let o = h.advance(0.3);
    ensure!(routed_of(&o).is_empty() && h.router.is_held("r"), "extended: {o:?}");
    ensure!(h.router.counters.hold_expired == 0, "not counted as expired");
    let o = h.started("q");
    let r = one_routed(&o).or_else(|_| one_routed(&h.advance(1.5)))?;
    ensure!(r.cached.total() >= 150 * 64, "{r:?}");
    lines.push(format!("progressing predecessor extended the hold; released at first token (held {} ms)", r.held_ms));

    // 3. The replica reports but never shows the placement: the booking stops
    // counting after `unseen_ttl`, and requests waiting on it are released.
    let mut h = Harness::new(Config { hold_margin_s: 10.0, ..Config::default() }, 1, 1);
    let r0 = Harness::rname(0, 0);
    one_routed(&h.route("q", k[..150].to_vec()))?;
    ensure!(held_of(&h.route("r", k.clone())).len() == 1, "held");
    h.advance(0.5);
    h.report(&r0, vec![], vec![], 0, 0, (0, 0.0), TransferCounters::default());
    let o = h.advance(h.router.cfg.unseen_ttl_s);
    ensure!(h.router.counters.bookings_dropped == 1, "dropped {}", h.router.counters.bookings_dropped);
    let r = one_routed(&o)?;
    ensure!(r.id == "r" && r.held_ms < (h.router.cfg.unseen_ttl_s * 1000.0) as u32 + 600, "{r:?}");
    lines.push(format!("unseen booking dropped after {:.0} s, its waiter released", h.router.cfg.unseen_ttl_s));
    let timers = h.router.timers_len();
    ensure!(timers < 16, "timers do not accumulate: {timers}");
    Ok(Outcome { name: "expiry".into(), lines })
}

/// Primary/standby: a router rebuilt from the subscription log decides like
/// the one that saw it live; activity follows the traffic.
pub fn failover() -> Result<Outcome> {
    let mut a = Harness::new(Config { hold_margin_s: 10.0, ..Config::default() }, 3, 2);
    let k = chain(9, 64);
    a.publish(1, &k[..48]);
    a.publish(2, &k[..64]);
    let r0 = Harness::rname(0, 0);
    a.gpu_events(&r0, vec![GpuEvent::Snapshot { group: 8, keys: KeyList(k[..8].to_vec()) }]);
    a.report(&Harness::rname(1, 0), vec![QueuedRequest("busy".into(), 400_000, 0)], vec![], 0, 0, (0, 0.0), TransferCounters::default());
    ensure!(!a.router.is_active(a.now), "no traffic yet");
    let mut b = Router::new(Config { standby: true, ..Config::default() }, vec![test_schema()], (0..3).map(|i| (format!("{}:7701", node_name(i)), format!("10.0.0.{i}:7701"))).collect(), 0);
    replay(&mut b, &a.log);
    b.take_output();
    ensure!(b.view.directory_len() == a.router.view.directory_len() && b.view.replica_count() == a.router.view.replica_count(), "rebuilt view");
    let da = one_routed(&a.route("q1", k.clone()))?;
    let ga = gathers_of(&a.out);
    ensure!(a.router.is_active(a.now) && ga.len() == 1, "the routing router gathers: {ga:?}");
    let o = Origin { conn: 9, req_id: 1 };
    b.route(a.now, o, Harness::request("q1", k.clone(), 64 * 64 + 10), None);
    let ob = b.take_output();
    let db = one_routed(&ob)?;
    ensure!(da.replica.name == db.replica.name && da.cached == db.cached, "same decision: {da:?} vs {db:?}");
    ensure!(b.is_active(a.now) && gathers_of(&ob).len() == 1, "the standby took traffic: active, gathers");
    ensure!(b.hello_reply(a.now, 1, Limits::default()).active, "hello reports the standby active");
    // The old primary goes quiet; a hold released there later sends no gather.
    let x = chain(77, 32);
    a.publish(2, &x[..16]);
    let pr = one_routed(&a.route("p", x.clone()))?;
    ensure!(pr.cached.total() == 16 * 64, "{pr:?}");
    ensure!(held_of(&a.route("w", x.clone())).len() == 1, "held on p");
    a.advance(a.router.cfg.active_window_s + 0.1);
    ensure!(!a.router.is_active(a.now) && a.router.is_held("w"), "inactive after the window, w still held");
    a.take();
    let rel = a.finished_as("p", Lifecycle::Failed);
    let w = one_routed(&rel)?;
    ensure!(w.id == "w" && w.cached.total() == 16 * 64 && !w.gathering && gathers_of(&rel).is_empty(), "an inactive router sends no gather: {rel:?}");
    Ok(Outcome {
        name: "failover".into(),
        lines: vec![format!("standby rebuilt {} directory keys from {} logged frames; same decision ({} cached on {})", b.view.directory_len(), a.log.len(), db.cached.total(), db.replica.name)],
    })
}

// ---------------------------------------------------------------------------
// Agentic trace on a closed-loop cluster model.

#[derive(Clone, Debug)]
pub struct AgenticParams {
    pub nodes: usize,
    pub per_node: usize,
    pub sessions: usize,
    pub turns_mean: f64,
    pub first_prompt_mean: f64,
    pub growth_mean: f64,
    pub output_mean: f64,
    pub think_s: f64,
    pub shared_prefix_tokens: usize,
    pub duration_s: f64,
    pub warmup_s: f64,
    pub gpu_capacity_tokens: u64,
    /// True rates of the simulated cluster (the router starts from its priors).
    pub prefill_s_per_token: f64,
    pub h2d_s_per_token: f64,
    pub gpu_s_per_token: f64,
    pub overhead_s: f64,
    /// Prefill shares its steps with running decodes: seconds per million
    /// KV tokens being decoded on the replica.
    pub decode_interference_s_per_mtok: f64,
    pub pull_bytes_per_s: f64,
    pub decode_tps: f64,
    pub publish_delay_s: f64,
    pub dir_batch_s: f64,
    pub report_s: f64,
    pub seed: u64,
}

impl Default for AgenticParams {
    fn default() -> Self {
        // Session shape from the production replay (Nov 5): 80k mean input,
        // 12.7 turns, +5.8k tokens per turn, 500 output tokens; the first
        // prompt is sized so the mean prompt over requests is ~100k.
        AgenticParams {
            nodes: 4,
            per_node: 2,
            sessions: 64,
            turns_mean: 12.7,
            first_prompt_mean: 45_000.0,
            growth_mean: 5_800.0,
            output_mean: 500.0,
            think_s: 3.0,
            shared_prefix_tokens: 12_000,
            duration_s: 900.0,
            warmup_s: 120.0,
            gpu_capacity_tokens: 2_000_000,
            prefill_s_per_token: 30e-6,
            h2d_s_per_token: 0.9e-6,
            gpu_s_per_token: 0.1e-6,
            overhead_s: 0.138,
            decode_interference_s_per_mtok: 0.25,
            pull_bytes_per_s: 36e9,
            decode_tps: 60.0,
            publish_delay_s: 0.5,
            dir_batch_s: 0.2,
            report_s: 0.05,
            seed: 1,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct AgenticResult {
    pub policy: String,
    pub requests: usize,
    pub mean_prompt: f64,
    pub hit_rate: f64,
    pub gpu_hit_rate: f64,
    pub router_hit_rate: f64,
    pub ttft_mean: f64,
    pub ttft_p50: f64,
    pub ttft_p90: f64,
    pub ttft_p99: f64,
    pub est_ttft_mean: f64,
    pub est_abs_err_mean: f64,
    pub held: u64,
    pub gathers: u64,
    pub route_p99_us: f64,
    pub max_replica_share: f64,
}

struct Lru {
    cap: usize,
    map: HashMap<u64, u64>,
    order: VecDeque<(u64, u64)>,
    stamp: u64,
}

impl Lru {
    fn new(cap: usize) -> Self {
        Lru { cap: cap.max(1), map: HashMap::new(), order: VecDeque::new(), stamp: 0 }
    }

    fn contains(&self, k: u64) -> bool {
        self.map.contains_key(&k)
    }

    /// Touches the chain (head last); returns new and evicted keys.
    fn insert(&mut self, keys: &[BlockKey], added: &mut Vec<BlockKey>, evicted: &mut Vec<BlockKey>, full: &mut HashMap<u64, BlockKey>) {
        for k in keys.iter().rev() {
            self.stamp += 1;
            if self.map.insert(k.short(), self.stamp).is_none() {
                added.push(*k);
                full.insert(k.short(), *k);
            }
            self.order.push_back((k.short(), self.stamp));
        }
        while self.map.len() > self.cap {
            let Some((k, s)) = self.order.pop_front() else { break };
            if self.map.get(&k) == Some(&s) {
                self.map.remove(&k);
                if let Some(fk) = full.remove(&k) {
                    evicted.push(fk);
                }
            }
        }
        if self.order.len() > 2 * self.map.len() + 4096 {
            let mut live: Vec<(u64, u64)> = self.map.iter().map(|(k, s)| (*s, *k)).collect();
            live.sort_unstable();
            self.order = live.into_iter().map(|(s, k)| (k, s)).collect();
        }
    }
}

struct SimReplica {
    name: ReplicaName,
    node: usize,
    queue: VecDeque<usize>,
    busy: Option<(usize, u32)>,
    gpu: Lru,
    full: HashMap<u64, BlockKey>,
    decoding: HashSet<usize>,
    step: (u32, f32),
    xfer: TransferCounters,
    served: usize,
}

struct Session {
    uid: u64,
    keys: Vec<BlockKey>,
    tokens: usize,
    turn: usize,
    turns: usize,
}

struct Req {
    id: String,
    session: usize,
    arrive: Time,
    routed_at: Option<Time>,
    replica: Option<usize>,
    prompt: usize,
    keys: Vec<BlockKey>,
    out_tokens: usize,
    est_ttft: f64,
    router_cached: u32,
    reused: usize,
    gpu_reused: usize,
    ttft: Option<f64>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Ev {
    Arrive(usize),
    Done(usize),
    Finish(usize),
    Publish(usize, usize),
    Flush,
    Report,
    Stats,
}

/// Runs the agentic trace under `policy`.
pub fn agentic(p: &AgenticParams, policy: Policy) -> Result<AgenticResult> {
    let cfg = Config { policy, trace_sample: 0.0, ..Config::default() };
    let mut h = Harness::with(cfg, test_schema(), p.nodes, p.per_node, p.gpu_capacity_tokens / BLOCK_TOKENS as u64);
    let bt = BLOCK_TOKENS as usize;
    let bytes_per_token = BLOCK_BYTES as f64 / bt as f64;
    let mut rng = Rng::new(p.seed);
    let mut reps: Vec<SimReplica> = (0..p.nodes)
        .flat_map(|n| (0..p.per_node).map(move |j| (n, j)))
        .map(|(n, j)| SimReplica {
            name: Harness::rname(n, j),
            node: n,
            queue: VecDeque::new(),
            busy: None,
            gpu: Lru::new((p.gpu_capacity_tokens / bt as u64) as usize),
            full: HashMap::new(),
            decoding: HashSet::new(),
            step: (0, 0.0),
            xfer: TransferCounters::default(),
            served: 0,
        })
        .collect();
    let rep_of: HashMap<ReplicaName, usize> = reps.iter().enumerate().map(|(i, r)| (r.name.clone(), i)).collect();
    for r in &reps {
        h.gpu_events(&r.name, vec![GpuEvent::Snapshot { group: 8, keys: KeyList::default() }]);
    }
    let shared = chain(424_242, p.shared_prefix_tokens / bt);
    let mut pools: Vec<HashSet<u64>> = vec![HashSet::new(); p.nodes];
    let mut pending_pub: Vec<Vec<BlockKey>> = Vec::new();
    let mut flips: Vec<Vec<BlockKey>> = vec![Vec::new(); p.nodes];
    let mut pulled_bytes = vec![0u64; p.nodes];
    let mut pull_busy_us = vec![0u64; p.nodes];
    let mut sessions: Vec<Session> = Vec::new();
    let mut reqs: Vec<Req> = Vec::new();
    let mut req_idx: HashMap<String, usize> = HashMap::new();
    let mut heap: BinaryHeap<Reverse<(Time, u64, Ev)>> = BinaryHeap::new();
    let mut seq = 0u64;
    let mut push = |heap: &mut BinaryHeap<Reverse<(Time, u64, Ev)>>, t: Time, ev: Ev| {
        seq += 1;
        heap.push(Reverse((t, seq, ev)));
    };
    let mut next_uid = 0u64;
    let mut new_session = |rng: &mut Rng, sessions: &mut Vec<Session>, slot: Option<usize>| -> usize {
        next_uid += 1;
        let first = (p.first_prompt_mean * (0.4 + 1.2 * rng.f64())) as usize;
        let s = Session { uid: next_uid, keys: shared.clone(), tokens: first.max(p.shared_prefix_tokens + bt), turn: 0, turns: 1 + rng.exp(p.turns_mean - 1.0).round() as usize };
        match slot {
            Some(i) => {
                sessions[i] = s;
                i
            }
            None => {
                sessions.push(s);
                sessions.len() - 1
            }
        }
    };
    for i in 0..p.sessions {
        let s = new_session(&mut rng, &mut sessions, None);
        let t = secs(rng.f64() * p.think_s * 4.0);
        push(&mut heap, t, Ev::Arrive(s));
        let _ = i;
    }
    push(&mut heap, 0, Ev::Flush);
    push(&mut heap, 0, Ev::Report);
    push(&mut heap, 0, Ev::Stats);
    let end = secs(p.duration_s);
    let warm = secs(p.warmup_s);
    let mut route_lat = Vec::new();

    // Applies router outputs: placements enqueue, gathers pull, resyncs answer.
    macro_rules! apply {
        ($outs:expr) => {{
            let outs: Vec<Output> = $outs;
            for o in outs {
                match o {
                    Output::Front { msg: FrontResponse::Routed(r), .. } => {
                        let Some(&ri) = req_idx.get(&r.id) else { continue };
                        let rep = rep_of[&r.replica.name];
                        let q = &mut reqs[ri];
                        q.routed_at = Some(h.now);
                        q.replica = Some(rep);
                        q.est_ttft = r.est_ttft_ms as f64 / 1000.0;
                        q.router_cached = r.cached.total();
                        reps[rep].queue.push_back(ri);
                    }
                    Output::Daemon { node, req: DaemonRequest::Gather(g) } => {
                        let node = node as usize;
                        for s in &g.sources {
                            let ks = &g.keys.0[s.from as usize..s.to as usize];
                            let bytes = ks.len() as u64 * BLOCK_BYTES;
                            let dt = bytes as f64 / p.pull_bytes_per_s;
                            pulled_bytes[node] += bytes;
                            pull_busy_us[node] += (dt * 1e6) as u64;
                            pending_pub.push(ks.to_vec());
                            push(&mut heap, h.now + secs(dt), Ev::Publish(node, pending_pub.len() - 1));
                        }
                    }
                    Output::Daemon { node, req: DaemonRequest::GpuResync(g) } => {
                        if let Some(&ri) = rep_of.get(&g.replica) {
                            let keys: Vec<BlockKey> = reps[ri].full.values().copied().collect();
                            let _ = node;
                            let o = h.gpu_events(&g.replica, vec![GpuEvent::Snapshot { group: 8, keys: KeyList(keys) }]);
                            let _ = o;
                        }
                    }
                    _ => {}
                }
            }
        }};
    }

    while let Some(Reverse((t, _, ev))) = heap.pop() {
        if t > end {
            break;
        }
        let outs = h.run_until(t);
        apply!(outs);
        h.take();
        match ev {
            Ev::Arrive(s) => {
                let sess = &mut sessions[s];
                let blocks = sess.tokens / bt;
                if sess.keys.len() < blocks {
                    let from = sess.keys.len();
                    sess.keys = extend(&sess.keys, sess.uid, from, blocks - from);
                }
                let id = format!("s{}-t{}", sess.uid, sess.turn);
                let out_tokens = (p.output_mean * (0.3 + 1.4 * rng.f64())) as usize;
                req_idx.insert(id.clone(), reqs.len());
                reqs.push(Req {
                    id: id.clone(),
                    session: s,
                    arrive: t,
                    routed_at: None,
                    replica: None,
                    prompt: sess.tokens,
                    keys: sess.keys[..blocks].to_vec(),
                    out_tokens,
                    est_ttft: 0.0,
                    router_cached: 0,
                    reused: 0,
                    gpu_reused: 0,
                    ttft: None,
                });
                let mut req = Harness::request(&id, sess.keys[..blocks].to_vec(), sess.tokens as u32);
                req.session = Some(format!("s{}", sess.uid));
                let o = h.origin();
                let t0 = Instant::now();
                h.router.route(h.now, o, req, None);
                route_lat.push(t0.elapsed().as_secs_f64());
                let outs = h.router.take_output();
                apply!(outs);
            }
            Ev::Done(ri) => {
                let rep = reqs[ri].replica.unwrap();
                let id = reqs[ri].id.clone();
                reqs[ri].ttft = Some(diff_s(t, reqs[ri].arrive));
                h.router.started(h.now, None, &id);
                let outs = h.router.take_output();
                apply!(outs);
                let keys = reqs[ri].keys.clone();
                let (mut added, mut evicted) = (Vec::new(), Vec::new());
                let r = &mut reps[rep];
                r.gpu.insert(&keys, &mut added, &mut evicted, &mut r.full);
                r.busy = None;
                r.decoding.insert(ri);
                let mut evs = Vec::new();
                if !added.is_empty() {
                    evs.push(GpuEvent::Stored { group: 8, parent: BlockKey::NONE, keys: KeyList(added) });
                }
                if !evicted.is_empty() {
                    evs.push(GpuEvent::Removed { group: 8, keys: KeyList(evicted) });
                }
                let (name, node) = (r.name.clone(), r.node);
                if !evs.is_empty() {
                    let o = h.gpu_events(&name, evs);
                    apply!(o);
                }
                let fresh: Vec<BlockKey> = keys.iter().copied().filter(|k| !pools[node].contains(&k.short())).collect();
                if !fresh.is_empty() {
                    pending_pub.push(fresh);
                    push(&mut heap, t + secs(p.publish_delay_s), Ev::Publish(node, pending_pub.len() - 1));
                }
                let dec = reqs[ri].out_tokens as f64 / p.decode_tps;
                push(&mut heap, t + secs(dec), Ev::Finish(ri));
            }
            Ev::Finish(ri) => {
                let rep = reqs[ri].replica.unwrap();
                let id = reqs[ri].id.clone();
                reps[rep].decoding.remove(&ri);
                h.router.finished(h.now, None, &id, Lifecycle::Completed);
                let outs = h.router.take_output();
                apply!(outs);
                let s = reqs[ri].session;
                let sess = &mut sessions[s];
                sess.turn += 1;
                let grow = reqs[ri].out_tokens + rng.exp(p.growth_mean) as usize;
                let next = if sess.turn >= sess.turns {
                    new_session(&mut rng, &mut sessions, Some(s))
                } else {
                    sess.tokens += grow;
                    s
                };
                push(&mut heap, t + secs(rng.exp(p.think_s)), Ev::Arrive(next));
            }
            Ev::Publish(node, i) => {
                let keys = std::mem::take(&mut pending_pub[i]);
                for k in keys {
                    if pools[node].insert(k.short()) {
                        flips[node].push(k);
                    }
                }
            }
            Ev::Flush => {
                for (n, f) in flips.iter_mut().enumerate() {
                    let ks = std::mem::take(f);
                    if !ks.is_empty() {
                        let o = h.publish(n, &ks);
                        apply!(o);
                    }
                }
                push(&mut heap, t + secs(p.dir_batch_s), Ev::Flush);
            }
            Ev::Report => {
                for ri in 0..reps.len() {
                    let r = &reps[ri];
                    let waiting = r.queue.iter().map(|&q| QueuedRequest(reqs[q].id.clone(), reqs[q].prompt as u32, 0)).collect();
                    let prefilling = r.busy.iter().map(|&(q, c)| QueuedRequest(reqs[q].id.clone(), reqs[q].prompt as u32, c)).collect();
                    let kv: u64 = r.decoding.iter().map(|&q| reqs[q].prompt as u64).sum();
                    let (name, step, xfer, nd) = (r.name.clone(), r.step, r.xfer, r.decoding.len() as u32);
                    reps[ri].step = (0, 0.0);
                    let o = h.report(&name, waiting, prefilling, nd, kv, step, xfer);
                    apply!(o);
                }
                push(&mut heap, t + secs(p.report_s), Ev::Report);
            }
            Ev::Stats => {
                for n in 0..p.nodes {
                    let o = h.node_stats(n, XferStat { bytes: pulled_bytes[n], ops: 0, busy_us: pull_busy_us[n], failures: 0 }, 0);
                    apply!(o);
                    let o = h.heartbeat(n);
                    apply!(o);
                }
                push(&mut heap, t + secs(1.0), Ev::Stats);
            }
        }
        // Idle replicas start their next request.
        for r in reps.iter_mut() {
            if r.busy.is_some() {
                continue;
            }
            let Some(q) = r.queue.pop_front() else { continue };
            let node = r.node;
            let keys = &reqs[q].keys;
            let mut i = 0;
            while i < keys.len() && r.gpu.contains(keys[i].short()) {
                i += 1;
            }
            let gpu = i;
            let (mut local, mut remote) = (0usize, 0usize);
            while i < keys.len() {
                let k = keys[i].short();
                if pools[node].contains(&k) {
                    local += 1;
                } else if pools.iter().any(|pl| pl.contains(&k)) {
                    remote += 1;
                } else {
                    break;
                }
                i += 1;
            }
            let reused = (i * bt).min(reqs[q].prompt.saturating_sub(1));
            let uncached = reqs[q].prompt - reused;
            let pool_tok = ((local + remote) * bt) as f64;
            let rdma = remote as f64 * BLOCK_BYTES as f64 / p.pull_bytes_per_s;
            let prefill = p.prefill_s_per_token * uncached as f64 * (1.0 + (reused as f64 + uncached as f64 / 2.0) / 262_144.0);
            let decoding_kv: usize = r.decoding.iter().map(|&d| reqs[d].prompt).sum();
            let interference = p.decode_interference_s_per_mtok * decoding_kv as f64 / 1e6;
            let service = p.overhead_s + (gpu * bt) as f64 * p.gpu_s_per_token + pool_tok * p.h2d_s_per_token + rdma + prefill + interference;
            r.xfer.h2d_bytes += (pool_tok * bytes_per_token) as u64;
            r.xfer.h2d_busy_us += (pool_tok * p.h2d_s_per_token * 1e6) as u64;
            if uncached >= 2048 {
                r.step = (uncached as u32, (prefill * 1000.0) as f32);
            }
            r.busy = Some((q, reused as u32));
            r.served += 1;
            reqs[q].reused = reused;
            reqs[q].gpu_reused = (gpu * bt).min(reused);
            push(&mut heap, t + secs(service), Ev::Done(q));
        }
    }

    let measured: Vec<&Req> = reqs.iter().filter(|q| q.arrive >= warm && q.ttft.is_some()).collect();
    ensure!(!measured.is_empty(), "no request completed");
    let prompt: f64 = measured.iter().map(|q| q.prompt as f64).sum();
    let mut ttft: Vec<f64> = measured.iter().map(|q| q.ttft.unwrap()).collect();
    let est: Vec<f64> = measured.iter().map(|q| q.est_ttft).collect();
    let err: Vec<f64> = measured.iter().map(|q| (q.est_ttft - (q.ttft.unwrap() - diff_s(q.routed_at.unwrap(), q.arrive))).abs()).collect();
    let served: Vec<usize> = reps.iter().map(|r| r.served).collect();
    let total_served: usize = served.iter().sum();
    Ok(AgenticResult {
        policy: policy.to_string(),
        requests: measured.len(),
        mean_prompt: prompt / measured.len() as f64,
        hit_rate: measured.iter().map(|q| q.reused as f64).sum::<f64>() / prompt,
        gpu_hit_rate: measured.iter().map(|q| q.gpu_reused as f64).sum::<f64>() / prompt,
        router_hit_rate: measured.iter().map(|q| q.router_cached as f64).sum::<f64>() / prompt,
        ttft_mean: mean(&ttft),
        ttft_p50: quantile(&mut ttft, 0.5),
        ttft_p90: quantile(&mut ttft, 0.9),
        ttft_p99: quantile(&mut ttft, 0.99),
        est_ttft_mean: mean(&est),
        est_abs_err_mean: mean(&err),
        held: h.router.counters.held[1],
        gathers: h.router.counters.gathers_sent,
        route_p99_us: quantile(&mut route_lat, 0.99) * 1e6,
        max_replica_share: *served.iter().max().unwrap_or(&0) as f64 / total_served.max(1) as f64,
    })
}

pub fn agentic_line(r: &AgenticResult) -> String {
    format!(
        "{:<15} n={:<5} prompt {:>6.0} tok | hit {:>5.1}% (gpu {:>5.1}%, router est {:>5.1}%) | TTFT mean {:>6.3}s p50 {:>6.3}s p90 {:>6.3}s p99 {:>6.3}s | est {:>6.3}s |err| {:>6.3}s | held {} gathers {} | max replica share {:>4.1}% | route p99 {:.0} us",
        r.policy,
        r.requests,
        r.mean_prompt,
        r.hit_rate * 100.0,
        r.gpu_hit_rate * 100.0,
        r.router_hit_rate * 100.0,
        r.ttft_mean,
        r.ttft_p50,
        r.ttft_p90,
        r.ttft_p99,
        r.est_ttft_mean,
        r.est_abs_err_mean,
        r.held,
        r.gathers,
        r.max_replica_share * 100.0,
        r.route_p99_us
    )
}
