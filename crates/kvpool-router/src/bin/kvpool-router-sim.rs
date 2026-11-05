//! kvpool-router-sim: replays a session trace (`requests.jsonl` of
//! `session_replay.py`) through the placement core against a simulated
//! cluster and prints TTFT quantiles and transfer volumes per policy.
//!
//! Cluster model:
//! - replicas prefill FIFO; a request occupies its replica for
//!   `overhead + uncached * prefill + pool-loaded * pool + gpu-hit * gpu`
//!   (the calibrated uncontended TTFT), starting once the replica is free and
//!   its pulled blocks have arrived;
//! - a replica's GPU prefix cache is an LRU bounded by its KV capacity;
//! - every node's pool keeps every block it computed or pulled (the pools
//!   are far larger than a replay's working set); computed blocks are
//!   published `--publish-delay-s` after the first token and reach the
//!   router in `--dir-batch-s` delta batches;
//! - cross-node pulls share per-node NIC capacity (a fluid queue per
//!   direction), each stream at most `--pull-gbps`;
//! - the replica's own lookup always loads every published block, whatever
//!   the policy, so a policy can only lose cache by placing a request while
//!   its prefix is still being computed elsewhere (counted as `dup`).
//!
//! Prompts are synthetic block chains: turn k of a session shares
//! `theoretical` tokens with the session's previous prompt, the rest is new.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::io::{BufRead, BufReader};
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Parser;
use kvpool_core::BlockKey;
use kvpool_router::gpu::GpuCache;
use kvpool_router::keys::short;
use kvpool_router::wire::{NodeCounters, QueuedRequest, ReplicaInfo, ReplicaLoad};
use kvpool_router::{Action, Config, GatherPlan, Policy, RouteRequest, Router};
use serde::Deserialize;

#[derive(Parser, Debug, Clone)]
#[command(version, about)]
struct Args {
    /// requests.jsonl of a session replay.
    #[arg(long)]
    trace: PathBuf,
    /// Comma-separated policies to compare: full, load-only, kv-tokens.
    #[arg(long, default_value = "full,load-only,kv-tokens")]
    policy: String,
    #[arg(long, default_value_t = 4)]
    nodes: usize,
    #[arg(long, default_value_t = 2)]
    replicas_per_node: usize,
    /// Arrival-rate multiplier (2 = the same requests in half the time).
    #[arg(long, default_value_t = 1.0)]
    scale: f64,
    /// Requests sent before this trace time are replayed but not measured.
    #[arg(long, default_value_t = 300.0)]
    warmup_s: f64,
    /// RDMA capacity per node and direction, GB/s (the router is told the same).
    #[arg(long, default_value_t = 200.0)]
    nic_gbps: f64,
    /// Rate of one pull stream, GB/s.
    #[arg(long, default_value_t = 36.0)]
    pull_gbps: f64,
    #[arg(long, default_value_t = 9_000_000)]
    gpu_kv_tokens: u64,
    #[arg(long, default_value_t = 26.8)]
    prefill_ms_per_ktok: f64,
    #[arg(long, default_value_t = 0.138)]
    overhead_s: f64,
    /// True time to load 1K cached tokens from the pool into a GPU.
    #[arg(long, default_value_t = 0.9)]
    pool_ms_per_ktok: f64,
    /// What the policy charges for it (the router's --pool-load-ms-per-ktok).
    #[arg(long, default_value_t = 0.1)]
    policy_pool_ms_per_ktok: f64,
    #[arg(long, default_value_t = 0.1)]
    gpu_ms_per_ktok: f64,
    /// First token to blocks stored in the node pool.
    #[arg(long, default_value_t = 0.3)]
    publish_delay_s: f64,
    /// Directory delta batching of the daemons.
    #[arg(long, default_value_t = 1.0)]
    dir_batch_s: f64,
    /// Minimum interval between two load reports of a replica.
    #[arg(long, default_value_t = 0.02)]
    report_interval_s: f64,
    /// Router decode term, seconds per million KV tokens.
    #[arg(long, default_value_t = 0.25)]
    decode_s_per_mtok: f64,
    #[arg(long, default_value_t = 64)]
    block_tokens: usize,
    #[arg(long, default_value_t = 116_928)]
    block_bytes: u64,
}

#[derive(Deserialize)]
struct Row {
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    session: serde_json::Value,
    #[serde(default)]
    ok: bool,
    sent: f64,
    #[serde(default)]
    ended: Option<f64>,
    #[serde(default)]
    ttft_s: Option<f64>,
    #[serde(default)]
    usage: Option<Usage>,
    #[serde(default)]
    theoretical: Option<u64>,
}

#[derive(Deserialize)]
struct Usage {
    prompt_tokens: u64,
    #[serde(default)]
    completion_tokens: u64,
}

struct TraceReq {
    sent: f64,
    session: String,
    keys: Vec<BlockKey>,
    prompt: u32,
    completion: u32,
    decode_s: f64,
    measured_ttft: f64,
}

fn load_trace(args: &Args) -> Result<Vec<TraceReq>> {
    let f = std::fs::File::open(&args.trace).with_context(|| format!("open {}", args.trace.display()))?;
    let mut rows = Vec::new();
    for (n, line) in BufReader::new(f).lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let row: Row = serde_json::from_str(&line).with_context(|| format!("line {}", n + 1))?;
        if row.ok && row.ttft_s.is_some() && row.usage.is_some() {
            rows.push(row);
        }
    }
    rows.sort_by(|a, b| a.sent.total_cmp(&b.sent));
    let bt = args.block_tokens;
    let mut streams: HashMap<String, Vec<BlockKey>> = HashMap::new();
    let mut next = 1u128;
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let usage = row.usage.as_ref().expect("filtered");
        let session = format!("{}:{}", row.kind.as_deref().unwrap_or(""), row.session);
        let blocks = usage.prompt_tokens as usize / bt;
        let stream = streams.entry(session.clone()).or_default();
        let shared = (row.theoretical.unwrap_or(0) as usize / bt).min(stream.len()).min(blocks);
        let mut keys = stream[..shared].to_vec();
        while keys.len() < blocks {
            keys.push(BlockKey(next));
            next += 1;
        }
        *stream = keys.clone();
        let ttft = row.ttft_s.unwrap_or(0.0);
        out.push(TraceReq {
            sent: row.sent,
            session,
            keys,
            prompt: usage.prompt_tokens.min(u32::MAX as u64) as u32,
            completion: usage.completion_tokens.min(u32::MAX as u64) as u32,
            decode_s: (row.ended.unwrap_or(row.sent + ttft) - row.sent - ttft).max(0.0),
            measured_ttft: ttft,
        });
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug)]
enum Ev {
    Arrive(usize),
    Tick,
    Begin(usize),
    First(usize),
    End(usize),
    Publish(usize),
    Report(usize),
    DirFlush,
    Counters,
}

impl Ev {
    fn periodic(self) -> bool {
        matches!(self, Ev::DirFlush | Ev::Counters)
    }
}

struct Item {
    t: f64,
    seq: u64,
    ev: Ev,
}

impl PartialEq for Item {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Item {}

impl PartialOrd for Item {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Item {
    /// Earliest first out of the max-heap; equal times in push order.
    fn cmp(&self, other: &Self) -> Ordering {
        other.t.total_cmp(&self.t).then(other.seq.cmp(&self.seq))
    }
}

struct SimReplica {
    node: usize,
    free_at: f64,
    gpu: GpuCache,
    active: Vec<usize>,
    report_due: bool,
    last_report: f64,
    seq: u64,
}

#[derive(Default)]
struct SimLink {
    rx_backlog: f64,
    tx_backlog: f64,
    last: f64,
    rx_total: f64,
    tx_total: f64,
}

#[derive(Clone, Default)]
struct Outcome {
    replica: Option<usize>,
    dispatched: f64,
    begin: f64,
    first: f64,
    cached_blocks: usize,
    gpu_blocks: usize,
    remote_blocks: usize,
    dup_blocks: usize,
    held: bool,
    rejected: bool,
}

struct Run<'a> {
    args: &'a Args,
    trace: &'a [TraceReq],
    router: Router,
    heap: BinaryHeap<Item>,
    seq: u64,
    live: usize,
    now: f64,
    tick_at: f64,
    reps: Vec<SimReplica>,
    links: Vec<SimLink>,
    /// Block -> nodes whose pool holds it.
    pool: HashMap<u64, u64>,
    dir_pending: Vec<Vec<u64>>,
    publishes: Vec<Option<(usize, Vec<u64>)>>,
    /// Block -> requests computing it now.
    computing: HashMap<u64, u32>,
    plans: HashMap<usize, GatherPlan>,
    out: Vec<Outcome>,
    rotate: usize,
}

impl<'a> Run<'a> {
    fn new(args: &'a Args, trace: &'a [TraceReq], policy: Policy) -> Self {
        let cfg = Config {
            policy,
            block_tokens: args.block_tokens as u32,
            block_bytes: args.block_bytes,
            default_prefill_tok_s: 1.0 / (args.prefill_ms_per_ktok * 1e-6),
            request_overhead_s: args.overhead_s,
            pool_load_s_per_ktok: args.policy_pool_ms_per_ktok / 1000.0,
            gpu_load_s_per_ktok: args.gpu_ms_per_ktok / 1000.0,
            pull_bytes_per_s: args.pull_gbps * 1e9,
            nic_bytes_per_s: args.nic_gbps * 1e9,
            decode_s_per_mtok: args.decode_s_per_mtok,
            publish_delay_s: args.publish_delay_s + args.dir_batch_s / 2.0,
            default_gpu_kv_tokens: args.gpu_kv_tokens,
            ..Config::default()
        };
        let nodes = args.nodes;
        let mut router = Router::new(cfg, (0..nodes).map(|n| (format!("sim-n{n}"), format!("sim-n{n}"))).collect());
        let capacity = (args.gpu_kv_tokens / args.block_tokens as u64) as usize;
        let mut reps = Vec::new();
        for n in 0..nodes {
            let list: Vec<ReplicaInfo> = (0..args.replicas_per_node)
                .map(|j| {
                    let r = n * args.replicas_per_node + j;
                    reps.push(SimReplica {
                        node: n,
                        free_at: 0.0,
                        gpu: GpuCache::new(capacity),
                        active: Vec::new(),
                        report_due: false,
                        last_report: f64::NEG_INFINITY,
                        seq: 0,
                    });
                    ReplicaInfo {
                        engine_id: format!("sim-r{r}"),
                        instance_id: 1000 + r as u64,
                        dp_rank: 0,
                        endpoint: String::new(),
                        gpu_kv_tokens: args.gpu_kv_tokens,
                    }
                })
                .collect();
            assert!(router.set_replicas(0.0, n, &list).is_empty());
            router.view.apply_dir(n, &[], &[], true);
        }
        Run {
            args,
            trace,
            router,
            heap: BinaryHeap::new(),
            seq: 0,
            live: 0,
            now: 0.0,
            tick_at: f64::INFINITY,
            reps,
            links: (0..nodes).map(|_| SimLink::default()).collect(),
            pool: HashMap::new(),
            dir_pending: vec![Vec::new(); nodes],
            publishes: Vec::new(),
            computing: HashMap::new(),
            plans: HashMap::new(),
            out: vec![Outcome::default(); trace.len()],
            rotate: 0,
        }
    }

    fn push(&mut self, t: f64, ev: Ev) {
        if !ev.periodic() {
            self.live += 1;
        }
        self.seq += 1;
        self.heap.push(Item { t, seq: self.seq, ev });
    }

    fn id(i: usize) -> String {
        format!("r{i}")
    }

    fn index(id: &str) -> usize {
        id[1..].parse().expect("simulated request id")
    }

    fn run(mut self) -> (Vec<Outcome>, Router) {
        let trace = self.trace;
        for (i, t) in trace.iter().enumerate() {
            let at = t.sent / self.args.scale;
            self.push(at, Ev::Arrive(i));
        }
        self.push(self.args.dir_batch_s, Ev::DirFlush);
        self.push(1.0, Ev::Counters);
        while let Some(item) = self.heap.pop() {
            self.now = item.t;
            if !item.ev.periodic() {
                self.live -= 1;
            }
            match item.ev {
                Ev::Arrive(i) => {
                    let t = &self.trace[i];
                    let req = RouteRequest { request_id: Self::id(i), keys: t.keys.clone(), prompt_tokens: t.prompt, candidates: Vec::new() };
                    let actions = self.router.route(self.now, req);
                    self.handle(actions);
                }
                Ev::Tick => {
                    self.tick_at = f64::INFINITY;
                    let actions = self.router.tick(self.now);
                    self.handle(actions);
                }
                Ev::Begin(i) => {
                    let r = self.out[i].replica.expect("dispatched");
                    self.schedule_report(r);
                }
                Ev::First(i) => self.first_token(i),
                Ev::End(i) => {
                    let actions = self.router.finished(self.now, &Self::id(i));
                    self.handle(actions);
                    let r = self.out[i].replica.expect("dispatched");
                    self.reps[r].active.retain(|&x| x != i);
                    self.schedule_report(r);
                }
                Ev::Publish(p) => self.publish(p),
                Ev::Report(r) => self.report(r),
                Ev::DirFlush => {
                    for n in 0..self.dir_pending.len() {
                        if !self.dir_pending[n].is_empty() {
                            let keys = std::mem::take(&mut self.dir_pending[n]);
                            self.router.view.apply_dir(n, &keys, &[], false);
                        }
                    }
                    if self.live > 0 || self.router.held() > 0 {
                        self.push(self.now + self.args.dir_batch_s, Ev::DirFlush);
                    }
                }
                Ev::Counters => {
                    for n in 0..self.links.len() {
                        let c =
                            NodeCounters { rdma_rx_bytes: self.links[n].rx_total as u64, rdma_tx_bytes: self.links[n].tx_total as u64, ..Default::default() };
                        self.router.view.node_counters(n, &c, self.now);
                    }
                    if self.live > 0 || self.router.held() > 0 {
                        self.push(self.now + 1.0, Ev::Counters);
                    }
                }
            }
            if let Some(t) = self.router.next_deadline() {
                if t < self.tick_at - 1e-9 {
                    self.tick_at = t;
                    let at = t.max(self.now);
                    self.push(at, Ev::Tick);
                }
            }
        }
        (self.out, self.router)
    }

    fn handle(&mut self, actions: Vec<Action>) {
        for a in &actions {
            if let Action::Gather(p) = a {
                self.plans.insert(Self::index(&p.request_id), p.clone());
            }
        }
        for a in actions {
            match a {
                Action::Routed(d) => self.dispatch(Self::index(&d.request_id), d.replica),
                Action::Held { request_id, .. } => self.out[Self::index(&request_id)].held = true,
                Action::Rejected { request_id, .. } => self.out[Self::index(&request_id)].rejected = true,
                Action::Gather(_) => {}
            }
        }
    }

    fn holders(&self, key: &BlockKey) -> u64 {
        self.pool.get(&short(*key)).copied().unwrap_or(0)
    }

    fn dispatch(&mut self, i: usize, r: usize) {
        let (args, trace) = (self.args, self.trace);
        let t = &trace[i];
        let keys = &t.keys;
        let node = self.reps[r].node;
        let own = 1u64 << node;
        let g = self.reps[r].gpu.leading_run(keys);
        let mut p = g;
        while p < keys.len() && self.holders(&keys[p]) != 0 {
            p += 1;
        }

        // Blocks this node lacks: the gather plan's stripes first, the rest
        // by the daemon's own lookup (one holder per run, rotating).
        let plan = self.plans.remove(&i).filter(|pl| pl.node == node);
        let mut source: HashMap<u64, usize> = HashMap::new();
        if let Some(pl) = &plan {
            for s in &pl.sources {
                for k in &pl.keys[s.from as usize..s.to as usize] {
                    if self.holders(k) & (1u64 << s.node) != 0 {
                        source.insert(short(*k), s.node);
                    }
                }
            }
        }
        let mut per_source: HashMap<usize, f64> = HashMap::new();
        let mut pulled = Vec::new();
        let mut j = g;
        while j < p {
            let m = self.holders(&keys[j]);
            if m & own != 0 {
                j += 1;
                continue;
            }
            if let Some(&s) = source.get(&short(keys[j])) {
                *per_source.entry(s).or_default() += args.block_bytes as f64;
                pulled.push(short(keys[j]));
                j += 1;
                continue;
            }
            let mut alive = m;
            let start = j;
            j += 1;
            while j < p {
                let m = self.holders(&keys[j]);
                if m & own != 0 || m & alive == 0 || source.contains_key(&short(keys[j])) {
                    break;
                }
                alive &= m;
                j += 1;
            }
            let n = alive.count_ones() as usize;
            let pick = self.rotate % n;
            self.rotate += 1;
            let mut bits = alive;
            for _ in 0..pick {
                bits &= bits - 1;
            }
            let s = bits.trailing_zeros() as usize;
            *per_source.entry(s).or_default() += (j - start) as f64 * args.block_bytes as f64;
            pulled.extend(keys[start..j].iter().map(|k| short(*k)));
        }
        let mut stripes: Vec<(usize, f64)> = per_source.into_iter().collect();
        stripes.sort_by_key(|s| s.0);
        let transfer = if stripes.is_empty() { 0.0 } else { self.transfer(node, &stripes) };
        if !pulled.is_empty() {
            self.publishes.push(Some((node, pulled.clone())));
            let idx = self.publishes.len() - 1;
            self.push(self.now + transfer, Ev::Publish(idx));
        }

        let bt = args.block_tokens;
        let uncached = (t.prompt as usize).saturating_sub(p * bt) as f64;
        let dup = keys[p..].iter().filter(|k| self.computing.get(&short(**k)).is_some_and(|c| *c > 0)).count();
        let svc = args.overhead_s
            + uncached / 1000.0 * args.prefill_ms_per_ktok / 1000.0
            + ((p - g) * bt) as f64 / 1000.0 * args.pool_ms_per_ktok / 1000.0
            + (g * bt) as f64 / 1000.0 * args.gpu_ms_per_ktok / 1000.0;
        let ready = self.now + transfer;
        let begin = self.reps[r].free_at.max(ready);
        let first = begin + svc;
        self.reps[r].free_at = first;
        let (mut added, mut evicted) = (Vec::new(), Vec::new());
        self.reps[r].gpu.insert_chain(keys, self.now, &mut added, &mut evicted);
        for k in &keys[p..] {
            *self.computing.entry(short(*k)).or_default() += 1;
        }
        let o = &mut self.out[i];
        o.replica = Some(r);
        o.dispatched = self.now;
        o.begin = begin;
        o.first = first;
        o.cached_blocks = p;
        o.gpu_blocks = g;
        o.remote_blocks = pulled.len();
        o.dup_blocks = dup;
        self.reps[r].active.push(i);
        self.push(begin, Ev::Begin(i));
        self.push(first, Ev::First(i));
        self.schedule_report(r);
    }

    /// Seconds until `stripes` (source node, bytes) arrive at `dst`.
    fn transfer(&mut self, dst: usize, stripes: &[(usize, f64)]) -> f64 {
        let cap = self.args.nic_gbps * 1e9;
        let pull = self.args.pull_gbps * 1e9;
        let now = self.now;
        let decay = |l: &mut SimLink| {
            let d = cap * (now - l.last).max(0.0);
            l.rx_backlog = (l.rx_backlog - d).max(0.0);
            l.tx_backlog = (l.tx_backlog - d).max(0.0);
            l.last = now;
        };
        let total: f64 = stripes.iter().map(|s| s.1).sum();
        decay(&mut self.links[dst]);
        let mut t = (self.links[dst].rx_backlog + total) / cap;
        self.links[dst].rx_backlog += total;
        self.links[dst].rx_total += total;
        for &(s, bytes) in stripes {
            let l = &mut self.links[s];
            decay(l);
            t = t.max((l.tx_backlog + bytes) / cap).max(bytes / pull);
            l.tx_backlog += bytes;
            l.tx_total += bytes;
        }
        t
    }

    fn first_token(&mut self, i: usize) {
        let actions = self.router.started(self.now, &Self::id(i));
        self.handle(actions);
        let o = self.out[i].clone();
        let r = o.replica.expect("dispatched");
        let trace = self.trace;
        let t = &trace[i];
        let computed: Vec<u64> = t.keys[o.cached_blocks..].iter().map(|k| short(*k)).collect();
        for k in &computed {
            if let Some(c) = self.computing.get_mut(k) {
                *c -= 1;
                if *c == 0 {
                    self.computing.remove(k);
                }
            }
        }
        if !computed.is_empty() {
            self.publishes.push(Some((self.reps[r].node, computed)));
            let idx = self.publishes.len() - 1;
            self.push(self.now + self.args.publish_delay_s, Ev::Publish(idx));
        }
        self.push(self.now + t.decode_s, Ev::End(i));
        self.schedule_report(r);
    }

    fn publish(&mut self, idx: usize) {
        let Some((node, keys)) = self.publishes[idx].take() else { return };
        let bit = 1u64 << node;
        for k in keys {
            let m = self.pool.entry(k).or_default();
            if *m & bit == 0 {
                *m |= bit;
                self.dir_pending[node].push(k);
            }
        }
    }

    fn schedule_report(&mut self, r: usize) {
        if self.reps[r].report_due {
            return;
        }
        self.reps[r].report_due = true;
        let at = self.now.max(self.reps[r].last_report + self.args.report_interval_s);
        self.push(at, Ev::Report(r));
    }

    /// The replica's scheduler queues as vLLM reports them: waiting requests
    /// show no computed tokens yet.
    fn report(&mut self, r: usize) {
        let now = self.now;
        let bt = self.args.block_tokens;
        let rep = &mut self.reps[r];
        rep.report_due = false;
        rep.last_report = now;
        rep.seq += 1;
        let (mut waiting, mut prefilling) = (Vec::new(), Vec::new());
        let (mut decoding, mut kv) = (0u32, 0u64);
        for &i in &rep.active {
            let o = &self.out[i];
            let t = &self.trace[i];
            let rid = format!("{}-{:08x}", Self::id(i), i);
            if now < o.begin {
                waiting.push(QueuedRequest(rid, t.prompt, 0));
            } else if now < o.first {
                let cached = (o.cached_blocks * bt).min(t.prompt as usize) as f64;
                let frac = ((now - o.begin) / (o.first - o.begin).max(1e-9)).clamp(0.0, 1.0);
                let computed = cached + frac * (t.prompt as f64 - cached);
                prefilling.push(QueuedRequest(rid, t.prompt, computed as u32));
            } else {
                decoding += 1;
                let frac = ((now - o.first) / t.decode_s.max(1e-9)).clamp(0.0, 1.0);
                kv += t.prompt as u64 + (frac * t.completion as f64) as u64;
            }
        }
        let prefill_step = 8192u32;
        let (step_tokens, step_ms) =
            if prefilling.is_empty() { (decoding, 25.0) } else { (prefill_step, (prefill_step as f64 * self.args.prefill_ms_per_ktok / 1000.0) as f32) };
        let load = ReplicaLoad {
            engine_id: format!("sim-r{r}"),
            at_ms: (now * 1000.0) as u64,
            seq: rep.seq,
            waiting,
            prefilling,
            decoding,
            decoding_kv_tokens: kv,
            kv_usage: 0.0,
            step_tokens,
            step_ms,
        };
        let actions = self.router.replica_load(now, &load);
        self.handle(actions);
    }
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    sorted[((sorted.len() - 1) as f64 * q) as usize]
}

fn main() -> Result<()> {
    let args = Args::parse();
    anyhow::ensure!(args.scale > 0.0 && args.nic_gbps > 0.0 && args.pull_gbps > 0.0, "scale and bandwidths must be positive");
    anyhow::ensure!(args.nodes >= 1 && args.nodes * args.replicas_per_node <= 64 && args.replicas_per_node >= 1, "1..=64 replicas");
    let policies: Vec<Policy> = args.policy.split(',').map(|p| p.trim().parse().map_err(anyhow::Error::msg)).collect::<Result<_>>()?;
    let trace = load_trace(&args)?;
    let measured: Vec<usize> = (0..trace.len()).filter(|&i| trace[i].sent >= args.warmup_s).collect();
    println!(
        "trace: {} requests ({} measured after {:.0} s warm-up), {:.1}M prompt tokens; {} nodes x {} replicas, scale {}x, NIC {} GB/s",
        trace.len(),
        measured.len(),
        args.warmup_s,
        trace.iter().map(|t| t.prompt as f64).sum::<f64>() / 1e6,
        args.nodes,
        args.replicas_per_node,
        args.scale,
        args.nic_gbps
    );
    let mut real: Vec<f64> = measured.iter().map(|&i| trace[i].measured_ttft).collect();
    real.sort_by(f64::total_cmp);
    println!(
        "measured in the trace (its own routing, scale 1x): TTFT p50 {:.3} p90 {:.3} p99 {:.3} s",
        quantile(&real, 0.5),
        quantile(&real, 0.9),
        quantile(&real, 0.99)
    );
    println!(
        "{:<10} {:>6} {:>7} {:>7} {:>7} {:>7} {:>7} {:>6} {:>8} {:>7} {:>8} {:>9} {:>8} {:>6} {:>5}",
        "policy", "n", "p50", "p90", "p99", "mean", "cached%", "held", "hold_ms", "expired", "dup_Mtok", "pulled_GB", "h2d_GB", "stay%", "imb"
    );
    for policy in policies {
        let (out, router) = Run::new(&args, &trace, policy).run();
        let bt = args.block_tokens as f64;
        let mut ttft = Vec::new();
        let (mut held, mut held_s, mut dup, mut pulled, mut h2d, mut cached, mut prompt) = (0usize, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut stays, mut turns) = (0usize, 0usize);
        let mut last: HashMap<&str, usize> = HashMap::new();
        let mut per_replica = vec![0.0f64; args.nodes * args.replicas_per_node];
        let measured_set: HashSet<usize> = measured.iter().copied().collect();
        for (i, o) in out.iter().enumerate() {
            let Some(r) = o.replica else { continue };
            let prev = last.insert(trace[i].session.as_str(), r);
            if !measured_set.contains(&i) {
                continue;
            }
            let arrival = trace[i].sent / args.scale;
            ttft.push(o.first - arrival);
            if o.held {
                held += 1;
                held_s += o.dispatched - arrival;
            }
            dup += o.dup_blocks as f64 * bt;
            pulled += o.remote_blocks as f64 * args.block_bytes as f64;
            h2d += (o.cached_blocks - o.gpu_blocks) as f64 * args.block_bytes as f64;
            cached += (o.cached_blocks as f64 * bt).min(trace[i].prompt as f64);
            prompt += trace[i].prompt as f64;
            per_replica[r] += trace[i].prompt as f64;
            if let Some(p) = prev {
                turns += 1;
                stays += (p == r) as usize;
            }
        }
        let n = ttft.len();
        ttft.sort_by(f64::total_cmp);
        let mean = ttft.iter().sum::<f64>() / n.max(1) as f64;
        let max = per_replica.iter().copied().fold(0.0, f64::max);
        let min = per_replica.iter().copied().fold(f64::INFINITY, f64::min);
        let rejected = out.iter().filter(|o| o.rejected).count();
        println!(
            "{:<10} {:>6} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>7.1} {:>6} {:>8.1} {:>7} {:>8.2} {:>9.1} {:>8.1} {:>6.1} {:>5.2}",
            policy.as_str(),
            n,
            quantile(&ttft, 0.5),
            quantile(&ttft, 0.9),
            quantile(&ttft, 0.99),
            mean,
            100.0 * cached / prompt.max(1.0),
            held,
            if held > 0 { 1000.0 * held_s / held as f64 } else { 0.0 },
            router.counters.hold_expired,
            dup / 1e6,
            pulled / 1e9,
            h2d / 1e9,
            100.0 * stays as f64 / turns.max(1) as f64,
            if min > 0.0 { max / min } else { f64::INFINITY },
        );
        if rejected > 0 {
            println!("  {rejected} requests rejected");
        }
    }
    Ok(())
}
