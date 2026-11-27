//! Placement core (`docs/router.md`, "Placement").
//!
//! For a request with block keys `K`:
//!
//! 1. Cached prefix: per candidate, the leading blocks it can load: blocks in
//!    any node's pool, blocks in its own GPU prefix, and blocks another
//!    replica computed and is publishing now (usable once published). Only
//!    candidates reaching the longest such prefix stay: a cached block is
//!    never computed again.
//! 2. In-flight prefix: if requests still prefilling are computing a longer
//!    run of `K`, the request is held until the predecessor's first token
//!    (or its failure, or a deadline).
//! 3. Per candidate, expected time to first token, without the request's own
//!    prefill (equal everywhere, since every candidate loads the same
//!    prefix): `max(queue, wait for publication) + load + decode`, where
//!    `queue` converts the work ahead with the replica's learned prefill rate,
//!    `load` is the transfer time of the prefix not on the replica's GPU over
//!    the bandwidth free now, and `decode` the small term for the decodes the
//!    request will slow down. Near-ties go to the larger GPU-resident prefix.
//! 4. Gather plan: the chosen replica's node pulls the blocks it lacks,
//!    striped over their holders in proportion to their free bandwidth.
//! 5. Booking: the request counts as queued work on the replica until its
//!    reports show it, and as computing its uncached blocks until its first
//!    token, when its prompt becomes GPU-resident there.

use std::collections::{BTreeMap, HashMap};

use kvpool_core::BlockKey;
use serde::{Deserialize, Serialize};

use crate::config::{Config, Policy};
use crate::keys::short;
use crate::view::{ClusterView, NodeId, ReplicaId, Report};
use crate::wire::{ReplicaInfo, ReplicaLoad};

#[derive(Debug, Clone, PartialEq)]
pub struct RouteRequest {
    pub request_id: String,
    pub keys: Vec<BlockKey>,
    pub prompt_tokens: u32,
    /// Dynamo instance ids the frontend can reach; empty means any.
    pub candidates: Vec<u64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Decision {
    pub request_id: String,
    pub replica: ReplicaId,
    pub engine_id: String,
    pub instance_id: u64,
    pub dp_rank: u32,
    pub node: NodeId,
    pub prompt_tokens: u32,
    /// Tokens the replica loads instead of computing.
    pub cached_tokens: u32,
    /// Of those, already in the replica's GPU prefix cache.
    pub gpu_tokens: u32,
    /// From the replica's node pool, and pulled from other nodes.
    pub local_tokens: u32,
    pub remote_tokens: u32,
    pub held_ms: u32,
    pub queue_s: f64,
    pub wait_s: f64,
    pub load_s: f64,
    pub decode_s: f64,
    pub candidates: u32,
}

/// `keys[from..to]` of a gather plan are pulled from `node`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stripe {
    pub node: NodeId,
    pub from: u32,
    pub to: u32,
}

/// What the chosen replica's node daemon should start loading now: every
/// listed block it holds only on disk is promoted, the stripes are pulled.
#[derive(Debug, Clone, PartialEq)]
pub struct GatherPlan {
    pub request_id: String,
    pub node: NodeId,
    pub keys: Vec<BlockKey>,
    /// Chain parent of each key.
    pub parents: Vec<BlockKey>,
    pub sources: Vec<Stripe>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    Routed(Decision),
    /// The request waits; it is answered by `until_ms` from now unless a
    /// later `Held` extends that.
    Held {
        request_id: String,
        until_ms: u32,
    },
    Rejected {
        request_id: String,
        message: String,
    },
    Gather(GatherPlan),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// Placed; not in any report yet.
    Placed,
    /// In the replica's waiting queue.
    Queued,
    /// Being prefilled.
    Prefilling,
    /// First token produced.
    Decoding,
}

#[derive(Debug, Clone)]
struct InFlight {
    id: String,
    gen: u64,
    replica: ReplicaId,
    /// Prompt keys until the first token, then empty.
    keys: Vec<BlockKey>,
    prompt_tokens: u32,
    cached_blocks: usize,
    uncached_tokens: f64,
    placed_at: f64,
    /// Expected first token.
    eta: f64,
    phase: Phase,
    /// `keys[cached_blocks..]` are registered as being computed.
    computing: bool,
    /// Never shown by a fresh report; no longer counted as queued work.
    dropped: bool,
}

#[derive(Debug, Clone)]
struct Held {
    req: RouteRequest,
    since: f64,
    until: f64,
    /// Predecessor (slot, generation) whose prefix this request waits for;
    /// `None` while waiting for blocks to be published.
    on: Option<(usize, u64)>,
    ignore_inflight: bool,
    announced: Option<f64>,
}

#[derive(Debug, Clone, Copy)]
struct Cand {
    r: ReplicaId,
    alive: bool,
    gpu_alive: bool,
    cached: usize,
    gpu: usize,
    local: usize,
    remote: usize,
    /// When every cached block is loadable by this candidate.
    avail: f64,
    queue_s: f64,
    load_s: f64,
    decode_s: f64,
    cost: f64,
}

impl Cand {
    fn new(r: ReplicaId) -> Self {
        Cand {
            r,
            alive: true,
            gpu_alive: true,
            cached: 0,
            gpu: 0,
            local: 0,
            remote: 0,
            avail: f64::NEG_INFINITY,
            queue_s: 0.0,
            load_s: 0.0,
            decode_s: 0.0,
            cost: 0.0,
        }
    }
}

enum Outcome {
    Reject(String),
    HoldOn { slot: usize, gen: u64, until: f64 },
    HoldUntil { until: f64 },
    Place(Cand, u32),
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Counters {
    pub routed: u64,
    pub rejected: u64,
    /// Requests held at least once.
    pub held: u64,
    /// Holds that ended because the predecessor started or failed.
    pub hold_released: u64,
    /// Holds that ran past their deadline (the prefix is computed again).
    pub hold_expired: u64,
    /// Held requests the frontend finished (cancelled).
    pub hold_cancelled: u64,
    pub held_ms_total: u64,
    pub gathers: u64,
    pub gather_blocks: u64,
    pub pulled_blocks: u64,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub gpu_tokens: u64,
    /// Requests that left the scheduler queues before their `started` arrived.
    pub implicit_starts: u64,
    /// Bookings no report ever showed.
    pub dropped_bookings: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ReplicaStat {
    pub engine_id: String,
    pub instance_id: u64,
    pub dp_rank: u32,
    pub node: u32,
    pub registered: bool,
    pub inflight: u32,
    pub queue_s: f64,
    pub decode_kv_tokens: f64,
    pub prefill_tok_s: f64,
    pub gpu_blocks: u64,
    /// Seconds since the last report; negative when there is none.
    pub report_age_s: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct NodeStat {
    pub addr: String,
    pub up: bool,
    pub snapshot_done: bool,
    pub blocks: u64,
    pub rx_gbps: f64,
    pub tx_gbps: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RouterStats {
    pub counters: Counters,
    pub inflight: u64,
    pub held: u64,
    pub directory_entries: u64,
    pub replicas: Vec<ReplicaStat>,
    pub nodes: Vec<NodeStat>,
}

pub struct Router {
    pub cfg: Config,
    pub view: ClusterView,
    slots: Vec<Option<InFlight>>,
    free: Vec<usize>,
    by_id: HashMap<String, usize>,
    next_gen: u64,
    /// Directory key -> slots of requests computing that block now.
    computing: HashMap<u64, Vec<usize>>,
    /// Held requests in arrival order.
    held: BTreeMap<u64, Held>,
    held_ids: HashMap<String, u64>,
    next_seq: u64,
    stripe_turn: usize,
    last_gc: f64,
    pub counters: Counters,
}

fn ms(s: f64) -> u32 {
    (s.max(0.0) * 1000.0).ceil().min(u32::MAX as f64) as u32
}

impl Router {
    /// `nodes`: (address to connect to, address peers use) per daemon.
    pub fn new(cfg: Config, nodes: Vec<(String, String)>) -> Self {
        let view = ClusterView::new(nodes, &cfg);
        Router {
            cfg,
            view,
            slots: Vec::new(),
            free: Vec::new(),
            by_id: HashMap::new(),
            next_gen: 0,
            computing: HashMap::new(),
            held: BTreeMap::new(),
            held_ids: HashMap::new(),
            next_seq: 0,
            stripe_turn: 0,
            last_gc: 0.0,
            counters: Counters::default(),
        }
    }

    pub fn set_replicas(&mut self, now: f64, node: NodeId, list: &[ReplicaInfo]) -> Vec<Action> {
        let retired = self.view.set_replicas(node, list);
        self.retire_replicas(now, &retired)
    }

    pub fn node_down(&mut self, now: f64, node: NodeId) -> Vec<Action> {
        let retired = self.view.node_down(node);
        self.retire_replicas(now, &retired)
    }

    fn retire_replicas(&mut self, now: f64, replicas: &[ReplicaId]) -> Vec<Action> {
        let slots: Vec<_> = replicas.iter().flat_map(|&r| self.view.replicas[r].inflight.iter().copied()).collect();
        // Remove all failed work before waking requests, so no waiter moves
        // from one retired predecessor to another.
        for &slot in &slots {
            self.stop_computing(slot);
        }
        let mut out = Vec::new();
        for slot in slots {
            let id = self.slot(slot).id.clone();
            self.by_id.remove(&id);
            self.release(slot, now, &mut out);
        }
        out
    }

    pub fn inflight(&self) -> usize {
        self.by_id.len()
    }

    pub fn held(&self) -> usize {
        self.held.len()
    }

    /// The phase of a placed request, if it is still in flight.
    pub fn phase(&self, request_id: &str) -> Option<Phase> {
        self.by_id.get(request_id).map(|&s| self.slot(s).phase)
    }

    /// Earliest time `tick` has work to do.
    pub fn next_deadline(&self) -> Option<f64> {
        self.held.values().map(|h| h.until).min_by(f64::total_cmp)
    }

    pub fn route(&mut self, now: f64, req: RouteRequest) -> Vec<Action> {
        let mut out = Vec::new();
        if self.by_id.contains_key(&req.request_id) || self.held_ids.contains_key(&req.request_id) {
            self.counters.rejected += 1;
            out.push(Action::Rejected { request_id: req.request_id, message: "duplicate request id".into() });
            return out;
        }
        let seq = self.next_seq;
        self.next_seq += 1;
        self.place(now, req, seq, now, false, None, &mut out);
        out
    }

    /// First output token of a placed request.
    pub fn started(&mut self, now: f64, request_id: &str) -> Vec<Action> {
        let mut out = Vec::new();
        if let Some(&slot) = self.by_id.get(request_id) {
            if self.slot(slot).phase != Phase::Decoding {
                self.mark_started(slot, now, &mut out);
            }
        }
        out
    }

    /// Completion, failure or cancellation, of a placed or a held request.
    pub fn finished(&mut self, now: f64, request_id: &str) -> Vec<Action> {
        let mut out = Vec::new();
        if let Some(seq) = self.held_ids.remove(request_id) {
            self.held.remove(&seq);
            self.counters.hold_cancelled += 1;
            return out;
        }
        if let Some(slot) = self.by_id.remove(request_id) {
            self.release(slot, now, &mut out);
        }
        out
    }

    /// Expires holds and old records.
    pub fn tick(&mut self, now: f64) -> Vec<Action> {
        let mut out = Vec::new();
        let unseen: Vec<_> = self.slots.iter().enumerate().filter_map(|(slot, q)| {
            q.as_ref().filter(|q| q.phase == Phase::Placed && !q.dropped && now - q.placed_at > self.cfg.unseen_ttl_s).map(|_| slot)
        }).collect();
        for slot in unseen {
            self.drop_booking(slot, now, &mut out);
        }
        let due: Vec<u64> = self.held.iter().filter(|(_, h)| h.until <= now).map(|(s, _)| *s).collect();
        for seq in due {
            let Some(h) = self.held.remove(&seq) else { continue };
            self.held_ids.remove(&h.req.request_id);
            let mut ignore_inflight = h.ignore_inflight;
            if let Some((slot, gen)) = h.on {
                // A predecessor that is visibly prefilling keeps the hold;
                // one that never showed up in a report is given up on.
                if !self.progressing(slot, gen, now) {
                    self.counters.hold_expired += 1;
                    ignore_inflight = true;
                }
            }
            self.place(now, h.req, seq, h.since, ignore_inflight, h.announced, &mut out);
        }
        if now - self.last_gc >= 10.0 {
            self.last_gc = now;
            let ttl = self.cfg.inflight_ttl_s;
            let old: Vec<usize> = self.slots.iter().enumerate().filter_map(|(i, q)| q.as_ref().filter(|q| now - q.placed_at > ttl).map(|_| i)).collect();
            for slot in old {
                let id = self.slot(slot).id.clone();
                self.by_id.remove(&id);
                self.release(slot, now, &mut out);
            }
        }
        out
    }

    /// Applies a replica's scheduler report: learns its prefill rate,
    /// reconciles the reported request ids with the router's bookings and
    /// keeps the queue summary.
    pub fn replica_load(&mut self, now: f64, load: &ReplicaLoad) -> Vec<Action> {
        let mut out = Vec::new();
        let Some(r) = self.view.replica_by_engine(&load.engine_id) else { return out };
        if !self.view.replicas[r].registered {
            return out;
        }
        {
            let cfg = &self.cfg;
            let rep = &mut self.view.replicas[r];
            if load.seq != 0 && load.seq <= rep.last_seq {
                return out;
            }
            rep.last_seq = load.seq;
            if load.step_tokens >= cfg.rate_min_step_tokens && load.step_ms > 0.0 {
                let sample = load.step_tokens as f64 * 1000.0 / load.step_ms as f64;
                let (lo, hi) = cfg.prefill_rate_bounds;
                let a = cfg.prefill_rate_alpha;
                rep.prefill_tok_s = ((1.0 - a) * rep.prefill_tok_s + a * sample).clamp(lo * cfg.default_prefill_tok_s, hi * cfg.default_prefill_tok_s);
            }
        }
        let rate = self.view.replicas[r].prefill_tok_s.max(1.0);
        let mut matched: Vec<(usize, Phase, f64)> = Vec::new();
        let mut work = 0.0;
        for (entries, phase) in [(&load.waiting, Phase::Queued), (&load.prefilling, Phase::Prefilling)] {
            for e in entries {
                // Waiting requests report no cache hits yet; the router's
                // booking knows how much of them is cached.
                let mut left = e.1.saturating_sub(e.2) as f64;
                if let Some(slot) = self.match_reported(&e.0, r) {
                    left = left.min(self.slot(slot).uncached_tokens);
                    matched.push((slot, phase, left));
                }
                work += left;
            }
        }
        matched.sort_by_key(|m| m.0);
        let mut started = Vec::new();
        let mut dropped = Vec::new();
        let mut resumed = Vec::new();
        for slot in self.view.replicas[r].inflight.clone() {
            let q = self.slots[slot].as_mut().expect("in-flight slot");
            match matched.binary_search_by_key(&slot, |m| m.0) {
                Ok(i) => {
                    let (_, phase, left) = matched[i];
                    if q.phase != Phase::Decoding {
                        if q.dropped {
                            resumed.push(slot);
                        }
                        q.phase = phase;
                        q.dropped = false;
                        if phase == Phase::Prefilling {
                            q.eta = now + left / rate;
                        }
                    }
                }
                Err(_) => match q.phase {
                    Phase::Queued | Phase::Prefilling => started.push(slot),
                    Phase::Placed if !q.dropped && now - q.placed_at > self.cfg.unseen_ttl_s => dropped.push(slot),
                    _ => {}
                },
            }
        }
        self.view.replicas[r].report = Some(Report {
            at: now,
            work_tokens: work,
            waiting: load.waiting.len(),
            prefilling: load.prefilling.len(),
            decoding: load.decoding,
            decoding_kv_tokens: load.decoding_kv_tokens,
            kv_usage: load.kv_usage,
            step_ms: load.step_ms,
        });
        for slot in resumed {
            self.start_computing(slot);
        }
        for slot in started {
            self.counters.implicit_starts += 1;
            self.mark_started(slot, now, &mut out);
        }
        for slot in dropped {
            self.drop_booking(slot, now, &mut out);
        }
        out
    }

    pub fn stats(&self, now: f64) -> RouterStats {
        RouterStats {
            counters: self.counters.clone(),
            inflight: self.by_id.len() as u64,
            held: self.held.len() as u64,
            directory_entries: self.view.directory_len() as u64,
            replicas: (0..self.view.replicas.len())
                .map(|r| {
                    let rep = &self.view.replicas[r];
                    ReplicaStat {
                        engine_id: rep.info.engine_id.clone(),
                        instance_id: rep.info.instance_id,
                        dp_rank: rep.info.dp_rank,
                        node: rep.node as u32,
                        registered: rep.registered,
                        inflight: rep.inflight.len() as u32,
                        queue_s: self.queue_s(r, now),
                        decode_kv_tokens: self.decode_kv(r, now),
                        prefill_tok_s: rep.prefill_tok_s,
                        gpu_blocks: rep.gpu.len() as u64,
                        report_age_s: rep.report.as_ref().map_or(-1.0, |p| now - p.at),
                    }
                })
                .collect(),
            nodes: self
                .view
                .nodes
                .iter()
                .map(|n| {
                    let (rx, tx) = n.link.load(now, self.cfg.link_window_s);
                    NodeStat { addr: n.addr.clone(), up: n.up, snapshot_done: n.snapshot_done, blocks: n.blocks, rx_gbps: rx / 1e9, tx_gbps: tx / 1e9 }
                })
                .collect(),
        }
    }

    fn slot(&self, slot: usize) -> &InFlight {
        self.slots[slot].as_ref().expect("live slot")
    }

    #[allow(clippy::too_many_arguments)]
    fn place(&mut self, now: f64, req: RouteRequest, seq: u64, since: f64, ignore_inflight: bool, announced: Option<f64>, out: &mut Vec<Action>) {
        match self.evaluate(now, &req, since, ignore_inflight) {
            Outcome::Reject(message) => {
                self.counters.rejected += 1;
                out.push(Action::Rejected { request_id: req.request_id, message });
            }
            Outcome::HoldOn { slot, gen, until } => self.hold(now, req, seq, since, until, Some((slot, gen)), ignore_inflight, announced, out),
            Outcome::HoldUntil { until } => self.hold(now, req, seq, since, until, None, ignore_inflight, announced, out),
            Outcome::Place(c, n) => self.commit(now, req, since, c, n, out),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn hold(
        &mut self,
        now: f64,
        req: RouteRequest,
        seq: u64,
        since: f64,
        until: f64,
        on: Option<(usize, u64)>,
        ignore_inflight: bool,
        announced: Option<f64>,
        out: &mut Vec<Action>,
    ) {
        if announced.is_none() {
            self.counters.held += 1;
        }
        let announced = match announced {
            Some(a) if until <= a + 1e-3 => Some(a),
            _ => {
                out.push(Action::Held { request_id: req.request_id.clone(), until_ms: ms(until - now) });
                Some(until)
            }
        };
        self.held_ids.insert(req.request_id.clone(), seq);
        self.held.insert(seq, Held { req, since, until, on, ignore_inflight, announced });
    }

    fn evaluate(&self, now: f64, req: &RouteRequest, since: f64, ignore_inflight: bool) -> Outcome {
        let cands = self.candidates(&req.candidates);
        if cands.is_empty() {
            let why = if req.candidates.is_empty() { "no replica is registered" } else { "none of the candidates is registered" };
            return Outcome::Reject(why.into());
        }
        let n_cands = cands.len() as u32;
        let mut cs: Vec<Cand> = cands.into_iter().map(Cand::new).collect();
        self.scan_prefix(now, &req.keys, &mut cs);
        let p_max = cs.iter().map(|c| c.cached).max().unwrap_or(0);
        cs.retain(|c| c.cached == p_max);

        let policy = self.cfg.policy;
        let may_hold = policy.holds() && now < since + self.cfg.max_hold_s;
        if may_hold && !ignore_inflight {
            if let Some((slot, gen, until)) = self.inflight_predecessor(now, &req.keys, p_max, since) {
                return Outcome::HoldOn { slot, gen, until };
            }
        }
        for c in cs.iter_mut() {
            self.cost(now, c, policy, req);
        }
        let best = self.choose(&cs, policy);
        if may_hold && best.avail > now + 1e-6 {
            return Outcome::HoldUntil { until: best.avail.min(since + self.cfg.max_hold_s) };
        }
        Outcome::Place(best, n_cands)
    }

    fn candidates(&self, ids: &[u64]) -> Vec<ReplicaId> {
        let mut out: Vec<ReplicaId> = if ids.is_empty() {
            (0..self.view.replicas.len()).filter(|&r| self.view.replicas[r].registered).collect()
        } else {
            ids.iter().flat_map(|&i| self.view.replicas_of_instance(i).iter().copied()).collect()
        };
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Walks the leading blocks while some candidate can still load them.
    fn scan_prefix(&self, now: f64, keys: &[BlockKey], cs: &mut [Cand]) {
        for k in keys {
            let s = short(*k);
            let nodes = self.view.holders(s);
            let gpus = self.view.gpu_mask(s);
            let mut pending: Option<Option<f64>> = None;
            let mut any = false;
            for c in cs.iter_mut().filter(|c| c.alive) {
                if c.gpu_alive && gpus & (1u64 << c.r) != 0 {
                    c.gpu += 1;
                    c.cached += 1;
                    any = true;
                    continue;
                }
                c.gpu_alive = false;
                let own = 1u64 << self.view.replicas[c.r].node;
                if nodes != 0 {
                    c.cached += 1;
                    if nodes & own != 0 {
                        c.local += 1;
                    } else {
                        c.remote += 1;
                    }
                    any = true;
                    continue;
                }
                match *pending.get_or_insert_with(|| self.publish_eta(now, s, gpus)) {
                    Some(t) => {
                        let at = self.gpu_nodes(gpus);
                        c.cached += 1;
                        if at & own != 0 {
                            c.local += 1;
                        } else {
                            c.remote += 1;
                        }
                        c.avail = c.avail.max(t);
                        any = true;
                    }
                    None => c.alive = false,
                }
            }
            if !any {
                break;
            }
        }
    }

    /// When a block that is only on replica GPUs should be in a pool, if a
    /// replica computed it recently enough to be publishing it.
    fn publish_eta(&self, now: f64, key: u64, gpus: u64) -> Option<f64> {
        let mut best: Option<f64> = None;
        let mut m = gpus;
        while m != 0 {
            let r = m.trailing_zeros() as usize;
            m &= m - 1;
            let Some(since) = self.view.replicas[r].gpu.since(key) else { continue };
            if since + self.cfg.publish_timeout_s <= now {
                continue;
            }
            let t = if since + self.cfg.publish_delay_s > now { since + self.cfg.publish_delay_s } else { now + self.cfg.publish_poll_s };
            best = Some(best.map_or(t, |b: f64| b.min(t)));
        }
        best
    }

    fn gpu_nodes(&self, gpus: u64) -> u64 {
        let mut nodes = 0;
        let mut m = gpus;
        while m != 0 {
            let r = m.trailing_zeros() as usize;
            m &= m - 1;
            nodes |= 1u64 << self.view.replicas[r].node;
        }
        nodes
    }

    /// The request computing the longest run of `keys` past the cached
    /// prefix, and how long to wait for it.
    fn inflight_predecessor(&self, now: f64, keys: &[BlockKey], cached: usize, since: f64) -> Option<(usize, u64, f64)> {
        let mut i = cached;
        let mut owners: Option<&Vec<usize>> = None;
        while i < keys.len() {
            match self.computing.get(&short(keys[i])) {
                Some(v) if !v.is_empty() => {
                    owners = Some(v);
                    i += 1;
                }
                _ => break,
            }
        }
        if i - cached < self.cfg.hold_min_blocks.max(1) {
            return None;
        }
        let slot = *owners?.iter().min_by(|a, b| self.slot(**a).eta.total_cmp(&self.slot(**b).eta).then(a.cmp(b)))?;
        let q = self.slot(slot);
        let until = (q.eta.max(now) + self.cfg.hold_margin_s + self.cfg.hold_margin_frac * (q.eta - q.placed_at).max(0.0)).min(since + self.cfg.max_hold_s);
        (until > now).then_some((slot, q.gen, until))
    }

    /// The predecessor is still alive and a fresh report shows it queued or
    /// prefilling.
    fn progressing(&self, slot: usize, gen: u64, now: f64) -> bool {
        let Some(q) = self.slots.get(slot).and_then(|q| q.as_ref()) else { return false };
        if q.gen != gen || !q.computing || !matches!(q.phase, Phase::Queued | Phase::Prefilling) {
            return false;
        }
        self.view.replicas[q.replica].report.as_ref().is_some_and(|p| now - p.at <= self.cfg.report_stale_s)
    }

    fn cost(&self, now: f64, c: &mut Cand, policy: Policy, req: &RouteRequest) {
        c.queue_s = self.queue_s(c.r, now);
        let kv = self.decode_kv(c.r, now);
        c.decode_s = self.cfg.decode_s_per_mtok * kv / 1e6;
        c.load_s = self.load_s(now, c, req);
        c.cost = match policy {
            Policy::Full => c.queue_s.max(c.avail - now) + c.load_s + c.decode_s,
            Policy::LoadOnly => c.queue_s,
            Policy::KvTokens => kv,
        };
    }

    fn choose(&self, cs: &[Cand], policy: Policy) -> Cand {
        let min = cs.iter().map(|c| c.cost).fold(f64::INFINITY, f64::min);
        let best = match policy {
            Policy::Full => {
                cs.iter().filter(|c| c.cost <= min + self.cfg.tie_s).max_by(|a, b| a.gpu.cmp(&b.gpu).then(b.cost.total_cmp(&a.cost)).then(b.r.cmp(&a.r)))
            }
            Policy::LoadOnly | Policy::KvTokens => cs.iter().min_by(|a, b| a.cost.total_cmp(&b.cost).then(a.r.cmp(&b.r))),
        };
        *best.expect("at least one candidate")
    }

    /// Seconds of work ahead of a new request on replica `r`.
    pub fn queue_s(&self, r: ReplicaId, now: f64) -> f64 {
        let rep = &self.view.replicas[r];
        let rate = rep.prefill_tok_s.max(1.0);
        let overhead = self.cfg.request_overhead_s;
        let booked = |phases: &[Phase]| -> f64 {
            rep.inflight.iter().map(|&s| self.slot(s)).filter(|q| !q.dropped && phases.contains(&q.phase)).map(|q| q.uncached_tokens / rate + overhead).sum()
        };
        match rep.report.as_ref().filter(|p| now - p.at <= self.cfg.report_stale_s) {
            Some(p) => {
                let reported = (p.work_tokens / rate + p.waiting as f64 * overhead - (now - p.at)).max(0.0);
                reported + booked(&[Phase::Placed])
            }
            None => booked(&[Phase::Placed, Phase::Queued, Phase::Prefilling]),
        }
    }

    /// KV tokens replica `r` is decoding or will decode once its booked
    /// requests start.
    fn decode_kv(&self, r: ReplicaId, now: f64) -> f64 {
        let rep = &self.view.replicas[r];
        let fresh = rep.report.as_ref().filter(|p| now - p.at <= self.cfg.report_stale_s);
        let mut kv = fresh.map_or(0.0, |p| p.decoding_kv_tokens as f64);
        for q in rep.inflight.iter().map(|&s| self.slot(s)).filter(|q| !q.dropped) {
            if fresh.is_none() || q.phase != Phase::Decoding {
                kv += q.prompt_tokens as f64;
            }
        }
        kv
    }

    /// Transfer time of the cached prefix into the candidate's GPU.
    fn load_s(&self, now: f64, c: &Cand, req: &RouteRequest) -> f64 {
        let bt = self.cfg.block_tokens as f64;
        let gpu_tokens = c.gpu as f64 * bt;
        let pool_tokens = (c.cached - c.gpu) as f64 * bt;
        let mut s = gpu_tokens / 1000.0 * self.cfg.gpu_load_s_per_ktok + pool_tokens / 1000.0 * self.cfg.pool_load_s_per_ktok;
        if c.remote > 0 {
            let node = self.view.replicas[c.r].node;
            let (rx, _) = self.view.link_headroom(node, now, &self.cfg);
            let mut transfer_s = c.remote as f64 * self.cfg.block_bytes as f64 / self.cfg.pull_bytes_per_s.min(rx);
            let mut bytes = vec![0.0; self.view.nodes.len()];
            for stripe in self.gather_sources(now, &req.keys, c.r, c.gpu, c.cached) {
                bytes[stripe.node] += (stripe.to - stripe.from) as f64 * self.cfg.block_bytes as f64;
            }
            for (source, bytes) in bytes.into_iter().enumerate().filter(|(_, b)| *b > 0.0) {
                let (_, tx) = self.view.link_headroom(source, now, &self.cfg);
                transfer_s = transfer_s.max(bytes / tx);
            }
            s += transfer_s;
        }
        s
    }

    fn commit(&mut self, now: f64, req: RouteRequest, since: f64, c: Cand, n_cands: u32, out: &mut Vec<Action>) {
        let bt = self.cfg.block_tokens as usize;
        let r = c.r;
        let rate = self.view.replicas[r].prefill_tok_s.max(1.0);
        let uncached = (req.prompt_tokens as usize).saturating_sub(c.cached * bt) as f64;
        let eta = now + c.queue_s.max(c.avail - now) + c.load_s + uncached / rate + self.cfg.request_overhead_s;
        let node = self.view.replicas[r].node;

        let plan = if self.cfg.policy.gathers() { self.gather_plan(now, &req, r, c.gpu, c.cached) } else { None };
        if let Some(p) = &plan {
            let srcs: Vec<(NodeId, f64)> = p.sources.iter().map(|s| (s.node, (s.to - s.from) as f64 * self.cfg.block_bytes as f64)).collect();
            if !srcs.is_empty() {
                self.view.book_transfer(now, self.cfg.link_window_s, node, &srcs);
            }
            self.counters.gathers += 1;
            self.counters.gather_blocks += p.keys.len() as u64;
            self.counters.pulled_blocks += p.sources.iter().map(|s| (s.to - s.from) as u64).sum::<u64>();
            self.stripe_turn = self.stripe_turn.wrapping_add(1);
        }

        let cached_tokens = (c.cached * bt).min(req.prompt_tokens as usize);
        let held_ms = if now > since { ms(now - since) } else { 0 };
        let rep = &self.view.replicas[r];
        let decision = Decision {
            request_id: req.request_id.clone(),
            replica: r,
            engine_id: rep.info.engine_id.clone(),
            instance_id: rep.info.instance_id,
            dp_rank: rep.info.dp_rank,
            node,
            prompt_tokens: req.prompt_tokens,
            cached_tokens: cached_tokens as u32,
            gpu_tokens: (c.gpu * bt).min(cached_tokens) as u32,
            local_tokens: (c.local * bt) as u32,
            remote_tokens: (c.remote * bt) as u32,
            held_ms,
            queue_s: c.queue_s,
            wait_s: (c.avail - now).max(0.0),
            load_s: c.load_s,
            decode_s: c.decode_s,
            candidates: n_cands,
        };
        self.counters.routed += 1;
        self.counters.prompt_tokens += req.prompt_tokens as u64;
        self.counters.cached_tokens += decision.cached_tokens as u64;
        self.counters.gpu_tokens += decision.gpu_tokens as u64;
        self.counters.held_ms_total += held_ms as u64;

        let gen = self.next_gen;
        self.next_gen += 1;
        let id = req.request_id;
        let q = InFlight {
            id: id.clone(),
            gen,
            replica: r,
            keys: req.keys,
            prompt_tokens: req.prompt_tokens,
            cached_blocks: c.cached,
            uncached_tokens: uncached,
            placed_at: now,
            eta,
            phase: Phase::Placed,
            computing: false,
            dropped: false,
        };
        let slot = match self.free.pop() {
            Some(s) => {
                self.slots[s] = Some(q);
                s
            }
            None => {
                self.slots.push(Some(q));
                self.slots.len() - 1
            }
        };
        self.start_computing(slot);
        self.view.replicas[r].inflight.push(slot);
        self.by_id.insert(id, slot);
        out.push(Action::Routed(decision));
        if let Some(p) = plan {
            out.push(Action::Gather(p));
        }
    }

    fn gather_plan(&self, now: f64, req: &RouteRequest, r: ReplicaId, gpu: usize, cached: usize) -> Option<GatherPlan> {
        if cached <= gpu {
            return None;
        }
        let keys = &req.keys;
        let dst = self.view.replicas[r].node;
        let sources = self.gather_sources(now, keys, r, gpu, cached);
        let parents = (gpu..cached).map(|j| if j == 0 { BlockKey::NONE } else { keys[j - 1] }).collect();
        Some(GatherPlan { request_id: req.request_id.clone(), node: dst, keys: keys[gpu..cached].to_vec(), parents, sources })
    }

    /// Costing and prefetch use the same source assignment. A fast source
    /// cannot hide a slow source that alone holds part of the prefix.
    fn gather_sources(&self, now: f64, keys: &[BlockKey], r: ReplicaId, gpu: usize, cached: usize) -> Vec<Stripe> {
        let dst = self.view.replicas[r].node;
        let own = 1u64 << dst;
        let mut sources = Vec::new();
        let mut i = gpu;
        while i < cached {
            let m = self.view.holders(short(keys[i]));
            // Local blocks need no source; blocks still being published are
            // found by the replica's own lookup.
            if m & own != 0 || m == 0 {
                i += 1;
                continue;
            }
            let start = i;
            let mut alive = m;
            i += 1;
            while i < cached {
                let m = self.view.holders(short(keys[i]));
                if m & own != 0 || m & alive == 0 {
                    break;
                }
                alive &= m;
                i += 1;
            }
            self.stripe(now, start, i, alive, gpu, &mut sources);
        }
        sources
    }

    /// Splits blocks `start..end`, held by every node in `holders`, over the
    /// holders with the most free transmit bandwidth, in proportion to it.
    fn stripe(&self, now: f64, start: usize, end: usize, holders: u64, base: usize, out: &mut Vec<Stripe>) {
        let n = self.view.nodes.len().max(1);
        let turn = self.stripe_turn % n;
        let mut srcs: Vec<(NodeId, f64)> = Vec::new();
        let mut m = holders;
        while m != 0 {
            let s = m.trailing_zeros() as usize;
            m &= m - 1;
            srcs.push((s, self.view.link_headroom(s, now, &self.cfg).1));
        }
        // Equal headroom rotates, so a prefix every node holds is not always
        // pulled from the same one.
        srcs.sort_by(|a, b| b.1.total_cmp(&a.1).then(((a.0 + n - turn) % n).cmp(&((b.0 + n - turn) % n))));
        let len = end - start;
        srcs.truncate(srcs.len().min((len / self.cfg.min_stripe_blocks.max(1)).max(1)));
        let total: f64 = srcs.iter().map(|s| s.1).sum();
        let mut acc = 0.0;
        let mut prev = start;
        for (idx, &(s, w)) in srcs.iter().enumerate() {
            acc += w;
            let b = if idx + 1 == srcs.len() { end } else { (start + (len as f64 * acc / total).round() as usize).clamp(prev, end) };
            if b > prev {
                out.push(Stripe { node: s, from: (prev - base) as u32, to: (b - base) as u32 });
                prev = b;
            }
        }
    }

    fn start_computing(&mut self, slot: usize) {
        let q = self.slots[slot].as_mut().expect("live slot");
        if q.cached_blocks >= q.keys.len() {
            return;
        }
        for k in &q.keys[q.cached_blocks..] {
            self.computing.entry(short(*k)).or_default().push(slot);
        }
        q.computing = true;
    }

    fn stop_computing(&mut self, slot: usize) {
        let Some(q) = self.slots[slot].as_mut() else { return };
        if !q.computing {
            return;
        }
        q.computing = false;
        for k in &q.keys[q.cached_blocks..] {
            let s = short(*k);
            if let Some(v) = self.computing.get_mut(&s) {
                v.retain(|&x| x != slot);
                if v.is_empty() {
                    self.computing.remove(&s);
                }
            }
        }
    }

    fn drop_booking(&mut self, slot: usize, now: f64, out: &mut Vec<Action>) {
        self.stop_computing(slot);
        let q = self.slots[slot].as_mut().expect("in-flight slot");
        q.dropped = true;
        let gen = q.gen;
        self.counters.dropped_bookings += 1;
        self.wake(slot, gen, now, out);
    }

    fn mark_started(&mut self, slot: usize, now: f64, out: &mut Vec<Action>) {
        self.stop_computing(slot);
        let q = self.slots[slot].as_mut().expect("live slot");
        q.phase = Phase::Decoding;
        q.dropped = false;
        let (r, gen, keys) = (q.replica, q.gen, std::mem::take(&mut q.keys));
        self.view.gpu_insert(r, &keys, now);
        self.wake(slot, gen, now, out);
    }

    fn release(&mut self, slot: usize, now: f64, out: &mut Vec<Action>) {
        self.stop_computing(slot);
        let (r, gen) = {
            let q = self.slot(slot);
            (q.replica, q.gen)
        };
        self.view.replicas[r].inflight.retain(|&s| s != slot);
        self.wake(slot, gen, now, out);
        self.slots[slot] = None;
        self.free.push(slot);
    }

    /// Re-places every request held on this predecessor.
    fn wake(&mut self, slot: usize, gen: u64, now: f64, out: &mut Vec<Action>) {
        let seqs: Vec<u64> = self.held.iter().filter(|(_, h)| h.on == Some((slot, gen))).map(|(s, _)| *s).collect();
        for seq in seqs {
            let Some(h) = self.held.remove(&seq) else { continue };
            self.held_ids.remove(&h.req.request_id);
            self.counters.hold_released += 1;
            self.place(now, h.req, seq, h.since, h.ignore_inflight, h.announced, out);
        }
    }

    /// The in-flight request on replica `r` whose id is `reported` or its
    /// longest prefix ending before an ASCII separator (vLLM appends a
    /// suffix to the frontend's id).
    fn match_reported(&self, reported: &str, r: ReplicaId) -> Option<usize> {
        let on_r = |id: &str| self.by_id.get(id).copied().filter(|&s| self.slot(s).replica == r);
        if let Some(s) = on_r(reported) {
            return Some(s);
        }
        let bytes = reported.as_bytes();
        (1..bytes.len()).rev().filter(|&p| bytes[p].is_ascii() && !bytes[p].is_ascii_alphanumeric()).find_map(|p| on_r(&reported[..p]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::{NodeCounters, QueuedRequest};

    const BT: u32 = 64;

    fn router_with(cfg: Config, nodes: usize, per_node: usize) -> Router {
        let mut rt = Router::new(cfg, (0..nodes).map(|i| (format!("n{i}:7701"), format!("10.0.0.{i}:7701"))).collect());
        for n in 0..nodes {
            let list: Vec<ReplicaInfo> = (0..per_node)
                .map(|j| {
                    let i = n * per_node + j;
                    ReplicaInfo { engine_id: format!("e{i}"), instance_id: 100 + i as u64, dp_rank: 0, endpoint: String::new(), gpu_kv_tokens: 9_000_000 }
                })
                .collect();
            assert!(rt.set_replicas(0.0, n, &list).is_empty());
            rt.view.apply_dir(n, &[], &[], true);
        }
        rt
    }

    fn router(nodes: usize, per_node: usize) -> Router {
        router_with(Config::default(), nodes, per_node)
    }

    /// Keys of a chain: requests built from the same `base` share prefixes.
    fn chain(base: u128, n: usize) -> Vec<BlockKey> {
        (0..n as u128).map(|i| BlockKey((base << 32) + i + 1)).collect()
    }

    fn shorts(keys: &[BlockKey]) -> Vec<u64> {
        keys.iter().map(|k| short(*k)).collect()
    }

    fn req(id: &str, keys: Vec<BlockKey>) -> RouteRequest {
        RouteRequest { request_id: id.into(), prompt_tokens: keys.len() as u32 * BT + 10, keys, candidates: Vec::new() }
    }

    fn routed(actions: &[Action]) -> Decision {
        actions
            .iter()
            .find_map(|a| match a {
                Action::Routed(d) => Some(d.clone()),
                _ => None,
            })
            .unwrap_or_else(|| panic!("not routed: {actions:?}"))
    }

    fn held(actions: &[Action]) -> u32 {
        actions
            .iter()
            .find_map(|a| match a {
                Action::Held { until_ms, .. } => Some(*until_ms),
                _ => None,
            })
            .unwrap_or_else(|| panic!("not held: {actions:?}"))
    }

    fn gather(actions: &[Action]) -> GatherPlan {
        actions
            .iter()
            .find_map(|a| match a {
                Action::Gather(p) => Some(p.clone()),
                _ => None,
            })
            .unwrap_or_else(|| panic!("no gather: {actions:?}"))
    }

    /// A report whose queue holds requests the router did not place.
    fn busy(rt: &mut Router, engine: &str, seq: u64, now: f64, tokens: u32) {
        let load = ReplicaLoad { engine_id: engine.into(), seq, waiting: vec![QueuedRequest(format!("foreign-{seq}"), tokens, 0)], ..Default::default() };
        rt.replica_load(now, &load);
    }

    #[test]
    fn cached_blocks_are_loaded_wherever_the_request_runs() {
        let mut rt = router(2, 1);
        let k = chain(1, 12);
        rt.view.apply_dir(0, &shorts(&k[..10]), &[], false);
        busy(&mut rt, "e0", 1, 0.0, 200_000);
        let a = rt.route(0.0, req("r", k.clone()));
        let d = routed(&a);
        assert_eq!((d.replica, d.cached_tokens, d.remote_tokens, d.gpu_tokens), (1, 640, 640, 0));
        let p = gather(&a);
        assert_eq!(p.node, 1);
        assert_eq!(p.keys, k[..10].to_vec());
        assert_eq!((p.parents[0], p.parents[1]), (BlockKey::NONE, k[0]));
        assert_eq!(p.sources, vec![Stripe { node: 0, from: 0, to: 10 }]);
        assert!(
            (rt.queue_s(1, 0.0) - ((2 * BT + 10) as f64 / rt.cfg.default_prefill_tok_s + rt.cfg.request_overhead_s)).abs() < 1e-9,
            "only the uncached part is booked"
        );
    }

    #[test]
    fn a_block_only_one_replica_can_load_decides_the_placement() {
        let mut rt = router(2, 1);
        let k = chain(2, 8);
        // Long resident on replica 0's GPU and in no pool: only replica 0 can
        // use it, and computing it elsewhere would recompute a cached block.
        rt.view.gpu_insert(0, &k[..4], 0.0);
        busy(&mut rt, "e0", 1, 100.0, 100_000);
        let d = routed(&rt.route(100.0, req("r", k)));
        assert_eq!((d.replica, d.cached_tokens, d.gpu_tokens), (0, 256, 256));
    }

    #[test]
    fn a_prefix_being_computed_is_waited_for_then_loaded() {
        let mut rt = router(2, 1);
        let k = chain(3, 30);
        let q = routed(&rt.route(0.0, req("q", k[..20].to_vec())));
        assert_eq!(q.cached_tokens, 0);
        let a = rt.route(0.1, req("r", k.clone()));
        assert!(held(&a) > 0);
        let mut k2 = k[..20].to_vec();
        k2.extend(chain(99, 3));
        let a2 = rt.route(0.2, req("r2", k2));
        assert!(held(&a2) > 0);
        assert_eq!(rt.held(), 2);

        // The predecessor's first token: its replica holds the prefix on GPU.
        let a = rt.started(1.0, "q");
        let ds: Vec<Decision> = a
            .iter()
            .filter_map(|a| match a {
                Action::Routed(d) => Some(d.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(ds.len(), 2, "both waiters are released: {a:?}");
        for d in &ds {
            assert_eq!((d.replica, d.cached_tokens, d.gpu_tokens), (q.replica, 20 * BT, 20 * BT));
            assert!(d.held_ms >= 800);
        }
        assert_eq!(rt.counters.hold_released, 2);
    }

    #[test]
    fn released_waiters_elsewhere_wait_for_publication() {
        let mut rt = router(2, 1);
        let k = chain(4, 30);
        let q = routed(&rt.route(0.0, req("q", k[..20].to_vec())));
        assert!(held(&rt.route(0.1, req("r", k.clone()))) > 0);
        // The predecessor's replica now has a long queue of other work.
        busy(&mut rt, &format!("e{}", q.replica), 1, 0.5, 400_000);
        let a = rt.started(1.0, "q");
        let until = held(&a);
        assert!((900..=1100).contains(&until), "held until the blocks are published: {a:?}");
        assert!(rt.tick(1.5).is_empty());
        rt.view.apply_dir(q.node, &shorts(&k[..20]), &[], false);
        let a = rt.tick(2.0);
        let d = routed(&a);
        assert_ne!(d.replica, q.replica);
        assert_eq!((d.cached_tokens, d.remote_tokens), (20 * BT, 20 * BT));
        assert_eq!(gather(&a).sources, vec![Stripe { node: q.node, from: 0, to: 20 }]);
    }

    #[test]
    fn a_failed_predecessor_releases_the_hold() {
        let mut rt = router(1, 2);
        let k = chain(5, 10);
        routed(&rt.route(0.0, req("q", k.clone())));
        held(&rt.route(0.0, req("r", k.clone())));
        let d = routed(&rt.finished(0.3, "q"));
        assert_eq!((d.request_id.as_str(), d.cached_tokens), ("r", 0));
        // `r` now computes the prefix itself, so a third request waits for it.
        held(&rt.route(0.4, req("s", k)));
    }

    #[test]
    fn holds_expire_at_the_deadline_unless_the_predecessor_is_prefilling() {
        let mut rt = router(1, 2);
        let k = chain(6, 10);
        routed(&rt.route(0.0, req("q", k.clone())));
        let until = held(&rt.route(0.0, req("r", k.clone()))) as f64 / 1000.0;
        assert!(rt.tick(until - 0.01).is_empty());
        let d = routed(&rt.tick(until + 0.001));
        assert_eq!((d.request_id.as_str(), d.cached_tokens), ("r", 0));
        assert_eq!(rt.counters.hold_expired, 1);

        let mut rt = router(1, 2);
        let q = routed(&rt.route(0.0, req("q", k.clone())));
        let until = held(&rt.route(0.0, req("r", k.clone()))) as f64 / 1000.0;
        let report = ReplicaLoad { engine_id: q.engine_id.clone(), seq: 1, prefilling: vec![QueuedRequest("q-1".into(), 650, 300)], ..Default::default() };
        rt.replica_load(until - 0.1, &report);
        let a = rt.tick(until + 0.001);
        assert!(held(&a) > 0, "a prefilling predecessor keeps the hold");
        assert_eq!(rt.counters.hold_expired, 0);
    }

    #[test]
    fn load_decides_when_bandwidth_is_ample() {
        let mut rt = router(2, 1);
        let k = chain(7, 40);
        rt.view.apply_dir(0, &shorts(&k), &[], false);
        rt.view.gpu_insert(0, &k, 0.0);
        let d = routed(&rt.route(10.0, req("idle", k.clone())));
        assert_eq!((d.replica, d.gpu_tokens), (0, 40 * BT), "with equal load the GPU-resident prefix wins");
        rt.finished(10.0, "idle");

        busy(&mut rt, "e0", 1, 10.0, 100_000);
        let d = routed(&rt.route(10.0, req("busy", k)));
        assert_eq!((d.replica, d.cached_tokens, d.remote_tokens), (1, 40 * BT, 40 * BT), "a busier replica loses its cache advantage");
    }

    #[test]
    fn long_local_hits_win_when_a_nic_is_saturated() {
        let cfg = Config { min_link_fraction: 0.01, ..Config::default() };
        let mut rt = router_with(cfg, 2, 1);
        // 400K tokens in node 0's pool; replica 0 has one short request queued.
        let k = chain(8, 6250);
        rt.view.apply_dir(0, &shorts(&k), &[], false);
        busy(&mut rt, "e0", 1, 0.0, 64);
        let d = routed(&rt.route(0.0, req("ample", k.clone())));
        assert_eq!(d.replica, 1, "a 20 ms pull beats a queued request");
        rt.finished(0.0, "ample");

        let mut rt = router_with(Config { min_link_fraction: 0.01, ..Config::default() }, 2, 1);
        rt.view.apply_dir(0, &shorts(&k), &[], false);
        rt.view.node_counters(1, &NodeCounters { rdma_rx_bytes: 0, ..Default::default() }, 0.0);
        rt.view.node_counters(1, &NodeCounters { rdma_rx_bytes: 199_000_000_000, ..Default::default() }, 1.0);
        busy(&mut rt, "e0", 1, 1.0, 64);
        let d = routed(&rt.route(1.0, req("saturated", k)));
        assert_eq!((d.replica, d.local_tokens), (0, 6250 * BT), "node 1's NIC is saturated: the local copy wins");
    }

    #[test]
    fn gather_stripes_follow_source_headroom() {
        let mut rt = router(3, 1);
        let k = chain(9, 64);
        rt.view.apply_dir(1, &shorts(&k), &[], false);
        rt.view.apply_dir(2, &shorts(&k), &[], false);
        rt.view.node_counters(2, &NodeCounters::default(), 0.0);
        rt.view.node_counters(2, &NodeCounters { rdma_tx_bytes: 150_000_000_000, ..Default::default() }, 1.0);
        busy(&mut rt, "e1", 1, 1.0, 400_000);
        busy(&mut rt, "e2", 1, 1.0, 400_000);
        let a = rt.route(1.0, req("r", k));
        assert_eq!(routed(&a).replica, 0);
        assert_eq!(gather(&a).sources, vec![Stripe { node: 1, from: 0, to: 51 }, Stripe { node: 2, from: 51, to: 64 }]);
    }

    #[test]
    fn reported_request_ids_reconcile_by_prefix() {
        let mut rt = router(1, 1);
        routed(&rt.route(0.0, req("req-1", chain(10, 10))));
        routed(&rt.route(0.0, req("req-10", chain(11, 10))));
        let load = |seq: u64, waiting: Vec<(&str, u32)>, prefilling: Vec<(&str, u32)>| ReplicaLoad {
            engine_id: "e0".into(),
            seq,
            waiting: waiting.into_iter().map(|(i, p)| QueuedRequest(i.into(), p, 0)).collect(),
            prefilling: prefilling.into_iter().map(|(i, p)| QueuedRequest(i.into(), p, 100)).collect(),
            ..Default::default()
        };
        rt.replica_load(0.1, &load(1, vec![("req-10-0a1b2c3d", 650), ("req-1-ffff0000", 650)], vec![]));
        assert_eq!((rt.phase("req-1"), rt.phase("req-10")), (Some(Phase::Queued), Some(Phase::Queued)));
        rt.replica_load(0.2, &load(2, vec![], vec![("req-10-0a1b2c3d", 650)]));
        assert_eq!((rt.phase("req-1"), rt.phase("req-10")), (Some(Phase::Decoding), Some(Phase::Prefilling)));
        assert_eq!(rt.counters.implicit_starts, 1);
        assert_eq!(rt.view.gpu_mask(short(chain(10, 1)[0])), 1, "a request that left the queues has its prompt on GPU");
        assert!(rt.replica_load(0.15, &load(1, vec![], vec![])).is_empty(), "older reports are ignored");
        assert_eq!(rt.phase("req-10"), Some(Phase::Prefilling));

        // A booking no report shows stops counting after a while.
        routed(&rt.route(1.0, req("lost", chain(12, 10))));
        assert!(rt.queue_s(0, 1.0) > rt.cfg.request_overhead_s);
        rt.replica_load(7.0, &load(3, vec![], vec![]));
        assert_eq!(rt.counters.dropped_bookings, 1);
        assert_eq!(rt.queue_s(0, 7.0), 0.0);
        let d = routed(&rt.route(7.0, req("again", chain(12, 10))));
        assert_eq!(d.cached_tokens, 0, "a dropped booking no longer holds its prefix");
    }

    #[test]
    fn queue_wait_counts_booked_uncached_work_at_the_learned_rate() {
        let mut rt = router(1, 1);
        let k = chain(13, 100);
        rt.view.apply_dir(0, &shorts(&k[..90]), &[], false);
        let d = routed(&rt.route(0.0, req("r", k)));
        assert_eq!(d.cached_tokens, 90 * BT);
        let rate = rt.cfg.default_prefill_tok_s;
        let report = ReplicaLoad {
            engine_id: "e0".into(),
            seq: 1,
            waiting: vec![QueuedRequest("r-x".into(), d.prompt_tokens, 0)],
            step_tokens: 8192,
            step_ms: 100.0,
            ..Default::default()
        };
        rt.replica_load(1.0, &report);
        let learned = rt.view.replicas[0].prefill_tok_s;
        assert!(learned > rate && learned < 81_920.0);
        let expected = (10 * BT + 10) as f64 / learned + rt.cfg.request_overhead_s;
        assert!((rt.queue_s(0, 1.0) - expected).abs() < 1e-9, "waiting work is the booked uncached part, not the prompt");
        assert!((rt.queue_s(0, 1.05) - (expected - 0.05)).abs() < 1e-9, "time since the report counts as progress");
    }

    #[test]
    fn duplicate_ids_and_unknown_candidates_are_rejected() {
        let mut rt = router(1, 1);
        routed(&rt.route(0.0, req("a", chain(14, 2))));
        assert!(matches!(&rt.route(0.0, req("a", chain(14, 2)))[0], Action::Rejected { .. }));
        let mut r = req("b", chain(15, 2));
        r.candidates = vec![999];
        assert!(matches!(&rt.route(0.0, r)[0], Action::Rejected { .. }));
        let mut r = req("c", chain(15, 2));
        r.candidates = vec![100];
        assert_eq!(routed(&rt.route(0.0, r)).instance_id, 100);
    }

    #[test]
    fn disconnected_node_releases_waiters_and_ignores_late_events() {
        let mut rt = router(2, 1);
        let k = chain(20, 20);
        let q = routed(&rt.route(0.0, req("q", k.clone())));
        assert_eq!(q.node, 0);
        held(&rt.route(0.1, req("waiter", k.clone())));
        let d = routed(&rt.node_down(0.2, 0));
        assert_eq!((d.request_id.as_str(), d.node, d.cached_tokens), ("waiter", 1, 0));
        assert_eq!(rt.held(), 0);
        assert_eq!(rt.phase("q"), None);
        assert!(rt.started(0.3, "q").is_empty());
        let late = ReplicaLoad { engine_id: q.engine_id, seq: 99, prefilling: vec![QueuedRequest("q-x".into(), 1290, 0)], ..Default::default() };
        assert!(rt.replica_load(0.3, &late).is_empty());
        assert!(rt.view.replicas[0].report.is_none());
        assert_eq!(rt.view.gpu_mask(short(k[0])), 0);
        let mut next = req("next", chain(21, 2));
        next.candidates = vec![100, 101];
        assert_eq!(routed(&rt.route(0.4, next)).instance_id, 101, "stale frontend discovery cannot select the disconnected node");
    }

    #[test]
    fn removed_gpu_holder_does_not_make_other_replicas_wait_for_publication() {
        let mut rt = router(2, 1);
        let k = chain(22, 10);
        let q = routed(&rt.route(0.0, req("q", k.clone())));
        rt.started(0.1, "q");
        assert_ne!(rt.view.gpu_mask(short(k[0])), 0);
        assert!(rt.set_replicas(0.2, q.node, &[]).is_empty());
        let d = routed(&rt.route(0.3, req("next", k.clone())));
        assert_eq!((d.node, d.cached_tokens, d.held_ms), (1, 0, 0));
        assert_eq!(rt.view.gpu_mask(short(k[0])), 0);
    }

    #[test]
    fn restarted_replica_does_not_inherit_bookings_or_prefill_rate() {
        let mut rt = router(1, 1);
        let k = chain(23, 10);
        routed(&rt.route(0.0, req("q", k.clone())));
        let load = ReplicaLoad { engine_id: "e0".into(), seq: 1, prefilling: vec![QueuedRequest("q-x".into(), 650, 0)], step_tokens: 8192, step_ms: 100.0, ..Default::default() };
        rt.replica_load(0.1, &load);
        assert_ne!(rt.view.replicas[0].prefill_tok_s, rt.cfg.default_prefill_tok_s);
        held(&rt.route(0.2, req("waiter", k)));
        let mut replacement = rt.view.replicas[0].info.clone();
        replacement.instance_id = 900;
        let d = routed(&rt.set_replicas(0.3, 0, &[replacement]));
        assert_eq!((d.instance_id, d.cached_tokens, d.queue_s), (900, 0, 0.0));
        assert_eq!(rt.phase("q"), None);
        assert_eq!(rt.inflight(), 1);
        assert_eq!(rt.view.replicas[0].prefill_tok_s, rt.cfg.default_prefill_tok_s);
    }

    #[test]
    fn gather_cost_accounts_for_the_source_that_alone_holds_a_prefix_part() {
        let mut rt = router(3, 1);
        let k = chain(24, 10_000);
        rt.view.apply_dir(1, &shorts(&k[..5000]), &[], true);
        rt.view.apply_dir(2, &shorts(&k[5000..]), &[], true);
        rt.view.node_counters(1, &NodeCounters::default(), 0.0);
        rt.view.node_counters(1, &NodeCounters { rdma_tx_bytes: 195_000_000_000, ..Default::default() }, 1.0);
        let mut request = req("r", k);
        request.candidates = vec![100];
        let actions = rt.route(1.0, request);
        let d = routed(&actions);
        let p = gather(&actions);
        assert_eq!(p.sources, vec![Stripe { node: 1, from: 0, to: 5000 }, Stripe { node: 2, from: 5000, to: 10_000 }]);
        let pool_s = 10_000.0 * BT as f64 / 1000.0 * rt.cfg.pool_load_s_per_ktok;
        let slow_source_s = 5000.0 * rt.cfg.block_bytes as f64 / 5e9;
        assert!((d.load_s - pool_s - slow_source_s).abs() < 1e-9, "the fast source cannot provide the slow source's blocks");
    }

    #[test]
    fn unseen_booking_expires_without_reports_and_late_start_is_counted() {
        let mut rt = router(1, 1);
        let k = chain(25, 2000);
        routed(&rt.route(0.0, req("q", k.clone())));
        held(&rt.route(4.9, req("waiter", k.clone())));
        let d = routed(&rt.tick(5.1));
        assert_eq!((d.request_id.as_str(), d.cached_tokens, d.queue_s), ("waiter", 0, 0.0));
        assert_eq!(rt.counters.dropped_bookings, 1);
        rt.tick(5.2);
        assert_eq!(rt.counters.dropped_bookings, 1, "an expired booking is dropped once");
        rt.started(5.3, "q");
        assert_eq!(rt.phase("q"), Some(Phase::Decoding));
        assert_ne!(rt.view.gpu_mask(short(k[0])), 0);
        assert!(rt.decode_kv(0, 5.3) >= k.len() as f64 * BT as f64);
    }

    #[test]
    fn late_report_restores_the_booking_and_its_inflight_prefix() {
        let mut rt = router(1, 1);
        let k = chain(26, 10);
        let q = routed(&rt.route(0.0, req("q", k.clone())));
        assert!(rt.tick(5.1).is_empty());
        assert_eq!(rt.queue_s(0, 5.1), 0.0);
        let load = ReplicaLoad { engine_id: q.engine_id, seq: 1, prefilling: vec![QueuedRequest("q-x".into(), q.prompt_tokens, 0)], ..Default::default() };
        rt.replica_load(5.2, &load);
        assert_eq!(rt.phase("q"), Some(Phase::Prefilling));
        assert!(rt.queue_s(0, 5.2) > 0.0);
        held(&rt.route(5.3, req("waiter", k)));
        let d = routed(&rt.started(5.4, "q"));
        assert_eq!((d.request_id.as_str(), d.cached_tokens), ("waiter", 10 * BT));
    }
}
