//! The scheduling core: a deterministic state machine over the cluster view.
//! Every entry point takes `now` and appends what the router must send to
//! an output buffer ([`Router::take_output`]); the service and the
//! simulator feed it the same events.
//!
//! A route request is placed as follows (`score` has the cost model):
//!
//! 1. Candidates: the named (or all) registered replicas of the request's
//!    schema on connected nodes. `cacheable = false` or the `load-only`
//!    policy skips prefix matching, holds and gathers.
//! 2. One scan over the keys gives every candidate its GPU prefix and how
//!    far pools (and blocks being published) extend it.
//! 3. In-flight prefix: if another request is computing the blocks right
//!    after the longest reusable prefix, and waiting for its first token is
//!    expected to cost less than computing them again plus `hold_slack_s`
//!    (the duplicate prefill would load a replica), the request is held,
//!    waiting on the first of those keys. It is re-evaluated when that key
//!    changes state (computed, abandoned, published) or at the deadline.
//! 4. Every candidate's TTFT is estimated; the smallest wins (near-ties go
//!    to more GPU-resident tokens, then to the session's previous replica).
//! 5. If the winner would look up blocks before they are published, the
//!    request is held until then (on the first such key).
//! 6. Booking: the request counts as queued work on the replica until its
//!    reports show it; its uncached blocks count as being computed until its
//!    first token, when its prompt joins the replica's GPU view. A gather
//!    plan is sent to the replica's node when this router is active.
//! 7. Completion (`finished{completed}`) puts the prompt in the replica's GPU
//!    view again, for `gpu_visibility_s` on a replica that reports GPU
//!    events: the next turn of a conversation is often routed before the
//!    replica's `stored` events arrive.
//!
//! Every event costs O(log n) in timers plus work proportional to what the
//! event touches (its keys, its replica's bookings); nothing scans all
//! requests or holds.

use std::collections::{HashMap, HashSet, VecDeque};

use kvpool_core::{BlockKey, KeyList, LoadReport, ReplicaGeneration, ReplicaName, Schema};
use kvpool_proto::front::{Held, LookupReply, LookupRequest, Outcome, ReplicaLookup, RouteInput, RouteRequest, Routed, RoutedReplica};
use kvpool_proto::hello::{HelloReply, Limits, ServerKind, PROTO_MAJOR, PROTO_MINOR};
use kvpool_proto::stream::{Gather, GatherSource, GpuEvents, GpuResync, ReplicaState, Replicas, Resync};
use kvpool_proto::{DaemonRequest, DaemonResponse, FrontResponse, StatsReply, WireError};

use crate::calib::{prefill_s, work_tokens};
use crate::config::{Config, Policy, SchemaInfo};
use crate::gpu::{Change, EventsOutcome, Mode};
use crate::ha::Activity;
use crate::metrics::{Exposition, Histogram, ERROR_S_BUCKETS, LATENCY_BUCKETS, TOKEN_ERROR_BUCKETS};
use crate::score::{queue_s, stripes, Estimate, PriceCtx, Scan};
use crate::timers::{diff_s, key_map, secs, KeyMap, Slab, Time, Timer, TimerHeap, WaitTable};
use crate::view::{ClusterView, NodeId, Replica, ReplicaId, Report, SnapshotProgress};

/// Where a reply goes: a frontend connection and the request's `req_id`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Origin {
    pub conn: u64,
    pub req_id: u64,
}

#[derive(Clone, Debug)]
pub enum Output {
    /// `more`: an intermediate frame (`REPLY | MORE`).
    Front { origin: Origin, more: bool, msg: FrontResponse },
    Daemon { node: NodeId, req: DaemonRequest },
}

/// What a daemon reply answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DaemonReq {
    Gather,
    Resync,
    GpuResync,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Placed; not in any report yet.
    Placed = 0,
    /// In the replica's waiting queue.
    Queued = 1,
    Prefilling = 2,
    /// First token produced.
    Decoding = 3,
}

/// How long, and how many, finished request ids are remembered for load
/// reports that still list them.
const FINISHED_IDS_S: f64 = 30.0;
const FINISHED_IDS_MAX: usize = 4096;

struct Booking {
    id: String,
    replica: ReplicaId,
    inc: u64,
    /// Short keys of the prompt: what it computes until its first token and
    /// what joins the replica's GPU view at first token and at completion.
    keys: Vec<u64>,
    usable: usize,
    prompt: u32,
    cached_tokens: u32,
    uncached: f64,
    /// Queued work in zero-context tokens.
    work: f64,
    placed_at: Time,
    est_ttft_s: f64,
    /// Expected first token.
    eta: Time,
    phase: Phase,
    computing: bool,
    dropped: bool,
    reuse_seen: bool,
    traced: bool,
}

/// A route request between admission and placement.
struct Pending {
    origin: Origin,
    id: String,
    schema: usize,
    keys: Vec<BlockKey>,
    prompt: u32,
    cacheable: bool,
    candidates: Vec<ReplicaName>,
    session: Option<String>,
    since: Time,
    return_keys: bool,
    /// The predecessor hold expired: compute the prefix ourselves.
    ignore_pred: bool,
    held: bool,
    announced: Option<Time>,
}

struct HoldState {
    p: Pending,
    wait_key: Option<u64>,
    pred: Option<(u32, u32)>,
}

enum Entry {
    Held(u32, u32),
    Placed(u32, u32),
}

#[derive(Clone, Debug, Default)]
pub struct Counters {
    /// Indexed by `cacheable as usize`.
    pub routed: [u64; 2],
    pub held: [u64; 2],
    pub errors: [u64; 2],
    pub prompt_tokens: u64,
    /// gpu, host, disk, remote.
    pub cached: [u64; 4],
    pub hold_expired: u64,
    pub hold_released: u64,
    pub hold_cancelled: u64,
    pub gathers_sent: u64,
    pub gathers_ok: u64,
    pub gathers_error: u64,
    pub gather_promote_blocks: u64,
    pub gather_pull_blocks: u64,
    pub reregistrations: u64,
    pub bookings_dropped: u64,
    pub implicit_starts: u64,
    pub gpu_resyncs: u64,
    /// GPU view entries added at completion (not already resident).
    pub gpu_visibility_blocks: u64,
    /// Lookups answered and refused.
    pub lookups: u64,
    pub lookup_errors: u64,
}

pub struct Router {
    pub cfg: Config,
    schemas: Vec<SchemaInfo>,
    schema_by_name: HashMap<String, usize>,
    pub view: ClusterView,
    bookings: Slab<Booking>,
    holds: Slab<HoldState>,
    by_id: HashMap<String, Entry>,
    /// Ids of recently finished placed requests, oldest first: a load
    /// report sent before a request finished but received after it still
    /// lists it, and its work is not ahead of anything any more.
    finished_ids: (VecDeque<(Time, String)>, HashSet<String>),
    computing: KeyMap<Vec<u32>>,
    timers: TimerHeap,
    waits: WaitTable,
    wakes: Vec<(u32, u32)>,
    sessions: HashMap<String, (ReplicaId, u64)>,
    pub counters: Counters,
    route_hist: Histogram,
    lookup_hist: Histogram,
    hold_hist: Histogram,
    ttft_err_hist: Histogram,
    gpu_err_hist: Histogram,
    gpu_gaps: HashMap<ReplicaName, u64>,
    activity: Activity,
    stripe_turn: usize,
    out: Vec<Output>,
}

fn ms(s: f64) -> u32 {
    (s.max(0.0) * 1000.0).ceil().min(u32::MAX as f64) as u32
}

/// Route-group keys of a `tokens` request, computed with the core key rule;
/// `None` when the request carries keys or is not cacheable.
pub fn route_keys(info: &SchemaInfo, req: &RouteRequest) -> Option<Result<Vec<BlockKey>, WireError>> {
    if !req.cacheable {
        return None;
    }
    token_keys(info, &req.tenant, req.adapter.as_ref().map(|a| a.as_slice()), &req.input, &req.extra_block_hashes)
}

/// Route-group keys of a `tokens` lookup; `None` when it carries keys.
pub fn lookup_keys(info: &SchemaInfo, req: &LookupRequest) -> Option<Result<Vec<BlockKey>, WireError>> {
    token_keys(info, &req.tenant, req.adapter.as_ref().map(|a| a.as_slice()), &req.input, &req.extra_block_hashes)
}

fn token_keys(info: &SchemaInfo, tenant: &[u8], adapter: Option<&[u8]>, input: &RouteInput, extras: &[kvpool_core::BlockExtra]) -> Option<Result<Vec<BlockKey>, WireError>> {
    let RouteInput::Tokens { tokens } = input else { return None };
    let group = info.route_group?;
    Some(info.schema.keys(group, tenant, adapter, &tokens.0, extras).map_err(|e| WireError::bad_request(e.to_string())))
}

/// The fields of a booking its replica's phase aggregates depend on.
#[derive(Clone, Copy)]
struct AggKey {
    replica: ReplicaId,
    inc: u64,
    phase: Phase,
    dropped: bool,
    work: f64,
    prompt: u32,
}

impl Booking {
    fn agg(&self) -> AggKey {
        AggKey { replica: self.replica, inc: self.inc, phase: self.phase, dropped: self.dropped, work: self.work, prompt: self.prompt }
    }
}

/// Applies `sign` (+1/-1) of a booking to its replica's phase aggregates.
fn agg_update(view: &mut ClusterView, b: AggKey, sign: f64) {
    if b.dropped {
        return;
    }
    if let Some(rep) = view.replica_mut(b.replica).filter(|rep| rep.inc == b.inc) {
        let a = &mut rep.agg[b.phase as usize];
        if sign > 0.0 {
            a.count += 1;
        } else {
            a.count = a.count.saturating_sub(1);
        }
        a.work += sign * b.work;
        a.prompt += sign * b.prompt as f64;
        if a.count == 0 {
            a.work = 0.0;
            a.prompt = 0.0;
        }
    }
}

fn trace_hash(id: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in id.bytes() {
        h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

impl Router {
    /// `nodes`: (address the router connects to, address peers use) per daemon.
    pub fn new(cfg: Config, schemas: Vec<Schema>, nodes: Vec<(String, String)>, now: Time) -> Self {
        let schemas: Vec<SchemaInfo> = schemas.into_iter().map(SchemaInfo::new).collect();
        let schema_by_name = schemas.iter().enumerate().map(|(i, s)| (s.schema.name.clone(), i)).collect();
        let view = ClusterView::new(nodes, &cfg);
        let mut timers = TimerHeap::new();
        timers.push(now + secs(1.0), Timer::Housekeeping);
        Router {
            activity: Activity::new(cfg.active_window_s, cfg.standby),
            cfg,
            schemas,
            schema_by_name,
            view,
            bookings: Slab::default(),
            holds: Slab::default(),
            by_id: HashMap::new(),
            finished_ids: (VecDeque::new(), HashSet::new()),
            computing: key_map(),
            timers,
            waits: WaitTable::new(),
            wakes: Vec::new(),
            sessions: HashMap::new(),
            counters: Counters::default(),
            route_hist: Histogram::new(LATENCY_BUCKETS),
            lookup_hist: Histogram::new(LATENCY_BUCKETS),
            hold_hist: Histogram::new(LATENCY_BUCKETS),
            ttft_err_hist: Histogram::new(ERROR_S_BUCKETS),
            gpu_err_hist: Histogram::new(TOKEN_ERROR_BUCKETS),
            gpu_gaps: HashMap::new(),
            stripe_turn: 0,
            out: Vec::new(),
        }
    }

    pub fn schemas(&self) -> &[SchemaInfo] {
        &self.schemas
    }

    pub fn schema_index(&self, name: &str) -> Option<usize> {
        self.schema_by_name.get(name).copied()
    }

    pub fn take_output(&mut self) -> Vec<Output> {
        std::mem::take(&mut self.out)
    }

    pub fn next_deadline(&self) -> Option<Time> {
        self.timers.next_at()
    }

    pub fn inflight(&self) -> usize {
        self.bookings.len()
    }

    pub fn held(&self) -> usize {
        self.holds.len()
    }

    pub fn timers_len(&self) -> usize {
        self.timers.len()
    }

    pub fn computing_len(&self) -> usize {
        self.computing.len()
    }

    pub fn is_active(&self, now: Time) -> bool {
        self.activity.active(now)
    }

    /// Phase of a placed request, if it is still in flight.
    pub fn phase(&self, id: &str) -> Option<Phase> {
        match self.by_id.get(id)? {
            Entry::Placed(s, g) => self.bookings.get(*s, *g).map(|b| if b.dropped { Phase::Placed } else { b.phase }),
            Entry::Held(..) => None,
        }
    }

    pub fn is_held(&self, id: &str) -> bool {
        matches!(self.by_id.get(id), Some(Entry::Held(..)))
    }

    /// Wall time the service measured for one `route` (not including holds).
    pub fn observe_route_seconds(&mut self, s: f64) {
        self.route_hist.observe(s);
    }

    /// Wall time the service measured for one `lookup`.
    pub fn observe_lookup_seconds(&mut self, s: f64) {
        self.lookup_hist.observe(s);
    }

    fn send(&mut self, origin: Origin, more: bool, msg: FrontResponse) {
        self.out.push(Output::Front { origin, more, msg });
    }

    // ----- frontend -----

    pub fn hello_reply(&self, now: Time, session: u64, limits: Limits) -> HelloReply {
        HelloReply {
            proto_major: PROTO_MAJOR,
            proto_minor: PROTO_MINOR,
            server: ServerKind::Router,
            server_name: self.cfg.name.clone(),
            node: String::new(),
            session: kvpool_core::SessionId(session),
            pool: None,
            limits,
            active: self.activity.active(now),
        }
    }

    /// A route request. `keys` are the route-group keys a `tokens` request
    /// was hashed to already (off the core thread); `None` computes them here.
    pub fn route(&mut self, now: Time, origin: Origin, req: RouteRequest, keys: Option<Result<Vec<BlockKey>, WireError>>) {
        self.activity.routed(now);
        let cacheable = req.cacheable;
        match self.admit(now, origin, req, keys) {
            Ok(p) => self.place(now, p),
            Err(e) => {
                self.counters.errors[cacheable as usize] += 1;
                self.send(origin, false, FrontResponse::Error(e));
            }
        }
        self.finish(now);
    }

    fn admit(&mut self, now: Time, origin: Origin, req: RouteRequest, keys: Option<Result<Vec<BlockKey>, WireError>>) -> Result<Pending, WireError> {
        if self.by_id.contains_key(&req.id) {
            return Err(WireError::bad_request(format!("duplicate request id {:?}", req.id)));
        }
        let schema = self.schema_index(&req.schema).ok_or_else(|| WireError::SchemaMismatch { reason: format!("router serves no schema named {:?}", req.schema) })?;
        let info = &self.schemas[schema];
        let cacheable = req.cacheable && info.route_group.is_some();
        let mut return_keys = false;
        let mut prompt = req.prompt_tokens;
        if let (0, RouteInput::Tokens { tokens }) = (prompt, &req.input) {
            prompt = tokens.0.len() as u32;
        }
        let keys = match (&req.input, cacheable) {
            (_, false) => Vec::new(),
            (RouteInput::Keys { group, keys }, true) => {
                if Some(*group) != info.route_group {
                    return Err(WireError::bad_request(format!("keys of group {group}; schema {:?} routes on group {:?}", req.schema, info.route_group)));
                }
                keys.0.clone()
            }
            (RouteInput::Tokens { .. }, true) => {
                return_keys = true;
                match keys.or_else(|| route_keys(info, &req)) {
                    Some(k) => k?,
                    None => Vec::new(),
                }
            }
        };
        if prompt == 0 {
            prompt = (keys.len() as u32).saturating_mul(info.block_tokens);
        }
        Ok(Pending {
            origin,
            id: req.id,
            schema,
            keys,
            prompt,
            cacheable,
            candidates: req.candidates,
            session: req.session,
            since: now,
            return_keys,
            ignore_pred: false,
            held: false,
            announced: None,
        })
    }

    /// A lookup: every candidate's reusable prefix and load, read from the
    /// view as `route` would see it. Nothing is booked, held, gathered or
    /// recorded, and the router does not become active.
    pub fn lookup(&mut self, now: Time, req: LookupRequest, keys: Option<Result<Vec<BlockKey>, WireError>>) -> Result<LookupReply, WireError> {
        let r = self.lookup_inner(now, req, keys);
        match r {
            Ok(_) => self.counters.lookups += 1,
            Err(_) => self.counters.lookup_errors += 1,
        }
        r
    }

    fn lookup_inner(&self, now: Time, req: LookupRequest, keys: Option<Result<Vec<BlockKey>, WireError>>) -> Result<LookupReply, WireError> {
        let schema = self.schema_index(&req.schema).ok_or_else(|| WireError::SchemaMismatch { reason: format!("router serves no schema named {:?}", req.schema) })?;
        let info = &self.schemas[schema];
        let mut prompt = req.prompt_tokens;
        if let (0, RouteInput::Tokens { tokens }) = (prompt, &req.input) {
            prompt = tokens.0.len() as u32;
        }
        let keys = match (&req.input, info.route_group) {
            (_, None) => Vec::new(),
            (RouteInput::Keys { group, keys }, Some(g)) => {
                if *group != g {
                    return Err(WireError::bad_request(format!("keys of group {group}; schema {:?} routes on group {g}", req.schema)));
                }
                keys.0.clone()
            }
            (RouteInput::Tokens { .. }, Some(_)) => match keys.or_else(|| lookup_keys(info, &req)) {
                Some(k) => k?,
                None => Vec::new(),
            },
        };
        if prompt == 0 {
            prompt = (keys.len() as u32).saturating_mul(info.block_tokens);
        }
        let cands = self.candidate_ids(schema, &req.candidates);
        let scan = if self.cfg.policy.matches_prefixes() && !keys.is_empty() { Scan::new(&self.view, &self.cfg, now, &keys, &cands) } else { Scan::none(&cands) };
        // The engine recomputes at least the last prompt token and drops
        // hits shorter than the schema's minimum.
        let cap = prompt.saturating_sub(1);
        let min_useful = info.schema.min_useful_hit_tokens;
        let tokens_of = |blocks: u32| {
            let t = blocks.saturating_mul(info.block_tokens).min(cap);
            if t < min_useful {
                0
            } else {
                t
            }
        };
        let mut best = 0;
        let replicas = scan
            .cands
            .iter()
            .map(|c| {
                let rep = self.view.rep(c.r);
                let attached = rep.attached && !self.view.detached.contains(c.r);
                let hit = tokens_of(c.usable);
                if attached {
                    best = best.max(hit);
                }
                let a = rep.calib.prefill_a.get();
                let report = rep.fresh_report(now, &self.cfg);
                ReplicaLookup {
                    name: rep.name.clone(),
                    attached,
                    hit_tokens: hit,
                    gpu_tokens: tokens_of(c.gpu).min(hit),
                    queued_tokens: if a > 0.0 { (queue_s(rep, now, &self.cfg) / a).round() as u64 } else { 0 },
                    inflight: rep.bookings.len() as u32,
                    waiting: report.map_or(0, |p| p.waiting as u32),
                    prefilling: report.map_or(0, |p| p.prefilling as u32),
                    decoding: report.map_or(0, |p| p.decoding),
                    decoding_kv_tokens: report.map_or(0, |p| p.decoding_kv),
                    kv_usage: report.map_or(0.0, |p| p.kv_usage),
                }
            })
            .collect();
        Ok(LookupReply { prompt_tokens: prompt, hit_tokens: best, replicas })
    }

    /// First output token of a placed request.
    pub fn started(&mut self, now: Time, origin: Option<Origin>, id: &str) {
        if let Some(o) = origin {
            self.send(o, false, FrontResponse::Ok);
        }
        if let Some(&Entry::Placed(slot, gen)) = self.by_id.get(id) {
            if self.bookings.get(slot, gen).is_some_and(|b| b.phase != Phase::Decoding) {
                self.mark_started(now, slot, true);
            }
        }
        self.finish(now);
    }

    /// Completion, failure or cancellation, of a placed or a held request.
    /// A completed placed request's prompt joins its replica's GPU view;
    /// failed or cancelled ones, and held ones, add nothing.
    pub fn finished(&mut self, now: Time, origin: Option<Origin>, id: &str, outcome: Outcome) {
        if let Some(o) = origin {
            self.send(o, false, FrontResponse::Ok);
        }
        match self.by_id.remove(id) {
            Some(Entry::Held(h, gen)) => {
                if let Some(hs) = self.take_hold(h, gen) {
                    self.counters.hold_cancelled += 1;
                    self.hold_hist.observe(diff_s(now, hs.p.since));
                    // Close the held route's stream.
                    self.send(hs.p.origin, false, FrontResponse::Error(WireError::Gone));
                }
            }
            Some(Entry::Placed(slot, gen)) if self.bookings.get(slot, gen).is_some() => {
                if outcome == Outcome::Completed {
                    let added = self.speculate_prompt(now, slot, self.cfg.gpu_visibility_s);
                    self.counters.gpu_visibility_blocks += added as u64;
                }
                self.forget_reported(slot);
                self.remember_finished(now, id);
                self.release(slot);
            }
            _ => {}
        }
        self.finish(now);
    }

    /// A frontend connection closed: its held requests are dropped (nobody
    /// awaits them). Placed requests stay until finished or reconciled, as
    /// their lifecycle may continue on another connection.
    pub fn conn_closed(&mut self, now: Time, conn: u64) {
        let held: Vec<(u32, u32)> = self.holds.iter().filter(|(_, h)| h.p.origin.conn == conn).map(|(i, _)| (i, self.holds.gen(i))).collect();
        for (h, gen) in held {
            if let Some(hs) = self.take_hold(h, gen) {
                self.by_id.remove(&hs.p.id);
                self.counters.hold_cancelled += 1;
            }
        }
        self.finish(now);
    }

    fn take_hold(&mut self, h: u32, gen: u32) -> Option<HoldState> {
        self.holds.get(h, gen)?;
        let hs = self.holds.remove(h)?;
        if let Some(k) = hs.wait_key {
            self.waits.remove(k, h, gen);
        }
        Some(hs)
    }

    // ----- placement -----

    fn candidates(&self, p: &Pending) -> Vec<ReplicaId> {
        self.candidate_ids(p.schema, &p.candidates)
    }

    /// Registered replicas of `schema` on connected nodes, restricted to
    /// `names` unless it is empty.
    fn candidate_ids(&self, schema: usize, names: &[ReplicaName]) -> Vec<ReplicaId> {
        let fp = self.schemas[schema].schema.fingerprint;
        let ok = |r: ReplicaId| -> bool {
            let rep = self.view.rep(r);
            rep.spec.schema_fp == fp && self.view.nodes[rep.node as usize].up
        };
        let mut out: Vec<ReplicaId> = if names.is_empty() {
            self.view.replica_ids().filter(|&r| ok(r)).collect()
        } else {
            names.iter().filter_map(|n| self.view.by_name(n)).filter(|&r| ok(r)).collect()
        };
        out.sort_unstable();
        out.dedup();
        out
    }

    fn place(&mut self, now: Time, p: Pending) {
        let cands = self.candidates(&p);
        if cands.is_empty() {
            self.counters.errors[p.cacheable as usize] += 1;
            self.end_hold_metric(now, &p);
            self.send(p.origin, false, FrontResponse::Error(WireError::Gone));
            return;
        }
        let policy = self.cfg.policy;
        let match_prefix = p.cacheable && policy.matches_prefixes() && !p.keys.is_empty();
        let gather = match_prefix && self.cfg.gather && self.activity.active(now);
        let may_hold = match_prefix && self.cfg.holds && now < p.since + secs(self.cfg.max_hold_s);
        let mut scan = if match_prefix { Scan::new(&self.view, &self.cfg, now, &p.keys, &cands) } else { Scan::none(&cands) };

        if may_hold && !p.ignore_pred {
            let u_max = scan.cands.iter().map(|c| c.usable).max().unwrap_or(0) as usize;
            if let Some((slot, gen, deadline)) = self.predecessor(now, &p, u_max) {
                let key = p.keys[u_max].short();
                self.hold(now, p, deadline, Some(key), Some((slot, gen)));
                return;
            }
        }

        let (best, n_cands) = {
            let info = &self.schemas[p.schema];
            let ctx = PriceCtx { view: &self.view, cfg: &self.cfg, info, now, prompt_tokens: p.prompt, gather, turn: self.stripe_turn, fetch_memo: Default::default() };
            let cs = scan.cands.clone();
            let mut ests: Vec<Estimate> = cs.iter().map(|c| ctx.estimate(&mut scan, c)).collect();
            if policy == Policy::LongestPrefix {
                let mx = ests.iter().map(|e| e.usable).max().unwrap_or(0);
                ests.retain(|e| e.usable == mx);
            }
            let n = ests.len();
            (self.choose(ests, p.session.as_deref()), n)
        };

        if may_hold {
            if let Some((avail, first)) = best.publish {
                // The replica would look the blocks up before they are published.
                let lookup_at = now + secs(best.queue);
                let until = avail.min(p.since + secs(self.cfg.max_hold_s));
                if until > lookup_at + secs(self.cfg.publish_poll_s / 2.0) {
                    let key = p.keys[first as usize].short();
                    let deadline = until - secs(best.queue).min(until - now);
                    self.hold(now, p, deadline.max(now + 1), Some(key), None);
                    return;
                }
            }
        }
        self.commit(now, p, best, &scan, gather, n_cands);
    }

    fn choose(&self, ests: Vec<Estimate>, session: Option<&str>) -> Estimate {
        let min = ests.iter().map(|e| e.ttft).fold(f64::INFINITY, f64::min);
        let pref = session.and_then(|s| self.sessions.get(s)).filter(|(r, inc)| self.view.replica(*r).is_some_and(|rep| rep.inc == *inc)).map(|(r, _)| *r);
        let tie = self.cfg.tie_s;
        ests.into_iter()
            .filter(|e| e.ttft <= min + tie)
            .max_by(|a, b| {
                a.cached.gpu.cmp(&b.cached.gpu).then((Some(a.r) == pref).cmp(&(Some(b.r) == pref))).then(b.ttft.total_cmp(&a.ttft)).then(b.r.cmp(&a.r))
            })
            .expect("at least one candidate")
    }

    /// The request computing the blocks right after the reusable prefix, and
    /// the hold deadline, if waiting for it beats computing them again.
    fn predecessor(&self, now: Time, p: &Pending, u_max: usize) -> Option<(u32, u32, Time)> {
        let k0 = p.keys.get(u_max)?.short();
        let owners = self.computing.get(&k0).filter(|v| !v.is_empty())?;
        let mut end = u_max;
        while end < p.keys.len() && self.computing.contains_key(&p.keys[end].short()) {
            end += 1;
        }
        let slot = *owners.iter().filter(|&&s| self.bookings.at(s).is_some()).min_by(|&&a, &&b| {
            let (x, y) = (self.bookings.at(a).unwrap(), self.bookings.at(b).unwrap());
            x.eta.cmp(&y.eta).then(a.cmp(&b))
        })?;
        let b = self.bookings.at(slot)?;
        let bt = self.schemas[p.schema].block_tokens as f64;
        let ctx = u_max as f64 * bt;
        let run = ((end - u_max) as f64 * bt).min((p.prompt as f64 - ctx).max(0.0));
        if run < self.cfg.hold_min_tokens.max(1) as f64 {
            return None;
        }
        let own = prefill_s(self.cfg.prefill_s_per_token, run, ctx, &self.cfg);
        let wait = diff_s(b.eta, now).max(0.0);
        if wait >= own + self.cfg.hold_slack_s {
            return None;
        }
        let margin = secs(self.cfg.hold_margin_s + self.cfg.hold_margin_frac * diff_s(b.eta, b.placed_at).max(0.0));
        let deadline = (b.eta.max(now) + margin).min(p.since + secs(self.cfg.max_hold_s));
        (deadline > now).then_some((slot, self.bookings.gen(slot), deadline))
    }

    fn hold(&mut self, now: Time, mut p: Pending, deadline: Time, wait_key: Option<u64>, pred: Option<(u32, u32)>) {
        if !p.held {
            p.held = true;
            self.counters.held[p.cacheable as usize] += 1;
        }
        if p.announced.is_none_or(|a| deadline > a + 1000) {
            p.announced = Some(deadline);
            self.send(p.origin, true, FrontResponse::Held(Held { id: p.id.clone(), until_ms: ms(diff_s(deadline, now)) }));
        }
        let id = p.id.clone();
        let (h, gen) = self.holds.insert(HoldState { p, wait_key, pred });
        self.by_id.insert(id, Entry::Held(h, gen));
        self.timers.push(deadline, Timer::Hold { hold: h, gen });
        if let Some(k) = wait_key {
            self.waits.add(k, h, gen);
        }
    }

    fn end_hold_metric(&mut self, now: Time, p: &Pending) {
        if p.held {
            self.hold_hist.observe(diff_s(now, p.since));
        }
    }

    fn commit(&mut self, now: Time, p: Pending, e: Estimate, scan: &Scan, gather: bool, n_cands: usize) {
        let r = e.r;
        let (node, inc, detached, rep_name, rep_gen, attrs) = {
            let rep = self.view.rep(r);
            (rep.node, rep.inc, !rep.attached, rep.name.clone(), rep.generation, rep.spec.attrs.clone())
        };
        let info = &self.schemas[p.schema];
        let (bt, route_group, bpt) = (info.block_tokens, info.route_group, info.bytes_per_token);
        let usable_tok = e.cached.total();
        let uncached = (p.prompt as f64 - usable_tok as f64).max(0.0);
        let work = work_tokens(uncached, usable_tok as f64, &self.cfg);

        // Gather plan: the blocks past the GPU prefix the replica will load.
        let mut gathering = false;
        if gather && !detached && e.usable > e.gpu_blocks {
            let (g, u) = (e.gpu_blocks, e.usable);
            let plan = stripes(&self.view, &self.cfg, now, scan, node, g, u, g, self.stripe_turn);
            let keys: Vec<BlockKey> = p.keys[g as usize..u as usize].to_vec();
            let parents: Vec<BlockKey> = (g as usize..u as usize).map(|j| if j == 0 { BlockKey::NONE } else { p.keys[j - 1] }).collect();
            let block_bytes = bpt * bt as f64;
            let mut rx = 0.0;
            for s in &plan {
                let bytes = (s.to - s.from) as f64 * block_bytes;
                rx += bytes;
                self.view.nodes[s.node as usize].calib.book(now, 0.0, bytes, &self.cfg);
            }
            if rx > 0.0 {
                self.view.nodes[node as usize].calib.book(now, rx, 0.0, &self.cfg);
            }
            let sources = plan
                .iter()
                .map(|s| {
                    let n = &self.view.nodes[s.node as usize];
                    GatherSource { node: n.name.clone(), addr: n.peer_addr.clone(), from: s.from, to: s.to }
                })
                .collect();
            if let Some(group) = route_group {
                self.out.push(Output::Daemon {
                    node,
                    req: DaemonRequest::Gather(Gather { group, keys: KeyList(keys), parents: KeyList(parents), sources, promote: true, request_id: Some(p.id.clone()) }),
                });
                self.counters.gathers_sent += 1;
                self.stripe_turn = self.stripe_turn.wrapping_add(1);
                gathering = true;
            }
        }

        let held_ms = if p.held { ms(diff_s(now, p.since)) } else { 0 };
        self.end_hold_metric(now, &p);
        let c = p.cacheable as usize;
        self.counters.routed[c] += 1;
        self.counters.prompt_tokens += p.prompt as u64;
        for (i, v) in [e.cached.gpu, e.cached.host, e.cached.disk, e.cached.remote].into_iter().enumerate() {
            self.counters.cached[i] += v as u64;
        }
        self.view.rep_mut(r).est_ttft_s = e.ttft;
        if let Some(s) = &p.session {
            if self.sessions.len() >= self.cfg.max_sessions {
                self.sessions.clear();
            }
            self.sessions.insert(s.clone(), (r, inc));
        }
        let traced = self.cfg.trace_sample > 0.0 && (trace_hash(&p.id) % 1_000_000) as f64 / 1e6 < self.cfg.trace_sample;
        if traced {
            self.trace_route(&p, &e, &rep_name, held_ms, gathering, n_cands);
        }
        let routed = Routed {
            id: p.id.clone(),
            replica: RoutedReplica { name: rep_name, node: self.view.nodes[node as usize].name.clone(), generation: rep_gen, attrs },
            cached: e.cached,
            prompt_tokens: p.prompt,
            held_ms,
            est_ttft_ms: (e.ttft * 1000.0) as f32,
            keys: if p.return_keys { Some(KeyList(p.keys.clone())) } else { None },
            gathering,
        };
        self.send(p.origin, false, FrontResponse::Routed(routed));

        let b = Booking {
            id: p.id.clone(),
            replica: r,
            inc,
            keys: if p.cacheable { p.keys.iter().map(|k| k.short()).collect() } else { Vec::new() },
            usable: e.usable as usize,
            prompt: p.prompt,
            cached_tokens: usable_tok,
            uncached,
            work,
            placed_at: now,
            est_ttft_s: e.ttft,
            eta: now + secs(e.ttft),
            phase: Phase::Placed,
            computing: false,
            dropped: false,
            reuse_seen: false,
            traced,
        };
        agg_update(&mut self.view, b.agg(), 1.0);
        let (slot, gen) = self.bookings.insert(b);
        self.view.rep_mut(r).bookings.push(slot);
        self.by_id.insert(p.id, Entry::Placed(slot, gen));
        self.start_computing(slot);
        self.timers.push(now + secs(self.cfg.unseen_ttl_s), Timer::Unseen { slot, gen });
        self.timers.push(now + secs(self.cfg.inflight_ttl_s), Timer::InflightTtl { slot, gen });
    }

    fn trace_route(&self, p: &Pending, e: &Estimate, name: &ReplicaName, held_ms: u32, gathering: bool, n_cands: usize) {
        let rec = serde_json::json!({
            "id": p.id,
            "schema": self.schemas[p.schema].schema.name,
            "prompt_tokens": p.prompt,
            "cacheable": p.cacheable,
            "candidates": n_cands,
            "chosen": {
                "replica": name.as_str(),
                "est_ttft_ms": e.ttft * 1e3,
                "queue_ms": e.queue * 1e3,
                "transfer_ms": (e.wait.max(e.fetch) + e.load) * 1e3,
                "prefill_ms": e.prefill * 1e3,
                "decode_ms": e.decode * 1e3,
            },
            "held_ms": held_ms,
            "cached": {"gpu": e.cached.gpu, "host": e.cached.host, "disk": e.cached.disk, "remote": e.cached.remote},
            "gather": gathering,
            "truncated": e.truncated,
        });
        tracing::info!(target: "kvpool::trace", "{rec}");
    }

    // ----- bookings -----

    fn start_computing(&mut self, slot: u32) {
        let Some(b) = self.bookings.at_mut(slot) else { return };
        if b.computing || b.phase == Phase::Decoding || b.usable >= b.keys.len() {
            return;
        }
        b.computing = true;
        for &k in &b.keys[b.usable..] {
            self.computing.entry(k).or_default().push(slot);
        }
    }

    fn stop_computing(&mut self, slot: u32) {
        let Some(b) = self.bookings.at_mut(slot) else { return };
        if !b.computing {
            return;
        }
        b.computing = false;
        for &k in &b.keys[b.usable..] {
            if let Some(v) = self.computing.get_mut(&k) {
                v.retain(|&x| x != slot);
                if v.is_empty() {
                    self.computing.remove(&k);
                }
            }
            if let Some(w) = self.waits.take(k) {
                self.wakes.extend(w);
            }
        }
    }

    /// Takes a booking's entry out of its replica's latest load report: its
    /// prefill is no longer ahead of new requests.
    fn forget_reported(&mut self, slot: u32) {
        let Some(b) = self.bookings.at(slot) else { return };
        let (r, inc) = (b.replica, b.inc);
        let Some(p) = self.view.replica_mut(r).filter(|rep| rep.inc == inc).and_then(|rep| rep.report.as_mut()) else { return };
        if let Some(i) = p.matched.iter().position(|m| m.0 == slot) {
            let (_, w, queued) = p.matched.swap_remove(i);
            p.work = (p.work - w).max(0.0);
            if queued {
                p.waiting = p.waiting.saturating_sub(1);
            } else {
                p.prefilling = p.prefilling.saturating_sub(1);
            }
        }
    }

    fn mark_started(&mut self, now: Time, slot: u32, explicit: bool) {
        self.stop_computing(slot);
        self.forget_reported(slot);
        let Some(b) = self.bookings.at(slot) else { return };
        let err = diff_s(now, b.placed_at) - b.est_ttft_s;
        if explicit {
            self.ttft_err_hist.observe(err);
            if b.traced {
                tracing::info!(target: "kvpool::trace", "{}", serde_json::json!({"id": b.id, "actual_ttft_ms": diff_s(now, b.placed_at) * 1e3}));
            }
        } else {
            self.counters.implicit_starts += 1;
        }
        let b = self.bookings.at_mut(slot).expect("live booking");
        let old = b.agg();
        agg_update(&mut self.view, old, -1.0);
        let b = self.bookings.at_mut(slot).expect("live booking");
        b.phase = Phase::Decoding;
        b.dropped = false;
        let new = b.agg();
        agg_update(&mut self.view, new, 1.0);
        self.speculate_prompt(now, slot, self.cfg.spec_confirm_s);
    }

    /// The booking's prompt is (assumed) resident on its replica from `now`:
    /// for `events_ttl_s` on a replica that reports GPU events (until its
    /// `stored` events confirm it), for `spec_ttl_s` within its capacity on
    /// one that does not. Returns the entries added.
    fn speculate_prompt(&mut self, now: Time, slot: u32, events_ttl_s: f64) -> usize {
        let Some(b) = self.bookings.at_mut(slot) else { return 0 };
        let (r, inc) = (b.replica, b.inc);
        if b.keys.is_empty() || self.view.replica(r).is_none_or(|rep| rep.inc != inc) {
            return 0;
        }
        let keys = std::mem::take(&mut b.keys);
        let ttl = secs(if self.view.rep(r).gpu.mode == Mode::Events { events_ttl_s } else { self.cfg.spec_ttl_s });
        let added = self.view.with_gpu(r, |g, out| {
            g.speculate(now, &keys, ttl, out);
            out.iter().filter(|c| matches!(c, Change::Set { .. })).count()
        });
        self.bookings.at_mut(slot).expect("live booking").keys = keys;
        self.arm_gpu_timer(r);
        added
    }

    fn arm_gpu_timer(&mut self, r: ReplicaId) {
        let rep = self.view.rep_mut(r);
        if let Some(t) = rep.gpu.next_expiry() {
            if rep.gpu_timer.is_none_or(|armed| t < armed) {
                rep.gpu_timer = Some(t);
                let inc = rep.inc;
                self.timers.push(t, Timer::GpuExpiry { replica: r, inc });
            }
        }
    }

    fn drop_booking(&mut self, slot: u32) {
        self.stop_computing(slot);
        let Some(b) = self.bookings.at(slot) else { return };
        if b.dropped {
            return;
        }
        let old = b.agg();
        agg_update(&mut self.view, old, -1.0);
        self.bookings.at_mut(slot).expect("live booking").dropped = true;
        self.counters.bookings_dropped += 1;
    }

    /// Removes a booking; the caller has removed its id.
    fn release(&mut self, slot: u32) {
        self.stop_computing(slot);
        let Some(b) = self.bookings.remove(slot) else { return };
        agg_update(&mut self.view, b.agg(), -1.0);
        if let Some(rep) = self.view.replica_mut(b.replica).filter(|rep| rep.inc == b.inc) {
            if let Some(i) = rep.bookings.iter().position(|&s| s == slot) {
                rep.bookings.swap_remove(i);
            }
        }
    }

    /// Drops every booking of a replica registration (restart, removal).
    fn retire_bookings(&mut self, r: ReplicaId) {
        let slots = std::mem::take(&mut self.view.rep_mut(r).bookings);
        for slot in slots {
            self.stop_computing(slot);
            if let Some(b) = self.bookings.remove(slot) {
                self.by_id.remove(&b.id);
            }
        }
        self.view.rep_mut(r).agg = Default::default();
    }

    fn progressing(&self, now: Time, slot: u32, gen: u32) -> bool {
        let Some(b) = self.bookings.get(slot, gen) else { return false };
        if !b.computing || !matches!(b.phase, Phase::Queued | Phase::Prefilling) {
            return false;
        }
        self.view.replica(b.replica).filter(|rep| rep.inc == b.inc).and_then(|rep| rep.fresh_report(now, &self.cfg)).is_some()
    }

    /// The booking on replica `r` whose id is `reported` or its longest
    /// prefix ending before an ASCII separator (engines append suffixes).
    fn remember_finished(&mut self, now: Time, id: &str) {
        let (order, set) = &mut self.finished_ids;
        while order.front().is_some_and(|(t, _)| diff_s(now, *t) > FINISHED_IDS_S) || order.len() >= FINISHED_IDS_MAX {
            if let Some((_, old)) = order.pop_front() {
                set.remove(&old);
            }
        }
        if set.insert(id.to_string()) {
            order.push_back((now, id.to_string()));
        }
    }

    /// Whether a reported entry is a request that finished (same id rule as
    /// [`Self::match_reported`]).
    fn reported_finished(&self, reported: &str) -> bool {
        let set = &self.finished_ids.1;
        if set.is_empty() {
            return false;
        }
        let bytes = reported.as_bytes();
        set.contains(reported) || (1..bytes.len()).rev().filter(|&p| bytes[p].is_ascii() && !bytes[p].is_ascii_alphanumeric()).any(|p| set.contains(&reported[..p]))
    }

    fn match_reported(&self, reported: &str, r: ReplicaId) -> Option<u32> {
        let on_r = |id: &str| match self.by_id.get(id) {
            Some(&Entry::Placed(s, g)) => self.bookings.get(s, g).filter(|b| b.replica == r).map(|_| s),
            _ => None,
        };
        if let Some(s) = on_r(reported) {
            return Some(s);
        }
        let bytes = reported.as_bytes();
        (1..bytes.len()).rev().filter(|&p| bytes[p].is_ascii() && !bytes[p].is_ascii_alphanumeric()).find_map(|p| on_r(&reported[..p]))
    }

    // ----- timers -----

    pub fn tick(&mut self, now: Time) {
        while let Some(t) = self.timers.pop_due(now) {
            match t {
                Timer::Hold { hold, gen } => {
                    let Some(hs) = self.take_hold(hold, gen) else { continue };
                    self.by_id.remove(&hs.p.id);
                    let mut p = hs.p;
                    if let Some((slot, pgen)) = hs.pred {
                        if !self.progressing(now, slot, pgen) {
                            self.counters.hold_expired += 1;
                            p.ignore_pred = true;
                        }
                    }
                    self.place(now, p);
                }
                Timer::Unseen { slot, gen } => {
                    let Some(b) = self.bookings.get(slot, gen) else { continue };
                    if b.phase != Phase::Placed || b.dropped {
                        continue;
                    }
                    let placed_at = b.placed_at;
                    let reported_since = self.view.replica(b.replica).filter(|rep| rep.inc == b.inc).and_then(|rep| rep.report.as_ref()).is_some_and(|p| p.at > placed_at);
                    if reported_since {
                        self.drop_booking(slot);
                    } else {
                        // A replica that does not report keeps its bookings.
                        self.timers.push(now + secs(self.cfg.unseen_ttl_s), Timer::Unseen { slot, gen });
                    }
                }
                Timer::InflightTtl { slot, gen } => {
                    if let Some(b) = self.bookings.get(slot, gen) {
                        let id = b.id.clone();
                        self.by_id.remove(&id);
                        self.release(slot);
                    }
                }
                Timer::GpuExpiry { replica, inc } => {
                    if self.view.replica(replica).is_none_or(|rep| rep.inc != inc) {
                        continue;
                    }
                    self.view.rep_mut(replica).gpu_timer = None;
                    self.view.with_gpu(replica, |g, out| g.expire(now, out));
                    self.arm_gpu_timer(replica);
                }
                Timer::Housekeeping => {
                    self.timers.push(now + secs(1.0), Timer::Housekeeping);
                    self.housekeeping(now);
                }
            }
        }
        self.finish(now);
    }

    fn housekeeping(&mut self, now: Time) {
        let retry = secs(self.cfg.gpu_resync_retry_s);
        let due: Vec<ReplicaId> = self
            .view
            .suspect
            .iter()
            .filter(|&r| self.view.replica(r).is_some_and(|rep| rep.attached && rep.gpu.resync_at.is_none_or(|t| t + retry <= now)))
            .collect();
        for r in due {
            self.request_gpu_resync(now, r);
        }
    }

    fn request_gpu_resync(&mut self, now: Time, r: ReplicaId) {
        let rep = self.view.rep_mut(r);
        rep.gpu.resync_at = Some(now);
        let (node, name) = (rep.node, rep.name.clone());
        self.counters.gpu_resyncs += 1;
        self.out.push(Output::Daemon { node, req: DaemonRequest::GpuResync(GpuResync { replica: name }) });
    }

    /// Wakes holds whose key changed and re-places them.
    fn finish(&mut self, now: Time) {
        loop {
            if !self.view.added.is_empty() {
                let added = std::mem::take(&mut self.view.added);
                for k in added {
                    if let Some(w) = self.waits.take(k) {
                        self.wakes.extend(w);
                    }
                }
            }
            let Some((h, gen)) = self.wakes.pop() else { break };
            if self.holds.get(h, gen).is_none() {
                continue;
            }
            let hs = self.holds.remove(h).expect("live hold");
            self.by_id.remove(&hs.p.id);
            self.counters.hold_released += 1;
            self.place(now, hs.p);
        }
        self.view.collect_added = !self.waits.is_empty();
    }

    // ----- daemons -----

    pub fn daemon_up(&mut self, now: Time, node: NodeId, reply: &HelloReply) {
        self.retire_node_replicas(now, node);
        self.view.node_up(node, &reply.node);
        self.finish(now);
    }

    pub fn daemon_down(&mut self, now: Time, node: NodeId) {
        self.retire_node_replicas(now, node);
        self.view.node_down(node);
        self.finish(now);
    }

    /// Forgets the node's registrations: its replicas go, or move to
    /// another node that registered them too.
    fn retire_node_replicas(&mut self, now: Time, node: NodeId) {
        self.set_replicas(now, node, Replicas { node: String::new(), replicas: Vec::new() });
    }

    fn remove_replica(&mut self, r: ReplicaId) {
        self.retire_bookings(r);
        if let Some(rep) = self.view.remove_replica(r) {
            self.gpu_gaps.remove(&rep.name);
        }
    }

    pub fn daemon_frame(&mut self, now: Time, node: NodeId, resp: DaemonResponse) {
        if node as usize >= self.view.nodes.len() {
            return;
        }
        self.view.collect_added = !self.waits.is_empty();
        match resp {
            DaemonResponse::DirSnapshot(s) => {
                let shard = s.shard;
                if self.view.dir_snapshot(now, node, s) == SnapshotProgress::Resync {
                    self.out.push(Output::Daemon { node, req: DaemonRequest::Resync(Resync { shard }) });
                }
            }
            DaemonResponse::DirDelta(d) => {
                let shard = d.shard;
                if self.view.dir_delta(now, node, d) {
                    self.out.push(Output::Daemon { node, req: DaemonRequest::Resync(Resync { shard }) });
                }
            }
            DaemonResponse::DirReset(r) => self.view.dir_reset(now, node, r.shard, r.reason),
            DaemonResponse::SnapshotsDone => self.view.nodes[node as usize].snapshots_done = true,
            DaemonResponse::Heartbeat(hb) => {
                let (resync, _) = self.view.heartbeat(now, node, &hb, &self.cfg);
                for shard in resync {
                    self.out.push(Output::Daemon { node, req: DaemonRequest::Resync(Resync { shard }) });
                }
            }
            DaemonResponse::Replicas(rs) => self.set_replicas(now, node, rs),
            DaemonResponse::ReplicaLoad(load) => self.replica_load(now, node, load),
            DaemonResponse::GpuEvents(ev) => self.gpu_events(now, node, ev),
            DaemonResponse::NodeStats(s) => self.view.nodes[node as usize].calib.observe(&s, &self.cfg),
            DaemonResponse::Error(e) => tracing::warn!(node = self.view.nodes[node as usize].name, error = %e, "daemon reported an error on the subscription"),
            _ => {}
        }
        self.finish(now);
    }

    pub fn daemon_reply(&mut self, now: Time, node: NodeId, kind: DaemonReq, resp: DaemonResponse) {
        match (kind, resp) {
            (DaemonReq::Gather, DaemonResponse::Gathered(g)) => {
                self.counters.gathers_ok += 1;
                self.counters.gather_promote_blocks += g.promoting as u64;
                self.counters.gather_pull_blocks += g.pulling as u64;
            }
            (DaemonReq::Gather, other) => {
                self.counters.gathers_error += 1;
                tracing::debug!(node, reply = ?other, "gather failed");
            }
            (DaemonReq::GpuResync, DaemonResponse::Error(e)) => tracing::debug!(node, error = %e, "gpu_resync not delivered"),
            (DaemonReq::Resync, DaemonResponse::Error(e)) => tracing::warn!(node, error = %e, "directory resync refused"),
            _ => {}
        }
        self.finish(now);
    }

    /// A gather that could not be sent (daemon unreachable).
    pub fn gather_failed(&mut self) {
        self.counters.gathers_error += 1;
    }

    /// The node's registrations are now `rs`: every name it lists, or
    /// listed before, is placed on its best registration across nodes.
    fn set_replicas(&mut self, now: Time, node: NodeId, rs: Replicas) {
        let claims: HashMap<ReplicaName, ReplicaState> = rs.replicas.into_iter().map(|st| (st.spec.name.clone(), st)).collect();
        let old = std::mem::replace(&mut self.view.nodes[node as usize].claims, claims);
        let mut names: Vec<ReplicaName> = old.into_keys().chain(self.view.nodes[node as usize].claims.keys().cloned()).collect();
        names.extend(self.view.nodes[node as usize].replicas.iter().map(|&r| self.view.rep(r).name.clone()));
        names.sort();
        names.dedup();
        for name in names {
            self.place_replica(now, &name);
        }
    }

    /// Makes the replica named `name` follow its best registration
    /// (`view::claim_order`): unchanged, updated in place (same node), moved
    /// to another node, or removed when no node lists it.
    fn place_replica(&mut self, now: Time, name: &ReplicaName) {
        let best = self.view.best_claim(name).map(|(n, st)| (n, st.clone()));
        let cur = self.view.by_name(name);
        let Some((node, st)) = best else {
            if let Some(r) = cur {
                self.remove_replica(r);
            }
            return;
        };
        let schema = self.schemas.iter().position(|s| s.schema.fingerprint == st.spec.schema_fp);
        let Some(r) = cur else {
            self.insert_replica(now, node, st.spec, st.generation, st.attached, schema);
            return;
        };
        let (rnode, rgen) = {
            let rep = self.view.rep(r);
            (rep.node, rep.generation)
        };
        if rnode != node {
            self.remove_replica(r);
            self.insert_replica(now, node, st.spec, st.generation, st.attached, schema);
            self.counters.reregistrations += 1;
        } else if st.generation != rgen {
            self.retire_bookings(r);
            self.view.clear_gpu(r);
            let inc = self.view.next_inc();
            let rep = self.view.rep_mut(r);
            let cap = if st.spec.gpu_capacity_blocks > 0 { st.spec.gpu_capacity_blocks } else { self.cfg.default_gpu_capacity_blocks };
            rep.gpu = crate::gpu::GpuView::new(cap);
            rep.gpu_timer = None;
            rep.generation = st.generation;
            rep.spec = st.spec;
            rep.schema = schema;
            rep.inc = inc;
            rep.report = None;
            rep.last_seq = None;
            rep.est_ttft_s = 0.0;
            rep.calib.reset_counters();
            self.view.suspect.remove(r);
            self.view.set_attached(r, st.attached);
            self.counters.reregistrations += 1;
            self.gpu_gaps.remove(name);
        } else {
            self.view.set_attached(r, st.attached);
            self.view.rep_mut(r).spec.attrs = st.spec.attrs;
        }
    }

    fn insert_replica(&mut self, _now: Time, node: NodeId, spec: kvpool_core::ReplicaSpec, generation: ReplicaGeneration, attached: bool, schema: Option<usize>) {
        let inc = self.view.next_inc();
        let mut rep = Replica::new(spec, node, generation, inc, schema, &self.cfg);
        rep.attached = attached;
        self.view.insert_replica(rep);
    }

    fn replica_load(&mut self, now: Time, node: NodeId, load: LoadReport) {
        let Some(r) = self.view.by_name(&load.replica) else { return };
        let (bpt, a) = {
            let rep = self.view.rep(r);
            if rep.node != node || rep.last_seq.is_some_and(|s| load.seq <= s) {
                return;
            }
            (rep.schema.map_or(1.0, |s| self.schemas[s].bytes_per_token), rep.calib.prefill_a.get())
        };
        let ctx_mean = if load.prefilling.is_empty() { 0.0 } else { load.prefilling.iter().map(|q| q.2 as f64).sum::<f64>() / load.prefilling.len() as f64 };
        {
            let cfg = &self.cfg;
            let rep = self.view.rep_mut(r);
            rep.last_seq = Some(load.seq);
            rep.calib.observe(&load, bpt, ctx_mean, cfg);
        }
        let mut matched: Vec<(u32, Phase, f64, f64, u32)> = Vec::new();
        let mut reported: Vec<(u32, f64, bool)> = Vec::new();
        let mut work = 0.0;
        for (entries, phase) in [(&load.waiting, Phase::Queued), (&load.prefilling, Phase::Prefilling)] {
            for e in entries {
                let mut left = e.1.saturating_sub(e.2) as f64;
                let mut ctx = e.2 as f64;
                if let Some(slot) = self.match_reported(&e.0, r) {
                    let b = self.bookings.at(slot).expect("matched booking");
                    if b.phase == Phase::Decoding {
                        // Started already (the report is older than its
                        // first token): no prefill of it is ahead.
                        continue;
                    }
                    if e.2 == 0 {
                        // Waiting requests report no cache hits yet; the
                        // booking knows how much of them is cached.
                        left = left.min(b.uncached);
                        ctx = b.cached_tokens as f64;
                    }
                    matched.push((slot, phase, left, ctx, e.2));
                    reported.push((slot, work_tokens(left, ctx, &self.cfg), phase == Phase::Queued));
                } else if self.reported_finished(&e.0) {
                    continue;
                }
                work += work_tokens(left, ctx, &self.cfg);
            }
        }
        matched.sort_by_key(|m| m.0);
        let mut started = Vec::new();
        let mut resumed = Vec::new();
        for slot in self.view.rep(r).bookings.clone() {
            let Some(b) = self.bookings.at(slot) else { continue };
            match matched.binary_search_by_key(&slot, |m| m.0) {
                Ok(i) => {
                    let (_, phase, left, ctx, computed) = matched[i];
                    if b.phase == Phase::Decoding {
                        continue;
                    }
                    if b.dropped {
                        resumed.push(slot);
                    }
                    let old = b.agg();
                    agg_update(&mut self.view, old, -1.0);
                    let b = self.bookings.at_mut(slot).expect("live booking");
                    b.phase = phase;
                    b.dropped = false;
                    let mut gpu_err = None;
                    if phase == Phase::Prefilling {
                        b.eta = now + secs(a * work_tokens(left, ctx, &self.cfg));
                        if !b.reuse_seen && computed > 0 {
                            b.reuse_seen = true;
                            gpu_err = Some(b.cached_tokens as f64 - computed as f64);
                        }
                    }
                    let new = b.agg();
                    agg_update(&mut self.view, new, 1.0);
                    if let Some(err) = gpu_err {
                        self.gpu_err_hist.observe(err);
                    }
                }
                Err(_) => {
                    if matches!(b.phase, Phase::Queued | Phase::Prefilling) && !b.dropped {
                        started.push(slot);
                    }
                }
            }
        }
        self.view.rep_mut(r).report = Some(Report {
            at: now,
            work,
            waiting: load.waiting.len(),
            prefilling: load.prefilling.len(),
            decoding: load.decoding,
            decoding_kv: load.decoding_kv_tokens,
            kv_usage: load.kv_usage,
            matched: reported,
        });
        for slot in resumed {
            self.start_computing(slot);
        }
        for slot in started {
            self.mark_started(now, slot, false);
        }
    }

    fn gpu_events(&mut self, now: Time, node: NodeId, ev: GpuEvents) {
        let Some(r) = self.view.by_name(&ev.replica) else { return };
        let group = {
            let rep = self.view.rep(r);
            if rep.node != node || rep.generation != ev.generation {
                return;
            }
            match rep.schema.and_then(|s| self.schemas[s].route_group) {
                Some(g) => g,
                None => return,
            }
        };
        let outcome = self.view.with_gpu(r, |g, out| g.apply(now, ev.seq, &ev.events, group, out));
        if let EventsOutcome::Applied { gap, resync } = outcome {
            if gap {
                *self.gpu_gaps.entry(ev.replica.clone()).or_default() += 1;
            }
            if resync && self.view.rep(r).attached {
                self.request_gpu_resync(now, r);
            }
        }
    }

    // ----- stats -----

    pub fn exposition(&self, now: Time) -> Exposition {
        let mut e = Exposition::new();
        let c = &self.counters;
        e.gauge("kvpool_router_info", &[("version", env!("CARGO_PKG_VERSION")), ("role", self.activity.role())], 1.0);
        e.gauge("kvpool_router_active", &[], self.activity.active(now) as u8 as f64);
        e.histogram("kvpool_router_route_seconds", &[], &self.route_hist);
        e.counter("kvpool_router_lookups_total", &[("result", "ok")], c.lookups as f64);
        e.counter("kvpool_router_lookups_total", &[("result", "error")], c.lookup_errors as f64);
        e.histogram("kvpool_router_lookup_seconds", &[], &self.lookup_hist);
        for (i, cache) in ["false", "true"].into_iter().enumerate() {
            e.counter("kvpool_router_routes_total", &[("result", "routed"), ("cacheable", cache)], c.routed[i] as f64);
            e.counter("kvpool_router_routes_total", &[("result", "held"), ("cacheable", cache)], c.held[i] as f64);
            e.counter("kvpool_router_routes_total", &[("result", "error"), ("cacheable", cache)], c.errors[i] as f64);
        }
        e.counter("kvpool_router_prompt_tokens_total", &[], c.prompt_tokens as f64);
        for (i, tier) in ["gpu", "host", "disk", "remote"].into_iter().enumerate() {
            e.counter("kvpool_router_cached_tokens_total", &[("tier", tier)], c.cached[i] as f64);
        }
        e.gauge("kvpool_router_inflight", &[], self.bookings.len() as f64);
        e.gauge("kvpool_router_held", &[], self.holds.len() as f64);
        e.histogram("kvpool_router_hold_seconds", &[], &self.hold_hist);
        e.counter("kvpool_router_hold_expired_total", &[], c.hold_expired as f64);
        e.counter("kvpool_router_hold_released_total", &[], c.hold_released as f64);
        e.counter("kvpool_router_hold_cancelled_total", &[], c.hold_cancelled as f64);
        e.counter("kvpool_router_gathers_total", &[("result", "ok")], c.gathers_ok as f64);
        e.counter("kvpool_router_gathers_total", &[("result", "error")], c.gathers_error as f64);
        e.counter("kvpool_router_gather_blocks_total", &[("kind", "promote")], c.gather_promote_blocks as f64);
        e.counter("kvpool_router_gather_blocks_total", &[("kind", "pull")], c.gather_pull_blocks as f64);
        for n in &self.view.nodes {
            let name = n.name.as_str();
            let h2d: Vec<f64> = n.replicas.iter().filter_map(|&r| self.view.replica(r)).map(|rep| rep.schema.map_or(1.0, |s| self.schemas[s].bytes_per_token) / rep.calib.h2d_s_per_token.get()).collect();
            if !h2d.is_empty() {
                e.gauge("kvpool_router_calibrated_bandwidth_bytes_per_second", &[("node", name), ("path", "h2d")], h2d.iter().sum::<f64>() / h2d.len() as f64);
            }
            e.gauge("kvpool_router_calibrated_bandwidth_bytes_per_second", &[("node", name), ("path", "disk")], n.calib.disk_bw.get());
            e.gauge("kvpool_router_calibrated_bandwidth_bytes_per_second", &[("node", name), ("path", "rdma")], n.calib.rdma_bw.get());
        }
        let reps: Vec<&Replica> = self.view.replica_ids().map(|r| self.view.rep(r)).collect();
        for rep in &reps {
            e.gauge("kvpool_router_calibrated_prefill_tokens_per_second", &[("replica", rep.name.as_str())], 1.0 / rep.calib.prefill_a.get());
        }
        for rep in &reps {
            e.gauge("kvpool_router_estimated_ttft_seconds", &[("replica", rep.name.as_str())], rep.est_ttft_s);
        }
        e.histogram("kvpool_router_ttft_error_seconds", &[], &self.ttft_err_hist);
        for rep in &reps {
            let n = rep.name.as_str();
            e.gauge("kvpool_router_replica_state", &[("replica", n), ("state", "attached")], rep.attached as u8 as f64);
            e.gauge("kvpool_router_replica_state", &[("replica", n), ("state", "detached")], !rep.attached as u8 as f64);
        }
        for rep in &reps {
            e.gauge("kvpool_router_replica_generation", &[("replica", rep.name.as_str())], rep.generation.0 as f64);
        }
        e.counter("kvpool_router_replica_reregistrations_total", &[], c.reregistrations as f64);
        for rep in &reps {
            let n = rep.name.as_str();
            let ev = rep.gpu.mode == Mode::Events;
            e.gauge("kvpool_router_gpu_view_mode", &[("replica", n), ("mode", "events")], ev as u8 as f64);
            e.gauge("kvpool_router_gpu_view_mode", &[("replica", n), ("mode", "speculative")], !ev as u8 as f64);
        }
        for rep in &reps {
            e.counter("kvpool_router_gpu_event_gaps_total", &[("replica", rep.name.as_str())], self.gpu_gaps.get(&rep.name).copied().unwrap_or(0) as f64);
        }
        e.histogram("kvpool_router_gpu_view_error_tokens", &[], &self.gpu_err_hist);
        e.counter("kvpool_router_gpu_resync_requests_total", &[], c.gpu_resyncs as f64);
        e.counter("kvpool_router_gpu_visibility_blocks_total", &[], c.gpu_visibility_blocks as f64);
        e.counter("kvpool_router_bookings_dropped_total", &[], c.bookings_dropped as f64);
        e.counter("kvpool_router_implicit_starts_total", &[], c.implicit_starts as f64);
        for n in &self.view.nodes {
            e.gauge("kvpool_router_directory_entries", &[("node", n.name.as_str())], n.blocks as f64);
        }
        for n in &self.view.nodes {
            e.counter("kvpool_router_dir_resyncs_total", &[("node", n.name.as_str())], n.dir_resyncs as f64);
        }
        for n in &self.view.nodes {
            for (i, reason) in ["backlog", "requested", "overflow"].into_iter().enumerate() {
                e.counter("kvpool_router_dir_resets_total", &[("node", n.name.as_str()), ("reason", reason)], n.dir_resets[i] as f64);
            }
        }
        for n in &self.view.nodes {
            e.gauge("kvpool_router_daemon_connected", &[("node", n.name.as_str())], n.up as u8 as f64);
        }
        e
    }

    pub fn stats(&self, now: Time) -> StatsReply {
        let mut info = std::collections::BTreeMap::new();
        info.insert("name".to_string(), self.cfg.name.clone());
        info.insert("version".to_string(), env!("CARGO_PKG_VERSION").to_string());
        info.insert("role".to_string(), self.activity.role().to_string());
        info.insert("policy".to_string(), self.cfg.policy.to_string());
        info.insert("active".to_string(), self.activity.active(now).to_string());
        info.insert("schemas".to_string(), self.schemas.iter().map(|s| s.schema.name.as_str()).collect::<Vec<_>>().join(","));
        StatsReply { counters: self.exposition(now).map, info }
    }
}

#[cfg(test)]
mod tests;
