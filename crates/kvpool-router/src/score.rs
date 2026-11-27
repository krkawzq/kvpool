//! Candidate scoring: one pass over a request's keys finds, for every
//! candidate at once, its GPU-resident prefix and how far the cluster lets it
//! continue (blocks held by any node, or being published from some GPU);
//! then every candidate gets an estimated time to first token:
//!
//! ```text
//! TTFT(r) = max(queue(r), publish_wait + fetch(r))      // gather overlaps the queue
//!         + load(r)                                     // GPU hits, host->GPU, disk->host
//!         + prefill(uncached, context)                  // with the attention term
//!         + overhead + decode_interference(r)
//! ```
//!
//! `fetch` is the cross-node part, priced with the same source stripes the
//! gather plan uses: the transfer cannot finish before its slowest source or
//! its destination's free receive bandwidth allow. A source promotes the
//! blocks it holds on disk only before they can be read (the puller
//! acquires them again once promoted), so each source's share costs its
//! expected disk-only part at its promotion bandwidth plus the read. The
//! directory does not tell tiers apart: the disk-only share of a node's
//! held blocks is estimated from its `node_stats` host usage, for remote
//! sources as for the destination's own pool (`cached.disk`). A remote
//! extension of the local prefix that saves less than `recompute_threshold`
//! is recomputed instead. The pass is O(keys) set operations whatever the
//! number of candidates; per-candidate work is O(log keys).

use std::collections::HashMap;

use kvpool_core::BlockKey;
use kvpool_proto::front::CachedTokens;

use crate::bitset::IdSet;
use crate::calib::work_tokens;
use crate::config::{Config, SchemaInfo};
use crate::timers::{diff_s, secs, Time};
use crate::view::{ClusterView, GpuHolders, NodeId, Replica, ReplicaId};

#[derive(Clone, Copy, Debug, Default)]
pub struct CandScan {
    pub r: ReplicaId,
    /// Leading blocks in the replica's GPU view.
    pub gpu: u32,
    /// Of those, speculative (or in a suspect view), and of those, held by no node.
    pub spec: u32,
    pub spec_unheld: u32,
    /// Leading blocks the replica can reuse (`>= gpu`).
    pub usable: u32,
}

/// Result of the pass over a request's keys.
pub struct Scan {
    /// Positions examined.
    pub len: usize,
    /// Directory holders per position.
    pub holders: Vec<IdSet>,
    /// Positions held by no node but resident on a GPU that is publishing
    /// them: (position, expected publication, nodes publishing).
    pub publishing: Vec<(u32, Time, IdSet)>,
    pub cands: Vec<CandScan>,
    /// Per node: number of positions `< i` local to it (held or being
    /// published there), built on demand.
    local_prefix: HashMap<NodeId, Vec<u32>>,
}

fn publishing(view: &ClusterView, cfg: &Config, now: Time, key: u64, h: &GpuHolders) -> Option<(Time, IdSet)> {
    let (timeout, delay, poll) = (secs(cfg.publish_timeout_s), secs(cfg.publish_delay_s), secs(cfg.publish_poll_s));
    let mut eta: Option<Time> = None;
    let mut nodes = IdSet::new();
    for r in h.any.iter() {
        if view.detached.contains(r) {
            continue;
        }
        let Some(rep) = view.replica(r) else { continue };
        let Some((_, since)) = rep.gpu.get(key) else { continue };
        if since + timeout <= now {
            continue;
        }
        let t = if since + delay > now { since + delay } else { now + poll };
        eta = Some(eta.map_or(t, |e| e.min(t)));
        nodes.insert(rep.node);
    }
    eta.map(|e| (e, nodes))
}

impl Scan {
    pub fn new(view: &ClusterView, cfg: &Config, now: Time, keys: &[BlockKey], cands: &[ReplicaId]) -> Scan {
        let mut out: Vec<CandScan> = cands.iter().map(|&r| CandScan { r, ..Default::default() }).collect();
        let mut slot_of = vec![usize::MAX; view.replica_slots()];
        for (i, &r) in cands.iter().enumerate() {
            slot_of[r as usize] = i;
        }
        let mut alive_gpu: IdSet = cands.iter().copied().collect();
        let suspect = view.suspect.and(&alive_gpu);
        let mut pool_alive = IdSet::new();
        let mut holders = Vec::with_capacity(keys.len().min(4096));
        let mut publ = Vec::new();
        let mut len = keys.len();
        let empty = IdSet::new();
        for (i, k) in keys.iter().enumerate() {
            let short = k.short();
            let dir = view.dir_holders(*k).filter(|s| !s.is_empty());
            let gpu = view.gpu_holders(short);
            let here = match gpu {
                Some(h) if !alive_gpu.is_empty() => alive_gpu.and(&h.any),
                _ => IdSet::new(),
            };
            let publish = match (dir, gpu) {
                (None, Some(h)) => publishing(view, cfg, now, short, h),
                _ => None,
            };
            let held = dir.is_some() || publish.is_some();
            if here != alive_gpu {
                let mut leaving = alive_gpu.clone();
                leaving.difference_with(&here);
                for r in leaving.iter() {
                    let c = &mut out[slot_of[r as usize]];
                    c.gpu = i as u32;
                    if view.detached.contains(r) {
                        // Without its session the replica reaches no pool.
                        c.usable = i as u32;
                    } else {
                        pool_alive.insert(r);
                    }
                }
                alive_gpu = here;
            }
            if !alive_gpu.is_empty() {
                let mut spec = suspect.and(&alive_gpu);
                if let Some(h) = gpu {
                    spec.union_with(&h.spec.and(&alive_gpu));
                }
                for r in spec.iter() {
                    let c = &mut out[slot_of[r as usize]];
                    c.spec += 1;
                    if !held {
                        c.spec_unheld += 1;
                    }
                }
            }
            if !held && !pool_alive.is_empty() {
                for r in pool_alive.iter() {
                    out[slot_of[r as usize]].usable = i as u32;
                }
                pool_alive.clear();
            }
            holders.push(dir.unwrap_or(&empty).clone());
            if let Some((eta, nodes)) = publish {
                publ.push((i as u32, eta, nodes));
            }
            if alive_gpu.is_empty() && pool_alive.is_empty() {
                len = i + 1;
                break;
            }
        }
        if len == keys.len() {
            let n = keys.len() as u32;
            for r in alive_gpu.iter() {
                let c = &mut out[slot_of[r as usize]];
                c.gpu = n;
                c.usable = n;
            }
            for r in pool_alive.iter() {
                out[slot_of[r as usize]].usable = n;
            }
        }
        Scan { len, holders, publishing: publ, cands: out, local_prefix: HashMap::new() }
    }

    /// Empty scan: every candidate starts from nothing (placement by load).
    pub fn none(cands: &[ReplicaId]) -> Scan {
        Scan {
            len: 0,
            holders: Vec::new(),
            publishing: Vec::new(),
            cands: cands.iter().map(|&r| CandScan { r, ..Default::default() }).collect(),
            local_prefix: HashMap::new(),
        }
    }

    fn prefix(&mut self, node: NodeId) -> &Vec<u32> {
        let (holders, publishing) = (&self.holders, &self.publishing);
        self.local_prefix.entry(node).or_insert_with(|| {
            let mut p = Vec::with_capacity(holders.len() + 1);
            p.push(0u32);
            let mut j = 0;
            for (i, h) in holders.iter().enumerate() {
                let mut local = h.contains(node);
                while j < publishing.len() && publishing[j].0 as usize <= i {
                    if publishing[j].0 as usize == i && publishing[j].2.contains(node) {
                        local = true;
                    }
                    j += 1;
                }
                p.push(p[i] + local as u32);
            }
            p
        })
    }

    /// Positions in `[from, to)` local to `node`.
    pub fn local_count(&mut self, node: NodeId, from: u32, to: u32) -> u32 {
        let p = self.prefix(node);
        let to = (to as usize).min(p.len() - 1);
        let from = (from as usize).min(to);
        p[to] - p[from]
    }

    /// End of the run of positions local to `node` starting at `from`,
    /// at most `to`.
    pub fn local_run_end(&mut self, node: NodeId, from: u32, to: u32) -> u32 {
        let p = self.prefix(node);
        let to = (to as usize).min(p.len() - 1);
        let from = (from as usize).min(to);
        // Positions in [from, x) all local <=> p[x] - p[from] == x - from;
        // the gap is monotone in x, so binary search the last x with none.
        let (mut lo, mut hi) = (from, to);
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            if p[mid] - p[from] == (mid - from) as u32 {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        lo as u32
    }

    /// Latest publication among positions `[from, to)`, and the first such position.
    pub fn publish_wait(&self, from: u32, to: u32) -> Option<(Time, u32)> {
        let mut out: Option<(Time, u32)> = None;
        for &(pos, eta, _) in self.publishing.iter().filter(|p| p.0 >= from && p.0 < to) {
            out = Some(match out {
                Some((t, first)) => (t.max(eta), first.min(pos)),
                None => (eta, pos),
            });
        }
        out
    }
}

/// `keys[from..to]` (relative to a gather's first key) come from `node`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stripe {
    pub node: NodeId,
    pub from: u32,
    pub to: u32,
}

/// Splits the non-local positions of `[from, to)` over their holders, each
/// run over the holders with the most free transmit bandwidth, in proportion
/// to it; positions are reported relative to `base`. Equal headroom rotates
/// with `turn`, so a prefix every node holds is not always pulled from one.
#[allow(clippy::too_many_arguments)]
pub fn stripes(view: &ClusterView, cfg: &Config, now: Time, scan: &Scan, dst: NodeId, from: u32, to: u32, base: u32, turn: usize) -> Vec<Stripe> {
    let to = (to as usize).min(scan.holders.len());
    let mut out = Vec::new();
    let mut i = from as usize;
    let n = view.nodes.len().max(1);
    while i < to {
        let m = &scan.holders[i];
        if m.is_empty() || m.contains(dst) {
            i += 1;
            continue;
        }
        let start = i;
        let mut alive = m.clone();
        i += 1;
        while i < to {
            let m = &scan.holders[i];
            if m.contains(dst) || !m.intersects(&alive) {
                break;
            }
            alive.intersect_with(m);
            i += 1;
        }
        let mut srcs: Vec<(NodeId, f64)> = alive.iter().filter(|&s| (s as usize) < view.nodes.len() && view.nodes[s as usize].up).map(|s| (s, view.nodes[s as usize].calib.headroom(now, cfg).1)).collect();
        if srcs.is_empty() {
            continue;
        }
        let turn = turn % n;
        srcs.sort_by(|a, b| b.1.total_cmp(&a.1).then(((a.0 as usize + n - turn) % n).cmp(&((b.0 as usize + n - turn) % n))));
        let len = i - start;
        srcs.truncate(srcs.len().min((len / cfg.min_stripe_blocks.max(1)).max(1)));
        let total: f64 = srcs.iter().map(|s| s.1).sum();
        let mut acc = 0.0;
        let mut prev = start;
        for (idx, &(s, w)) in srcs.iter().enumerate() {
            acc += w;
            let b = if idx + 1 == srcs.len() { i } else { (start + (len as f64 * acc / total).round() as usize).clamp(prev, i) };
            if b > prev {
                out.push(Stripe { node: s, from: (prev as u32).saturating_sub(base), to: (b as u32).saturating_sub(base) });
                prev = b;
            }
        }
    }
    out
}

/// Seconds to bring the remote positions of `[from, to)` to `dst`.
#[allow(clippy::too_many_arguments)]
fn fetch_s(view: &ClusterView, cfg: &Config, now: Time, scan: &Scan, dst: NodeId, from: u32, to: u32, block_bytes: f64, turn: usize) -> f64 {
    let plan = stripes(view, cfg, now, scan, dst, from, to, 0, turn);
    if plan.is_empty() {
        return 0.0;
    }
    let mut per_src: HashMap<NodeId, f64> = HashMap::new();
    let mut total = 0.0;
    for s in &plan {
        let b = (s.to - s.from) as f64 * block_bytes;
        *per_src.entry(s.node).or_default() += b;
        total += b;
    }
    let d = &view.nodes[dst as usize].calib;
    let rx = d.headroom(now, cfg).0.min(d.rdma_bw.get());
    let mut t = total / rx.max(1.0);
    for (s, b) in per_src {
        let src = &view.nodes[s as usize];
        let promote = b * src.calib.disk_fraction(src.blocks) / src.calib.disk_bw.get().max(1.0);
        t = t.max(promote + b / src.calib.headroom(now, cfg).1.max(1.0));
    }
    t
}

/// Seconds of work ahead of a new request on the replica.
pub fn queue_s(rep: &Replica, now: Time, cfg: &Config) -> f64 {
    let a = rep.calib.prefill_a.get();
    let oh = cfg.request_overhead_s;
    let [pl, q, pf, _] = rep.agg;
    match rep.fresh_report(now, cfg) {
        Some(p) => (a * p.work + p.waiting as f64 * oh - diff_s(now, p.at)).max(0.0) + a * pl.work + pl.count as f64 * oh,
        None => a * (pl.work + q.work + pf.work) + (pl.count + q.count + pf.count) as f64 * oh,
    }
}

/// KV tokens the replica decodes, or will once its bookings start.
pub fn decode_kv(rep: &Replica, now: Time, cfg: &Config) -> f64 {
    let [pl, q, pf, d] = rep.agg;
    match rep.fresh_report(now, cfg) {
        Some(p) => p.decoding_kv as f64 + pl.prompt + q.prompt + pf.prompt,
        None => pl.prompt + q.prompt + pf.prompt + d.prompt,
    }
}

/// A candidate's estimate and the prefix it would use.
#[derive(Clone, Debug)]
pub struct Estimate {
    pub r: ReplicaId,
    pub ttft: f64,
    pub queue: f64,
    pub wait: f64,
    pub fetch: f64,
    pub load: f64,
    pub prefill: f64,
    pub decode: f64,
    pub gpu_blocks: u32,
    /// Blocks reused: GPU prefix, then pools.
    pub usable: u32,
    pub cached: CachedTokens,
    /// Expected publication of blocks it waits for, and the first of them.
    pub publish: Option<(Time, u32)>,
    /// The remote extension is recomputed rather than pulled.
    pub truncated: bool,
}

/// What pricing needs besides the scan.
pub struct PriceCtx<'a> {
    pub view: &'a ClusterView,
    pub cfg: &'a Config,
    pub info: &'a SchemaInfo,
    pub now: Time,
    pub prompt_tokens: u32,
    /// The router sends gather plans (fetch overlaps the queue).
    pub gather: bool,
    pub turn: usize,
    /// Fetch time by (destination, from, to): candidates of one node with
    /// the same GPU prefix share it.
    pub fetch_memo: std::cell::RefCell<HashMap<(NodeId, u32, u32), f64>>,
}

impl PriceCtx<'_> {
    /// Estimate for candidate `c` reusing `usable` blocks.
    fn price(&self, scan: &mut Scan, c: &CandScan, usable: u32) -> Estimate {
        let (view, cfg) = (self.view, self.cfg);
        let rep = view.rep(c.r);
        let node = rep.node;
        let bt = self.info.block_tokens as f64;
        let p = self.prompt_tokens as f64;
        let a = rep.calib.prefill_a.get();
        let h2d = rep.calib.h2d_s_per_token.get();
        let g = c.gpu.min(usable);
        let gpu_tok = (g as f64 * bt).min(p);
        let usable_tok = (usable as f64 * bt).min(p);
        let pool_tok = usable_tok - gpu_tok;
        let local_blocks = if usable > g { scan.local_count(node, g, usable) } else { 0 };
        let local_tok = (local_blocks as f64 * bt).min(pool_tok);
        let remote_tok = pool_tok - local_tok;
        let spec_tok = (c.spec.min(g) as f64 * bt).min(gpu_tok);
        let spec_unheld_tok = (c.spec_unheld.min(c.spec).min(g) as f64 * bt).min(spec_tok);
        let uncached = p - usable_tok;
        let publish = if usable > g { scan.publish_wait(g, usable) } else { None };
        let wait = publish.map_or(0.0, |(t, _)| diff_s(t, self.now).max(0.0));
        let block_bytes = self.info.bytes_per_token * bt;
        let fetch = if remote_tok > 0.0 {
            let memo = self.fetch_memo.borrow().get(&(node, g, usable)).copied();
            memo.unwrap_or_else(|| {
                let f = fetch_s(view, cfg, self.now, scan, node, g, usable, block_bytes, self.turn);
                self.fetch_memo.borrow_mut().insert((node, g, usable), f);
                f
            })
        } else {
            0.0
        };
        let ncal = &view.nodes[node as usize].calib;
        let disk_tok = local_tok * ncal.disk_fraction(view.nodes[node as usize].blocks);
        let disk = disk_tok * self.info.bytes_per_token / ncal.disk_bw.get().max(1.0);
        let miss = 1.0 - cfg.speculative_trust;
        let load = gpu_tok * cfg.gpu_s_per_ktok / 1000.0 + pool_tok * h2d + disk + miss * ((spec_tok - spec_unheld_tok) * h2d + spec_unheld_tok * a);
        let prefill = a * work_tokens(uncached, usable_tok, cfg);
        let queue = queue_s(rep, self.now, cfg);
        let decode = cfg.decode_s_per_mtok * decode_kv(rep, self.now, cfg) / 1e6;
        let start = if self.gather { queue.max(wait + fetch) } else { queue.max(wait) + fetch };
        let ttft = start + load + prefill + cfg.request_overhead_s + decode;
        let remote = remote_tok.round() as u32;
        let (local, on_disk) = (local_tok.round() as u32, disk_tok.round() as u32);
        Estimate {
            r: c.r,
            ttft,
            queue,
            wait,
            fetch,
            load,
            prefill,
            decode,
            gpu_blocks: g,
            usable,
            cached: CachedTokens { gpu: gpu_tok.round() as u32, host: local.saturating_sub(on_disk), disk: on_disk.min(local), remote },
            publish,
            truncated: false,
        }
    }

    /// Best use of the cluster's prefix for candidate `c`: everything it
    /// can reach, or only its local run when pulling the rest saves less
    /// than `recompute_threshold`.
    pub fn estimate(&self, scan: &mut Scan, c: &CandScan) -> Estimate {
        let full = self.price(scan, c, c.usable);
        if full.cached.remote == 0 || full.usable <= full.gpu_blocks {
            return full;
        }
        let node = self.view.rep(c.r).node;
        let local_end = scan.local_run_end(node, full.gpu_blocks, full.usable);
        let mut local = self.price(scan, c, local_end);
        if full.ttft > local.ttft - self.cfg.recompute_threshold_s {
            local.truncated = true;
            local
        } else {
            full
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitset::IdSet;

    #[test]
    fn local_runs_and_counts() {
        let holders: Vec<IdSet> = [vec![0], vec![0, 1], vec![1], vec![0], vec![]].into_iter().map(|v| v.into_iter().collect()).collect();
        let mut scan = Scan { len: 5, holders, publishing: vec![(4, 7, IdSet::single(0))], cands: vec![], local_prefix: HashMap::new() };
        assert_eq!(scan.local_count(0, 0, 5), 4, "position 4 is being published to node 0");
        assert_eq!(scan.local_count(1, 0, 5), 2);
        assert_eq!(scan.local_run_end(0, 0, 5), 2);
        assert_eq!(scan.local_run_end(0, 3, 5), 5);
        assert_eq!(scan.local_run_end(1, 0, 5), 0);
        assert_eq!(scan.local_run_end(1, 1, 5), 3);
        assert_eq!(scan.publish_wait(0, 4), None);
        assert_eq!(scan.publish_wait(0, 5), Some((7, 4)));
    }
}
