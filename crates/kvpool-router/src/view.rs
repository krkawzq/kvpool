//! The router's cluster view, rebuilt entirely from daemon subscriptions:
//!
//! - nodes (one per configured daemon) with their directory synchronisation
//!   state per shard and their transfer calibration;
//! - the directory: per shard, short key -> nodes holding it;
//! - replicas by stable name, each slot holding the current generation; a
//!   slot is reused only after its replica is gone from every index;
//! - the GPU index: short key -> replicas whose GPU view holds it (and which
//!   of those hold it only speculatively).
//!
//! Directory rules (contract §4.6): a shard's snapshot arrives in chunks of
//! one `seq` and replaces the node's holdings of that shard; a delta applies
//! when `base_seq` equals the shard's sequence, is stale when `seq` is not
//! ahead, and is a gap otherwise, answered by `resync` of that shard only.
//! `dir_reset` announces a fresh snapshot. A heartbeat sequence the shard
//! has not reached by the next heartbeat is a silent gap.

use std::collections::{HashMap, HashSet};

use kvpool_core::{BlockKey, PoolEpoch, ReplicaGeneration, ReplicaName, ReplicaSpec, SHARDS};
use kvpool_proto::stream::{DirDelta, DirSnapshot, Heartbeat, ReplicaState, ResetReason};

use crate::bitset::IdSet;
use crate::calib::{NodeCalib, ReplicaCalib};
use crate::config::Config;
use crate::gpu::{Change, GpuView};
use crate::timers::{diff_s, key_map, KeyMap, Time};

pub type NodeId = u32;
pub type ReplicaId = u32;

/// Deltas buffered for a shard whose snapshot is still arriving.
const MAX_BUFFERED_DELTAS: usize = 4096;

/// What one `dir_snapshot` chunk did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapshotProgress {
    /// More chunks of the snapshot follow.
    Partial,
    /// The shard is synchronised.
    Done,
    /// The snapshot is applied but the deltas buffered meanwhile have a
    /// gap: send `resync` for the shard.
    Resync,
}

#[derive(Default, Debug)]
pub struct ShardSync {
    /// Sequence the shard's state is at; `None` before its first snapshot.
    pub seq: Option<u64>,
    assembling: Option<(u64, Vec<u64>)>,
    buffered: Vec<DirDelta>,
    /// Highest `seq` of a delta not buffered because the buffer was full.
    dropped_seq: Option<u64>,
    /// Sequence the last heartbeat announced and the shard had not reached.
    expect: Option<u64>,
    /// A snapshot was asked for (or announced) at this time.
    pub resync_at: Option<Time>,
    /// Keys this node holds in the shard.
    pub count: u64,
}

pub struct Node {
    /// Address the router connects to.
    pub addr: String,
    /// Address other daemons reach this one at (gather sources).
    pub peer_addr: String,
    /// Daemon node name (from its hello; the address until then).
    pub name: String,
    pub up: bool,
    pub epoch: Option<PoolEpoch>,
    pub snapshots_done: bool,
    pub shards: Vec<ShardSync>,
    pub blocks: u64,
    pub calib: NodeCalib,
    /// Replicas placed on this node (the current registration of each name).
    pub replicas: Vec<ReplicaId>,
    /// Every registration the node's latest `replicas` frame lists, current
    /// or not: a name registered on several nodes is placed on the best of
    /// them ([`claim_order`]), and another node's registration takes over
    /// when the current one goes away.
    pub claims: HashMap<ReplicaName, ReplicaState>,
    pub dir_resyncs: u64,
    /// By reason: backlog, requested, overflow.
    pub dir_resets: [u64; 3],
}

impl Node {
    fn new(addr: String, peer_addr: String, cfg: &Config) -> Self {
        Node {
            name: addr.clone(),
            addr,
            peer_addr,
            up: false,
            epoch: None,
            snapshots_done: false,
            shards: (0..SHARDS).map(|_| ShardSync::default()).collect(),
            blocks: 0,
            calib: NodeCalib::new(cfg),
            replicas: Vec::new(),
            claims: HashMap::new(),
            dir_resyncs: 0,
            dir_resets: [0; 3],
        }
    }

    pub fn synced(&self) -> bool {
        self.shards.iter().all(|s| s.seq.is_some())
    }
}

/// Summary of a replica's latest load report, reconciled with bookings.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub at: Time,
    /// Prefill left in the waiting and prefilling queues, in zero-context
    /// tokens (see `calib::work_tokens`).
    pub work: f64,
    pub waiting: usize,
    pub prefilling: usize,
    pub decoding: u32,
    pub decoding_kv: u64,
    pub kv_usage: f32,
    /// `(booking slot, work, queued)` of the entries matched to bookings:
    /// a booking that starts or finishes before the next report takes its
    /// work out at once (the next report would not list it either).
    pub matched: Vec<(u32, f64, bool)>,
}

/// Router bookings of a replica by phase: count, queued work (zero-context
/// tokens) and prompt tokens.
#[derive(Clone, Copy, Debug, Default)]
pub struct PhaseAgg {
    pub count: u32,
    pub work: f64,
    pub prompt: f64,
}

pub struct Replica {
    pub name: ReplicaName,
    pub node: NodeId,
    pub spec: ReplicaSpec,
    pub generation: ReplicaGeneration,
    /// Router-wide id of this registration; bookings and timers carry it.
    pub inc: u64,
    pub attached: bool,
    /// Index into the router's schemas (by fingerprint).
    pub schema: Option<usize>,
    pub gpu: GpuView,
    /// Expiry timer armed for the GPU view at this time.
    pub gpu_timer: Option<Time>,
    pub calib: ReplicaCalib,
    pub report: Option<Report>,
    pub last_seq: Option<u64>,
    /// Booking slots placed here and not finished.
    pub bookings: Vec<u32>,
    /// Indexed by `Phase as usize`; dropped bookings are in none.
    pub agg: [PhaseAgg; 4],
    pub est_ttft_s: f64,
}

impl Replica {
    pub fn new(spec: ReplicaSpec, node: NodeId, generation: ReplicaGeneration, inc: u64, schema: Option<usize>, cfg: &Config) -> Self {
        let cap = if spec.gpu_capacity_blocks > 0 { spec.gpu_capacity_blocks } else { cfg.default_gpu_capacity_blocks };
        Replica {
            name: spec.name.clone(),
            node,
            generation,
            inc,
            attached: true,
            schema,
            gpu: GpuView::new(cap),
            gpu_timer: None,
            calib: ReplicaCalib::new(cfg),
            report: None,
            last_seq: None,
            bookings: Vec::new(),
            agg: [PhaseAgg::default(); 4],
            est_ttft_s: 0.0,
            spec,
        }
    }

    /// The latest report, if fresh.
    pub fn fresh_report(&self, now: Time, cfg: &Config) -> Option<&Report> {
        self.report.as_ref().filter(|p| diff_s(now, p.at) <= cfg.report_stale_s)
    }
}

/// Orders two nodes' registrations `(node, node name, state)` of one
/// replica name; the greater one is current. Generations count per daemon,
/// so they only order registrations on one node and play no part here.
///
/// 1. An attached registration beats a detached one: the replica moved to
///    the node it is attached on, and the old node keeps the detached
///    record of its previous session.
/// 2. Otherwise the later `since_ms` wins. Both attached means the old
///    node has not yet seen its session close (the engine restarted
///    elsewhere first), so the newer registration is the live process;
///    both detached, the one that was attached more recently.
/// 3. Equal times: the smaller node name, then the smaller node id, so
///    that every router (whatever its `--daemons` order) picks the same.
pub fn claim_order(a: (NodeId, &str, &ReplicaState), b: (NodeId, &str, &ReplicaState)) -> std::cmp::Ordering {
    a.2.attached.cmp(&b.2.attached).then(a.2.since_ms.cmp(&b.2.since_ms)).then_with(|| b.1.cmp(a.1)).then(b.0.cmp(&a.0))
}

#[derive(Clone, Debug, Default)]
pub struct GpuHolders {
    pub any: IdSet,
    /// Subset of `any` holding the key speculatively.
    pub spec: IdSet,
}

pub struct ClusterView {
    pub nodes: Vec<Node>,
    replicas: Vec<Option<Replica>>,
    free: Vec<ReplicaId>,
    by_name: HashMap<ReplicaName, ReplicaId>,
    dir: Vec<KeyMap<IdSet>>,
    gpu_index: KeyMap<GpuHolders>,
    next_inc: u64,
    /// Replicas whose GPU view is suspect, and replicas not attached.
    pub suspect: IdSet,
    pub detached: IdSet,
    /// Keys that became held by a node or resident on a GPU, collected while
    /// `collect_added` is set (holds are waiting).
    pub collect_added: bool,
    pub added: Vec<u64>,
    scratch: Vec<Change>,
}

impl ClusterView {
    /// `nodes`: (address to connect to, address peers use) per daemon.
    pub fn new(nodes: Vec<(String, String)>, cfg: &Config) -> Self {
        ClusterView {
            nodes: nodes.into_iter().map(|(a, p)| Node::new(a, p, cfg)).collect(),
            replicas: Vec::new(),
            free: Vec::new(),
            by_name: HashMap::new(),
            dir: (0..SHARDS).map(|_| key_map()).collect(),
            gpu_index: key_map(),
            next_inc: 0,
            suspect: IdSet::new(),
            detached: IdSet::new(),
            collect_added: false,
            added: Vec::new(),
            scratch: Vec::new(),
        }
    }

    // ----- replicas -----

    pub fn replica(&self, r: ReplicaId) -> Option<&Replica> {
        self.replicas.get(r as usize).and_then(|x| x.as_ref())
    }

    pub fn replica_mut(&mut self, r: ReplicaId) -> Option<&mut Replica> {
        self.replicas.get_mut(r as usize).and_then(|x| x.as_mut())
    }

    pub fn rep(&self, r: ReplicaId) -> &Replica {
        self.replica(r).expect("live replica")
    }

    pub fn rep_mut(&mut self, r: ReplicaId) -> &mut Replica {
        self.replica_mut(r).expect("live replica")
    }

    pub fn by_name(&self, name: &ReplicaName) -> Option<ReplicaId> {
        self.by_name.get(name).copied()
    }

    /// Live replica ids in slot order.
    pub fn replica_ids(&self) -> impl Iterator<Item = ReplicaId> + '_ {
        self.replicas.iter().enumerate().filter(|(_, r)| r.is_some()).map(|(i, _)| i as ReplicaId)
    }

    pub fn replica_count(&self) -> usize {
        self.by_name.len()
    }

    /// Slots ever allocated (live plus free).
    pub fn replica_slots(&self) -> usize {
        self.replicas.len()
    }

    pub fn next_inc(&mut self) -> u64 {
        self.next_inc += 1;
        self.next_inc
    }

    pub fn insert_replica(&mut self, rep: Replica) -> ReplicaId {
        let r = match self.free.pop() {
            Some(r) => r,
            None => {
                self.replicas.push(None);
                self.replicas.len() as ReplicaId - 1
            }
        };
        self.by_name.insert(rep.name.clone(), r);
        self.nodes[rep.node as usize].replicas.push(r);
        if !rep.attached {
            self.detached.insert(r);
        }
        self.replicas[r as usize] = Some(rep);
        r
    }

    /// Removes a replica from every index and frees its slot. Its bookings
    /// must have been retired.
    pub fn remove_replica(&mut self, r: ReplicaId) -> Option<Replica> {
        self.clear_gpu(r);
        let rep = self.replicas.get_mut(r as usize)?.take()?;
        self.by_name.remove(&rep.name);
        self.nodes[rep.node as usize].replicas.retain(|&x| x != r);
        self.suspect.remove(r);
        self.detached.remove(r);
        self.free.push(r);
        Some(rep)
    }

    pub fn set_attached(&mut self, r: ReplicaId, attached: bool) {
        self.rep_mut(r).attached = attached;
        if attached {
            self.detached.remove(r);
        } else {
            self.detached.insert(r);
        }
    }

    /// The node whose registration of `name` is current, with that
    /// registration.
    pub fn best_claim(&self, name: &ReplicaName) -> Option<(NodeId, &ReplicaState)> {
        let mut best: Option<(NodeId, &ReplicaState)> = None;
        for (i, n) in self.nodes.iter().enumerate() {
            let Some(st) = n.claims.get(name) else { continue };
            let wins = best.is_none_or(|(b, bst)| claim_order((i as NodeId, n.name.as_str(), st), (b, self.nodes[b as usize].name.as_str(), bst)).is_gt());
            if wins {
                best = Some((i as NodeId, st));
            }
        }
        best
    }

    // ----- GPU view -----

    pub fn gpu_holders(&self, short: u64) -> Option<&GpuHolders> {
        self.gpu_index.get(&short)
    }

    pub fn gpu_index_len(&self) -> usize {
        self.gpu_index.len()
    }

    /// Runs `f` on replica `r`'s GPU view and mirrors its changes into the
    /// GPU index.
    pub fn with_gpu<T>(&mut self, r: ReplicaId, f: impl FnOnce(&mut GpuView, &mut Vec<Change>) -> T) -> T {
        let mut changes = std::mem::take(&mut self.scratch);
        changes.clear();
        let rep = self.replicas[r as usize].as_mut().expect("live replica");
        let t = f(&mut rep.gpu, &mut changes);
        let suspect = rep.gpu.suspect;
        for c in &changes {
            match *c {
                Change::Set { key, speculative } => {
                    let h = self.gpu_index.entry(key).or_default();
                    if h.any.insert(r) && self.collect_added {
                        self.added.push(key);
                    }
                    if speculative {
                        h.spec.insert(r);
                    } else {
                        h.spec.remove(r);
                    }
                }
                Change::Remove(key) => {
                    if let Some(h) = self.gpu_index.get_mut(&key) {
                        h.any.remove(r);
                        h.spec.remove(r);
                        if h.any.is_empty() {
                            self.gpu_index.remove(&key);
                        }
                    }
                }
            }
        }
        self.scratch = changes;
        if suspect {
            self.suspect.insert(r);
        } else {
            self.suspect.remove(r);
        }
        t
    }

    pub fn clear_gpu(&mut self, r: ReplicaId) {
        if self.replica(r).is_some() {
            self.with_gpu(r, |g, out| g.clear(out));
        }
    }

    // ----- directory -----

    pub fn dir_holders(&self, key: BlockKey) -> Option<&IdSet> {
        self.dir[key.shard() as usize].get(&key.short())
    }

    pub fn directory_len(&self) -> usize {
        self.dir.iter().map(|d| d.len()).sum()
    }

    fn present(&mut self, node: NodeId, shard: usize, key: u64) {
        let set = self.dir[shard].entry(key).or_default();
        if set.insert(node) {
            self.nodes[node as usize].shards[shard].count += 1;
            self.nodes[node as usize].blocks += 1;
            if self.collect_added {
                self.added.push(key);
            }
        }
    }

    fn absent(&mut self, node: NodeId, shard: usize, key: u64) {
        if let Some(set) = self.dir[shard].get_mut(&key) {
            if set.remove(node) {
                self.nodes[node as usize].shards[shard].count -= 1;
                self.nodes[node as usize].blocks -= 1;
            }
            if set.is_empty() {
                self.dir[shard].remove(&key);
            }
        }
    }

    /// Replaces the node's holdings of `shard` by `keys`.
    fn replace_shard(&mut self, node: NodeId, shard: usize, keys: Vec<u64>) {
        let n = &mut self.nodes[node as usize];
        if n.shards[shard].count > 0 {
            let keep: HashSet<u64> = keys.iter().copied().collect();
            let mut dropped = 0u64;
            self.dir[shard].retain(|k, set| {
                if !keep.contains(k) && set.remove(node) {
                    dropped += 1;
                }
                !set.is_empty()
            });
            n.shards[shard].count -= dropped;
            n.blocks -= dropped;
        }
        for k in keys {
            self.present(node, shard, k);
        }
    }

    /// One `dir_snapshot` chunk. A completed snapshot applies the deltas
    /// buffered while it arrived; a gap among them, or a delta lost because
    /// the buffer was full, asks for a resync at once.
    pub fn dir_snapshot(&mut self, now: Time, node: NodeId, s: DirSnapshot) -> SnapshotProgress {
        let shard = s.shard as usize % SHARDS as usize;
        let st = &mut self.nodes[node as usize].shards[shard];
        match &mut st.assembling {
            Some((seq, keys)) if *seq == s.seq => keys.extend(s.keys.iter().map(|k| k.short())),
            _ => st.assembling = Some((s.seq, s.keys.iter().map(|k| k.short()).collect())),
        }
        if !s.last {
            return SnapshotProgress::Partial;
        }
        let (seq, keys) = st.assembling.take().expect("assembling");
        let buffered = std::mem::take(&mut st.buffered);
        let dropped = st.dropped_seq.take();
        st.seq = Some(seq);
        st.resync_at = None;
        st.expect = None;
        self.replace_shard(node, shard, keys);
        let mut resync = false;
        for d in buffered {
            resync |= self.dir_delta(now, node, d);
        }
        let st = &mut self.nodes[node as usize].shards[shard];
        if !resync && st.resync_at.is_none() && dropped.is_some_and(|d| st.seq.is_some_and(|cur| d > cur)) {
            st.resync_at = Some(now);
            self.nodes[node as usize].dir_resyncs += 1;
            resync = true;
        }
        if resync {
            SnapshotProgress::Resync
        } else {
            SnapshotProgress::Done
        }
    }

    /// One `dir_delta`; returns true when the shard must be resynchronised.
    pub fn dir_delta(&mut self, now: Time, node: NodeId, d: DirDelta) -> bool {
        let shard = d.shard as usize % SHARDS as usize;
        let st = &mut self.nodes[node as usize].shards[shard];
        let Some(cur) = st.seq.filter(|_| st.assembling.is_none()) else {
            if st.buffered.len() < MAX_BUFFERED_DELTAS {
                st.buffered.push(d);
            } else {
                st.dropped_seq = st.dropped_seq.max(Some(d.seq));
            }
            return false;
        };
        if d.seq <= cur {
            return false;
        }
        if d.base_seq != cur {
            if st.resync_at.is_some() {
                return false;
            }
            st.resync_at = Some(now);
            self.nodes[node as usize].dir_resyncs += 1;
            return true;
        }
        st.seq = Some(d.seq);
        if st.expect.is_some_and(|e| e <= d.seq) {
            st.expect = None;
        }
        for k in d.present.iter() {
            self.present(node, shard, k.short());
        }
        for k in d.absent.iter() {
            self.absent(node, shard, k.short());
        }
        false
    }

    /// `dir_reset`: a fresh snapshot of the shard follows.
    pub fn dir_reset(&mut self, now: Time, node: NodeId, shard: u16, reason: ResetReason) {
        let n = &mut self.nodes[node as usize];
        let i = match reason {
            ResetReason::Backlog => 0,
            ResetReason::Requested => 1,
            ResetReason::Overflow => 2,
        };
        n.dir_resets[i] += 1;
        let st = &mut n.shards[shard as usize % SHARDS as usize];
        st.resync_at.get_or_insert(now);
    }

    /// Checks the heartbeat's sequences; returns shards to resynchronise and
    /// whether the daemon's epoch changed (its whole state is replaced).
    pub fn heartbeat(&mut self, now: Time, node: NodeId, hb: &Heartbeat, cfg: &Config) -> (Vec<u16>, bool) {
        let n = &mut self.nodes[node as usize];
        let mut epoch_changed = false;
        match n.epoch {
            Some(e) if e != hb.epoch => epoch_changed = true,
            None => n.epoch = Some(hb.epoch),
            _ => {}
        }
        if epoch_changed {
            n.epoch = Some(hb.epoch);
            for st in n.shards.iter_mut() {
                st.seq = None;
                st.assembling = None;
                st.buffered.clear();
                st.dropped_seq = None;
                st.expect = None;
                st.resync_at = Some(now);
            }
            self.clear_node_dir(node);
            self.nodes[node as usize].dir_resyncs += SHARDS as u64;
            return ((0..SHARDS).collect(), true);
        }
        let mut resync = Vec::new();
        let retry = cfg.dir_resync_retry_s;
        for (shard, &hb_seq) in hb.seqs.iter().enumerate().take(SHARDS as usize) {
            let st = &mut n.shards[shard];
            if st.assembling.is_some() {
                continue;
            }
            if let Some(at) = st.resync_at {
                if diff_s(now, at) >= retry {
                    st.resync_at = Some(now);
                    resync.push(shard as u16);
                }
                continue;
            }
            let Some(cur) = st.seq else { continue };
            if cur >= hb_seq {
                st.expect = None;
            } else if st.expect.is_some_and(|e| cur < e) {
                st.expect = None;
                st.resync_at = Some(now);
                resync.push(shard as u16);
            } else {
                st.expect = Some(hb_seq);
            }
        }
        n.dir_resyncs += resync.len() as u64;
        (resync, false)
    }

    fn clear_node_dir(&mut self, node: NodeId) {
        for d in self.dir.iter_mut() {
            d.retain(|_, set| {
                set.remove(node);
                !set.is_empty()
            });
        }
        let n = &mut self.nodes[node as usize];
        for st in n.shards.iter_mut() {
            st.count = 0;
        }
        n.blocks = 0;
    }

    /// The subscription to `node` is up: its state restarts from snapshots.
    pub fn node_up(&mut self, node: NodeId, name: &str) {
        self.node_reset(node);
        let n = &mut self.nodes[node as usize];
        n.up = true;
        if !name.is_empty() {
            n.name = name.to_string();
        }
    }

    /// The subscription ended: the node's directory and traffic are unknown
    /// until it streams again. Its replicas must be retired by the caller.
    pub fn node_down(&mut self, node: NodeId) {
        self.node_reset(node);
        self.nodes[node as usize].up = false;
    }

    fn node_reset(&mut self, node: NodeId) {
        if self.nodes[node as usize].blocks > 0 {
            self.clear_node_dir(node);
        }
        let n = &mut self.nodes[node as usize];
        n.epoch = None;
        n.snapshots_done = false;
        for st in n.shards.iter_mut() {
            *st = ShardSync::default();
        }
        n.calib.reset_counters();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kvpool_core::KeyList;

    fn view(nodes: usize) -> ClusterView {
        let cfg = Config::default();
        let mut v = ClusterView::new((0..nodes).map(|i| (format!("n{i}:1"), format!("n{i}:1"))).collect(), &cfg);
        for n in 0..nodes as u32 {
            v.node_up(n, &format!("n{n}"));
        }
        v
    }

    /// Keys of one shard.
    fn k(shard: u16, i: u64) -> BlockKey {
        BlockKey(((shard as u128) << 122) | i as u128)
    }

    fn kl(shard: u16, ids: &[u64]) -> KeyList {
        KeyList(ids.iter().map(|&i| k(shard, i)).collect())
    }

    fn snap(shard: u16, seq: u64, ids: &[u64], last: bool) -> DirSnapshot {
        DirSnapshot { shard, seq, keys: kl(shard, ids), last }
    }

    fn delta(shard: u16, base: u64, seq: u64, present: &[u64], absent: &[u64]) -> DirDelta {
        DirDelta { shard, base_seq: base, seq, present: kl(shard, present), absent: kl(shard, absent) }
    }

    fn holders(v: &ClusterView, shard: u16, i: u64) -> Vec<u32> {
        v.dir_holders(k(shard, i)).map_or(vec![], |s| s.iter().collect())
    }

    #[test]
    fn snapshots_deltas_stale_frames_and_gaps() {
        let mut v = view(2);
        assert_eq!(v.dir_snapshot(0, 0, snap(3, 10, &[1, 2], false)), SnapshotProgress::Partial);
        // A delta during the snapshot waits for it.
        assert!(!v.dir_delta(0, 0, delta(3, 10, 11, &[4], &[1])));
        assert_eq!(v.dir_snapshot(0, 0, snap(3, 10, &[3], true)), SnapshotProgress::Done);
        assert_eq!((holders(&v, 3, 1), holders(&v, 3, 2), holders(&v, 3, 3), holders(&v, 3, 4)), (vec![], vec![0], vec![0], vec![0]));
        assert_eq!(v.nodes[0].shards[3].seq, Some(11));
        assert!(!v.dir_delta(0, 0, delta(3, 10, 11, &[9], &[])), "stale");
        assert!(holders(&v, 3, 9).is_empty());
        assert!(v.dir_delta(5, 0, delta(3, 12, 13, &[9], &[])), "gap");
        assert!(!v.dir_delta(6, 0, delta(3, 13, 14, &[9], &[])), "one resync per gap");
        assert_eq!(v.nodes[0].dir_resyncs, 1);
        // The resync snapshot replaces only this node's holdings.
        v.dir_snapshot(0, 1, snap(3, 1, &[2, 7], true));
        v.dir_snapshot(0, 0, snap(3, 20, &[7, 8], true));
        assert_eq!(holders(&v, 3, 2), vec![1]);
        assert_eq!(holders(&v, 3, 7), vec![0, 1]);
        assert_eq!((v.nodes[0].blocks, v.nodes[1].blocks), (2, 2));
        assert!(v.nodes[0].shards[3].resync_at.is_none());
        v.node_down(1);
        assert_eq!(holders(&v, 3, 7), vec![0]);
        assert_eq!(v.directory_len(), 2);
    }

    #[test]
    fn a_gap_among_buffered_deltas_resyncs_when_the_snapshot_completes() {
        let mut v = view(1);
        v.dir_snapshot(0, 0, snap(3, 10, &[1], false));
        assert!(!v.dir_delta(1, 0, delta(3, 9, 10, &[5], &[])), "stale once the snapshot is in");
        assert!(!v.dir_delta(1, 0, delta(3, 10, 11, &[2], &[])));
        assert!(!v.dir_delta(1, 0, delta(3, 12, 13, &[3], &[])), "11..12 is lost");
        assert_eq!(v.dir_snapshot(7, 0, snap(3, 10, &[], true)), SnapshotProgress::Resync);
        assert_eq!((holders(&v, 3, 1), holders(&v, 3, 2), holders(&v, 3, 3), holders(&v, 3, 5)), (vec![0], vec![0], vec![], vec![]));
        assert_eq!(v.nodes[0].shards[3].seq, Some(11));
        assert_eq!(v.nodes[0].shards[3].resync_at, Some(7));
        assert_eq!(v.nodes[0].dir_resyncs, 1);
        // The resync snapshot brings the shard up to date.
        assert_eq!(v.dir_snapshot(8, 0, snap(3, 13, &[1, 2, 3], true)), SnapshotProgress::Done);
        assert!(v.nodes[0].shards[3].resync_at.is_none());
    }

    #[test]
    fn deltas_beyond_the_buffer_resync_when_the_snapshot_completes() {
        let mut v = view(1);
        v.dir_snapshot(0, 0, snap(4, 0, &[], false));
        for i in 0..MAX_BUFFERED_DELTAS as u64 + 3 {
            assert!(!v.dir_delta(1, 0, delta(4, i, i + 1, &[i], &[])));
        }
        assert_eq!(v.dir_snapshot(2, 0, snap(4, 0, &[], true)), SnapshotProgress::Resync);
        assert_eq!(v.nodes[0].shards[4].seq, Some(MAX_BUFFERED_DELTAS as u64));
        // Dropped deltas the snapshot already covers need nothing.
        v.dir_snapshot(3, 0, snap(5, 0, &[], false));
        for i in 0..MAX_BUFFERED_DELTAS as u64 + 3 {
            v.dir_delta(3, 0, delta(5, i, i + 1, &[], &[]));
        }
        assert_eq!(v.dir_snapshot(4, 0, snap(5, MAX_BUFFERED_DELTAS as u64 + 3, &[], true)), SnapshotProgress::Done);
    }

    #[test]
    fn heartbeats_find_silent_gaps_and_epoch_changes() {
        let cfg = Config::default();
        let mut v = view(1);
        for s in 0..SHARDS {
            v.dir_snapshot(0, 0, snap(s, 5, &[], true));
        }
        let mut seqs = vec![5u64; SHARDS as usize];
        seqs[2] = 6;
        let hb = |seqs: &Vec<u64>, e: u64| Heartbeat { node: "n0".into(), epoch: PoolEpoch(e), at_ms: 0, seqs: seqs.clone() };
        assert_eq!(v.heartbeat(0, 0, &hb(&seqs, 1), &cfg), (vec![], false), "the delta may still be on its way");
        assert_eq!(v.heartbeat(1, 0, &hb(&seqs, 1), &cfg), (vec![2], false), "not by the next heartbeat");
        assert_eq!(v.heartbeat(2, 0, &hb(&seqs, 1), &cfg), (vec![], false), "the resync is outstanding");
        let later = crate::timers::secs(cfg.dir_resync_retry_s) + 2;
        assert_eq!(v.heartbeat(later, 0, &hb(&seqs, 1), &cfg), (vec![2], false), "and retried");
        v.dir_snapshot(0, 0, snap(2, 6, &[1], true));
        assert_eq!(v.heartbeat(later + 1, 0, &hb(&seqs, 1), &cfg), (vec![], false));
        let (all, changed) = v.heartbeat(later + 2, 0, &hb(&seqs, 2), &cfg);
        assert!(changed && all.len() == SHARDS as usize);
        assert_eq!(v.directory_len(), 0);
    }
}
