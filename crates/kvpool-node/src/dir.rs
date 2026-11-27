//! Directory of peers' blocks (package C2): subscribes to every peer
//! daemon, applies snapshots and deltas per shard with gap detection and
//! single-shard resync, and answers `RemotePlane::locate`. Peer health and
//! back-off live here (peer-level only for transport failures).
//!
//! Holders are kept per key as a bitset over the configured peers (inline
//! for the first 64, growing beyond), in 64 shard maps that follow
//! [`BlockKey::shard`]. Keys are stored by their low 64 bits: a collision
//! only makes `locate` propose a run the peer does not have, which costs a
//! short grant and never wrong data, since pulls verify every slot header.
//!
//! A peer that disconnects is masked out of lookups at once (one flag);
//! its bits are then cleared shard by shard by its follower thread before
//! it reconnects, so no lookup ever waits behind an O(entries) sweep.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use parking_lot::{Condvar, Mutex, RwLock};
use tracing::{debug, info, warn};

use kvpool_core::{BlockKey, PoolEpoch, SHARDS};
use kvpool_proto::stream::{Resync, Subscribe};
use kvpool_proto::{DaemonRequest, DaemonResponse};

use crate::iface::RemoteRun;
use crate::net::conn::{kind, Conn, Closer};

/// Peers holding one key.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Holders {
    Inline(u64),
    Heap(Vec<u64>),
}

impl Holders {
    fn word(&self, w: usize) -> u64 {
        match self {
            Holders::Inline(b) if w == 0 => *b,
            Holders::Inline(_) => 0,
            Holders::Heap(v) => v.get(w).copied().unwrap_or(0),
        }
    }

    fn set(&mut self, peer: usize) {
        let (w, bit) = (peer / 64, 1u64 << (peer % 64));
        match self {
            Holders::Inline(b) if w == 0 => *b |= bit,
            Holders::Inline(b) => {
                let mut v = vec![0u64; w + 1];
                v[0] = *b;
                v[w] |= bit;
                *self = Holders::Heap(v);
            }
            Holders::Heap(v) => {
                if v.len() <= w {
                    v.resize(w + 1, 0);
                }
                v[w] |= bit;
            }
        }
    }

    /// Clears `peer`; returns whether no holder is left.
    fn clear(&mut self, peer: usize) -> bool {
        let (w, bit) = (peer / 64, 1u64 << (peer % 64));
        match self {
            Holders::Inline(b) => {
                if w == 0 {
                    *b &= !bit;
                }
                *b == 0
            }
            Holders::Heap(v) => {
                if let Some(x) = v.get_mut(w) {
                    *x &= !bit;
                }
                v.iter().all(|&x| x == 0)
            }
        }
    }
}

/// A set of peer indexes as words.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct PeerSet(Vec<u64>);

impl PeerSet {
    fn with_len(peers: usize) -> PeerSet {
        PeerSet(vec![0; peers.div_ceil(64).max(1)])
    }

    fn insert(&mut self, i: usize) {
        self.0[i / 64] |= 1 << (i % 64);
    }

    fn is_empty(&self) -> bool {
        self.0.iter().all(|&w| w == 0)
    }

    /// `self & h`, or `None` when empty.
    fn and(&self, h: &Holders) -> Option<PeerSet> {
        let out = PeerSet(self.0.iter().enumerate().map(|(w, &x)| x & h.word(w)).collect());
        (!out.is_empty()).then_some(out)
    }

    fn members(&self) -> Vec<usize> {
        let mut out = Vec::new();
        for (w, &x) in self.0.iter().enumerate() {
            let mut x = x;
            while x != 0 {
                let b = x.trailing_zeros() as usize;
                out.push(w * 64 + b);
                x &= x - 1;
            }
        }
        out
    }
}

/// Transport health of peers, keyed by peer port address. Only transport
/// failures (connect, control I/O) count; block-level and rail-level
/// failures never back a peer off.
pub struct PeerHealth {
    initial_ms: u32,
    cap_ms: u32,
    peers: Mutex<HashMap<String, Health>>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Health {
    failures: u32,
    backoff_ms: u32,
    until: Option<Instant>,
}

impl PeerHealth {
    pub fn new(initial_ms: u32, cap_ms: u32) -> PeerHealth {
        PeerHealth { initial_ms: initial_ms.max(1), cap_ms: cap_ms.max(initial_ms.max(1)), peers: Mutex::new(HashMap::new()) }
    }

    /// Whether the peer may be used now (not in back-off).
    pub fn usable(&self, addr: &str) -> bool {
        self.peers.lock().get(addr).and_then(|h| h.until).is_none_or(|t| t <= Instant::now())
    }

    /// Records a transport failure; returns the back-off now in force.
    pub fn failure(&self, addr: &str) -> Duration {
        let mut peers = self.peers.lock();
        let h = peers.entry(addr.to_string()).or_default();
        h.backoff_ms = if h.failures == 0 { self.initial_ms } else { h.backoff_ms.saturating_mul(2).min(self.cap_ms) };
        h.failures += 1;
        let d = Duration::from_millis(h.backoff_ms as u64);
        h.until = Some(Instant::now() + d);
        d
    }

    pub fn success(&self, addr: &str) {
        if let Some(h) = self.peers.lock().get_mut(addr) {
            *h = Health::default();
        }
    }

    /// Remaining back-off of a peer.
    pub fn backoff(&self, addr: &str) -> Duration {
        self.peers.lock().get(addr).and_then(|h| h.until).map_or(Duration::ZERO, |t| t.saturating_duration_since(Instant::now()))
    }
}

/// One configured peer as the directory follows it.
struct DirPeer {
    addr: String,
    node: RwLock<String>,
    /// Subscription live: entries are used by lookups.
    active: AtomicBool,
    resyncs: AtomicU64,
    closer: Mutex<Option<Closer>>,
}

/// Directory replica of every configured peer's held blocks.
pub struct Directory {
    node: String,
    shards: Vec<RwLock<HashMap<u64, Holders>>>,
    peers: Vec<DirPeer>,
    entries: AtomicU64,
    health: Arc<PeerHealth>,
    pick: AtomicUsize,
    stop: AtomicBool,
    wake: (Mutex<()>, Condvar),
    threads: Mutex<Vec<std::thread::JoinHandle<()>>>,
}

/// Where a follower stands on one shard of its peer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShardSync {
    /// Waiting for a snapshot (initial, after a reset or a resync request).
    Waiting,
    /// Snapshot chunks of this sequence are arriving.
    Receiving(u64),
    Synced(u64),
}

impl Directory {
    pub fn new(node: &str, peers: &[String], health: Arc<PeerHealth>) -> Arc<Directory> {
        Arc::new(Directory {
            node: node.to_string(),
            shards: (0..SHARDS).map(|_| RwLock::new(HashMap::new())).collect(),
            peers: peers
                .iter()
                .map(|a| DirPeer { addr: a.clone(), node: RwLock::new(String::new()), active: AtomicBool::new(false), resyncs: AtomicU64::new(0), closer: Mutex::new(None) })
                .collect(),
            entries: AtomicU64::new(0),
            health,
            pick: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            wake: (Mutex::new(()), Condvar::new()),
            threads: Mutex::new(Vec::new()),
        })
    }

    pub fn health(&self) -> &Arc<PeerHealth> {
        &self.health
    }

    /// Keys known to be held by at least one peer.
    pub fn entries(&self) -> u64 {
        self.entries.load(Ordering::Relaxed)
    }

    /// `(addr, node, subscription live, resyncs)` of each configured peer.
    pub fn peers(&self) -> Vec<(String, String, bool, u64)> {
        self.peers.iter().map(|p| (p.addr.clone(), p.node.read().clone(), p.active.load(Ordering::Acquire), p.resyncs.load(Ordering::Relaxed))).collect()
    }

    fn short(key: BlockKey) -> u64 {
        key.short()
    }

    fn usable_peers(&self) -> PeerSet {
        let mut set = PeerSet::with_len(self.peers.len());
        for (i, p) in self.peers.iter().enumerate() {
            if p.active.load(Ordering::Acquire) && self.health.usable(&p.addr) {
                set.insert(i);
            }
        }
        set
    }

    fn holders(&self, key: BlockKey) -> Option<Holders> {
        self.shards[key.shard() as usize].read().get(&Self::short(key)).cloned()
    }

    /// The usable peer holding the longest run of `keys[from..]`, ties
    /// rotated so a prefix many peers hold is not always read from the same
    /// NICs.
    pub fn locate(&self, keys: &[BlockKey], from: usize) -> Option<RemoteRun> {
        let first = *keys.get(from)?;
        let usable = self.usable_peers();
        if usable.is_empty() {
            return None;
        }
        let mut alive = usable.and(&self.holders(first)?)?;
        let mut to = from + 1;
        for &k in &keys[from + 1..] {
            let Some(next) = self.holders(k).and_then(|h| alive.and(&h)) else { break };
            alive = next;
            to += 1;
        }
        let members = alive.members();
        let pick = members[self.pick.fetch_add(1, Ordering::Relaxed) % members.len()];
        let p = &self.peers[pick];
        Some(RemoteRun { node: p.node.read().clone(), addr: p.addr.clone(), from, to })
    }

    fn add(&self, peer: usize, keys: &[BlockKey]) {
        for chunk in by_shard(keys) {
            let mut map = self.shards[chunk.0 as usize].write();
            for &k in &chunk.1 {
                let h = map.entry(Self::short(k)).or_insert_with(|| {
                    self.entries.fetch_add(1, Ordering::Relaxed);
                    Holders::Inline(0)
                });
                h.set(peer);
            }
        }
    }

    fn remove(&self, peer: usize, keys: &[BlockKey]) {
        for chunk in by_shard(keys) {
            let mut map = self.shards[chunk.0 as usize].write();
            for &k in &chunk.1 {
                let s = Self::short(k);
                if map.get_mut(&s).is_some_and(|h| h.clear(peer)) {
                    map.remove(&s);
                    self.entries.fetch_sub(1, Ordering::Relaxed);
                }
            }
        }
    }

    /// Drops `peer` from one shard (before applying its fresh snapshot).
    fn clear_shard(&self, peer: usize, shard: u16) {
        let mut map = self.shards[shard as usize].write();
        let before = map.len();
        map.retain(|_, h| !h.clear(peer));
        self.entries.fetch_sub((before - map.len()) as u64, Ordering::Relaxed);
    }

    fn forget(&self, peer: usize) {
        for s in 0..SHARDS {
            self.clear_shard(peer, s);
        }
    }

    /// Starts one follower thread per configured peer.
    pub fn start(self: &Arc<Self>) -> Result<()> {
        for i in 0..self.peers.len() {
            let dir = self.clone();
            let h = std::thread::Builder::new().name(format!("kvpool-dir-{i}")).spawn(move || dir.run(i))?;
            self.threads.lock().push(h);
        }
        Ok(())
    }

    pub fn shutdown(&self) {
        {
            let _g = self.wake.0.lock();
            self.stop.store(true, Ordering::Release);
            self.wake.1.notify_all();
        }
        for p in &self.peers {
            if let Some(c) = p.closer.lock().as_ref() {
                c.close();
            }
        }
        let threads = std::mem::take(&mut *self.threads.lock());
        for t in threads {
            let _ = t.join();
        }
    }

    fn stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    fn run(&self, i: usize) {
        let mut reported = false;
        let mut delay = Duration::from_millis(200);
        while !self.stopped() {
            let started = Instant::now();
            let result = self.follow(i);
            let p = &self.peers[i];
            p.active.store(false, Ordering::Release);
            p.closer.lock().take();
            self.forget(i);
            if self.stopped() {
                break;
            }
            match result {
                Err(e) if !reported => {
                    warn!(peer = p.addr, error = %format!("{e:#}"), "directory subscription lost; retrying");
                    reported = true;
                }
                Err(e) => debug!(peer = p.addr, error = %format!("{e:#}"), "directory subscription retry failed"),
                Ok(()) => reported = false,
            }
            // A subscription that lived a while restarts the retry delay.
            if started.elapsed() > Duration::from_secs(10) {
                delay = Duration::from_millis(200);
            }
            let mut g = self.wake.0.lock();
            if !self.stopped() {
                self.wake.1.wait_for(&mut g, delay);
            }
            delay = (delay * 2).min(Duration::from_secs(5));
        }
    }

    fn follow(&self, i: usize) -> Result<()> {
        let p = &self.peers[i];
        let mut conn = Conn::open(&p.addr, &self.node, &format!("{}/dir", self.node), Duration::from_secs(2), Duration::from_secs(5))?;
        {
            let mut closer = p.closer.lock();
            if self.stopped() {
                return Ok(());
            }
            *closer = Some(conn.closer()?);
        }
        *p.node.write() = conn.hello.node.clone();
        let sub = conn.send(&DaemonRequest::Subscribe(Subscribe { subscriber: self.node.clone(), directory: true, telemetry: false, shards: None }))?;
        p.active.store(true, Ordering::Release);
        let mut state = vec![ShardSync::Waiting; SHARDS as usize];
        let mut epoch: Option<PoolEpoch> = None;
        let mut synced_once = false;
        loop {
            let f = conn.read()?;
            if f.flags.is_event() {
                continue;
            }
            let msg: DaemonResponse = f.decode()?;
            if f.req_id != sub {
                if let DaemonResponse::Error(e) = msg {
                    warn!(peer = p.addr, error = %e, "directory resync refused");
                }
                continue;
            }
            let mut gaps = Vec::new();
            match msg {
                DaemonResponse::DirSnapshot(s) => {
                    let Some(st) = state.get_mut(s.shard as usize) else { bail!("snapshot of unknown shard {}", s.shard) };
                    if *st != ShardSync::Receiving(s.seq) {
                        self.clear_shard(i, s.shard);
                        *st = ShardSync::Receiving(s.seq);
                    }
                    self.add(i, s.keys.as_slice());
                    if s.last {
                        *st = ShardSync::Synced(s.seq);
                    }
                }
                DaemonResponse::DirDelta(d) => {
                    let Some(st) = state.get_mut(d.shard as usize) else { bail!("delta of unknown shard {}", d.shard) };
                    if let ShardSync::Synced(cur) = *st {
                        if d.seq <= cur {
                            // Stale: already covered.
                        } else if d.base_seq <= cur {
                            // Deltas carry final states, so one overlapping
                            // what we have still yields the state at `seq`.
                            self.add(i, d.present.as_slice());
                            self.remove(i, d.absent.as_slice());
                            *st = ShardSync::Synced(d.seq);
                        } else {
                            gaps.push(d.shard);
                        }
                    }
                }
                DaemonResponse::DirReset(r) => {
                    if let Some(st) = state.get_mut(r.shard as usize) {
                        *st = ShardSync::Waiting;
                    }
                }
                DaemonResponse::SnapshotsDone => {
                    if !synced_once {
                        synced_once = true;
                        self.health.success(&p.addr);
                        info!(peer = p.addr, node = %p.node.read(), entries = self.entries(), "directory snapshot received");
                    }
                }
                DaemonResponse::Heartbeat(h) => {
                    if epoch.is_some_and(|e| e != h.epoch) {
                        bail!("peer epoch changed from {} to {}", epoch.unwrap(), h.epoch);
                    }
                    epoch = Some(h.epoch);
                    for (shard, &seq) in h.seqs.iter().enumerate() {
                        if matches!(state.get(shard), Some(ShardSync::Synced(cur)) if seq > *cur) {
                            gaps.push(shard as u16);
                        }
                    }
                }
                DaemonResponse::Error(e) => bail!("peer refused the subscription: {e}"),
                other => debug!(peer = p.addr, frame = kind(&other), "ignored subscription frame"),
            }
            for shard in gaps {
                state[shard as usize] = ShardSync::Waiting;
                p.resyncs.fetch_add(1, Ordering::Relaxed);
                debug!(peer = p.addr, shard, "directory gap; resynchronising the shard");
                conn.send(&DaemonRequest::Resync(Resync { shard }))?;
            }
        }
    }
}

/// Keys grouped by shard, in shard order.
fn by_shard(keys: &[BlockKey]) -> Vec<(u16, Vec<BlockKey>)> {
    let mut groups: Vec<(u16, Vec<BlockKey>)> = Vec::new();
    let mut sorted: Vec<BlockKey> = keys.to_vec();
    sorted.sort_by_key(|k| k.shard());
    for k in sorted {
        match groups.last_mut() {
            Some((s, v)) if *s == k.shard() => v.push(k),
            _ => groups.push((k.shard(), vec![k])),
        }
    }
    groups
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(i: u128) -> BlockKey {
        // Spread over shards (top bits) and keep the low bits distinct.
        BlockKey((i.wrapping_mul(0x9e37_79b9_7f4a_7c15) << 64) | i)
    }

    fn dir(peers: usize) -> Arc<Directory> {
        let addrs: Vec<String> = (0..peers).map(|i| format!("p{i}:1")).collect();
        let d = Directory::new("me", &addrs, Arc::new(PeerHealth::new(100, 1000)));
        for p in &d.peers {
            p.active.store(true, Ordering::Release);
        }
        d
    }

    #[test]
    fn locate_prefers_the_longest_holder_and_rotates_ties() {
        let d = dir(3);
        let keys: Vec<BlockKey> = (1..=4).map(key).collect();
        d.add(0, &keys[..2]);
        d.add(1, &keys);
        d.add(2, &keys);
        let picks: Vec<_> = (0..4).map(|_| d.locate(&keys, 0).unwrap()).collect();
        assert!(picks.iter().all(|r| r.from == 0 && r.to == 4 && r.addr != "p0:1"));
        assert!(picks.iter().any(|r| r.addr == "p1:1") && picks.iter().any(|r| r.addr == "p2:1"));
        d.health.failure("p1:1");
        assert!((0..4).all(|_| d.locate(&keys, 0).unwrap().addr == "p2:1"), "a backed-off peer is skipped");
        d.peers[2].active.store(false, Ordering::Release);
        let r = d.locate(&keys, 0).unwrap();
        assert_eq!((r.addr.as_str(), r.to), ("p0:1", 2), "an inactive peer is masked at once");
        assert_eq!(d.locate(&keys, 2), None);
        let r = d.locate(&keys, 1).unwrap();
        assert_eq!((r.from, r.to), (1, 2));
    }

    #[test]
    fn holder_sets_grow_past_sixty_four_peers() {
        let d = dir(130);
        let keys: Vec<BlockKey> = (1..=3).map(key).collect();
        d.add(129, &keys);
        d.add(70, &keys[..1]);
        assert_eq!(d.entries(), 3);
        let r = d.locate(&keys, 0).unwrap();
        assert_eq!((r.addr.as_str(), r.to), ("p129:1", 3));
        d.remove(129, &keys);
        assert_eq!(d.entries(), 1);
        assert_eq!(d.locate(&keys, 0).unwrap().addr, "p70:1");
        d.forget(70);
        assert_eq!(d.entries(), 0);
        assert_eq!(d.locate(&keys, 0), None);
    }

    #[test]
    fn clearing_a_shard_only_touches_that_peer_and_shard() {
        let d = dir(2);
        let keys: Vec<BlockKey> = (1..=200).map(key).collect();
        d.add(0, &keys);
        d.add(1, &keys);
        let shard = keys[0].shard();
        d.clear_shard(0, shard);
        for k in &keys {
            let h = d.holders(*k).unwrap();
            assert_eq!(h.word(0) & 1 == 0, k.shard() == shard);
            assert_eq!(h.word(0) & 2, 2);
        }
        d.clear_shard(1, shard);
        assert_eq!(d.entries() as usize, keys.iter().filter(|k| k.shard() != shard).count());
    }

    #[test]
    fn backoff_grows_exponentially_up_to_the_cap() {
        let h = PeerHealth::new(100, 350);
        let got: Vec<u128> = (0..4).map(|_| h.failure("a").as_millis()).collect();
        assert_eq!(got, vec![100, 200, 350, 350]);
        assert!(!h.usable("a"));
        h.success("a");
        assert!(h.usable("a"));
        assert_eq!(h.failure("a").as_millis(), 100);
    }
}
