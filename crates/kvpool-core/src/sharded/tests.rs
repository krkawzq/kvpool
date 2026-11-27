//! Tests of the sharded index beyond the conformance suite: cross-shard
//! chains, structural invariants after random operation sequences
//! (proptest), concurrent use, and two benchmarks (ignored; run with
//! `cargo test --release -p kvpool-core -- --ignored --nocapture bench_`).

use std::collections::{HashMap, HashSet};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

use proptest::prelude::*;
use proptest::strategy::Union;

use super::*;
use crate::conformance;

const C: ClassId = ClassId(0);

/// A key in an arbitrary shard, derived from `i`.
fn key(i: u128) -> BlockKey {
    BlockKey(xxhash_rust::xxh3::xxh3_128(&i.to_le_bytes()).max(1))
}

/// A chain of `n` keys spread over shards.
fn spread_chain(n: usize, base: u128) -> Vec<(BlockKey, BlockKey)> {
    (0..n).map(|i| (key(base + i as u128), if i == 0 { BlockKey::NONE } else { key(base + i as u128 - 1) })).collect()
}

fn keys_of(blocks: &[(BlockKey, BlockKey)]) -> Vec<BlockKey> {
    blocks.iter().map(|b| b.0).collect()
}

/// One class, `host` slots split over NUMA 0 and 1, devices `(dev, nslots, weight)`.
fn cfg(host: u32, disks: &[(u8, u32, u32)]) -> IndexConfig {
    let half = host / 2;
    IndexConfig {
        classes: vec![ClassConfig {
            id: C,
            slot_bytes: 8192,
            data_bytes: 4096,
            host: vec![HostPartition { numa: 0, first_slot: 0, nslots: half }, HostPartition { numa: 1, first_slot: half, nslots: host - half }],
            disks: disks.iter().map(|&(dev, nslots, weight)| DiskConfig { dev, nslots, weight }).collect(),
        }],
        ..IndexConfig::default()
    }
}

/// Stores `blocks` and publishes the reserved ones up to the first block
/// that could not be stored, so no published block lacks its parent.
fn store_prefix(idx: &dyn BlockIndex, holder: SessionId, rid: u64, blocks: &[(BlockKey, BlockKey)], now: NowMs) -> Vec<SlotRef> {
    let r = idx.reserve(holder, ReservationId(rid), C, blocks, None, 10_000, now).unwrap();
    let held = idx.scan(&keys_of(blocks));
    let mut ok = HashMap::new();
    let mut good = true;
    let mut slots = Vec::new();
    for (i, s) in r.iter().enumerate() {
        match s {
            ReserveSlot::Reserved(slot) => {
                ok.insert(blocks[i].0, good);
                slots.push(*slot);
            }
            ReserveSlot::Present => good &= matches!(held.get(i), Some(Presence::HostReady(_) | Presence::Disk { .. })),
            ReserveSlot::Full => good = false,
        }
    }
    let t = idx.take_reservation(holder, ReservationId(rid), now).unwrap();
    let flags: Vec<bool> = t.items.iter().map(|it| ok[&it.key]).collect();
    idx.publish(t, &flags, now);
    slots
}

impl Stale {
    /// Pins the operation holds on its entry.
    fn pins(&self) -> u32 {
        !matches!(self, Stale::Fill { .. }) as u32
    }
}

impl ShardedIndex {
    /// Checks every derived structure against the entries. Call while no
    /// other thread uses the index.
    fn check(&self) {
        let mut lease_pins: HashMap<(BlockKey, SessionId, LeaseId), u32> = HashMap::new();
        let (mut nleases, mut nres) = (0u64, 0u64);
        for stripe in self.sessions.iter() {
            for (&sid, sess) in stripe.lock().iter() {
                assert!(!sess.is_empty(), "empty sessions are dropped");
                for (&id, l) in &sess.leases {
                    nleases += 1;
                    assert_eq!(l.keys.len(), l.incs.len());
                    assert!(l.valid <= l.keys.len());
                    for &k in &l.keys {
                        *lease_pins.entry((k, sid, id)).or_default() += 1;
                    }
                }
                nres += sess.res.len() as u64;
            }
        }
        assert_eq!(self.leases.load(Ordering::Relaxed), nleases);
        assert_eq!(self.reservations.load(Ordering::Relaxed), nres);

        let ncls = self.slots.classes.len();
        let mut host_slots: Vec<HashSet<u32>> = vec![HashSet::new(); ncls];
        let mut disk_slots: Vec<Vec<HashSet<u32>>> = self.slots.classes.iter().map(|c| vec![HashSet::new(); c.disks.len()]).collect();
        let mut all: HashMap<BlockKey, (BlockKey, bool)> = HashMap::new();
        let mut kids_all: HashMap<BlockKey, (u32, Vec<BlockKey>)> = HashMap::new();
        let mut protected = vec![0u32; ncls];
        let mut pinned_seen: HashMap<(BlockKey, SessionId, LeaseId), u32> = HashMap::new();
        for s in 0..NSHARDS {
            let st = self.lock(s);
            assert!(!self.shards[s].has_mail.load(Ordering::Relaxed));
            assert_eq!(self.shards[s].held_count.load(Ordering::Relaxed), st.held.len());
            let held: HashSet<BlockKey> = st.held.iter().copied().collect();
            assert_eq!(held.len(), st.held.len(), "held list has duplicates");
            let mut counts = vec![[0u32; 3]; ncls];
            let (mut members, mut wb, mut soft) = (0usize, 0usize, 0usize);
            for (&k, e) in &st.entries {
                assert_eq!(k.shard() as usize, s);
                assert_eq!(e.held(), held.contains(&k), "held list of {k:?}");
                if e.held() {
                    assert_eq!(st.held[e.held_pos as usize], k);
                }
                let f = self.facets_of(&st, k);
                let l = &st.lru[e.class as usize];
                for seg in 0..2 {
                    assert_eq!(l.host[seg].contains(&(e.tick, k)), f.host_seg as usize == seg + 1, "host candidate {k:?}");
                }
                for (d, sets) in l.disk.iter().enumerate() {
                    for (seg, set) in sets.iter().enumerate() {
                        assert_eq!(set.contains(&(e.tick, k)), f.disk_seg as usize == seg + 1 && f.disk_dev as usize == d, "disk candidate {k:?}");
                    }
                }
                members += (f.host_seg > 0) as usize + (f.disk_seg > 0) as usize;
                assert_eq!(st.wb.contains(&(e.tick, k)), f.wb, "write-back candidate {k:?}");
                wb += f.wb as usize;
                assert_eq!(e.soft_until != 0, st.soft.contains(&(e.soft_until, k)));
                soft += (e.soft_until != 0) as usize;
                for (i, flag) in [f.filling, f.pinned, f.protected].into_iter().enumerate() {
                    counts[e.class as usize][i] += flag as u32;
                }
                protected[e.class as usize] += f.protected as u32;
                let cs = &self.slots.classes[e.class as usize];
                if let Some(h) = e.host {
                    assert!(host_slots[e.class as usize].insert(h.slot), "host slot {} used twice", h.slot);
                    assert_eq!(h.generation, cs.host.generation(h.slot), "a slot in use keeps its generation");
                }
                if let Some(d) = e.disk {
                    assert!(disk_slots[e.class as usize][d.dev_idx as usize].insert(d.slot), "disk slot used twice");
                    assert_eq!(d.generation, cs.disks[d.dev_idx as usize].slots.generation(d.slot));
                }
                for x in e.extra.iter().flat_map(|x| &x.deferred) {
                    let fresh = match x.disk {
                        None => host_slots[x.class as usize].insert(x.slot),
                        Some(i) => disk_slots[x.class as usize][i as usize].insert(x.slot),
                    };
                    assert!(fresh, "deferred slot used twice");
                }
                let stale = e.extra.as_ref().map_or(&[][..], |x| &x.stale[..]);
                for x in stale {
                    if let Stale::Fill { class, slot, generation, .. } = *x {
                        assert!(host_slots[class as usize].insert(slot), "stale fill slot used twice");
                        assert_eq!(generation, self.slots.classes[class as usize].host.generation(slot), "a stale fill's slot is not reallocated");
                    }
                }
                let stale_pins: u32 = stale.iter().map(Stale::pins).sum();
                assert_eq!(e.pins, e.pinners().len() as u32 + e.promoting as u32 + e.writing as u32 + stale_pins, "pin count of {k:?}");
                for &(sid, id) in e.pinners() {
                    *pinned_seen.entry((k, sid, id)).or_default() += 1;
                }
                if e.promoting {
                    assert!(is_daemon(e.fill));
                    assert!(e.disk.is_some());
                    assert!(e.host.is_some_and(|h| !h.ready), "a promotion keeps its host slot");
                }
                if e.writing {
                    assert!(e.disk.is_none_or(|d| !d.ready));
                }
                if e.host_ready() {
                    assert_eq!(e.fill, NO_FILL);
                }
                if !e.live() {
                    assert!(e.pins > 0 || e.fill != NO_FILL || e.has_stale(), "dead entry {k:?} kept without pins or writers");
                }
                if let Some(x) = &e.extra {
                    assert!(!(x.pinners.is_empty() && x.deferred.is_empty() && x.stale.is_empty()));
                    assert!(e.pins > 0 || x.deferred.is_empty(), "deferred slots outlive pins");
                }
                all.insert(k, (e.parent, e.live()));
            }
            let total: usize = st.lru.iter().map(|l| l.host.iter().map(BTreeSet::len).sum::<usize>() + l.disk.iter().flatten().map(BTreeSet::len).sum::<usize>()).sum();
            assert_eq!(total, members, "stale eviction candidates");
            assert_eq!(st.wb.len(), wb);
            assert_eq!(st.soft.len(), soft);
            for (c, l) in st.lru.iter().enumerate() {
                assert_eq!([l.filling, l.pinned, l.protected], counts[c]);
                let tiers = std::iter::once(Tier::Host).chain((0..l.disk.len()).map(|d| Tier::Disk(d as u8)));
                for tier in tiers {
                    let sets = match tier {
                        Tier::Host => &l.host,
                        Tier::Disk(d) => &l.disk[d as usize],
                    };
                    let expect = match (sets[0].first(), sets[1].first()) {
                        (Some(&(t, _)), _) => t,
                        (None, Some(&(t, _))) => PROTECTED_HINT | t,
                        (None, None) => EMPTY,
                    };
                    assert_eq!(self.shards[s].hints[self.hint_index(c as u16, tier)].load(Ordering::Relaxed), expect, "eviction hint");
                }
            }
            for (&p, k) in &st.kids {
                assert_eq!(p.shard() as usize, s);
                kids_all.insert(p, (k.live, k.keys()));
            }
            assert!(st.flips.len() as u64 <= st.seq);
        }
        assert_eq!(lease_pins, pinned_seen, "lease pins match entry pinners");
        for (&k, &(p, _)) in &all {
            if p != BlockKey::NONE {
                assert!(kids_all.get(&p).is_some_and(|x| x.1.contains(&k)), "{k:?} missing from its parent's children");
            }
        }
        for (p, (live, list)) in &kids_all {
            assert!(!list.is_empty());
            let mut uniq = HashSet::new();
            let mut n = 0;
            for c in list {
                assert!(uniq.insert(*c), "child listed twice");
                let (cp, clive) = all.get(c).expect("listed child exists");
                assert_eq!(cp, p);
                n += *clive as u32;
            }
            assert_eq!(*live, n, "live children of {p:?}");
        }
        for q in self.quarantine.lock().iter() {
            assert!(host_slots[q.class as usize].insert(q.slot), "quarantined slot in use");
        }
        for (c, cs) in self.slots.classes.iter().enumerate() {
            let retired = self.classes[c].retired.load(Ordering::Relaxed) as usize;
            let quarantined = self.quarantine.lock().iter().filter(|q| q.class as usize == c).count();
            assert_eq!(self.classes[c].quarantined.load(Ordering::Relaxed) as usize, quarantined);
            assert_eq!(cs.host.used() as usize, host_slots[c].len() + retired, "host slots leaked or shared");
            for (d, ds) in cs.disks.iter().enumerate() {
                assert_eq!(ds.slots.used() as usize, disk_slots[c][d].len(), "disk slots leaked or shared");
            }
            assert_eq!(self.classes[c].protected.load(Ordering::Relaxed), protected[c]);
        }
    }

    /// Held blocks whose parent is not held.
    fn orphans(&self) -> Vec<BlockKey> {
        let mut held = HashMap::new();
        for s in 0..NSHARDS {
            let st = self.lock(s);
            for &k in &st.held {
                held.insert(k, st.entries[&k].parent);
            }
        }
        held.iter().filter(|(_, p)| **p != BlockKey::NONE && !held.contains_key(*p)).map(|(k, _)| *k).collect()
    }

    fn total_pins(&self) -> u64 {
        (0..NSHARDS).map(|s| self.lock(s).entries.values().map(|e| e.pins as u64).sum::<u64>()).sum()
    }
}

/// A directory consumer's view: per shard, the sequence reached and the
/// held keys, built only from flips.
struct Directory {
    shards: Vec<(u64, HashSet<BlockKey>)>,
}

impl Directory {
    fn new() -> Self {
        Directory { shards: (0..NSHARDS).map(|_| (0, HashSet::new())).collect() }
    }

    /// Applies new flips, checking that each one changes the holding state.
    fn pull(&mut self, idx: &dyn BlockIndex) {
        for s in 0..NSHARDS {
            let mut out = Vec::new();
            let b = idx.take_flips(s as u16, usize::MAX, &mut out);
            assert!(!b.overflowed);
            let (seq, set) = &mut self.shards[s];
            for f in &out {
                assert_eq!(f.key.shard() as usize, s);
                assert_eq!(f.seq, *seq + 1, "flip sequence has no gaps");
                *seq = f.seq;
                if f.present {
                    assert!(set.insert(f.key), "present flip for a held key");
                } else {
                    assert!(set.remove(&f.key), "absent flip for a key not held");
                }
            }
            assert_eq!(b.seq, *seq);
        }
    }

    fn matches_snapshots(&self, idx: &dyn BlockIndex) {
        for s in 0..NSHARDS {
            let snap = idx.shard_snapshot(s as u16);
            assert_eq!(snap.seq, self.shards[s].0);
            assert_eq!(snap.keys.iter().copied().collect::<HashSet<_>>(), self.shards[s].1, "directory of shard {s}");
        }
    }
}

// ---- targeted tests ------------------------------------------------------

#[test]
fn spread_keys_meet_the_contract_too() {
    // The conformance keys all live in shard 0, so leaf-first eviction is
    // repeated here with a chain whose blocks live in different shards.
    let idx = ShardedIndex::new(cfg(8, &[]));
    let a = spread_chain(6, 0);
    store_prefix(&idx, SessionId(1), 1, &a, 0);
    let b = spread_chain(4, 100);
    store_prefix(&idx, SessionId(1), 2, &b, 1);
    assert_eq!(idx.held_prefix(&keys_of(&a)), 4, "chain A lost its two tail blocks, never its head");
    assert_eq!(idx.held_prefix(&keys_of(&b)), 4);
    assert_eq!(idx.stats().evicted_last_copies, 2);
    assert!(idx.orphans().is_empty());
    idx.check();
}

#[test]
fn damage_reclaims_a_subtree_spread_over_shards() {
    let idx = ShardedIndex::new(cfg(16, &[]));
    let a = spread_chain(5, 0);
    store_prefix(&idx, SessionId(1), 1, &a, 0);
    let branch: Vec<(BlockKey, BlockKey)> = (0..3).map(|i| (key(50 + i), if i == 0 { a[1].0 } else { key(50 + i - 1) })).collect();
    store_prefix(&idx, SessionId(1), 2, &branch, 0);
    idx.acquire(SessionId(2), LeaseId(1), &keys_of(&branch), 1000, 0).unwrap();
    let mut dir = Directory::new();
    dir.pull(&idx);
    let removed = idx.drop_copy(a[1].0, CopyTier::Host, 1);
    assert_eq!(removed, 1 + 3 + 3, "the block, the rest of chain A and the branch");
    assert_eq!(idx.held_prefix(&keys_of(&a)), 1);
    assert!(idx.scan(&keys_of(&branch)).is_empty());
    assert_eq!(idx.stats().subtree_reclaimed, 6);
    dir.pull(&idx);
    dir.matches_snapshots(&idx);
    let g = idx.lease(SessionId(2), LeaseId(1), 1).unwrap();
    assert_eq!((g.ready.len(), g.pending), (0, 0), "the lease on the branch is cut");
    assert_eq!(idx.stats().classes[0].host_used, 1 + 3, "pinned branch slots stay allocated");
    idx.check();
    idx.release(SessionId(2), LeaseId(1), 0, 1).unwrap();
    assert_eq!(idx.stats().classes[0].host_used, 1);
    idx.check();
}

#[test]
fn filling_children_keep_their_parent() {
    let idx = ShardedIndex::new(cfg(4, &[]));
    let a = spread_chain(2, 0);
    store_prefix(&idx, SessionId(1), 1, &a, 0);
    // A third block is being written below the chain; storing elsewhere
    // must not evict its parent, which would orphan it on publish.
    let child = [(key(2), a[1].0)];
    idx.reserve(SessionId(1), ReservationId(2), C, &child, None, 1000, 1).unwrap();
    let r = idx.reserve(SessionId(1), ReservationId(3), C, &spread_chain(2, 10), None, 1000, 2).unwrap();
    assert_eq!(r.iter().filter(|s| matches!(s, ReserveSlot::Full)).count(), 1, "only one slot was free");
    assert_eq!(idx.held_prefix(&keys_of(&a)), 2);
    let t = idx.take_reservation(SessionId(1), ReservationId(2), 3).unwrap();
    idx.publish(t, &[true], 3);
    assert!(idx.orphans().is_empty());
    idx.check();
}

#[test]
fn protected_segment_is_bounded_and_evicted_last() {
    let mut c = cfg(10, &[]);
    c.protected_fraction = 0.2;
    let idx = ShardedIndex::new(c);
    let blocks: Vec<_> = (0..10).map(|i| (key(i), BlockKey::NONE)).collect();
    for (i, b) in blocks.iter().enumerate() {
        store_prefix(&idx, SessionId(1), i as u64, &[*b], i as u64);
    }
    for b in &blocks[..6] {
        idx.touch(&[b.0], 20);
        idx.touch(&[b.0], 21);
    }
    assert_eq!(idx.stats().classes[0].host_protected, 2, "budget is 20% of 10 slots");
    idx.check();
    // The two protected blocks outlive every probation block.
    for i in 0..8 {
        store_prefix(&idx, SessionId(1), 100 + i, &[(key(1000 + i as u128), BlockKey::NONE)], 30 + i);
    }
    let survivors: Vec<_> = blocks.iter().filter(|b| idx.held_prefix(&[b.0]) == 1).collect();
    assert_eq!(survivors.len(), 2);
    assert_eq!(idx.stats().classes[0].host_protected, 2);
    idx.check();
}

#[test]
fn writeback_offers_newer_candidates_past_rejected_old_ones() {
    let idx = ShardedIndex::new(cfg(3000, &[(0, 100, 1)]));
    for i in 0..2000u64 {
        store_prefix(&idx, SessionId(1), i, &[(key(i as u128), BlockKey::NONE)], 0);
    }
    let hot = key(5000);
    store_prefix(&idx, SessionId(1), 9999, &[(hot, BlockKey::NONE)], 0);
    idx.touch(&[hot], 1);
    let mut taken = Vec::new();
    let mut calls = 0;
    while taken.is_empty() && calls < 3 {
        let mut offered = 0;
        taken = idx.take_writebacks(
            1,
            &mut |c| {
                offered += 1;
                c.hits >= 1
            },
            2,
        );
        assert!(offered <= 1024, "a call examines a bounded number of candidates");
        calls += 1;
    }
    assert_eq!(taken.iter().map(|w| w.key).collect::<Vec<_>>(), vec![hot]);
    assert_eq!(calls, 2);
    idx.finish_writeback(&taken[0], true, 3);
    idx.check();
}

#[test]
fn dead_entries_are_reused_and_old_leases_stay_cut() {
    let idx = ShardedIndex::new(cfg(8, &[]));
    let k = key(1);
    let slot = idx.begin_fills(C, &[(k, BlockKey::NONE)], None, 0).unwrap()[0].unwrap();
    let g = idx.acquire(SessionId(2), LeaseId(1), &[k], 1000, 0).unwrap();
    assert_eq!(g.pending, 1);
    let out = idx.finish_fill(k, slot, BlockKey::NONE, false, 1);
    assert_eq!(out.waiters, vec![(SessionId(2), LeaseId(1))]);
    let r = idx.reserve(SessionId(1), ReservationId(1), C, &[(k, BlockKey::NONE)], None, 1000, 2).unwrap();
    assert!(matches!(r[0], ReserveSlot::Reserved(_)), "a dead block can be stored again while a reader holds its old pin");
    let t = idx.take_reservation(SessionId(1), ReservationId(1), 2).unwrap();
    assert_eq!(idx.publish(t, &[true], 2).published, vec![k]);
    let g = idx.lease(SessionId(2), LeaseId(1), 3).unwrap();
    assert_eq!((g.ready.len(), g.pending), (0, 0), "the lease cut by the failed fill stays cut");
    assert_eq!(idx.stats().classes[0].host_used, 2, "the failed fill's slot waits for the reader");
    idx.check();
    idx.release(SessionId(2), LeaseId(1), 0, 3).unwrap();
    assert_eq!(idx.stats().classes[0].host_used, 1);
    idx.check();
}

#[test]
fn dropping_a_disk_copy_during_writeback_keeps_pins_balanced() {
    let idx = ShardedIndex::new(cfg(8, &[(0, 8, 1)]));
    let k = key(1);
    store_prefix(&idx, SessionId(1), 1, &[(k, BlockKey::NONE)], 0);
    let wb = idx.take_writebacks(4, &mut |_| true, 1);
    assert_eq!(wb.len(), 1);
    assert_eq!(idx.drop_copy(k, CopyTier::Disk, 2), 0, "the host copy keeps the block");
    assert!(idx.take_writebacks(4, &mut |_| true, 2).is_empty(), "not offered again while its write-back runs");
    idx.finish_writeback(&wb[0], true, 3);
    assert_eq!(idx.total_pins(), 0);
    let s = idx.stats();
    assert_eq!((s.classes[0].disk_used, s.classes[0].host_pinned), (0, 0));
    idx.check();
}

#[test]
fn flip_overflow_is_reported_once() {
    let mut c = cfg(16, &[]);
    c.flip_backlog = 4;
    let idx = ShardedIndex::new(c);
    conformance::store(&idx, SessionId(1), 1, &conformance::chain(10, 0), 0);
    let mut out = Vec::new();
    let b = idx.take_flips(0, usize::MAX, &mut out);
    assert!(b.overflowed);
    assert_eq!(out.iter().map(|f| f.seq).collect::<Vec<_>>(), vec![7, 8, 9, 10]);
    assert_eq!(b.seq, 10);
    assert_eq!(idx.shard_snapshot(0).seq, 10, "a consumer resynchronizes from the snapshot");
    assert!(!idx.take_flips(0, usize::MAX, &mut out).overflowed);
}

#[test]
fn taking_no_flips_reports_the_position_before_buffered_ones() {
    let idx = ShardedIndex::new(cfg(16, &[]));
    conformance::store(&idx, SessionId(1), 1, &conformance::chain(2, 0), 0);
    let mut out = Vec::new();
    assert_eq!(idx.take_flips(0, 0, &mut out).seq, 0);
    assert_eq!(idx.take_flips(0, 1, &mut out).seq, 1);
    assert_eq!(idx.take_flips(0, 10, &mut out).seq, 2);
    assert_eq!(out.len(), 2);
}

#[test]
fn soft_pins_expire_at_eviction_time_too() {
    let idx = ShardedIndex::new(cfg(2, &[]));
    store_prefix(&idx, SessionId(1), 1, &[(key(1), BlockKey::NONE), (key(2), key(1))], 0);
    assert_eq!(idx.pin_prefix(&[key(1), key(2)], 100, 0), 2);
    let r = idx.reserve(SessionId(1), ReservationId(2), C, &[(key(3), BlockKey::NONE)], None, 1000, 50).unwrap();
    assert_eq!(r, vec![ReserveSlot::Full], "soft-pinned blocks are not evicted");
    idx.abort_reservation(SessionId(1), ReservationId(2)).unwrap();
    let r = idx.reserve(SessionId(1), ReservationId(3), C, &[(key(3), BlockKey::NONE)], None, 1000, 200).unwrap();
    assert!(matches!(r[0], ReserveSlot::Reserved(_)), "an expired soft pin no longer protects");
    assert_eq!(idx.tick(300).expired_soft_pins, 2, "pins reaped by eviction are reported by the next tick");
    idx.check();
}

#[test]
fn recovery_derives_chain_depths() {
    let idx = ShardedIndex::new(cfg(8, &[(0, 8, 1)]));
    let found = vec![
        RecoveredBlock { slot: 4, generation: 3, key: key(3), parent: key(2) },
        RecoveredBlock { slot: 1, generation: 5, key: key(1), parent: BlockKey::NONE },
        RecoveredBlock { slot: 2, generation: 1, key: key(2), parent: key(1) },
        RecoveredBlock { slot: 2, generation: 1, key: key(9), parent: BlockKey::NONE },
    ];
    let mut gens = vec![0; 8];
    gens[4] = 3;
    gens[1] = 5;
    gens[2] = 1;
    idx.recover(C, 0, found, gens).unwrap();
    assert_eq!(idx.held_prefix(&[key(1), key(2), key(3)]), 3);
    assert_eq!(idx.held_prefix(&[key(9)]), 0, "a second block claiming the same slot is ignored");
    let p = idx.begin_promotions(&[key(1), key(2), key(3)], None, 8, 0);
    for x in &p {
        assert!(idx.finish_promotion(x, true, 0).published);
    }
    let mut depths = Vec::new();
    idx.take_writebacks(8, &mut |c| {
        depths.push((c.key, c.depth));
        false
    }, 1);
    assert!(depths.is_empty(), "promoted blocks keep their disk copies");
    let s = idx.lock(key(3).shard() as usize);
    assert_eq!(s.entries[&key(3)].depth, 3);
    drop(s);
    idx.check();
}

#[test]
fn invalid_configurations_are_rejected() {
    let mut c = cfg(8, &[]);
    c.low_watermark = 0.95;
    assert!(ShardedIndex::try_new(c).is_err());
    let mut c = cfg(8, &[]);
    c.classes.push(c.classes[0].clone());
    assert!(ShardedIndex::try_new(c).is_err());
    let mut c = cfg(8, &[]);
    c.classes[0].host[1].first_slot = 5;
    assert!(ShardedIndex::try_new(c).is_err());
    let c = cfg(8, &[(0, 4, 1), (0, 4, 1)]);
    assert!(ShardedIndex::try_new(c).is_err());
}

// ---- random operation sequences -----------------------------------------

const CHAINS: usize = 6;
const LEN: usize = 8;

/// Chains form a small tree: chain `c` shares its first `c % 3` blocks with
/// chain 0.
fn tree_key(c: usize, i: usize) -> BlockKey {
    if i < c % 3 {
        key(i as u128 + 1)
    } else {
        key(((c << 8) | i) as u128 + 1)
    }
}

fn tree_blocks(c: usize, from: usize, len: usize) -> Vec<(BlockKey, BlockKey)> {
    (from..(from + len).min(LEN)).map(|i| (tree_key(c, i), if i == 0 { BlockKey::NONE } else { tree_key(c, i - 1) })).collect()
}

#[derive(Debug, Clone)]
enum Op {
    Store { c: usize, len: usize, sess: u64 },
    Reserve { c: usize, len: usize, sess: u64, ttl: u32 },
    Commit { pick: usize, mask: u8 },
    Abort { pick: usize },
    Fill { c: usize, from: usize, len: usize, fail: Option<usize> },
    StartFill { c: usize, from: usize, len: usize },
    FinishFill { pick: usize, ok: bool },
    Retire { pick: usize },
    StartPromote { c: usize, len: usize, max: usize },
    FinishPromote { pick: usize, ok: bool },
    StartWriteback { max: usize },
    FinishWriteback { pick: usize, ok: bool },
    Device { dev: u8, online: bool },
    Acquire { c: usize, len: usize, sess: u64, ttl: u32 },
    Release { pick: usize, from: u32 },
    Lease { pick: usize },
    Touch { c: usize, len: usize },
    Pin { c: usize, len: usize, ttl: u32 },
    Promote { c: usize, len: usize, max: usize, fail: Option<usize> },
    Writeback { max: usize, all: bool, fail: u16 },
    Drop { c: usize, i: usize, disk: bool },
    Tick { dt: u64 },
    Close { sess: u64 },
}

/// `full` adds operations whose legitimate use can leave a published block
/// without its parent (partial commits, out-of-order fills).
fn ops(full: bool) -> impl Strategy<Value = Vec<Op>> {
    let c = 0..CHAINS;
    let len = 1..=LEN;
    let sess = 1u64..4;
    let ttl = prop_oneof![Just(50u32), Just(500), Just(5000)];
    let mut arms: Vec<(u32, BoxedStrategy<Op>)> = vec![
        (6, (c.clone(), len.clone(), sess.clone()).prop_map(|(c, len, sess)| Op::Store { c, len, sess }).boxed()),
        (2, (c.clone(), 0..LEN, len.clone(), proptest::option::of(0..LEN)).prop_map(|(c, from, len, fail)| Op::Fill { c, from, len, fail }).boxed()),
        (4, (c.clone(), len.clone(), sess.clone(), ttl.clone()).prop_map(|(c, len, sess, ttl)| Op::Acquire { c, len, sess, ttl }).boxed()),
        (3, (0..8usize, 0..4u32).prop_map(|(pick, from)| Op::Release { pick, from }).boxed()),
        (1, (0..8usize).prop_map(|pick| Op::Lease { pick }).boxed()),
        (3, (c.clone(), len.clone()).prop_map(|(c, len)| Op::Touch { c, len }).boxed()),
        (1, (c.clone(), len.clone(), ttl.clone()).prop_map(|(c, len, ttl)| Op::Pin { c, len, ttl }).boxed()),
        (2, (c.clone(), len.clone(), 1..4usize, proptest::option::of(0..4usize)).prop_map(|(c, len, max, fail)| Op::Promote { c, len, max, fail }).boxed()),
        (2, (1..6usize, any::<bool>(), any::<u16>()).prop_map(|(max, all, fail)| Op::Writeback { max, all, fail: fail & 0x0101 }).boxed()),
        (1, (c.clone(), 0..LEN, any::<bool>()).prop_map(|(c, i, disk)| Op::Drop { c, i, disk }).boxed()),
        (2, (0u64..800).prop_map(|dt| Op::Tick { dt }).boxed()),
        (1, sess.clone().prop_map(|sess| Op::Close { sess }).boxed()),
        (1, (0..2u8, any::<bool>()).prop_map(|(dev, online)| Op::Device { dev, online }).boxed()),
        (1, (c.clone(), len.clone(), 1..4usize).prop_map(|(c, len, max)| Op::StartPromote { c, len, max }).boxed()),
        (1, (0..8usize, any::<bool>()).prop_map(|(pick, ok)| Op::FinishPromote { pick, ok }).boxed()),
        (1, (1..4usize).prop_map(|max| Op::StartWriteback { max }).boxed()),
        (1, (0..8usize, any::<bool>()).prop_map(|(pick, ok)| Op::FinishWriteback { pick, ok }).boxed()),
    ];
    if full {
        arms.extend([
            (3, (c.clone(), len.clone(), sess.clone(), ttl.clone()).prop_map(|(c, len, sess, ttl)| Op::Reserve { c, len, sess, ttl }).boxed()),
            (3, (0..8usize, any::<u8>()).prop_map(|(pick, mask)| Op::Commit { pick, mask }).boxed()),
            (1, (0..8usize).prop_map(|pick| Op::Abort { pick }).boxed()),
            (2, (c.clone(), 0..LEN, len.clone()).prop_map(|(c, from, len)| Op::StartFill { c, from, len }).boxed()),
            (2, (0..8usize, any::<bool>()).prop_map(|(pick, ok)| Op::FinishFill { pick, ok }).boxed()),
            (1, (0..8usize).prop_map(|pick| Op::Retire { pick }).boxed()),
        ]);
    }
    proptest::collection::vec(Union::new_weighted(arms), 1..80)
}

struct Run {
    idx: ShardedIndex,
    now: NowMs,
    next: u64,
    pending: Vec<(SessionId, ReservationId)>,
    fills: Vec<(BlockKey, BlockKey, SlotRef)>,
    promotions: Vec<Promotion>,
    writebacks: Vec<WriteBack>,
    leases: Vec<(SessionId, LeaseId)>,
    /// Latest generation handed out per (tier, device, slot).
    gens: HashMap<(u8, u8, u32), u32>,
    dir: Directory,
}

impl Run {
    fn new() -> Self {
        let mut c = cfg(12, &[(0, 10, 1), (1, 10, 2)]);
        c.protected_fraction = 0.3;
        Run {
            idx: ShardedIndex::new(c),
            now: 0,
            next: 1,
            pending: Vec::new(),
            fills: Vec::new(),
            promotions: Vec::new(),
            writebacks: Vec::new(),
            leases: Vec::new(),
            gens: HashMap::new(),
            dir: Directory::new(),
        }
    }

    fn id(&mut self) -> u64 {
        self.next += 1;
        self.next
    }

    /// Generations of a slot strictly increase with every hand-out.
    fn handed_out(&mut self, tier: u8, dev: u8, r: SlotRef) {
        if let Some(prev) = self.gens.insert((tier, dev, r.slot), r.generation) {
            assert!(r.generation > prev, "generation of slot {} went from {prev} to {}", r.slot, r.generation);
        }
    }

    fn chain_keys(c: usize, len: usize) -> Vec<BlockKey> {
        keys_of(&tree_blocks(c, 0, len))
    }

    fn apply(&mut self, op: &Op) {
        let now = self.now;
        let numa = Some((self.next % 2) as u16);
        match *op {
            Op::Store { c, len, sess } => {
                let rid = self.id();
                for r in store_prefix(&self.idx, SessionId(sess), rid, &tree_blocks(c, 0, len), now) {
                    self.handed_out(0, 0, r);
                }
            }
            Op::Reserve { c, len, sess, ttl } => {
                let rid = self.id();
                let r = self.idx.reserve(SessionId(sess), ReservationId(rid), C, &tree_blocks(c, 0, len), numa, ttl, now).unwrap();
                for s in r {
                    if let ReserveSlot::Reserved(r) = s {
                        self.handed_out(0, 0, r);
                    }
                }
                self.pending.push((SessionId(sess), ReservationId(rid)));
            }
            Op::Commit { pick, mask } => {
                if self.pending.is_empty() {
                    return;
                }
                let (sess, rid) = self.pending.remove(pick % self.pending.len());
                match self.idx.take_reservation(sess, rid, now) {
                    Ok(t) => {
                        let ok: Vec<bool> = (0..t.items.len()).map(|i| mask >> (i % 8) & 1 == 1).collect();
                        self.idx.publish(t, &ok, now);
                    }
                    Err(e) => assert!(matches!(e, IndexError::Gone | IndexError::Expired)),
                }
            }
            Op::Abort { pick } => {
                if self.pending.is_empty() {
                    return;
                }
                let (sess, rid) = self.pending.remove(pick % self.pending.len());
                let r = self.idx.abort_reservation(sess, rid);
                assert!(matches!(r, Ok(()) | Err(IndexError::Gone)));
            }
            Op::Fill { c, from, len, fail } => {
                let blocks = tree_blocks(c, from, len);
                if blocks.is_empty() || self.idx.held_prefix(&Self::chain_keys(c, from)) < from {
                    return;
                }
                let slots = self.idx.begin_fills(C, &blocks, numa, now).unwrap();
                let mut broken = false;
                for (i, (s, b)) in slots.iter().zip(&blocks).enumerate() {
                    match s {
                        Some(r) => {
                            self.handed_out(0, 0, *r);
                            let ok = !broken && fail != Some(i);
                            broken |= !ok;
                            self.idx.finish_fill(b.0, *r, b.1, ok, now);
                        }
                        None => broken |= self.idx.held_prefix(&[b.0]) == 0,
                    }
                }
            }
            Op::StartFill { c, from, len } => {
                let blocks = tree_blocks(c, from, len);
                let slots = self.idx.begin_fills(C, &blocks, numa, now).unwrap();
                for (s, b) in slots.iter().zip(&blocks) {
                    if let Some(r) = s {
                        self.handed_out(0, 0, *r);
                        self.fills.push((b.0, b.1, *r));
                    }
                }
            }
            Op::FinishFill { pick, ok } => {
                if self.fills.is_empty() {
                    return;
                }
                let (k, p, r) = self.fills.remove(pick % self.fills.len());
                self.idx.finish_fill(k, r, p, ok, now);
            }
            Op::Retire { pick } => {
                if self.fills.is_empty() {
                    return;
                }
                let (k, _, r) = self.fills.remove(pick % self.fills.len());
                assert!(!self.idx.retire_fill(k, r, now).published);
                assert!(self.idx.scan(&[k]).is_empty() || self.idx.held_prefix(&[k]) == 1, "a retired fill is never readable");
            }
            Op::Device { dev, online } => {
                self.idx.set_device_online(C, dev, online, now).unwrap();
                if !online {
                    let keys: Vec<BlockKey> = (0..CHAINS).flat_map(|c| Self::chain_keys(c, LEN)).collect();
                    for k in keys {
                        assert!(!self.idx.scan(&[k]).contains(&Presence::Disk { dev }), "{k:?} still reported on offline device {dev}");
                    }
                }
            }
            Op::Acquire { c, len, sess, ttl } => {
                let lid = self.id();
                let keys = Self::chain_keys(c, len);
                let g = self.idx.acquire(SessionId(sess), LeaseId(lid), &keys, ttl, now).unwrap();
                self.check_grant(&keys, &g);
                if g.pinned() > 0 {
                    self.leases.push((SessionId(sess), LeaseId(lid)));
                }
            }
            Op::Release { pick, from } => {
                if self.leases.is_empty() {
                    return;
                }
                let i = pick % self.leases.len();
                let (sess, lid) = self.leases[i];
                match self.idx.release(sess, lid, from, now) {
                    Ok(()) | Err(IndexError::Expired) if from > 0 => {}
                    Ok(()) | Err(IndexError::Expired) | Err(IndexError::Gone) => {
                        self.leases.remove(i);
                    }
                    Err(e) => panic!("release: {e}"),
                }
            }
            Op::Lease { pick } => {
                if self.leases.is_empty() {
                    return;
                }
                let i = pick % self.leases.len();
                let (sess, lid) = self.leases[i];
                if let Err(e) = self.idx.lease(sess, lid, now) {
                    assert!(matches!(e, IndexError::Expired));
                }
            }
            Op::Touch { c, len } => self.idx.touch(&Self::chain_keys(c, len), now),
            Op::Pin { c, len, ttl } => {
                self.idx.pin_prefix(&Self::chain_keys(c, len), ttl, now);
            }
            Op::Promote { c, len, max, fail } => {
                let keys = Self::chain_keys(c, len);
                let p = self.idx.begin_promotions(&keys, numa, max, now);
                for (j, pr) in p.iter().enumerate() {
                    self.handed_out(0, 0, pr.host);
                    self.idx.finish_promotion(pr, fail != Some(j), now);
                }
            }
            Op::Writeback { max, all, fail } => {
                let wb = self.idx.take_writebacks(max, &mut |c| all || c.hits >= 1, now);
                for (j, w) in wb.iter().enumerate() {
                    self.handed_out(1, w.dev, w.disk);
                    self.idx.finish_writeback(w, fail >> (j % 16) & 1 == 0, now);
                }
            }
            Op::Drop { c, i, disk } => {
                self.idx.drop_copy(tree_key(c, i), if disk { CopyTier::Disk } else { CopyTier::Host }, now);
            }
            Op::Tick { dt } => {
                self.now += dt;
                let r = self.idx.tick(self.now);
                self.leases.retain(|l| !r.expired_leases.contains(l));
            }
            Op::StartPromote { c, len, max } => {
                let p = self.idx.begin_promotions(&Self::chain_keys(c, len), numa, max, now);
                for pr in p {
                    self.handed_out(0, 0, pr.host);
                    self.promotions.push(pr);
                }
            }
            Op::FinishPromote { pick, ok } => {
                if self.promotions.is_empty() {
                    return;
                }
                let pr = self.promotions.remove(pick % self.promotions.len());
                self.idx.finish_promotion(&pr, ok, now);
            }
            Op::StartWriteback { max } => {
                for w in self.idx.take_writebacks(max, &mut |_| true, now) {
                    self.handed_out(1, w.dev, w.disk);
                    self.writebacks.push(w);
                }
            }
            Op::FinishWriteback { pick, ok } => {
                if self.writebacks.is_empty() {
                    return;
                }
                let w = self.writebacks.remove(pick % self.writebacks.len());
                self.idx.finish_writeback(&w, ok, now);
            }
            Op::Close { sess } => {
                self.idx.close_session(SessionId(sess), now);
                self.leases.retain(|l| l.0 != SessionId(sess));
                self.pending.retain(|r| r.0 != SessionId(sess));
            }
        }
    }

    /// A grant's ready slots are what a scan reports right after it.
    fn check_grant(&self, keys: &[BlockKey], g: &LeaseGrant) {
        let scan = self.idx.scan(keys);
        for (i, r) in g.ready.iter().enumerate() {
            assert_eq!(scan[i], Presence::HostReady(*r));
        }
        assert!(scan.len() >= g.pinned() as usize);
    }

    /// Ends everything in flight; afterwards no pin may remain.
    fn wind_down(&mut self) {
        let now = self.now;
        for (sess, lid) in std::mem::take(&mut self.leases) {
            let _ = self.idx.release(sess, lid, 0, now);
        }
        for (sess, rid) in std::mem::take(&mut self.pending) {
            let _ = self.idx.abort_reservation(sess, rid);
        }
        for (k, p, r) in std::mem::take(&mut self.fills) {
            self.idx.finish_fill(k, r, p, false, now);
        }
        for pr in std::mem::take(&mut self.promotions) {
            self.idx.finish_promotion(&pr, false, now);
        }
        for w in std::mem::take(&mut self.writebacks) {
            self.idx.finish_writeback(&w, true, now);
        }
        for s in 1..4 {
            self.idx.close_session(SessionId(s), now);
        }
        self.idx.check();
        assert_eq!(self.idx.total_pins(), 0, "pins leaked");
        let st = self.idx.stats();
        assert_eq!((st.leases, st.reservations, st.classes[0].host_pinned, st.classes[0].host_filling), (0, 0, 0, 0));
    }
}

fn run_ops(ops: &[Op], orphan_free: bool) {
    let mut r = Run::new();
    for op in ops {
        r.apply(op);
        r.idx.check();
        r.dir.pull(&r.idx);
        r.dir.matches_snapshots(&r.idx);
        if orphan_free {
            assert!(r.idx.orphans().is_empty(), "orphans after {op:?}");
        }
    }
    r.wind_down();
    r.dir.pull(&r.idx);
    r.dir.matches_snapshots(&r.idx);
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 128, failure_persistence: None, ..ProptestConfig::default() })]

    #[test]
    fn random_operations_keep_every_invariant(ops in ops(true)) {
        run_ops(&ops, false);
    }

    #[test]
    fn chain_respecting_operations_never_orphan_a_block(ops in ops(false)) {
        run_ops(&ops, true);
    }
}

// ---- concurrency ---------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn worker(idx: &ShardedIndex, t: u64, iters: usize, clock: &AtomicU64, chains: usize) {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (t + 1).wrapping_mul(0x2545_f491_4f6c_dd1d));
    let sess = SessionId(t + 1);
    let mut id = t << 40;
    let chain = |c: u64, len: usize| spread_chain(len, c as u128 * 1000);
    for _ in 0..iters {
        let now = clock.fetch_add(1, Ordering::Relaxed);
        id += 1;
        let c = rng.below(chains as u64);
        let len = 1 + rng.below(16) as usize;
        let blocks = chain(c, len);
        let keys = keys_of(&blocks);
        let numa = Some((t % 2) as u16);
        match rng.below(20) {
            0..=5 => {
                store_prefix(idx, sess, id, &blocks, now);
            }
            6..=9 => {
                let g = idx.acquire(sess, LeaseId(id), &keys, 50, now).unwrap();
                if g.pinned() > 0 {
                    let _ = idx.lease(sess, LeaseId(id), now);
                    if rng.below(2) == 0 {
                        let _ = idx.release(sess, LeaseId(id), 1 + rng.below(4) as u32, now);
                    }
                    if rng.below(8) != 0 {
                        let _ = idx.release(sess, LeaseId(id), 0, now);
                    }
                }
            }
            10..=11 => idx.touch(&keys, now),
            12 => {
                for p in idx.begin_promotions(&keys, numa, 4, now) {
                    idx.finish_promotion(&p, rng.below(10) != 0, now);
                }
            }
            13..=14 => {
                for w in idx.take_writebacks(4, &mut |_| true, now) {
                    idx.finish_writeback(&w, rng.below(10) != 0, now);
                }
            }
            15 => {
                let from = rng.below(len as u64) as usize;
                let run = &blocks[from..];
                if let Ok(slots) = idx.begin_fills(C, run, numa, now) {
                    for (s, b) in slots.iter().zip(run) {
                        if let Some(s) = s {
                            idx.finish_fill(b.0, *s, b.1, rng.below(10) != 0, now);
                        }
                    }
                }
            }
            16 => {
                idx.pin_prefix(&keys[..1], 20, now);
            }
            17 => {
                if rng.below(4) == 0 {
                    let tier = if rng.below(2) == 0 { CopyTier::Host } else { CopyTier::Disk };
                    idx.drop_copy(keys[rng.below(len as u64) as usize], tier, now);
                }
            }
            18 => {
                let r = idx.reserve(sess, ReservationId(id), C, &blocks, numa, 30, now).unwrap();
                if rng.below(2) == 0 && r.iter().any(|s| matches!(s, ReserveSlot::Reserved(_))) {
                    let _ = idx.abort_reservation(sess, ReservationId(id));
                }
            }
            _ => {
                idx.tick(now);
            }
        }
    }
}

#[test]
fn concurrent_operations_keep_the_index_consistent() {
    let idx = Arc::new(ShardedIndex::new(cfg(256, &[(0, 192, 1), (1, 192, 2)])));
    let clock = Arc::new(AtomicU64::new(1));
    let stop = Arc::new(AtomicBool::new(false));
    let consumer = {
        let (idx, stop) = (idx.clone(), stop.clone());
        std::thread::spawn(move || {
            let mut dir = Directory::new();
            while !stop.load(Ordering::Acquire) {
                dir.pull(&*idx);
            }
            dir.pull(&*idx);
            dir
        })
    };
    let threads: Vec<_> = (0..8)
        .map(|t| {
            let (idx, clock) = (idx.clone(), clock.clone());
            std::thread::spawn(move || worker(&idx, t, 3000, &clock, 24))
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
    stop.store(true, Ordering::Release);
    let dir = consumer.join().unwrap();
    dir.matches_snapshots(&*idx);
    idx.check();
    for t in 0..8 {
        idx.close_session(SessionId(t + 1), u64::MAX / 4);
    }
    idx.tick(u64::MAX / 2);
    idx.check();
    assert_eq!(idx.total_pins(), 0);
    let s = idx.stats();
    assert_eq!((s.leases, s.reservations, s.classes[0].host_pinned), (0, 0, 0));
    eprintln!("concurrent: held {} of {} entries, lock wait {} us", s.held, s.blocks, s.lock_wait_ns / 1000);
}

// ---- benchmarks (ignored) ------------------------------------------------

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Fills an index of `blocks` blocks (chains of 64) using `threads` writers.
fn populate(blocks: usize, threads: usize) -> (Arc<ShardedIndex>, Duration) {
    let host = blocks as u32 + 1024;
    let mut c = cfg(host, &[]);
    c.flip_backlog = 1 << 20;
    let idx = Arc::new(ShardedIndex::new(c));
    let chains = blocks / 64;
    let t0 = Instant::now();
    let hs: Vec<_> = (0..threads)
        .map(|t| {
            let idx = idx.clone();
            std::thread::spawn(move || {
                let mut c = t;
                while c < chains {
                    let blocks = spread_chain(64, c as u128 * 64);
                    conformance::store(&*idx, SessionId(t as u64 + 1), c as u64, &blocks, 0);
                    if c % 64 == t {
                        // Keep flip buffers from growing without bound.
                        let mut out = Vec::new();
                        for s in 0..SHARDS {
                            out.clear();
                            idx.take_flips(s, usize::MAX, &mut out);
                        }
                    }
                    c += threads;
                }
            })
        })
        .collect();
    for h in hs {
        h.join().unwrap();
    }
    (idx, t0.elapsed())
}

#[test]
#[ignore]
fn bench_shard_snapshot_10m() {
    let blocks = env_usize("KVPOOL_BENCH_BLOCKS", 10_000_000);
    let (idx, built) = populate(blocks, 16);
    let s = idx.stats();
    eprintln!("populated {} held blocks in {:.1} s", s.held, built.as_secs_f64());
    // `held` measures the locked section alone (lock, copy, unlock) on a
    // buffer prepared the way `shard_snapshot` prepares it; `call` is the
    // whole call including that preparation.
    let (mut held, mut call) = (Vec::new(), Vec::new());
    for round in 0..3 {
        for sh in 0..NSHARDS {
            let n = idx.shards[sh].held_count.load(Ordering::Relaxed);
            let mut buf = vec![BlockKey::NONE; n + n / 16 + 64];
            let t = Instant::now();
            idx.copy_held(sh, &mut buf);
            let h = t.elapsed();
            let t = Instant::now();
            let snap = idx.shard_snapshot(sh as u16);
            let c = t.elapsed();
            assert_eq!(snap.keys.len(), buf.len());
            if round > 0 {
                held.push(h);
                call.push(c);
            }
        }
    }
    held.sort();
    call.sort();
    let max = *held.last().unwrap();
    eprintln!(
        "shard_snapshot (~{} keys/shard, idle): lock held p50 {:?} max {:?}; whole call p50 {:?} max {:?}",
        s.held / 64,
        held[held.len() / 2],
        max,
        call[call.len() / 2],
        call.last().unwrap()
    );

    // Under concurrent readers and writers the call also waits for the lock.
    let stop = Arc::new(AtomicBool::new(false));
    let load: Vec<_> = (0..8)
        .map(|t| {
            let (idx, stop) = (idx.clone(), stop.clone());
            std::thread::spawn(move || {
                let mut rng = Rng(t + 7);
                let mut n = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    let c = rng.below((blocks / 64) as u64);
                    let keys = keys_of(&spread_chain(32, c as u128 * 64));
                    let id = LeaseId(n);
                    if idx.acquire(SessionId(100 + t), id, &keys, 1000, 0).unwrap().pinned() > 0 {
                        idx.release(SessionId(100 + t), id, 0, 0).unwrap();
                    }
                    idx.touch(&keys, 0);
                    n += 1;
                }
                n
            })
        })
        .collect();
    let mut busy = Vec::new();
    for _ in 0..3 {
        for sh in 0..SHARDS {
            let t = Instant::now();
            idx.shard_snapshot(sh);
            busy.push(t.elapsed());
        }
    }
    stop.store(true, Ordering::Relaxed);
    let ops: u64 = load.into_iter().map(|h| h.join().unwrap()).sum();
    busy.sort();
    eprintln!("shard_snapshot under load ({} reader ops): p50 {:?}, max {:?}", ops, busy[busy.len() / 2], busy.last().unwrap());
    assert!(max < Duration::from_millis(1), "a shard snapshot holds its lock for under 1 ms");
}

#[test]
#[ignore]
fn bench_throughput() {
    let blocks = env_usize("KVPOOL_BENCH_BLOCKS", 1 << 20);
    let secs = env_usize("KVPOOL_BENCH_SECS", 2) as u64;
    let (idx, _) = populate(blocks, 16);
    let chains = blocks / 64;
    for threads in [1usize, 4, 16] {
        let wait0 = idx.stats().lock_wait_ns;
        let stop = Arc::new(AtomicBool::new(false));
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                let (idx, stop) = (idx.clone(), stop.clone());
                std::thread::spawn(move || {
                    let mut rng = Rng(t as u64 * 31 + 1);
                    let mut n = 0u64;
                    let sess = SessionId(1000 + t as u64);
                    while !stop.load(Ordering::Relaxed) {
                        let c = rng.below(chains as u64);
                        let keys = keys_of(&spread_chain(32, c as u128 * 64));
                        let id = LeaseId(n);
                        if idx.acquire(sess, id, &keys, 1000, 0).unwrap().pinned() > 0 {
                            idx.release(sess, id, 0, 0).unwrap();
                        }
                        n += 1;
                    }
                    n
                })
            })
            .collect();
        std::thread::sleep(Duration::from_secs(secs));
        stop.store(true, Ordering::Relaxed);
        let n: u64 = hs.into_iter().map(|h| h.join().unwrap()).sum();
        let wait = idx.stats().lock_wait_ns - wait0;
        eprintln!(
            "acquire+release of 32 keys, {threads:>2} threads: {:.0} pairs/s ({:.1} M keys/s), lock wait {:.1} ms",
            n as f64 / secs as f64,
            n as f64 * 32.0 / secs as f64 / 1e6,
            wait as f64 / 1e6
        );
    }
}

#[test]
fn a_fill_lost_to_a_concurrent_caller_scans_as_filling() {
    // Two callers race to begin fills of the same chains. Whatever one of
    // them did not get the other has taken, so right after its own call
    // returns every key of the chain scans as filling, never as absent,
    // even while the other caller is still between its passes.
    let idx = Arc::new(ShardedIndex::new(cfg(1 << 14, &[])));
    for round in 0..400u128 {
        let blocks = spread_chain(12, 1_000_000 + round * 100);
        let keys = keys_of(&blocks);
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let handles: Vec<_> = (0..2)
            .map(|_| {
                let (idx, blocks, keys, barrier) = (idx.clone(), blocks.clone(), keys.clone(), barrier.clone());
                std::thread::spawn(move || {
                    barrier.wait();
                    let got = idx.begin_fills(C, &blocks, None, 1).unwrap();
                    let seen = idx.scan(&keys);
                    (got, seen)
                })
            })
            .collect();
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        for (got, seen) in &results {
            assert_eq!(seen.len(), keys.len(), "round {round}: a key scanned absent: {seen:?} after {got:?}");
            assert!(seen.iter().all(|p| matches!(p, Presence::HostFilling)), "round {round}: {seen:?}");
        }
        let owned: usize = results.iter().map(|(got, _)| got.iter().filter(|s| s.is_some()).count()).sum();
        assert_eq!(owned, keys.len(), "round {round}: every key is filled by exactly one caller");
        for (i, k) in keys.iter().enumerate() {
            let slot = results.iter().find_map(|(got, _)| got[i]).expect("filled by one caller");
            idx.finish_fill(*k, slot, blocks[i].1, false, 2);
        }
    }
}
