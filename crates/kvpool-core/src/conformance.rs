//! Behavioural contract of [`BlockIndex`], runnable against any
//! implementation: `conformance::run_all(|cfg| Box::new(MyIndex::new(cfg)))`.
//! Package A runs it against the sharded index; this crate runs it against
//! [`crate::reference::ReferenceIndex`].

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use crate::index::*;
use crate::key::BlockKey;
use crate::types::{ClassId, LeaseId, ReservationId, SessionId};

pub type Factory<'a> = &'a dyn Fn(IndexConfig) -> Box<dyn BlockIndex>;

const C: ClassId = ClassId(0);
const S1: SessionId = SessionId(1);
const S2: SessionId = SessionId(2);

/// One class: `host` slots split evenly over NUMA 0 and 1, one disk device.
pub fn config(host: u32, disk: u32) -> IndexConfig {
    let half = host / 2;
    IndexConfig {
        classes: vec![ClassConfig {
            id: C,
            slot_bytes: 8192,
            data_bytes: 4096,
            host: vec![
                HostPartition { numa: 0, first_slot: 0, nslots: half },
                HostPartition { numa: 1, first_slot: half, nslots: host - half },
            ],
            disks: if disk > 0 { vec![DiskConfig { dev: 0, nslots: disk, weight: 1 }] } else { vec![] },
        }],
        ..IndexConfig::default()
    }
}

pub fn chain(n: u128, base: u128) -> Vec<(BlockKey, BlockKey)> {
    (0..n).map(|i| (BlockKey(base + i + 1), if i == 0 { BlockKey::NONE } else { BlockKey(base + i) })).collect()
}

fn keys(blocks: &[(BlockKey, BlockKey)]) -> Vec<BlockKey> {
    blocks.iter().map(|b| b.0).collect()
}

/// One class with `host` slots on NUMA 0 and two equally weighted devices
/// of `disk` slots each.
pub fn two_disk_config(host: u32, disk: u32) -> IndexConfig {
    let mut cfg = config(host, disk);
    cfg.classes[0].disks.push(DiskConfig { dev: 1, nslots: disk, weight: 1 });
    cfg
}

/// Stores `blocks` as `holder` and publishes them all.
pub fn store(idx: &dyn BlockIndex, holder: SessionId, rid: u64, blocks: &[(BlockKey, BlockKey)], now: NowMs) -> Vec<BlockKey> {
    let r = idx.reserve(holder, ReservationId(rid), C, blocks, None, 10_000, now).unwrap();
    assert!(r.iter().all(|s| matches!(s, ReserveSlot::Reserved(_) | ReserveSlot::Present)), "{r:?}");
    let t = idx.take_reservation(holder, ReservationId(rid), now).unwrap();
    let ok = vec![true; t.items.len()];
    idx.publish(t, &ok, now).published
}

fn all_flips(idx: &dyn BlockIndex) -> Vec<Flip> {
    let mut out = Vec::new();
    for s in 0..crate::key::SHARDS {
        idx.take_flips(s, usize::MAX, &mut out);
    }
    out.sort_by_key(|f| (f.key.shard(), f.seq));
    out
}

pub fn run_all(make: Factory<'_>) {
    leases_pin_ready_and_pending_blocks(make);
    leases_expire_and_ids_are_checked(make);
    reservations_publish_only_on_commit(make);
    flips_follow_holding_only(make);
    eviction_is_leaf_first(make);
    damaged_blocks_take_their_subtree(make);
    promotions_and_recovery(make);
    sessions_release_everything_on_close(make);
    soft_pins_and_watermarks(make);
    numa_preference(make);
    writeback_admission(make);
    publish_reports_waiters(make);
    retired_slots_are_never_reused(make);
    offline_devices_hold_and_receive_nothing(make);
    dead_entries_are_reused_with_their_pins(make);
    a_dropped_disk_copy_ends_its_write_back(make);
    flip_sequence_never_claims_buffered_flips(make);
}

pub fn leases_pin_ready_and_pending_blocks(make: Factory<'_>) {
    let idx = make(config(16, 0));
    let a = chain(2, 0);
    store(&*idx, S1, 1, &a, 0);
    let b = vec![(BlockKey(3), BlockKey(2)), (BlockKey(4), BlockKey(3))];
    let fills = idx.begin_fills(C, &b, None, 0).unwrap();
    assert!(fills.iter().all(Option::is_some));
    assert_eq!(idx.scan(&[BlockKey(1), BlockKey(2), BlockKey(3), BlockKey(9)]).len(), 3);
    assert!(matches!(idx.scan(&[BlockKey(3)])[0], Presence::HostFilling));

    let all = [BlockKey(1), BlockKey(2), BlockKey(3), BlockKey(4), BlockKey(5)];
    let g = idx.acquire(S2, LeaseId(1), &all, 1000, 0).unwrap();
    assert_eq!((g.ready.len(), g.pending), (2, 2), "absent keys end the lease, filling keys are pending");

    let out = idx.finish_fill(BlockKey(3), BlockKey(2), true, 1);
    assert!(out.published);
    assert_eq!(out.waiters, vec![(S2, LeaseId(1))]);
    assert_eq!(idx.lease(S2, LeaseId(1), 1).unwrap().ready.len(), 3);
    let out = idx.finish_fill(BlockKey(4), BlockKey(3), false, 1);
    assert!(!out.published);
    assert_eq!(out.waiters, vec![(S2, LeaseId(1))]);
    let g = idx.lease(S2, LeaseId(1), 1).unwrap();
    assert_eq!((g.ready.len(), g.pending), (3, 0), "a failed fill cuts the lease");
    assert_eq!(idx.held_prefix(&all), 3);

    idx.release(S2, LeaseId(1), 1, 2).unwrap();
    assert_eq!(idx.lease(S2, LeaseId(1), 2).unwrap().ready.len(), 1);
    idx.release(S2, LeaseId(1), 0, 2).unwrap();
    assert_eq!(idx.lease(S2, LeaseId(1), 2), Err(IndexError::Gone));
    assert_eq!(idx.release(S2, LeaseId(1), 0, 2), Err(IndexError::Gone));

    let empty = idx.acquire(S2, LeaseId(2), &[BlockKey(99)], 1000, 2).unwrap();
    assert_eq!((empty.ready.len(), empty.pending), (0, 0));
    assert_eq!(idx.lease(S2, LeaseId(2), 2), Err(IndexError::Gone), "an empty grant creates no lease");
}

pub fn leases_expire_and_ids_are_checked(make: Factory<'_>) {
    let idx = make(config(16, 0));
    store(&*idx, S1, 1, &chain(2, 0), 0);
    let k = [BlockKey(1), BlockKey(2)];
    idx.acquire(S2, LeaseId(1), &k, 100, 0).unwrap();
    assert_eq!(idx.acquire(S2, LeaseId(1), &k, 100, 0), Err(IndexError::Duplicate));
    assert!(matches!(idx.acquire(S2, LeaseId(9), &k, 0, 0), Err(IndexError::Invalid(_))));
    assert_eq!(idx.extend_lease(S2, LeaseId(1), 100, 50).unwrap(), 150);
    assert_eq!(idx.lease(S2, LeaseId(1), 150), Err(IndexError::Expired));
    assert_eq!(idx.release(S2, LeaseId(1), 0, 150), Err(IndexError::Expired), "the reader learns its data may be torn");
    assert_eq!(idx.lease(S2, LeaseId(1), 150), Err(IndexError::Gone));

    idx.acquire(S2, LeaseId(2), &k, 100, 200).unwrap();
    let r = idx.tick(300);
    assert_eq!(r.expired_leases, vec![(S2, LeaseId(2))]);
    assert_eq!(idx.release(S2, LeaseId(2), 0, 300), Err(IndexError::Gone));
    assert_eq!(idx.stats().leases, 0);
    let pinned: u32 = idx.stats().classes.iter().map(|c| c.host_pinned).sum();
    assert_eq!(pinned, 0, "expiry drops every pin");
}

pub fn reservations_publish_only_on_commit(make: Factory<'_>) {
    let idx = make(config(16, 0));
    let blocks = chain(3, 0);
    let r = idx.reserve(S1, ReservationId(1), C, &blocks, None, 1000, 0).unwrap();
    assert!(r.iter().all(|s| matches!(s, ReserveSlot::Reserved(_))));
    assert_eq!(idx.reserve(S1, ReservationId(1), C, &blocks, None, 1000, 0), Err(IndexError::Duplicate));
    let again = idx.reserve(S2, ReservationId(1), C, &blocks, None, 1000, 0).unwrap();
    assert!(again.iter().all(|s| *s == ReserveSlot::Present), "a block being stored is not stored twice");
    assert_eq!(idx.held_prefix(&keys(&blocks)), 0, "reserved blocks are invisible to readers");
    assert!(matches!(idx.reserve(S1, ReservationId(2), ClassId(7), &blocks, None, 1000, 0), Err(IndexError::UnknownClass(_))));

    let t = idx.take_reservation(S1, ReservationId(1), 0).unwrap();
    assert_eq!(t.items.len(), 3);
    idx.close_session(S1);
    let published = idx.publish(t, &[true, false, true], 1);
    assert_eq!(published.published, vec![BlockKey(1), BlockKey(3)], "a ticket survives its session closing");
    assert!(published.waiters.is_empty());
    assert_eq!(idx.held_prefix(&keys(&blocks)), 1);

    idx.reserve(S2, ReservationId(5), C, &chain(2, 100), None, 100, 0).unwrap();
    assert_eq!(idx.take_reservation(S2, ReservationId(5), 100).map(|_| ()), Err(IndexError::Expired));
    idx.reserve(S2, ReservationId(6), C, &chain(2, 200), None, 100, 0).unwrap();
    idx.abort_reservation(S2, ReservationId(6)).unwrap();
    assert_eq!(idx.abort_reservation(S2, ReservationId(6)), Err(IndexError::Gone));
    assert_eq!(idx.stats().classes[0].host_used, 2, "aborted and expired reservations free their slots");
}

pub fn flips_follow_holding_only(make: Factory<'_>) {
    let idx = make(config(4, 8));
    let notified = Arc::new(AtomicUsize::new(0));
    let n = notified.clone();
    idx.set_flip_notifier(Box::new(move |_| {
        n.fetch_add(1, Ordering::Relaxed);
    }));
    let blocks = chain(2, 0);
    store(&*idx, S1, 1, &blocks, 0);
    let f = all_flips(&*idx);
    assert_eq!(f.len(), 2);
    assert!(f.iter().all(|f| f.present));
    assert!(notified.load(Ordering::Relaxed) >= 1);
    let snap = idx.shard_snapshot(BlockKey(1).shard());
    assert!(snap.keys.contains(&BlockKey(1)));
    assert_eq!(snap.seq, f.iter().filter(|x| x.key.shard() == BlockKey(1).shard()).map(|x| x.seq).max().unwrap());

    // A disk copy and the loss of the host copy do not change holding.
    let wb = idx.take_writebacks(10, &mut |_| true, 1);
    assert_eq!(wb.len(), 2);
    for w in &wb {
        idx.finish_writeback(w.key, true, 1);
    }
    assert!(all_flips(&*idx).is_empty());
    store(&*idx, S1, 2, &chain(4, 100), 2);
    assert!(all_flips(&*idx).iter().all(|f| f.present), "host copies with disk copies were evicted silently");
    assert_eq!(idx.held_prefix(&keys(&blocks)), 2);
    assert!(matches!(idx.scan(&[BlockKey(1)])[0], Presence::Disk { dev: 0 }));
    assert_eq!(idx.drop_copy(BlockKey(2), CopyTier::Disk, 3), 1);
    let f = all_flips(&*idx);
    assert_eq!(f.len(), 1);
    assert!(!f[0].present && f[0].key == BlockKey(2));
}

pub fn eviction_is_leaf_first(make: Factory<'_>) {
    let idx = make(config(4, 0));
    store(&*idx, S1, 1, &chain(3, 0), 0);
    // Touch so the head is the oldest block; leaf-first must still keep it.
    idx.touch(&[BlockKey(3), BlockKey(2), BlockKey(1)], 1);
    store(&*idx, S1, 2, &chain(2, 100), 2);
    assert_eq!(idx.held_prefix(&[BlockKey(1), BlockKey(2), BlockKey(3)]), 2, "only the tail was evicted, although the head is older");
    assert_eq!(idx.held_prefix(&[BlockKey(101), BlockKey(102)]), 2);
    assert_eq!(idx.stats().evicted_last_copies, 1);
    let c = &idx.stats().classes[0];
    assert_eq!((c.evicted_host, c.evicted_disk), (Evictions { copies: 0, last_copies: 1 }, Evictions::default()));
}

pub fn damaged_blocks_take_their_subtree(make: Factory<'_>) {
    let idx = make(config(8, 0));
    let blocks = chain(3, 0);
    store(&*idx, S1, 1, &blocks, 0);
    all_flips(&*idx);
    idx.acquire(S2, LeaseId(1), &[BlockKey(1), BlockKey(2), BlockKey(3)], 1000, 0).unwrap();
    let removed = idx.drop_copy(BlockKey(2), CopyTier::Host, 1);
    assert_eq!(removed, 2, "block 2 and its child 3");
    assert_eq!(idx.held_prefix(&keys(&blocks)), 1);
    assert_eq!(idx.scan(&[BlockKey(3)]).len(), 0, "descendants are invisible at once");
    let f = all_flips(&*idx);
    assert_eq!(f.iter().filter(|f| !f.present).count(), 2);
    let g = idx.lease(S2, LeaseId(1), 1).unwrap();
    assert_eq!((g.ready.len(), g.pending), (1, 0), "the lease is cut at the damaged block");
    assert_eq!(idx.stats().classes[0].host_used, 3, "slots a reader may still be copying stay allocated");
    idx.release(S2, LeaseId(1), 0, 1).unwrap();
    assert_eq!(idx.stats().classes[0].host_used, 1);
}

pub fn promotions_and_recovery(make: Factory<'_>) {
    let idx = make(config(4, 8));
    let found = vec![
        RecoveredBlock { slot: 3, generation: 7, key: BlockKey(1), parent: BlockKey::NONE },
        RecoveredBlock { slot: 5, generation: 2, key: BlockKey(2), parent: BlockKey(1) },
    ];
    let mut gens = vec![0; 8];
    gens[3] = 7;
    gens[5] = 2;
    idx.recover(C, 0, found, gens).unwrap();
    assert_eq!(idx.held_prefix(&[BlockKey(1), BlockKey(2)]), 2);
    assert_eq!(idx.stats().classes[0].disk_used, 2);
    let p = idx.begin_promotions(&[BlockKey(1), BlockKey(2), BlockKey(3)], Some(1), 8, 0);
    assert_eq!(p.len(), 2);
    assert!(p.iter().all(|p| p.verify), "recovered copies are verified once");
    assert_eq!(p[0].disk, SlotRef { class: C, slot: 3, generation: 7 });
    assert!(idx.begin_promotions(&[BlockKey(1)], None, 8, 0).is_empty(), "no second promotion");
    let g = idx.acquire(S2, LeaseId(1), &[BlockKey(1), BlockKey(2)], 1000, 0).unwrap();
    assert_eq!(g.pending, 2);
    assert!(idx.finish_promotion(BlockKey(1), true, 1).published);
    let out = idx.finish_promotion(BlockKey(2), false, 1);
    assert_eq!(out.waiters, vec![(S2, LeaseId(1))]);
    assert_eq!(idx.held_prefix(&[BlockKey(1), BlockKey(2)]), 1, "a failed promotion drops the block");
    assert!(matches!(idx.scan(&[BlockKey(1)])[0], Presence::HostReady(_)));
    assert!(all_flips(&*idx).iter().any(|f| f.key == BlockKey(2) && !f.present));
}

pub fn sessions_release_everything_on_close(make: Factory<'_>) {
    let idx = make(config(8, 0));
    store(&*idx, S1, 1, &chain(2, 0), 0);
    idx.acquire(S2, LeaseId(1), &[BlockKey(1), BlockKey(2)], 1000, 0).unwrap();
    idx.reserve(S2, ReservationId(1), C, &chain(2, 50), None, 1000, 0).unwrap();
    idx.close_session(S2);
    let s = idx.stats();
    assert_eq!((s.leases, s.reservations, s.classes[0].host_pinned, s.classes[0].host_used), (0, 0, 0, 2));
}

pub fn soft_pins_and_watermarks(make: Factory<'_>) {
    let idx = make(config(10, 0));
    store(&*idx, S1, 1, &chain(1, 0), 0);
    assert_eq!(idx.pin_prefix(&[BlockKey(1), BlockKey(77)], 1000, 0), 1);
    for i in 0..9u64 {
        store(&*idx, S1, 10 + i, &chain(1, 100 + 10 * i as u128), 1 + i);
    }
    assert_eq!(idx.stats().classes[0].host_used, 10);
    let r = idx.tick(20);
    assert!(r.evicted_host >= 1, "above the high watermark eviction runs to the low one");
    assert_eq!(idx.held_prefix(&[BlockKey(1)]), 1, "soft-pinned blocks survive");
    assert!(idx.stats().classes[0].host_used <= 8);
    let r = idx.tick(2000);
    assert_eq!(r.expired_soft_pins, 1);
}

pub fn numa_preference(make: Factory<'_>) {
    let idx = make(config(8, 0));
    let r = idx.reserve(S1, ReservationId(1), C, &chain(2, 0), Some(1), 1000, 0).unwrap();
    for s in r {
        let ReserveSlot::Reserved(s) = s else { panic!() };
        assert!(s.slot >= 4, "NUMA 1 owns slots 4..8");
    }
    let r = idx.reserve(S1, ReservationId(2), C, &chain(5, 10), Some(0), 1000, 0).unwrap();
    assert!(r.iter().all(|s| matches!(s, ReserveSlot::Reserved(_))), "allocation falls back to other nodes");
    let numa = &idx.stats().classes[0].host_numa;
    assert!(numa.contains(&(0, 4, 4)) && numa.contains(&(1, 3, 4)), "{numa:?}");
}

pub fn writeback_admission(make: Factory<'_>) {
    let idx = make(config(8, 8));
    store(&*idx, S1, 1, &chain(3, 0), 0);
    idx.touch(&[BlockKey(2)], 1);
    let mut offered = Vec::new();
    let wb = idx.take_writebacks(
        10,
        &mut |c| {
            offered.push(c.key);
            c.hits >= 1
        },
        2,
    );
    assert_eq!(offered.len(), 3);
    assert_eq!(wb.iter().map(|w| w.key).collect::<Vec<_>>(), vec![BlockKey(2)]);
    assert_eq!(idx.stats().writeback_backlog, 2);
    let again = idx.take_writebacks(10, &mut |_| true, 3);
    assert_eq!(again.len(), 2, "rejected candidates are offered again");
    idx.finish_writeback(again[0].key, false, 4);
    assert_eq!(idx.stats().classes[0].disk_used, 2, "a failed write frees its disk slot");
}

pub fn publish_reports_waiters(make: Factory<'_>) {
    let idx = make(config(16, 0));
    let blocks = chain(3, 0);
    idx.reserve(S1, ReservationId(1), C, &blocks, None, 1000, 0).unwrap();
    let g = idx.acquire(S2, LeaseId(7), &keys(&blocks), 1000, 0).unwrap();
    assert_eq!((g.ready.len(), g.pending), (0, 3), "blocks being written are pending");
    let t = idx.take_reservation(S1, ReservationId(1), 0).unwrap();
    let out = idx.publish(t, &[true, true, false], 1);
    assert_eq!(out.published, vec![BlockKey(1), BlockKey(2)]);
    assert_eq!(out.waiters, vec![(S2, LeaseId(7))], "one entry per waiting lease");
    let g = idx.lease(S2, LeaseId(7), 1).unwrap();
    assert_eq!((g.ready.len(), g.pending), (2, 0), "published blocks are ready, the freed one cuts the lease");
}

pub fn retired_slots_are_never_reused(make: Factory<'_>) {
    let idx = make(config(4, 0));
    let blocks = chain(2, 0);
    let slots = idx.begin_fills(C, &blocks, None, 0).unwrap();
    let retired = slots[0].unwrap().slot;
    idx.acquire(S2, LeaseId(1), &keys(&blocks), 1000, 0).unwrap();
    let out = idx.retire_fill(BlockKey(1), 1);
    assert!(!out.published);
    assert_eq!(out.waiters, vec![(S2, LeaseId(1))]);
    let g = idx.lease(S2, LeaseId(1), 1).unwrap();
    assert_eq!((g.ready.len(), g.pending), (0, 0), "the lease is cut at the retired block");
    assert!(idx.scan(&[BlockKey(1)]).is_empty());
    assert_eq!(idx.retire_fill(BlockKey(1), 1), FillOutcome::default(), "only fills in progress retire");
    assert!(idx.finish_fill(BlockKey(2), BlockKey(1), true, 1).published);
    idx.release(S2, LeaseId(1), 0, 1).unwrap();
    let c = &idx.stats().classes[0];
    assert_eq!((c.retired_slots, c.host_used), (1, 2), "a retired slot stays allocated");
    // Churn through the remaining slots: the retired one never comes back.
    for i in 0..20u64 {
        let r = idx.reserve(S1, ReservationId(10 + i), C, &chain(3, 100 + 10 * i as u128), None, 1000, 2 + i).unwrap();
        for s in &r {
            if let ReserveSlot::Reserved(s) = s {
                assert_ne!(s.slot, retired);
            }
        }
        let t = idx.take_reservation(S1, ReservationId(10 + i), 2 + i).unwrap();
        let ok = vec![true; t.items.len()];
        idx.publish(t, &ok, 2 + i);
    }
    assert_eq!(idx.stats().classes[0].retired_slots, 1);
    let refill = idx.begin_fills(C, &chain(1, 0), None, 30).unwrap();
    assert!(refill[0].is_some_and(|s| s.slot != retired), "the key itself can be filled again");
}

pub fn offline_devices_hold_and_receive_nothing(make: Factory<'_>) {
    let idx = make(two_disk_config(16, 8));
    store(&*idx, S1, 1, &chain(2, 0), 0);
    store(&*idx, S1, 2, &chain(2, 100), 0);
    let wb = idx.take_writebacks(10, &mut |_| true, 1);
    assert_eq!(wb.len(), 4);
    for w in &wb {
        idx.finish_writeback(w.key, true, 1);
    }
    let dev_of = |k: BlockKey| wb.iter().find(|w| w.key == k).unwrap().dev;
    let d = dev_of(BlockKey(2));
    let kept = [BlockKey(1), BlockKey(101), BlockKey(102)].into_iter().find(|&k| dev_of(k) == d).expect("copies spread over both devices");
    assert_eq!(idx.drop_copy(BlockKey(2), CopyTier::Host, 2), 0);
    all_flips(&*idx);

    assert_eq!(idx.set_device_online(C, d, false, 3), Ok(1), "only the block whose last copy was there");
    assert_eq!(idx.set_device_online(C, d, false, 3), Ok(0));
    assert_eq!(idx.held_prefix(&[BlockKey(1), BlockKey(2)]), 1);
    let f = all_flips(&*idx);
    assert!(f.len() == 1 && f[0].key == BlockKey(2) && !f[0].present, "{f:?}");
    assert!(matches!(idx.scan(&[kept]).as_slice(), [Presence::HostReady(_)]), "a block with a host copy keeps it");
    let disks = idx.stats().classes[0].disks.clone();
    let off = disks.iter().find(|x| x.dev == d).unwrap();
    assert_eq!((off.online, off.used), (false, 0));
    assert!(matches!(idx.set_device_online(C, 9, false, 3), Err(IndexError::Invalid(_))));

    // The block that lost its disk copy is written back again, elsewhere.
    store(&*idx, S1, 3, &chain(3, 200), 4);
    let wb = idx.take_writebacks(10, &mut |_| true, 5);
    assert!(wb.iter().any(|w| w.key == kept));
    assert!(wb.len() == 4 && wb.iter().all(|w| w.dev != d), "{wb:?}");
    for w in &wb {
        idx.finish_writeback(w.key, true, 5);
    }
    idx.set_device_online(C, d, true, 6).unwrap();
    store(&*idx, S1, 4, &chain(2, 300), 6);
    let wb = idx.take_writebacks(10, &mut |_| true, 7);
    assert!(wb.iter().any(|w| w.dev == d), "back online, the device takes copies again");

    // With every device offline nothing is offered.
    let other = if d == 0 { 1 } else { 0 };
    idx.set_device_online(C, d, false, 8).unwrap();
    idx.set_device_online(C, other, false, 8).unwrap();
    store(&*idx, S1, 5, &chain(1, 400), 8);
    let mut offered = 0;
    assert!(idx.take_writebacks(10, &mut |_| { offered += 1; true }, 9).is_empty());
    assert_eq!(offered, 0);
}

pub fn dead_entries_are_reused_with_their_pins(make: Factory<'_>) {
    let idx = make(config(8, 0));
    let blocks = chain(2, 0);
    store(&*idx, S1, 1, &blocks, 0);
    idx.acquire(S2, LeaseId(1), &keys(&blocks), 1000, 0).unwrap();
    assert_eq!(idx.drop_copy(BlockKey(1), CopyTier::Host, 1), 2);
    // Both entries are dead but pinned; storing the keys again reuses them.
    assert_eq!(store(&*idx, S1, 2, &blocks, 2), keys(&blocks));
    assert_eq!(idx.held_prefix(&keys(&blocks)), 2);
    let g = idx.lease(S2, LeaseId(1), 2).unwrap();
    assert_eq!((g.ready.len(), g.pending), (0, 0), "the old lease stays cut");
    idx.release(S2, LeaseId(1), 0, 3).unwrap();
    let c = &idx.stats().classes[0];
    assert_eq!((c.host_pinned, c.host_used), (0, 2), "old pins released, old slots freed");
    idx.acquire(S2, LeaseId(2), &keys(&blocks), 1000, 3).unwrap();
    idx.close_session(S2);
    assert_eq!(idx.stats().classes[0].host_pinned, 0);
}

pub fn a_dropped_disk_copy_ends_its_write_back(make: Factory<'_>) {
    let idx = make(config(8, 8));
    store(&*idx, S1, 1, &chain(1, 0), 0);
    let wb = idx.take_writebacks(10, &mut |_| true, 1);
    assert_eq!(wb.len(), 1);
    assert_eq!(idx.drop_copy(BlockKey(1), CopyTier::Disk, 2), 0, "the host copy remains");
    idx.finish_writeback(BlockKey(1), true, 3);
    let c = &idx.stats().classes[0];
    assert_eq!((c.host_pinned, c.disk_used), (0, 0), "the write-back pin and the dropped slot are released");
    assert!(matches!(idx.scan(&[BlockKey(1)]).as_slice(), [Presence::HostReady(_)]));
    assert_eq!(idx.take_writebacks(10, &mut |_| true, 4).len(), 1, "the block is a candidate again");
}

pub fn flip_sequence_never_claims_buffered_flips(make: Factory<'_>) {
    let idx = make(config(8, 0));
    // Keys 1..=3 share shard 0.
    store(&*idx, S1, 1, &chain(3, 0), 0);
    let mut out = Vec::new();
    assert_eq!(idx.take_flips(0, 0, &mut out).seq, 0, "nothing taken, the first flip is still buffered");
    assert!(out.is_empty());
    assert_eq!(idx.take_flips(0, 1, &mut out).seq, 1);
    assert_eq!(idx.take_flips(0, 0, &mut out).seq, 1);
    assert_eq!(idx.take_flips(0, usize::MAX, &mut out).seq, 3);
    assert_eq!(idx.take_flips(0, 0, &mut out).seq, 3, "an empty buffer reports the current sequence");
    assert_eq!(out.iter().map(|f| f.seq).collect::<Vec<_>>(), vec![1, 2, 3]);
}
