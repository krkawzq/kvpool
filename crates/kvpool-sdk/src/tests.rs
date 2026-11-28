//! Behaviour of the session, the router client and the C ABI against the
//! fakes of `crate::testing`.

use std::os::fd::RawFd;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use kvpool_core::{BlockKey, GpuEvent, GroupKind, GroupSpec, LeaseId, LoadReport, ReplicaName, ReplicaSpec, Replication, Schema, TransferCounters};
use kvpool_proto::front::{Outcome, RouteInput as WireInput};
use kvpool_proto::hello::Role;
use kvpool_proto::session::SessionEvent;
use kvpool_proto::WireError;

use crate::router::{DecisionSource, FallbackReason};
use crate::session::{AcquireOptions, BatchItem, BatchResult, QueryOptions};
use crate::testing::{wait_until, FakeDaemon, FakeRouter, RouteBehavior};
use crate::*;

const WAIT: Duration = Duration::from_secs(5);

fn schema() -> Schema {
    Schema {
        name: "test-schema".into(),
        fingerprint: 0xfeed,
        block_tokens: 64,
        min_useful_hit_tokens: 192,
        groups: vec![
            GroupSpec { id: 8, kind: GroupKind::Full, bytes_per_block: 4096, replication: Replication::Replicated { ranks: 1 }, cacheable: true, block_tokens: None },
            GroupSpec {
                id: 9,
                kind: GroupKind::Sliding { window_tokens: 128 },
                bytes_per_block: 4096,
                replication: Replication::PerRank { ranks: 2 },
                cacheable: true,
                block_tokens: None,
            },
        ],
    }
}

fn sock(tag: &str) -> PathBuf {
    crate::testing::reserve_descriptors();
    static N: AtomicU32 = AtomicU32::new(0);
    std::env::temp_dir().join(format!("kvsdk-{}-{}-{tag}.sock", std::process::id(), N.fetch_add(1, Ordering::Relaxed)))
}

fn keys(n: usize, seed: u32) -> Vec<BlockKey> {
    let tokens: Vec<u32> = (0..n as u32 * 64).map(|t| t.wrapping_mul(31).wrapping_add(seed)).collect();
    schema().keys(8, b"", None, &tokens, &[]).unwrap()
}

fn parents(keys: &[BlockKey]) -> Vec<BlockKey> {
    std::iter::once(BlockKey::NONE).chain(keys.iter().copied()).take(keys.len()).collect()
}

fn config(d: &FakeDaemon, role: Role) -> SessionConfig {
    let mut c = SessionConfig::new(d.path(), schema(), role, "test");
    c.default_deadline = Duration::from_millis(500);
    c.reconnect_backoff_max = Duration::from_millis(50);
    c
}

fn connect(d: &FakeDaemon) -> CacheSession {
    let s = CacheSession::connect(config(d, Role::Scheduler)).unwrap();
    assert!(matches!(s.state(), SessionState::Connected { .. }), "{:?}", s.state());
    s
}

fn connected(s: &CacheSession) -> bool {
    matches!(s.state(), SessionState::Connected { .. })
}

fn readable(fd: RawFd) -> bool {
    let mut p = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
    // SAFETY: one valid pollfd.
    unsafe { libc::poll(&mut p, 1, 0) == 1 }
}

fn spec(name: &str) -> ReplicaSpec {
    ReplicaSpec { name: ReplicaName::new(name).unwrap(), node: "n0".into(), schema_fp: 0xfeed, gpu_capacity_blocks: 100, attrs: Default::default() }
}

fn report(seq: u64) -> LoadReport {
    LoadReport {
        replica: ReplicaName::new("n0/r0").unwrap(),
        seq,
        at_ms: 0,
        waiting: Vec::new(),
        prefilling: Vec::new(),
        decoding: 1,
        decoding_kv_tokens: 64,
        kv_usage: 0.5,
        step_tokens: 10,
        step_ms: 2.0,
        step_prefill_tokens: 8,
        transfer: TransferCounters::default(),
    }
}

// ---- session ----------------------------------------------------------------

#[test]
fn query_acquire_release_round_trip() {
    let d = FakeDaemon::start(sock("basic"), schema(), 64);
    let k = keys(5, 1);
    d.state().put(&k[..4]);
    let s = connect(&d);
    assert_eq!(s.epoch(), Some(kvpool_core::PoolEpoch(1)));

    let p = s.query(8, &k, &QueryOptions::default());
    assert_eq!((p.ready, p.pending, p.status.clone()), (4, 0, CallStatus::Ok));
    assert_eq!(p.kind(), PrefixKind::Ready);

    let l = s.acquire(8, &k, &AcquireOptions::default());
    assert_eq!((l.ready, l.slots.len(), l.status.clone()), (4, 4, CallStatus::Ok));
    assert_eq!(d.live_leases(), 1);
    let snap = s.lease_state(l.id).unwrap();
    assert_eq!((snap.ready, snap.lost.clone()), (4, None));
    assert!(snap.expires_in_ms > 29_000);

    let batches = d.state().batches;
    s.release(l.id, 0);
    assert!(s.lease_state(l.id).is_none());
    assert_eq!(d.state().batches, batches, "release is deferred");
    s.flush().unwrap();
    assert!(wait_until(WAIT, || d.live_leases() == 0));
    assert_eq!(d.state().batches, batches + 1);
    assert_eq!(s.stats().live_leases, 0);
}

#[test]
fn partial_release_keeps_the_head() {
    let d = FakeDaemon::start(sock("partial"), schema(), 64);
    let k = keys(6, 2);
    d.state().put(&k);
    let s = connect(&d);
    let l = s.acquire(8, &k, &AcquireOptions::default());
    s.release(l.id, 4);
    let snap = s.lease_state(l.id).unwrap();
    assert_eq!((snap.ready, snap.slots.len()), (4, 4));
    s.flush().unwrap();
    assert!(wait_until(WAIT, || d.state().leases.values().next().is_some_and(|x| x.keys.len() == 4)));
}

#[test]
fn deadline_answers_a_miss_and_late_grants_are_released() {
    let d = FakeDaemon::start(sock("late"), schema(), 64);
    let k = keys(4, 3);
    d.state().put(&k);
    let s = connect(&d);
    d.state().reply_delay = Duration::from_millis(300);

    let opts = AcquireOptions { deadline: Some(Duration::from_millis(5)), ..AcquireOptions::default() };
    let l = s.acquire(8, &k, &opts);
    assert_eq!(l.status, CallStatus::Timeout);
    assert_eq!(l.ready, 0);
    assert!(connected(&s), "a timeout does not disconnect");
    // The daemon granted the lease; the SDK releases it once the late reply
    // arrives, without the engine flushing.
    assert_eq!(d.live_leases(), 1);
    assert!(wait_until(WAIT, || d.live_leases() == 0));

    let r = s.reserve(8, &keys(2, 99), &parents(&keys(2, 99)), None, Some(Duration::from_millis(5)));
    assert_eq!(r.status, CallStatus::Timeout);
    assert_eq!(d.state().reservations.len(), 1);
    assert!(wait_until(WAIT, || d.state().reservations.is_empty()));
    assert_eq!(d.op_count("commit"), 1);

    let st = s.stats();
    assert_eq!(st.timeouts, 2);
    let m = s.metrics();
    assert_eq!(m["kvpool_sdk_timeouts_total{op=\"acquire\"}"], 1.0);
    assert_eq!(m["kvpool_sdk_late_grants_total{kind=\"lease\"}"], 1.0);
}

#[test]
fn deadlines_grow_with_the_keys_of_the_round_trip_up_to_the_cap() {
    let d = FakeDaemon::start(sock("per-key"), schema(), 128);
    let short = keys(4, 31);
    let long = keys(64, 32);
    d.state().put(&short);
    d.state().put(&long);
    let mut cfg = config(&d, Role::Scheduler);
    cfg.default_deadline = Duration::from_millis(5);
    cfg.deadline_per_key = Duration::from_millis(2);
    cfg.max_deadline = Duration::from_millis(1000);
    let s = CacheSession::connect(cfg.clone()).unwrap();
    d.state().reply_delay = Duration::from_millis(40);
    let opts = AcquireOptions::default();
    // 5 + 4 × 2 ms is shorter than the daemon's 40 ms.
    assert_eq!(s.acquire(8, &short, &opts).status, CallStatus::Timeout);
    // 5 + 64 × 2 ms is not.
    let l = s.acquire(8, &long, &opts);
    assert_eq!((l.status.clone(), l.ready), (CallStatus::Ok, 64));
    s.release(l.id, 0);
    s.close();

    cfg.max_deadline = Duration::from_millis(15);
    let s = CacheSession::connect(cfg).unwrap();
    assert_eq!(s.acquire(8, &long, &opts).status, CallStatus::Timeout, "the extension stops at max_deadline");
    // A call's own deadline above the cap is kept.
    let opts = AcquireOptions { deadline: Some(Duration::from_millis(1000)), ..AcquireOptions::default() };
    assert_eq!(s.acquire(8, &long, &opts).status, CallStatus::Ok);
}

#[test]
fn busy_backs_off_the_group_only() {
    let d = FakeDaemon::start(sock("busy"), schema(), 64);
    let k = keys(4, 4);
    d.state().put(&k);
    let s = connect(&d);
    d.state().busy.insert(8, 400);
    let p = s.query(8, &k, &QueryOptions::default());
    assert_eq!(p.status, CallStatus::Busy { retry_after_ms: 400 });
    d.state().busy.clear();
    let batches = d.state().batches;
    let p = s.query(8, &k, &QueryOptions::default());
    assert!(matches!(p.status, CallStatus::Busy { retry_after_ms } if retry_after_ms <= 400));
    assert_eq!(d.state().batches, batches, "backed-off calls are not sent");
    let other = keys(4, 40);
    assert_eq!(s.query(9, &other, &QueryOptions::default()).status, CallStatus::Ok, "other groups are unaffected");
    std::thread::sleep(Duration::from_millis(450));
    assert_eq!(s.query(8, &k, &QueryOptions::default()).ready, 4);
    assert_eq!(s.stats().busy, 2);
}

#[test]
fn a_fill_refused_for_budget_cuts_the_group_queries_before_that_key() {
    let d = FakeDaemon::start(sock("fillbusy"), schema(), 64);
    let k = keys(10, 6);
    d.state().put(&k[..4]);
    let s = connect(&d);
    d.state().fill_busy.insert(8, 300);
    let p = s.query(8, &k, &QueryOptions::default());
    assert_eq!((p.ready, p.pending, p.busy_retry_ms, p.status.clone()), (4, 0, 300, CallStatus::Ok));
    d.state().fill_busy.clear();
    let p = s.query(8, &k, &QueryOptions::default());
    assert_eq!(d.state().query_lens.last(), Some(&4), "cut before the refused key");
    assert!(p.status.is_ok() && p.ready == 4 && p.busy_retry_ms > 0 && p.busy_retry_ms <= 300, "{p:?}");
    assert_eq!(s.query(8, &k[..3], &QueryOptions::default()).busy_retry_ms, 0, "a prefix ending before the key is not cut");
    assert_eq!(d.state().query_lens.last(), Some(&3));
    let batches = d.state().batches;
    let p = s.query(8, &k[4..], &QueryOptions::default());
    assert!(matches!(p.status, CallStatus::Busy { retry_after_ms } if retry_after_ms <= 300), "{p:?}");
    assert_eq!(d.state().batches, batches, "a query starting at the refused key is not sent");
    let p = s.query(8, &k, &QueryOptions { prefetch: false, ..QueryOptions::default() });
    assert_eq!((p.ready, p.busy_retry_ms, d.state().query_lens.last().copied()), (4, 0, Some(10)), "queries without prefetch start no fill and are not cut");
    assert_eq!(s.query(9, &keys(4, 60), &QueryOptions::default()).busy_retry_ms, 0, "other groups are unaffected");
    std::thread::sleep(Duration::from_millis(350));
    assert_eq!(s.query(8, &k, &QueryOptions::default()).busy_retry_ms, 0);
    assert_eq!(d.state().query_lens.last(), Some(&10), "the back-off ended");
    let m = s.metrics();
    assert_eq!(m["kvpool_sdk_query_cuts_total"], 2.0);
    assert_eq!(m["kvpool_sdk_busy_total{op=\"query\"}"], 2.0, "the daemon's signal and the unsent query");
}

#[test]
fn overloaded_slows_the_whole_session() {
    let d = FakeDaemon::start(sock("overload"), schema(), 64);
    let s = connect(&d);
    d.state().overloaded = Some(400);
    assert_eq!(s.query(8, &keys(4, 5), &QueryOptions::default()).status, CallStatus::Overloaded { retry_after_ms: 400 });
    d.state().overloaded = None;
    assert!(matches!(s.query(9, &keys(4, 6), &QueryOptions::default()).status, CallStatus::Overloaded { .. }));
    std::thread::sleep(Duration::from_millis(450));
    assert_eq!(s.query(9, &keys(4, 6), &QueryOptions::default()).status, CallStatus::Ok);
}

#[test]
fn short_queries_are_skipped_and_short_hits_absent() {
    let d = FakeDaemon::start(sock("useful"), schema(), 64);
    let k = keys(6, 7);
    d.state().put(&k[..2]);
    let s = connect(&d);
    let batches = d.state().batches;
    assert_eq!(s.query(8, &k[..2], &QueryOptions::default()).status, CallStatus::Skipped);
    assert_eq!(s.acquire(8, &k[..2], &AcquireOptions::default()).status, CallStatus::Skipped);
    assert_eq!(d.state().batches, batches, "skipped calls are not sent");

    let p = s.query(8, &k, &QueryOptions::default());
    assert_eq!((p.ready, p.pending, p.status.clone(), p.kind()), (0, 0, CallStatus::Ok, PrefixKind::Absent));
    let l = s.acquire(8, &k, &AcquireOptions::default());
    assert_eq!((l.ready, l.status.clone()), (0, CallStatus::Ok));
    assert!(s.lease_state(l.id).is_none());
    assert!(wait_until(WAIT, || d.live_leases() == 0), "the useless pin is released");
    assert_eq!(s.metrics()["kvpool_sdk_skipped_queries_total"], 2.0);
}

#[test]
fn deferred_ops_ride_on_one_round_trip() {
    let d = FakeDaemon::start(sock("defer"), schema(), 64);
    let k = keys(4, 8);
    d.state().put(&k);
    let s = connect(&d);
    let l = s.acquire(8, &k, &AcquireOptions::default());
    let fresh = keys(3, 80);
    let r = s.reserve(8, &fresh, &parents(&fresh), None, None);
    assert_eq!(r.slots.iter().filter(|x| x.is_some()).count(), 3);
    let start = d.state().batches;

    // One scheduling step: deferred ops, then the end-of-step flush.
    s.touch(8, &k);
    s.pin_prefix(8, &k, Duration::from_secs(5));
    s.extend(l.id, Duration::from_secs(60));
    s.commit(r.id, true, &[1]);
    s.report(Some(report(1)), vec![GpuEvent::Cleared]);
    s.release(l.id, 0);
    assert_eq!(d.state().batches, start);
    s.flush().unwrap();
    assert!(wait_until(WAIT, || d.op_count("release") == 1));
    let st = d.state();
    assert_eq!(st.batches, start + 1, "one round trip for the whole step");
    for op in ["touch", "pin_prefix", "extend", "commit", "report_load", "gpu_events", "release"] {
        assert_eq!(st.ops.get(op), Some(&1), "{op}");
    }
    assert!(st.blocks.contains_key(&fresh[0]) && !st.blocks.contains_key(&fresh[1]) && st.blocks.contains_key(&fresh[2]));
    drop(st);

    // Deferred ops also ride on the next synchronous call.
    s.touch(8, &k);
    let before = d.state().batches;
    s.query(8, &k, &QueryOptions::default());
    assert_eq!(d.state().batches, before + 1);
    assert_eq!(d.op_count("touch"), 2);
    s.flush().unwrap();
    assert_eq!(d.state().batches, before + 1, "an empty flush sends nothing");
}

#[test]
fn batch_sends_mixed_ops_in_order() {
    let d = FakeDaemon::start(sock("batch"), schema(), 64);
    let k = keys(4, 9);
    d.state().put(&k);
    let s = connect(&d);
    let fresh = keys(3, 90);
    let before = d.state().batches;
    let mut b = s.batch();
    b.push(BatchItem::Query { group: 8, keys: k.clone(), opts: QueryOptions::default() });
    b.push(BatchItem::Acquire { group: 8, keys: k[..1].to_vec(), opts: AcquireOptions::default() });
    b.push(BatchItem::Acquire { group: 8, keys: k.clone(), opts: AcquireOptions::default() });
    b.push(BatchItem::Reserve { group: 8, keys: fresh.clone(), parents: parents(&fresh), ttl: None });
    let rs = b.send(None);
    assert_eq!(d.state().batches, before + 1);
    assert!(matches!(&rs[0], BatchResult::Prefix(p) if p.ready == 4));
    assert!(matches!(&rs[1], BatchResult::Lease(l) if l.status == CallStatus::Skipped));
    assert!(matches!(&rs[2], BatchResult::Lease(l) if l.ready == 4));
    assert!(matches!(&rs[3], BatchResult::Reservation(r) if r.slots.len() == 3 && r.status.is_ok()));
}

#[test]
fn events_raise_wakeups_on_the_fd() {
    let d = FakeDaemon::start(sock("wake"), schema(), 64);
    let k = keys(5, 10);
    d.state().put(&k[..2]);
    d.state().filling.extend(k[2..].iter().copied());
    let s = connect(&d);
    s.drain_wakeups();
    assert!(!readable(s.wakeup_fd()));

    let p = s.query(8, &k, &QueryOptions { notify: 7, ..QueryOptions::default() });
    assert_eq!((p.ready, p.pending, p.kind()), (2, 3, PrefixKind::Pending));
    let l = s.acquire(8, &k, &AcquireOptions::default());
    assert_eq!((l.ready, l.pending), (2, 3));
    d.complete_fills();
    assert!(wait_until(WAIT, || readable(s.wakeup_fd())));
    let mut ws = Vec::new();
    assert!(wait_until(WAIT, || {
        ws.extend(s.drain_wakeups());
        ws.len() >= 2
    }));
    assert!(ws.contains(&Wakeup::LeaseUpdated(l.id)), "{ws:?}");
    assert!(ws.contains(&Wakeup::QueryReady(7)), "{ws:?}");
    assert!(!readable(s.wakeup_fd()));
    assert_eq!(s.lease_state(l.id).unwrap().slots.len(), 5);

    d.push_event(SessionEvent::GpuResyncRequested);
    d.push_event(SessionEvent::LeaseLost { lease: l.id, error: WireError::Expired });
    assert!(wait_until(WAIT, || s.lease_state(l.id).unwrap().lost.is_some()));
    let ws = s.drain_wakeups();
    assert_eq!(ws, vec![Wakeup::GpuResyncRequested, Wakeup::LeaseLost(l.id, WireError::Expired)]);
    assert_eq!(s.metrics()["kvpool_sdk_leases_lost_total{reason=\"expired\"}"], 1.0);

    // A bounded drain leaves the fd readable for the rest.
    d.push_event(SessionEvent::QueryReady { notify: 1, prefix: Default::default() });
    d.push_event(SessionEvent::QueryReady { notify: 2, prefix: Default::default() });
    assert!(wait_until(WAIT, || s.stats().live_leases == 0 && readable(s.wakeup_fd())));
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(s.drain_wakeups_upto(1).len(), 1);
    assert!(readable(s.wakeup_fd()));
    assert_eq!(s.drain_wakeups_upto(8).len(), 1);
    assert!(!readable(s.wakeup_fd()));
}

#[test]
fn reconnects_and_re_registers_after_a_drop() {
    let d = FakeDaemon::start(sock("reconn"), schema(), 64);
    let k = keys(4, 11);
    d.state().put(&k);
    let mut cfg = config(&d, Role::Scheduler);
    cfg.replica = Some(spec("n0/r0"));
    let s = CacheSession::connect(cfg).unwrap();
    assert_eq!(s.replica_generation(), Some(kvpool_core::ReplicaGeneration(1)));
    let ws = s.drain_wakeups();
    assert!(ws.contains(&Wakeup::StateChanged) && ws.contains(&Wakeup::GpuResyncRequested), "{ws:?}");
    let l = s.acquire(8, &k, &AcquireOptions::default());
    let r = s.reserve(8, &keys(1, 110), &[BlockKey::NONE], None, None);
    s.touch(8, &k);

    d.stop();
    assert!(wait_until(WAIT, || s.state() == SessionState::Detached));
    assert_eq!(s.query(8, &k, &QueryOptions::default()).status, CallStatus::Detached);
    assert_eq!(s.lease_state(l.id).unwrap().lost, Some(WireError::Gone), "the daemon released the pins with the session");
    let ws = s.drain_wakeups();
    assert!(ws.contains(&Wakeup::LeaseLost(l.id, WireError::Gone)), "{ws:?}");
    assert!(ws.contains(&Wakeup::ReservationLost(r.id, WireError::Gone)), "{ws:?}");
    assert!(ws.contains(&Wakeup::StateChanged));
    s.release(l.id, 0);
    s.commit(r.id, true, &[]);
    s.flush().unwrap();

    d.resume();
    assert!(wait_until(WAIT, || connected(&s)));
    assert_eq!(s.replica_generation(), Some(kvpool_core::ReplicaGeneration(2)));
    assert_eq!(d.op_count("register_replica"), 2);
    assert_eq!(d.op_count("touch"), 0, "ops of the lost connection are dropped");
    assert_eq!(d.op_count("release"), 0);
    assert_eq!(s.query(8, &k, &QueryOptions::default()).ready, 4);
    assert!(s.drain_wakeups().contains(&Wakeup::GpuResyncRequested));
    assert_eq!(s.stats().reconnects, 1);
    assert_eq!(s.metrics()["kvpool_sdk_session_state{state=\"connected\"}"], 1.0);
}

#[test]
fn repeated_wakeups_coalesce_and_the_queue_is_bounded() {
    let d = FakeDaemon::start(sock("wake-cap"), schema(), 64);
    let k = keys(4, 14);
    d.state().put(&k[..1]);
    d.state().filling.extend(k[1..].iter().copied());
    let mut cfg = config(&d, Role::Scheduler);
    cfg.max_wakeups = 8;
    let s = CacheSession::connect(cfg).unwrap();
    let l = s.acquire(8, &k, &AcquireOptions::default());
    assert_eq!((l.ready, l.pending), (1, 3));
    s.drain_wakeups();
    let update = || {
        let view = kvpool_proto::session::LeaseView { lease: l.id, epoch: kvpool_core::PoolEpoch(1), ready: 1, pending: 3, slots: vec![0], expires_in_ms: 1000 };
        SessionEvent::LeaseUpdate(view)
    };
    for _ in 0..3 {
        d.push_event(update());
        d.push_event(SessionEvent::GpuResyncRequested);
        d.push_event(SessionEvent::QueryReady { notify: 5, prefix: Default::default() });
    }
    d.push_event(SessionEvent::QueryReady { notify: 6, prefix: Default::default() });
    // The reply comes after the events on the connection: they are in.
    s.query(8, &k, &QueryOptions::default());
    let ws = s.drain_wakeups();
    assert_eq!(ws, vec![Wakeup::LeaseUpdated(l.id), Wakeup::GpuResyncRequested, Wakeup::QueryReady(5), Wakeup::QueryReady(6)]);
    // Drained ones are queued again.
    d.push_event(update());
    assert!(wait_until(WAIT, || s.drain_wakeups() == vec![Wakeup::LeaseUpdated(l.id)]));

    // Past the bound, hints are dropped and one StateChanged stands for them.
    for tag in 0..20 {
        d.push_event(SessionEvent::QueryReady { notify: 100 + tag, prefix: Default::default() });
    }
    d.push_event(SessionEvent::LeaseLost { lease: l.id, error: WireError::Expired });
    assert!(wait_until(WAIT, || s.lease_state(l.id).unwrap().lost.is_some()));
    let ws = s.drain_wakeups();
    let tags: Vec<u64> = ws.iter().filter_map(|w| if let Wakeup::QueryReady(t) = w { Some(*t) } else { None }).collect();
    assert_eq!(tags, (100..108).collect::<Vec<u64>>(), "{ws:?}");
    assert_eq!(ws[8], Wakeup::StateChanged, "{ws:?}");
    assert_eq!(ws[9], Wakeup::LeaseLost(l.id, WireError::Expired), "losses are kept: {ws:?}");
    assert_eq!(ws.len(), 10);
    assert_eq!(s.metrics()["kvpool_sdk_wakeups_dropped_total"], 12.0);
    assert!(!readable(s.wakeup_fd()));
}

#[test]
fn a_registration_the_daemon_cannot_take_now_is_retried() {
    let d = FakeDaemon::start(sock("reg-retry"), schema(), 64);
    d.state().register_errors.push_back(WireError::Busy { retry_after_ms: 5 });
    let mut cfg = config(&d, Role::Scheduler);
    cfg.replica = Some(spec("n0/r0"));
    let s = CacheSession::connect(cfg.clone()).unwrap();
    assert!(wait_until(WAIT, || connected(&s)));
    assert_eq!(s.replica_generation(), Some(kvpool_core::ReplicaGeneration(1)));
    assert_eq!((d.op_count("register_replica"), d.state().hellos), (2, 2));

    // Also when reconnecting; the GPU resync follows the registration.
    d.state().register_errors.extend([WireError::Overloaded { retry_after_ms: 5 }, WireError::internal("no")]);
    s.drain_wakeups();
    d.kill_sessions();
    assert!(wait_until(WAIT, || s.replica_generation() == Some(kvpool_core::ReplicaGeneration(2)) && connected(&s)));
    assert_eq!(d.op_count("register_replica"), 5);
    assert!(s.drain_wakeups().contains(&Wakeup::GpuResyncRequested));

    // A refusal of the spec: the reconnected session runs unregistered.
    d.state().register_errors.push_back(WireError::bad_request("no such schema"));
    d.kill_sessions();
    assert!(wait_until(WAIT, || d.op_count("register_replica") == 6 && connected(&s)));
    assert_eq!(s.replica_generation(), None);
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(d.op_count("register_replica"), 6, "not retried");
    s.close();
    // ... and fails the first connection.
    d.state().register_errors.push_back(WireError::bad_request("no such schema"));
    assert!(matches!(CacheSession::connect(cfg), Err(SdkError::Wire(WireError::BadRequest { .. }))));
}

#[test]
fn deferred_ops_beyond_one_frame_are_split_in_order() {
    let d = FakeDaemon::start(sock("split"), schema(), 64);
    let k = keys(4, 15);
    d.state().put(&k);
    let s = connect(&d);
    // 17.6 MB per op on the wire: four exceed one 64 MiB frame.
    let big: Vec<BlockKey> = (1..=1_100_000u128).map(BlockKey).collect();
    let r = s.reserve(8, &keys(1, 150), &[BlockKey::NONE], None, None);
    assert_eq!(r.status, CallStatus::Ok);
    for _ in 0..4 {
        s.touch(8, &big);
    }
    s.commit(r.id, true, &[]);
    let trips = s.stats().round_trips;
    s.flush().unwrap();
    assert!(wait_until(Duration::from_secs(30), || d.op_count("commit") == 1));
    assert_eq!(d.op_count("touch"), 4);
    assert!(s.stats().round_trips >= trips + 2);
    let log = d.state().op_log.clone();
    assert_eq!(&log[log.len() - 5..], &["touch", "touch", "touch", "touch", "commit"]);

    // Ahead of a synchronous call, which still gets its answer.
    for _ in 0..4 {
        s.touch(8, &big);
    }
    let p = s.query(8, &k, &QueryOptions { deadline: Some(Duration::from_secs(30)), ..QueryOptions::default() });
    assert_eq!((p.status, p.ready), (CallStatus::Ok, 4));
    assert_eq!(d.op_count("touch"), 8);
    assert_eq!(d.state().op_log.last(), Some(&"query"));

    // An op that alone exceeds a frame cannot be sent: it is counted, the
    // others still go.
    let huge: Vec<BlockKey> = (1..=4_300_000u128).map(BlockKey).collect();
    s.touch(8, &huge);
    s.pin_prefix(8, &k, Duration::from_secs(1));
    s.flush().unwrap();
    assert!(wait_until(Duration::from_secs(30), || d.op_count("pin_prefix") == 1));
    assert_eq!(d.op_count("touch"), 8);
    assert_eq!(s.metrics()["kvpool_sdk_deferred_errors_total{op=\"touch\"}"], 1.0);
}

#[test]
fn a_new_epoch_gives_workers_a_new_pool() {
    let d = FakeDaemon::start(sock("epoch"), schema(), 16);
    let s = CacheSession::connect(config(&d, Role::Worker)).unwrap();
    let pool = s.pool().expect("workers map the pool");
    assert_eq!(pool.epoch(), kvpool_core::PoolEpoch(1));
    let addr = pool.slot_addr(8, 3).unwrap();
    let view = pool.view();
    // SAFETY: slot 3 of the mapped pool.
    unsafe { std::ptr::write_bytes(addr as *mut u8, 0xab, 4096) };
    s.drain_wakeups();

    d.restart();
    assert!(wait_until(WAIT, || s.epoch() == Some(kvpool_core::PoolEpoch(2))));
    let new = s.pool().unwrap();
    assert_eq!(new.epoch(), kvpool_core::PoolEpoch(2));
    assert_ne!(new.slot_addr(8, 3), Some(addr));
    assert!(s.drain_wakeups().contains(&Wakeup::StateChanged));
    // The old epoch's mapping lives as long as its view.
    drop(pool);
    // SAFETY: `view` keeps the old mapping alive.
    assert_eq!(unsafe { *(view.class_of_group(8).unwrap().slot_addr(3).unwrap() as *const u8) }, 0xab);
    assert!(matches!(s.state(), SessionState::Connected { epoch, .. } if epoch.0 == 2));
}

#[test]
fn a_daemon_restart_loses_leases_as_gone_at_once() {
    let d = FakeDaemon::start(sock("epoch-gone"), schema(), 16);
    let k = keys(4, 12);
    d.state().put(&k);
    let s = connect(&d);
    let l = s.acquire(8, &k, &AcquireOptions::default());
    let r = s.reserve(8, &keys(1, 120), &[BlockKey::NONE], None, None);
    assert_eq!((l.ready, r.status.clone()), (4, CallStatus::Ok));
    s.drain_wakeups();

    d.restart();
    assert!(wait_until(WAIT, || s.epoch() == Some(kvpool_core::PoolEpoch(2))));
    assert_eq!(s.lease_state(l.id).unwrap().lost, Some(WireError::Gone));
    let ws = s.drain_wakeups();
    assert!(ws.contains(&Wakeup::LeaseLost(l.id, WireError::Gone)), "{ws:?}");
    assert!(ws.contains(&Wakeup::ReservationLost(r.id, WireError::Gone)), "{ws:?}");
    assert!(!ws.iter().any(|w| matches!(w, Wakeup::LeaseLost(_, WireError::EpochChanged { .. }) | Wakeup::ReservationLost(_, WireError::EpochChanged { .. }))), "{ws:?}");
    assert_eq!(s.stats().live_leases, 0);
}

/// Resident pages of the first segment of `view`'s first class.
fn resident_pages(view: &kvpool_core::HostPoolView) -> (usize, usize) {
    let seg = &view.classes[0].segments[0];
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let pages = (seg.len as usize).div_ceil(page);
    let mut v = vec![0u8; pages];
    // SAFETY: the range is one mapping kept alive by `view`.
    assert_eq!(unsafe { libc::mincore(seg.base_ptr as *mut libc::c_void, seg.len as usize, v.as_mut_ptr()) }, 0);
    (v.iter().filter(|&&b| b & 1 != 0).count(), pages)
}

#[test]
fn workers_map_the_pool_populated_unless_disabled() {
    for map_populate in [true, false] {
        let d = FakeDaemon::start(sock(if map_populate { "map-pop" } else { "map-lazy" }), schema(), 16);
        let mut cfg = config(&d, Role::Worker);
        cfg.map_populate = map_populate;
        assert!(SessionConfig::new("/x", schema(), Role::Worker, "w").map_populate);
        let s = CacheSession::connect(cfg).unwrap();
        let view = s.pool().unwrap().view();
        let (resident, pages) = resident_pages(&view);
        if map_populate {
            assert_eq!(resident, pages);
            assert!(s.metrics()["kvpool_sdk_pool_populate_seconds"] > 0.0);
        } else {
            assert_eq!(resident, 0, "pages appear on first touch only");
            assert!(!s.metrics().contains_key("kvpool_sdk_pool_populate_seconds"));
        }
    }
}

/// Whether any page of `[addr, addr + len)` is still mapped.
fn mapped(addr: u64, len: usize) -> bool {
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let mut v = vec![0u8; len.div_ceil(page)];
    // SAFETY: mincore only reports on the range; ENOMEM means unmapped.
    unsafe { libc::mincore(addr as *mut libc::c_void, len, v.as_mut_ptr()) == 0 }
}

#[test]
fn a_reconnection_maps_the_new_pool_lazily_and_unmaps_the_old_one() {
    let d = FakeDaemon::start(sock("remap-lazy"), schema(), 16);
    let s = CacheSession::connect(config(&d, Role::Worker)).unwrap();
    let old = s.pool().unwrap().view();
    let (resident, pages) = resident_pages(&old);
    assert_eq!(resident, pages, "the first connection populates");
    let populate_seconds = s.metrics()["kvpool_sdk_pool_populate_seconds"];
    let seg = &old.classes[0].segments[0];
    let (addr, len) = (seg.base_ptr, seg.len as usize);

    d.restart();
    assert!(wait_until(WAIT, || s.epoch() == Some(kvpool_core::PoolEpoch(2))));
    let new = s.pool().unwrap().view();
    assert_eq!(resident_pages(&new).0, 0, "a reconnection maps without populating");
    assert_eq!(s.metrics()["kvpool_sdk_pool_populate_seconds"], populate_seconds);
    assert!(mapped(addr, len), "the old view keeps its mapping");
    drop(old);
    assert!(wait_until(WAIT, || !mapped(addr, len)), "the old mapping goes once its last view does");
}

#[test]
fn an_absent_daemon_gives_a_detached_session_that_attaches_later() {
    let path = sock("late-daemon");
    let mut cfg = SessionConfig::new(&path, schema(), Role::Scheduler, "test");
    cfg.reconnect_backoff_max = Duration::from_millis(20);
    let s = CacheSession::connect(cfg).unwrap();
    assert_eq!(s.state(), SessionState::Detached);
    assert_eq!(s.query(8, &keys(4, 12), &QueryOptions::default()).status, CallStatus::Detached);
    assert!(matches!(s.flush(), Ok(())));
    let d = FakeDaemon::start(&path, schema(), 16);
    assert!(wait_until(WAIT, || connected(&s)));
    assert_eq!(s.query(8, &keys(4, 12), &QueryOptions::default()).status, CallStatus::Ok);
    drop(d);
}

#[test]
fn refusals_reconnecting_cannot_fix_fail_connect() {
    let mut other = schema();
    other.fingerprint = 1;
    let d = FakeDaemon::start(sock("mismatch"), other, 16);
    let err = CacheSession::connect(config(&d, Role::Scheduler)).unwrap_err();
    assert!(matches!(err, SdkError::Wire(WireError::SchemaMismatch { .. })), "{err}");

    let d = FakeDaemon::start(sock("version"), schema(), 16);
    d.state().hello_error = Some(WireError::VersionMismatch { expected: 2, got: 3 });
    assert!(matches!(CacheSession::connect(config(&d, Role::Scheduler)), Err(SdkError::Wire(WireError::VersionMismatch { .. }))));

    let mut bad = config(&d, Role::Router);
    assert!(matches!(CacheSession::connect(bad.clone()), Err(SdkError::Config(_))));
    bad.role = Role::Scheduler;
    bad.schema.groups.clear();
    assert!(matches!(CacheSession::connect(bad), Err(SdkError::Config(_))));
}

#[test]
fn a_worker_hello_internal_error_fails_connect_and_allows_reconnect() {
    let d = FakeDaemon::start(sock("populate-error"), schema(), 16);
    let mut cfg = config(&d, Role::Worker);
    cfg.populate = true;
    let error = WireError::internal("host pool population failed: out of memory");
    d.state().hello_error = Some(error.clone());
    let err = CacheSession::connect(cfg.clone()).unwrap_err();
    assert!(matches!(err, SdkError::Wire(WireError::Internal { message }) if message == "host pool population failed: out of memory"));

    d.state().hello_error = None;
    let s = CacheSession::connect(cfg).unwrap();
    assert!(connected(&s));
    d.state().hello_error = Some(error);
    d.restart();
    assert!(wait_until(WAIT, || s.state() == SessionState::Detached));
    d.state().hello_error = None;
    assert!(wait_until(WAIT, || s.epoch() == Some(kvpool_core::PoolEpoch(2)) && connected(&s)));
}

#[test]
fn a_silent_daemon_leaves_connect_bounded() {
    let d = FakeDaemon::start(sock("silent"), schema(), 16);
    d.state().hello_silent = true;
    let mut cfg = config(&d, Role::Scheduler);
    cfg.connect_timeout = Duration::from_millis(50);
    let t = std::time::Instant::now();
    let s = CacheSession::connect(cfg).unwrap();
    assert!(t.elapsed() < Duration::from_secs(1));
    assert!(!connected(&s));
    let t = std::time::Instant::now();
    s.close();
    assert!(t.elapsed() < Duration::from_secs(1), "close interrupts a pending hello");
    assert_eq!(s.state(), SessionState::Closed);
}

#[test]
fn close_delivers_queued_ops_and_ends_the_session() {
    let d = FakeDaemon::start(sock("close"), schema(), 64);
    let s = connect(&d);
    let fresh = keys(3, 13);
    let r = s.reserve(8, &fresh, &parents(&fresh), None, None);
    s.commit(r.id, true, &[]);
    let clone = s.clone();
    s.close();
    assert_eq!(d.op_count("commit"), 1);
    assert!(d.state().blocks.contains_key(&fresh[2]));
    assert!(wait_until(WAIT, || d.sessions() == 0));
    assert_eq!(clone.state(), SessionState::Closed);
    assert_eq!(clone.query(8, &fresh, &QueryOptions::default()).status, CallStatus::Closed);
    assert!(matches!(clone.flush(), Err(SdkError::Closed)));
}

#[test]
fn dropping_the_last_clone_closes() {
    let d = FakeDaemon::start(sock("drop"), schema(), 16);
    let s = connect(&d);
    assert!(wait_until(WAIT, || d.sessions() == 1));
    let c = s.clone();
    drop(s);
    assert_eq!(d.sessions(), 1);
    drop(c);
    assert!(wait_until(WAIT, || d.sessions() == 0));
}

#[test]
fn concurrent_callers_share_one_session() {
    let d = FakeDaemon::start(sock("threads"), schema(), 1024);
    let s = connect(&d);
    let k = keys(4, 14);
    d.state().put(&k);
    std::thread::scope(|sc| {
        for _ in 0..8 {
            let (s, k) = (s.clone(), k.clone());
            sc.spawn(move || {
                for _ in 0..50 {
                    let l = s.acquire(8, &k, &AcquireOptions::default());
                    assert_eq!(l.ready, 4);
                    s.release(l.id, 0);
                    s.flush().unwrap();
                }
            });
        }
    });
    assert!(wait_until(WAIT, || d.live_leases() == 0));
    assert!(s.stats().round_trips >= 400);
}

// ---- router client ------------------------------------------------------------

fn rname(s: &str) -> ReplicaName {
    ReplicaName::new(s).unwrap()
}

fn route_req(id: &str, schema_name: &str, tokens: usize) -> RouteRequest {
    RouteRequest {
        id: id.into(),
        schema: schema_name.into(),
        tenant: b"t".to_vec(),
        adapter: None,
        input: RouteInput::Tokens((0..tokens as u32).collect()),
        prompt_tokens: tokens as u32,
        extra_block_hashes: Vec::new(),
        cacheable: true,
        candidates: vec![rname("n0/r0"), rname("n0/r1")],
        session: None,
    }
}

fn router_cfg(endpoints: &[&str], timeout_ms: u64) -> RouterConfig {
    let mut c = RouterConfig::new(endpoints.iter().map(|e| e.parse().unwrap()).collect(), "fe");
    c.timeout = Duration::from_millis(timeout_ms);
    c.probe_interval = Duration::from_millis(50);
    c.schemas = vec![schema()];
    c
}

fn behave(replica: &str, after_ms: u64) -> RouteBehavior {
    RouteBehavior::Route { replica: replica.into(), node: "n1".into(), after: Duration::from_millis(after_ms) }
}

#[test]
fn routes_with_locally_computed_keys() {
    let r = FakeRouter::start_unix(sock("router"), behave("n1/r0", 0));
    let c = RouterClient::new(router_cfg(&[r.endpoint()], 500), Box::new(LeastInflight::new())).unwrap();
    let d = c.route(route_req("a", "test-schema", 200)).unwrap();
    assert_eq!(d.source, DecisionSource::Router { endpoint: 0 });
    assert_eq!(d.replica, rname("n1/r0"));
    assert_eq!(d.node.as_deref(), Some("n1"));
    assert_eq!(d.attrs["dynamo.instance_id"], "n1/r0-id");
    assert_eq!(d.cached.total(), 192);
    let want = schema().keys(8, b"t", None, &(0..200).collect::<Vec<u32>>(), &[]).unwrap();
    assert_eq!(d.keys.as_deref(), Some(want.as_slice()));
    {
        let st = r.state();
        assert!(matches!(&st.routes[0].input, WireInput::Keys { group: 8, keys } if keys.as_slice() == want.as_slice()));
    }
    c.started("a");
    c.finished("a", Outcome::Completed);
    assert!(wait_until(WAIT, || r.state().finished.len() == 1));
    assert_eq!(r.state().started, vec!["a".to_string()]);
    assert_eq!(c.active_endpoint(), Some(0));
}

#[test]
fn unknown_schemas_forward_tokens() {
    let r = FakeRouter::start_unix(sock("router-tok"), behave("n1/r0", 0));
    let c = RouterClient::new(router_cfg(&[r.endpoint()], 500), Box::new(LeastInflight::new())).unwrap();
    let d = c.route(route_req("a", "other", 130)).unwrap();
    assert_eq!(d.keys, Some(vec![BlockKey(131)]), "keys come from the router");
    assert!(matches!(&r.state().routes[0].input, WireInput::Tokens { tokens } if tokens.0.len() == 130));
    let mut nc = route_req("b", "test-schema", 300);
    nc.cacheable = false;
    let d = c.route(nc).unwrap();
    assert_eq!(d.keys, None, "non-cacheable requests are not hashed");
}

#[test]
fn timeouts_fall_back_and_fail_over() {
    let primary = FakeRouter::start_unix(sock("silent"), RouteBehavior::Silent);
    let backup = FakeRouter::start_unix(sock("backup"), behave("n2/r0", 0));
    let mut cfg = router_cfg(&[primary.endpoint(), backup.endpoint()], 300);
    cfg.probe_interval = Duration::from_secs(60);
    let c = RouterClient::new(cfg, Box::new(LeastInflight::new())).unwrap();
    let d1 = c.route(route_req("1", "test-schema", 64)).unwrap();
    assert_eq!(d1.source, DecisionSource::Fallback(FallbackReason::Timeout));
    assert_eq!(d1.replica, rname("n0/r0"));
    assert!(d1.keys.is_some(), "fallback decisions carry the local keys");
    assert_eq!(c.active_endpoint(), Some(0));
    let d2 = c.route(route_req("2", "test-schema", 64)).unwrap();
    assert_eq!(d2.replica, rname("n0/r1"), "least inflight");
    assert_eq!(c.active_endpoint(), Some(1), "second consecutive timeout fails over");
    let d3 = c.route(route_req("3", "test-schema", 64)).unwrap();
    assert_eq!(d3.source, DecisionSource::Router { endpoint: 1 });
    let m = c.metrics();
    assert_eq!(m["kvpool_sdk_route_fallback_total{reason=\"timeout\"}"], 2.0);
    assert_eq!(m["kvpool_sdk_router_failovers_total"], 1.0);
    assert_eq!(m["kvpool_sdk_router_active_endpoint"], 1.0);
}

fn lookup_req(schema_name: &str, tokens: usize) -> LookupRequest {
    LookupRequest {
        schema: schema_name.into(),
        tenant: b"t".to_vec(),
        adapter: None,
        input: RouteInput::Tokens((0..tokens as u32).collect()),
        prompt_tokens: 0,
        extra_block_hashes: Vec::new(),
        candidates: Vec::new(),
    }
}

#[test]
fn lookups_send_local_keys_and_return_the_replicas() {
    let r = FakeRouter::start_unix(sock("lookup"), behave("n1/r0", 0));
    let c = RouterClient::new(router_cfg(&[r.endpoint()], 500), Box::new(LeastInflight::new())).unwrap();
    let l = c.lookup(lookup_req("test-schema", 200)).unwrap();
    assert_eq!((l.prompt_tokens, l.hit_tokens, l.endpoint), (200, 100, 0));
    assert_eq!(l.replicas[0].name, rname("n1/r0"));
    let want = schema().keys(8, b"t", None, &(0..200).collect::<Vec<u32>>(), &[]).unwrap();
    {
        let st = r.state();
        assert!(st.routes.is_empty());
        assert!(matches!(&st.lookups[0].input, WireInput::Keys { group: 8, keys } if keys.as_slice() == want.as_slice()));
        assert_eq!(st.lookups[0].prompt_tokens, 200);
    }
    let l = c.lookup(lookup_req("other", 130)).unwrap();
    assert_eq!(l.prompt_tokens, 130);
    assert!(matches!(&r.state().lookups[1].input, WireInput::Tokens { tokens } if tokens.0.len() == 130), "unknown schemas forward tokens");
    assert_eq!(c.metrics()["kvpool_sdk_lookups_total{result=\"ok\"}"], 2.0);
}

#[test]
fn lookups_time_out_fail_over_and_report_refusals() {
    let primary = FakeRouter::start_unix(sock("lookup-silent"), RouteBehavior::Silent);
    let backup = FakeRouter::start_unix(sock("lookup-backup"), behave("n2/r0", 0));
    let mut cfg = router_cfg(&[primary.endpoint(), backup.endpoint()], 200);
    cfg.probe_interval = Duration::from_secs(60);
    let c = RouterClient::new(cfg, Box::new(LeastInflight::new())).unwrap();
    assert!(matches!(c.lookup(lookup_req("test-schema", 64)), Err(SdkError::Timeout)));
    assert!(matches!(c.lookup(lookup_req("test-schema", 64)), Err(SdkError::Timeout)));
    assert_eq!(c.active_endpoint(), Some(1), "second consecutive timeout fails over");
    assert_eq!(c.lookup(lookup_req("test-schema", 64)).unwrap().endpoint, 1);
    backup.state().behavior = RouteBehavior::Error(WireError::bad_request("unknown variant `lookup`"));
    assert!(matches!(c.lookup(lookup_req("test-schema", 64)), Err(SdkError::Wire(WireError::BadRequest { .. }))));
    assert_eq!(c.active_endpoint(), Some(1), "a refusal is an answer");
    let none = RouterClient::new(router_cfg(&[], 50), Box::new(LeastInflight::new())).unwrap();
    assert!(matches!(none.lookup(lookup_req("test-schema", 64)), Err(SdkError::Config(_))));
}

#[test]
fn late_answers_are_cancelled() {
    let r = FakeRouter::start_unix(sock("slow"), behave("n1/r0", 0));
    let c = RouterClient::new(router_cfg(&[r.endpoint()], 300), Box::new(LeastInflight::new())).unwrap();
    // Connect first, so the deadline below covers the route alone.
    assert_eq!(c.route(route_req("warm", "test-schema", 64)).unwrap().source, DecisionSource::Router { endpoint: 0 });
    r.state().behavior = behave("n1/r0", 900);
    let d = c.route(route_req("x", "test-schema", 64)).unwrap();
    assert_eq!(d.source, DecisionSource::Fallback(FallbackReason::Timeout));
    assert!(wait_until(WAIT, || r.state().finished.len() == 1));
    assert_eq!(r.state().finished[0], ("x".to_string(), Outcome::Cancelled));
}

#[test]
fn unreachable_endpoints_are_skipped_and_probed_back() {
    let primary_path = sock("down");
    let backup = FakeRouter::start_unix(sock("up"), behave("n2/r0", 0));
    let c = RouterClient::new(router_cfg(&[primary_path.to_str().unwrap(), backup.endpoint()], 2000), Box::new(LeastInflight::new())).unwrap();
    let d = c.route(route_req("1", "test-schema", 64)).unwrap();
    assert_eq!(d.source, DecisionSource::Router { endpoint: 1 });
    assert_eq!(c.active_endpoint(), Some(1));
    let primary = FakeRouter::start_unix(&primary_path, behave("n1/r0", 0));
    assert!(wait_until(WAIT, || c.active_endpoint() == Some(0)), "the probe switches back");
    let d = c.route(route_req("2", "test-schema", 64)).unwrap();
    assert_eq!(d.source, DecisionSource::Router { endpoint: 0 });
    assert_eq!(primary.state().routes.len(), 1);

    backup.stop();
    primary.stop();
    let d = c.route(route_req("3", "test-schema", 64)).unwrap();
    assert_eq!(d.source, DecisionSource::Fallback(FallbackReason::Unreachable));
    assert_eq!(c.active_endpoint(), None);
    assert_eq!(c.metrics()["kvpool_sdk_router_active_endpoint"], -1.0);
    primary.resume();
    assert!(wait_until(WAIT, || c.active_endpoint() == Some(0)));
}

#[test]
fn concurrent_routes_to_a_stalled_router_each_keep_their_own_deadline() {
    // Accepts connections but never answers hello.
    let r = FakeRouter::start_unix(sock("stalled"), behave("n1/r0", 0));
    r.state().mute = true;
    let timeout = Duration::from_millis(300);
    let mut cfg = router_cfg(&[r.endpoint()], timeout.as_millis() as u64);
    // The first probe comes after the burst below.
    cfg.probe_interval = Duration::from_secs(1);
    let c = std::sync::Arc::new(RouterClient::new(cfg, Box::new(LeastInflight::new())).unwrap());
    let t0 = std::time::Instant::now();
    let threads: Vec<_> = (0..8u64)
        .map(|i| {
            let c = c.clone();
            std::thread::spawn(move || {
                // Staggered starts: later callers join the attempt in flight.
                std::thread::sleep(Duration::from_millis(i * 20));
                let start = std::time::Instant::now();
                let d = c.route(route_req(&format!("s{i}"), "test-schema", 64)).unwrap();
                (d.source, start.elapsed())
            })
        })
        .collect();
    for t in threads {
        let (source, took) = t.join().unwrap();
        assert!(matches!(source, DecisionSource::Fallback(FallbackReason::Timeout | FallbackReason::Unreachable)), "{source:?}");
        assert!(took < timeout + Duration::from_millis(150), "a route waited {took:?}");
    }
    assert!(t0.elapsed() < timeout * 3, "routes were serialised: {:?}", t0.elapsed());
    assert_eq!(r.state().hellos, 1, "one connection attempt at a time");

    // Once the router answers, the probe connects again.
    r.state().mute = false;
    assert!(wait_until(WAIT, || c.route(route_req("ok", "test-schema", 64)).unwrap().source == DecisionSource::Router { endpoint: 0 }));
}

#[test]
fn held_routes_extend_the_deadline() {
    let r = FakeRouter::start_unix(sock("hold"), behave("n1/r0", 0));
    let c = RouterClient::new(router_cfg(&[r.endpoint()], 300), Box::new(LeastInflight::new())).unwrap();
    c.route(route_req("warm", "test-schema", 64)).unwrap();
    r.state().behavior = RouteBehavior::Hold { until_ms: 2000, replica: "n1/r1".into(), after: Duration::from_millis(700) };
    let d = c.route(route_req("h", "test-schema", 64)).unwrap();
    assert_eq!(d.source, DecisionSource::Router { endpoint: 0 });
    assert_eq!(d.replica, rname("n1/r1"));
    assert!(d.held_ms >= 600, "{}", d.held_ms);
    assert_eq!(c.metrics()["kvpool_sdk_route_hold_seconds_count"], 1.0);
}

#[test]
fn rejections_and_missing_routers_use_the_fallback() {
    let r = FakeRouter::start_tcp(RouteBehavior::Error(WireError::bad_request("no")));
    let c = RouterClient::new(router_cfg(&[r.endpoint()], 200), Box::new(Random::new(3))).unwrap();
    let d = c.route(route_req("r", "test-schema", 64)).unwrap();
    assert!(matches!(d.source, DecisionSource::Fallback(FallbackReason::Rejected(WireError::BadRequest { .. }))));
    assert_eq!(c.active_endpoint(), Some(0), "an answer is not a failure");

    let none = RouterClient::new(router_cfg(&[], 20), Box::new(LeastInflight::new())).unwrap();
    assert_eq!(none.route(route_req("n", "test-schema", 64)).unwrap().source, DecisionSource::Fallback(FallbackReason::NoRouter));
    let mut no_candidates = route_req("n2", "test-schema", 64);
    no_candidates.candidates.clear();
    assert!(matches!(none.route(no_candidates), Err(SdkError::NoCandidates)));
}

struct Pinned;

impl Fallback for Pinned {
    fn pick(&self, _req: &RouteRequest, candidates: &[ReplicaName]) -> Option<ReplicaName> {
        candidates.last().cloned()
    }
}

#[test]
fn custom_fallbacks_are_used() {
    let c = RouterClient::new(router_cfg(&[], 20), Box::new(Pinned)).unwrap();
    assert_eq!(c.route(route_req("p", "test-schema", 64)).unwrap().replica, rname("n0/r1"));
    c.close();
    assert!(matches!(c.route(route_req("q", "test-schema", 64)), Err(SdkError::Closed)));
}

// ---- C ABI ----------------------------------------------------------------------

mod capi_tests {
    use std::ffi::{CStr, CString};

    use super::*;
    use crate::capi::*;

    struct CSchema {
        _name: CString,
        _groups: Vec<kvpool_group_spec_t>,
        raw: kvpool_schema_t,
    }

    fn c_schema() -> CSchema {
        let name = CString::new("test-schema").unwrap();
        let groups = vec![
            kvpool_group_spec_t { id: 8, kind: 0, window_tokens: 0, bytes_per_block: 4096, replication: 0, ranks: 1, cacheable: 1, block_tokens: 0 },
            kvpool_group_spec_t { id: 9, kind: 1, window_tokens: 128, bytes_per_block: 4096, replication: 1, ranks: 2, cacheable: 1, block_tokens: 0 },
        ];
        let raw = kvpool_schema_t { name: name.as_ptr(), fingerprint: 0xfeed, block_tokens: 64, min_useful_hit_tokens: 192, groups: groups.as_ptr(), n_groups: 2 };
        CSchema { _name: name, _groups: groups, raw }
    }

    fn last_error() -> String {
        unsafe { CStr::from_ptr(kvpool_last_error()) }.to_string_lossy().into_owned()
    }

    #[test]
    fn session_calls_through_the_c_abi() {
        let d = FakeDaemon::start(sock("capi"), schema(), 64);
        let k = keys(4, 20);
        d.state().put(&k);
        let sch = c_schema();
        let path = CString::new(d.path().to_str().unwrap()).unwrap();
        let name = CString::new("c-client").unwrap();
        let replica = kvpool_proto::frame::encode_body(&spec("n0/c")).unwrap();
        let cfg = kvpool_session_config_t {
            socket_path: path.as_ptr(),
            schema: &sch.raw,
            role: 0,
            client_name: name.as_ptr(),
            numa: -1,
            default_deadline_us: 500_000,
            connect_timeout_ms: 0,
            reconnect_backoff_max_ms: 0,
            lease_ttl_ms: 0,
            reservation_ttl_ms: 0,
            replica_msgpack: replica.as_ptr(),
            replica_len: replica.len(),
            want_pool: 0,
            populate: 0,
            no_map_populate: 0,
            deadline_per_key_ns: 0,
            max_deadline_us: 0,
        };
        let mut s: *mut kvpool_session_t = std::ptr::null_mut();
        unsafe {
            assert_eq!(kvpool_session_connect(&cfg, &mut s), kvpool_status_t::KVPOOL_OK, "{}", last_error());
            let mut epoch = 0;
            assert_eq!(kvpool_session_state(s, &mut epoch), 1);
            assert_eq!(epoch, 1);
            assert!(kvpool_session_wakeup_fd(s) >= 0);
            let ck: Vec<kvpool_key_t> = k.iter().map(|&x| x.into()).collect();

            let mut p = std::mem::zeroed::<kvpool_prefix_t>();
            assert_eq!(kvpool_session_query(s, 8, ck.as_ptr(), 4, 1, 0, 0, &mut p), kvpool_status_t::KVPOOL_OK);
            assert_eq!((p.status, p.ready, p.tiers.host), (kvpool_status_t::KVPOOL_OK, 4, 4));
            assert_eq!(kvpool_session_query(s, 8, ck.as_ptr(), 2, 1, 0, 0, &mut p), kvpool_status_t::KVPOOL_OK);
            assert_eq!(p.status, kvpool_status_t::KVPOOL_SKIPPED);

            let mut slots = [0u32; 4];
            let mut small = kvpool_lease_t { status: kvpool_status_t::KVPOOL_OK, id: 0, epoch: 0, ready: 0, pending: 0, slots: slots.as_mut_ptr(), slots_cap: 2 };
            assert_eq!(kvpool_session_acquire(s, 8, ck.as_ptr(), 4, 0, 1, 0, &mut small), kvpool_status_t::KVPOOL_BUFFER_TOO_SMALL);
            assert!(!last_error().is_empty());
            let mut l = kvpool_lease_t { slots_cap: 4, ..small };
            assert_eq!(kvpool_session_acquire(s, 8, ck.as_ptr(), 4, 0, 1, 0, &mut l), kvpool_status_t::KVPOOL_OK);
            assert_eq!((l.status, l.ready, l.epoch), (kvpool_status_t::KVPOOL_OK, 4, 1));
            assert_eq!(slots, [0, 1, 2, 3]);
            let mut st = kvpool_lease_t { id: 0, ..l };
            assert_eq!(kvpool_session_lease_state(s, l.id, &mut st), kvpool_status_t::KVPOOL_OK);
            assert_eq!((st.status, st.ready), (kvpool_status_t::KVPOOL_OK, 4));
            assert_eq!(kvpool_session_lease_state(s, 999, &mut st), kvpool_status_t::KVPOOL_GONE);
            kvpool_session_extend(s, l.id, 60_000);
            kvpool_session_touch(s, 8, ck.as_ptr(), 4);
            kvpool_session_pin_prefix(s, 8, ck.as_ptr(), 4, 1000);
            kvpool_session_release(s, l.id, 0);

            let fresh: Vec<kvpool_key_t> = keys(2, 21).iter().map(|&x| x.into()).collect();
            let fp: Vec<kvpool_key_t> = parents(&keys(2, 21)).iter().map(|&x| x.into()).collect();
            let mut rslots = [7i64; 2];
            let mut r = kvpool_reservation_t { status: kvpool_status_t::KVPOOL_OK, id: 0, epoch: 0, slots: rslots.as_mut_ptr(), present: 0, full: 0 };
            assert_eq!(kvpool_session_reserve(s, 8, fresh.as_ptr(), fp.as_ptr(), 2, 0, 0, &mut r), kvpool_status_t::KVPOOL_OK);
            assert_eq!(r.status, kvpool_status_t::KVPOOL_OK);
            assert!(rslots.iter().all(|&x| x >= 4));
            kvpool_session_commit(s, r.id, 1, std::ptr::null(), 0);

            let load = kvpool_proto::frame::encode_body(&report(1)).unwrap();
            let events = kvpool_proto::frame::encode_body(&vec![GpuEvent::Cleared]).unwrap();
            assert_eq!(kvpool_session_report(s, load.as_ptr(), load.len(), events.as_ptr(), events.len()), kvpool_status_t::KVPOOL_OK);
            assert_eq!(kvpool_session_report(s, b"\xc1".as_ptr(), 1, std::ptr::null(), 0), kvpool_status_t::KVPOOL_INVALID_ARGUMENT);
            assert_eq!(kvpool_session_flush(s), kvpool_status_t::KVPOOL_OK);
            assert!(wait_until(WAIT, || d.op_count("gpu_events") == 1 && d.live_leases() == 0));
            for op in ["extend", "touch", "pin_prefix", "release", "commit", "report_load"] {
                assert_eq!(d.op_count(op), 1, "{op}");
            }

            let mut ws: [kvpool_wakeup_t; 1] = std::mem::zeroed();
            let mut n = 0;
            assert_eq!(kvpool_session_drain_wakeups(s, ws.as_mut_ptr(), 1, &mut n), kvpool_status_t::KVPOOL_OK);
            assert_eq!((n, ws[0].kind), (1, KVPOOL_WAKEUP_STATE_CHANGED));
            assert_eq!(kvpool_session_drain_wakeups(s, ws.as_mut_ptr(), 1, &mut n), kvpool_status_t::KVPOOL_OK);
            assert_eq!((n, ws[0].kind), (1, KVPOOL_WAKEUP_GPU_RESYNC_REQUESTED));
            assert_eq!(kvpool_session_drain_wakeups(s, ws.as_mut_ptr(), 1, &mut n), kvpool_status_t::KVPOOL_OK);
            assert_eq!(n, 0);
            kvpool_session_close(s);
        }
        assert!(wait_until(WAIT, || d.sessions() == 0));
    }

    #[test]
    fn invalid_arguments_are_reported() {
        let mut s: *mut kvpool_session_t = std::ptr::null_mut();
        unsafe {
            assert_eq!(kvpool_session_connect(std::ptr::null(), &mut s), kvpool_status_t::KVPOOL_INVALID_ARGUMENT);
            assert!(last_error().contains("NULL"));
            let sch = c_schema();
            let cfg = kvpool_session_config_t {
                socket_path: std::ptr::null(),
                schema: &sch.raw,
                role: 0,
                client_name: std::ptr::null(),
                numa: -1,
                default_deadline_us: 0,
                connect_timeout_ms: 0,
                reconnect_backoff_max_ms: 0,
                lease_ttl_ms: 0,
                reservation_ttl_ms: 0,
                replica_msgpack: std::ptr::null(),
                replica_len: 0,
                want_pool: 0,
                populate: 0,
                no_map_populate: 0,
                deadline_per_key_ns: 0,
                max_deadline_us: 0,
            };
            assert_eq!(kvpool_session_connect(&cfg, &mut s), kvpool_status_t::KVPOOL_INVALID_ARGUMENT);
            assert!(last_error().contains("socket_path"));
            assert!(s.is_null());
            let msg = CStr::from_ptr(kvpool_status_str(kvpool_status_t::KVPOOL_DETACHED)).to_str().unwrap();
            assert_eq!(msg, "detached");
        }
    }

    #[test]
    fn router_calls_through_the_c_abi() {
        let r = FakeRouter::start_unix(sock("capi-router"), behave("n1/r0", 0));
        let sch = c_schema();
        let ep = CString::new(r.endpoint()).unwrap();
        let eps = [ep.as_ptr()];
        let cfg = kvpool_router_config_t {
            endpoints: eps.as_ptr(),
            n_endpoints: 1,
            timeout_ms: 500,
            failover_after: 0,
            client_name: std::ptr::null(),
            schemas: &sch.raw,
            n_schemas: 1,
            fallback: 0,
            probe_interval_ms: 0,
        };
        let id = CString::new("req-1").unwrap();
        let schema_name = CString::new("test-schema").unwrap();
        let cand = CString::new("n0/r0").unwrap();
        let cands = [cand.as_ptr()];
        let tokens: Vec<u32> = (0..200).collect();
        let req = kvpool_route_request_t {
            id: id.as_ptr(),
            schema: schema_name.as_ptr(),
            tenant: std::ptr::null(),
            tenant_len: 0,
            adapter: std::ptr::null(),
            adapter_len: 0,
            tokens: tokens.as_ptr(),
            n_tokens: tokens.len(),
            keys: std::ptr::null(),
            n_keys: 0,
            keys_group: 0,
            prompt_tokens: 200,
            extras: std::ptr::null(),
            n_extras: 0,
            cacheable: 1,
            candidates: cands.as_ptr(),
            n_candidates: 1,
        };
        let mut rt: *mut kvpool_router_t = std::ptr::null_mut();
        unsafe {
            assert_eq!(kvpool_router_new(&cfg, &mut rt), kvpool_status_t::KVPOOL_OK, "{}", last_error());
            let mut d: kvpool_route_decision_t = std::mem::zeroed();
            assert_eq!(kvpool_router_route(rt, &req, &mut d), kvpool_status_t::KVPOOL_OK, "{}", last_error());
            assert_eq!(CStr::from_ptr(d.replica.as_ptr()).to_str().unwrap(), "n1/r0");
            assert_eq!(CStr::from_ptr(d.node.as_ptr()).to_str().unwrap(), "n1");
            assert_eq!((d.cached_gpu, d.cached_host, d.from_fallback), (64, 128, 0));
            assert_eq!(d.n_keys, 3);
            let want = schema().keys(8, b"", None, &tokens, &[]).unwrap();
            assert_eq!(BlockKey::from(*d.keys.add(2)), want[2]);
            let attrs: std::collections::BTreeMap<String, String> = kvpool_proto::frame::decode_body(std::slice::from_raw_parts(d.attrs_msgpack, d.attrs_len)).unwrap();
            assert_eq!(attrs["dynamo.instance_id"], "n1/r0-id");
            kvpool_route_decision_free(&mut d);
            assert!(d.keys.is_null() && d.attrs_msgpack.is_null());
            kvpool_router_started(rt, id.as_ptr());
            kvpool_router_finished(rt, id.as_ptr(), 2);
            assert!(wait_until(WAIT, || r.state().finished.len() == 1));
            assert_eq!(r.state().finished[0].1, Outcome::Cancelled);
            kvpool_router_free(rt);
        }
    }

    #[test]
    fn config_fields_reach_the_rust_configs() {
        let sch = c_schema();
        let path = CString::new("/tmp/kvpool-none.sock").unwrap();
        let mut cfg = kvpool_session_config_t {
            socket_path: path.as_ptr(),
            schema: &sch.raw,
            role: 1,
            client_name: std::ptr::null(),
            numa: -1,
            default_deadline_us: 0,
            connect_timeout_ms: 0,
            reconnect_backoff_max_ms: 0,
            lease_ttl_ms: 0,
            reservation_ttl_ms: 0,
            replica_msgpack: std::ptr::null(),
            replica_len: 0,
            want_pool: 1,
            populate: 0,
            no_map_populate: 0,
            deadline_per_key_ns: 0,
            max_deadline_us: 0,
        };
        assert!(unsafe { session_config(&cfg) }.unwrap().map_populate, "MAP_POPULATE by default");
        cfg.no_map_populate = 1;
        assert!(!unsafe { session_config(&cfg) }.unwrap().map_populate);

        let ep = CString::new("/tmp/kvpool-router.sock").unwrap();
        let eps = [ep.as_ptr()];
        let mut rc = kvpool_router_config_t {
            endpoints: eps.as_ptr(),
            n_endpoints: 1,
            timeout_ms: 0,
            failover_after: 0,
            client_name: std::ptr::null(),
            schemas: std::ptr::null(),
            n_schemas: 0,
            fallback: 0,
            probe_interval_ms: 0,
        };
        assert_eq!(unsafe { router_config(&rc) }.unwrap().0.probe_interval, Duration::from_secs(1));
        rc.probe_interval_ms = 50;
        assert_eq!(unsafe { router_config(&rc) }.unwrap().0.probe_interval, Duration::from_millis(50));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn engine_configs_take_device_and_cpus() {
        use engine::*;
        let cpus = [4u32, 5, 6];
        let mut c: kvpool_engine_config_t = unsafe { std::mem::zeroed() };
        c.device = -1;
        let cfg = unsafe { engine_config(1, &c) }.unwrap();
        assert_eq!((cfg.device, cfg.cpus.clone(), cfg.copy_threads), (1, vec![], 3), "the layout's device, the defaults");
        c.device = 2;
        c.cpus = cpus.as_ptr();
        c.n_cpus = cpus.len();
        let cfg = unsafe { engine_config(1, &c) }.unwrap();
        assert_eq!((cfg.device, cfg.cpus), (2, vec![4, 5, 6]));
        c.cpus = std::ptr::null();
        assert!(unsafe { engine_config(1, &c) }.unwrap_err().contains("cpus"));
        assert_eq!(unsafe { engine_config(3, std::ptr::null()) }.unwrap().device, 3);
    }

    /// A C session on `d` (scheduler or worker); the strings live in the
    /// returned holder.
    #[cfg(feature = "cuda")]
    struct CSession {
        _sch: CSchema,
        _path: CString,
        raw: *mut kvpool_session_t,
    }

    #[cfg(feature = "cuda")]
    fn c_session(d: &FakeDaemon, worker: bool) -> CSession {
        let sch = c_schema();
        let path = CString::new(d.path().to_str().unwrap()).unwrap();
        let cfg = kvpool_session_config_t {
            socket_path: path.as_ptr(),
            schema: &sch.raw,
            role: u32::from(worker),
            client_name: std::ptr::null(),
            numa: -1,
            default_deadline_us: 0,
            connect_timeout_ms: 0,
            reconnect_backoff_max_ms: 0,
            lease_ttl_ms: 0,
            reservation_ttl_ms: 0,
            replica_msgpack: std::ptr::null(),
            replica_len: 0,
            want_pool: u32::from(worker),
            populate: 0,
            no_map_populate: 0,
            deadline_per_key_ns: 0,
            max_deadline_us: 0,
        };
        let mut raw = std::ptr::null_mut();
        assert_eq!(unsafe { kvpool_session_connect(&cfg, &mut raw) }, kvpool_status_t::KVPOOL_OK, "{}", last_error());
        CSession { _sch: sch, _path: path, raw }
    }

    #[cfg(feature = "cuda")]
    fn c_layout(base: u64, tensor: &mut Vec<engine::kvpool_tensor_layout_t>, group: &mut Vec<engine::kvpool_group_layout_t>) -> engine::kvpool_kv_layout_t {
        tensor.push(engine::kvpool_tensor_layout_t { base_ptr: base, num_blocks: 16, block_stride_bytes: 4096, page_bytes: 4096, page_offset: 0 });
        group.push(engine::kvpool_group_layout_t { group_id: 8, blocks_per_slot: 1, replication: 0, ranks: 1, tensors: tensor.as_ptr(), n_tensors: 1 });
        engine::kvpool_kv_layout_t { device: 0, groups: group.as_ptr(), n_groups: 1 }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn engines_need_a_worker_pool() {
        use engine::*;
        let d = FakeDaemon::start(sock("engine-sched"), schema(), 16);
        let s = c_session(&d, false);
        let (mut t, mut g) = (Vec::new(), Vec::new());
        let layout = c_layout(0x1000, &mut t, &mut g);
        let mut e: *mut kvpool_engine_t = std::ptr::null_mut();
        unsafe {
            assert_eq!(kvpool_engine_new(s.raw, &layout, std::ptr::null(), &mut e), kvpool_status_t::KVPOOL_DETACHED);
            assert!(last_error().contains("pool"));
            assert_eq!(kvpool_engine_new(std::ptr::null(), &layout, std::ptr::null(), &mut e), kvpool_status_t::KVPOOL_INVALID_ARGUMENT);
            assert!(e.is_null());
            assert_eq!(kvpool_engine_epoch(std::ptr::null()), 0);
            kvpool_session_close(s.raw);
        }
    }

    /// Host -> GPU -> host through the C ABI on CUDA device 0.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a GPU and the kvpool-cuda implementation"]
    fn engine_round_trip_through_the_c_abi() {
        use engine::*;
        type Malloc = unsafe extern "C" fn(*mut *mut libc::c_void, usize) -> i32;
        type Memcpy = unsafe extern "C" fn(*mut libc::c_void, *const libc::c_void, usize, i32) -> i32;
        let lib = ["libcudart.so", "libcudart.so.13", "libcudart.so.12"]
            .iter()
            .map(|n| unsafe { libc::dlopen(CString::new(*n).unwrap().as_ptr(), libc::RTLD_NOW) })
            .find(|h| !h.is_null())
            .expect("libcudart");
        let (malloc, memcpy): (Malloc, Memcpy) = unsafe {
            (
                std::mem::transmute::<*mut libc::c_void, Malloc>(libc::dlsym(lib, c"cudaMalloc".as_ptr())),
                std::mem::transmute::<*mut libc::c_void, Memcpy>(libc::dlsym(lib, c"cudaMemcpy".as_ptr())),
            )
        };
        let mut dev: *mut libc::c_void = std::ptr::null_mut();
        assert_eq!(unsafe { malloc(&mut dev, 16 * 4096) }, 0);

        let d = FakeDaemon::start(sock("engine"), schema(), 16);
        let s = c_session(&d, true);
        let pool = unsafe { (*s.raw).session() }.pool().unwrap();
        let (src, dst) = (pool.slot_addr(8, 0).unwrap(), pool.slot_addr(8, 1).unwrap());
        unsafe { std::ptr::write_bytes(src as *mut u8, 0x5a, 4096) };
        let (mut t, mut g) = (Vec::new(), Vec::new());
        let layout = c_layout(dev as u64, &mut t, &mut g);
        let mut e: *mut kvpool_engine_t = std::ptr::null_mut();
        unsafe {
            let cpus = [0u32, 1, 2];
            let mut cfg: kvpool_engine_config_t = std::mem::zeroed();
            cfg.ranks = 1;
            cfg.numa = -1;
            cfg.device = -1;
            cfg.cpus = cpus.as_ptr();
            cfg.n_cpus = cpus.len();
            assert_eq!(kvpool_engine_new(s.raw, &layout, &cfg, &mut e), kvpool_status_t::KVPOOL_OK, "{}", last_error());
            assert_eq!(kvpool_engine_epoch(e), 1);
            let mut job = 0;
            assert_eq!(kvpool_engine_load(e, 8, 1, [0u32].as_ptr(), 1, [3u32].as_ptr(), 1, 0, 1, &mut job), kvpool_status_t::KVPOOL_OK);
            let mut res: [kvpool_job_result_t; 1] = std::mem::zeroed();
            let mut n = 0;
            assert_eq!(kvpool_engine_wait(e, &job, 1, 10_000, res.as_mut_ptr(), 1, &mut n), kvpool_status_t::KVPOOL_OK);
            assert_eq!((n, res[0].status, res[0].job), (1, kvpool_status_t::KVPOOL_OK, job));
            let mut back = vec![0u8; 4096];
            assert_eq!(memcpy(back.as_mut_ptr().cast(), (dev as *const u8).add(3 * 4096).cast(), 4096, 2), 0);
            assert!(back.iter().all(|&b| b == 0x5a));
            assert_eq!(kvpool_engine_store(e, 8, 1, [3u32].as_ptr(), 1, [1u32].as_ptr(), 1, 0, &mut job), kvpool_status_t::KVPOOL_OK);
            assert_eq!(kvpool_engine_wait(e, &job, 1, 10_000, res.as_mut_ptr(), 1, &mut n), kvpool_status_t::KVPOOL_OK);
            assert_eq!(*(dst as *const u8), 0x5a);
            let mut st: kvpool_staged_t = std::mem::zeroed();
            assert_eq!(kvpool_engine_stage(e, 8, 1, [0u32].as_ptr(), 1, 1, 0, 1, &mut st), kvpool_status_t::KVPOOL_OK, "{}", last_error());
            assert_eq!(kvpool_engine_wait(e, &st.job, 1, 10_000, res.as_mut_ptr(), 1, &mut n), kvpool_status_t::KVPOOL_OK);
            assert_eq!(res[0].status, kvpool_status_t::KVPOOL_OK);
            assert_eq!(kvpool_engine_scatter(e, 8, st.gather_ptr, st.gather_bytes, 1, [5u32].as_ptr(), 1, 0, st.id, 1, &mut job), kvpool_status_t::KVPOOL_OK);
            assert_eq!(kvpool_engine_wait(e, &job, 1, 10_000, res.as_mut_ptr(), 1, &mut n), kvpool_status_t::KVPOOL_OK);
            assert_eq!(res[0].status, kvpool_status_t::KVPOOL_OK);
            assert_eq!(memcpy(back.as_mut_ptr().cast(), (dev as *const u8).add(5 * 4096).cast(), 4096, 2), 0);
            assert!(back.iter().all(|&b| b == 0x5a), "the expedited sharded load wrote block 5");
            assert_eq!(kvpool_engine_load(e, 8, 2, [0u32].as_ptr(), 1, [3u32].as_ptr(), 1, 0, 0, &mut job), kvpool_status_t::KVPOOL_EPOCH_CHANGED);
            assert_eq!(kvpool_engine_poll(e, res.as_mut_ptr(), 1, &mut n), kvpool_status_t::KVPOOL_OK);
            assert_eq!(n, 0);
            kvpool_engine_free(e);
            kvpool_session_close(s.raw);
        }
    }

    #[test]
    fn lease_ids_are_client_chosen_and_unique() {
        let d = FakeDaemon::start(sock("ids"), schema(), 64);
        let k = keys(4, 22);
        d.state().put(&k);
        let s = connect(&d);
        let a = s.acquire(8, &k, &AcquireOptions::default());
        let b = s.acquire(8, &k, &AcquireOptions::default());
        assert_ne!(a.id, b.id);
        assert_ne!(a.id, LeaseId(0));
        assert_eq!(d.live_leases(), 2);
    }
}

