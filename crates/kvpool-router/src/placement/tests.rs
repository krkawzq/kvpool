use kvpool_core::{GpuEvent, QueuedRequest, ReplicaSpec, TransferCounters};
use kvpool_proto::stream::{DirDelta, DirSnapshot, ResetReason};

use super::*;
use crate::sim::{self, chain, daemon_reqs, errors_of, gathers_of, held_of, one_routed, routed_of, Harness};

fn busy(h: &mut Harness, r: &ReplicaName, tokens: u32) {
    h.report(r, vec![QueuedRequest(format!("foreign-{}", h.now), tokens, 0)], vec![], 0, 0, (0, 0.0), TransferCounters::default());
}

fn rn(node: usize, j: usize) -> ReplicaName {
    Harness::rname(node, j)
}

#[test]
fn cached_blocks_are_loaded_wherever_the_request_runs() {
    let mut h = Harness::new(Config::default(), 2, 1);
    let k = chain(1, 12);
    h.publish(0, &k[..10]);
    busy(&mut h, &rn(0, 0), 200_000);
    let o = h.route("r", k.clone());
    let d = one_routed(&o).unwrap();
    assert_eq!(d.replica.name, rn(1, 0));
    assert_eq!((d.cached.total(), d.cached.remote, d.cached.gpu), (640, 640, 0));
    assert_eq!(d.keys, None, "keys input: nothing to return");
    let g = gathers_of(&o);
    assert_eq!(g.len(), 1);
    let (node, g) = &g[0];
    assert_eq!(*node, 1);
    assert_eq!(g.keys.0, k[..10].to_vec());
    assert_eq!((g.parents.0[0], g.parents.0[1]), (BlockKey::NONE, k[0]));
    assert_eq!(g.sources.len(), 1);
    assert_eq!((g.sources[0].node.as_str(), g.sources[0].addr.as_str(), g.sources[0].from, g.sources[0].to), ("n0", "10.0.0.0:7701", 0, 10));
    assert!(g.promote && d.gathering);
}

#[test]
fn remote_disk_only_blocks_cost_their_promotion_at_the_source() {
    let route = |host_used: u32| {
        let mut h = Harness::new(Config { disk_bytes_per_s: 2e8, ..Config::default() }, 2, 1);
        let k = chain(70, 40);
        h.publish(0, &k[..32]);
        h.host_usage(0, 1_000, host_used);
        busy(&mut h, &rn(0, 0), 2_000_000);
        let d = one_routed(&h.route("r", k)).unwrap();
        assert_eq!(d.replica.name, rn(1, 0));
        assert_eq!((d.cached.remote, d.cached.disk), (32 * 64, 0), "remote blocks stay remote, wherever they sit at the source");
        d.est_ttft_ms
    };
    // All 32 held blocks in host memory, then all on disk: the source must
    // promote 3.7 MB at 200 MB/s (18.7 ms) before they can be read.
    let (hot, cold) = (route(32), route(0));
    assert!((cold - hot - 18.7).abs() < 2.0, "hot {hot} ms, cold {cold} ms");
}

#[test]
fn local_pool_hits_are_split_into_host_and_disk_by_node_usage() {
    let mut h = Harness::new(Config::default(), 1, 1);
    let k = chain(71, 40);
    h.publish(0, &k[..32]);
    h.host_usage(0, 1_000, 16);
    let d = one_routed(&h.route("r", k)).unwrap();
    assert_eq!((d.cached.gpu, d.cached.host, d.cached.disk, d.cached.remote), (0, 16 * 64, 16 * 64, 0));
}

#[test]
fn every_candidate_is_scored_not_only_the_longest_prefix() {
    for (policy, expect) in [(Policy::Ttft, rn(0, 1)), (Policy::LongestPrefix, rn(0, 0))] {
        let mut h = Harness::new(Config { policy, ..Config::default() }, 1, 2);
        let k = chain(2, 60);
        h.gpu_events(&rn(0, 0), vec![GpuEvent::Snapshot { group: 8, keys: KeyList(k[..40].to_vec()) }]);
        h.gpu_events(&rn(0, 1), vec![GpuEvent::Snapshot { group: 8, keys: KeyList(k[..30].to_vec()) }]);
        // Long resident: no longer expected to be published.
        h.advance(10.0);
        busy(&mut h, &rn(0, 0), 200_000);
        let d = one_routed(&h.route("r", k.clone())).unwrap();
        assert_eq!(d.replica.name, expect, "{policy}");
    }
}

#[test]
fn gpu_hits_win_unless_the_replica_is_overloaded() {
    let mut h = Harness::new(Config::default(), 1, 2);
    let k = chain(3, 8);
    h.gpu_events(&rn(0, 0), vec![GpuEvent::Snapshot { group: 8, keys: KeyList(k[..4].to_vec()) }]);
    h.advance(100.0);
    let d = one_routed(&h.route("a", k.clone())).unwrap();
    assert_eq!((d.replica.name.clone(), d.cached.gpu), (rn(0, 0), 256));
    h.finished("a");
    busy(&mut h, &rn(0, 0), 100_000);
    let d = one_routed(&h.route("b", k.clone())).unwrap();
    assert_eq!((d.replica.name.clone(), d.cached.total()), (rn(0, 1), 0), "a long queue costs more than recomputing 256 tokens");
}

#[test]
fn a_prefix_in_flight_is_waited_for_then_reused() {
    let mut h = Harness::new(Config::default(), 2, 1);
    let k = chain(4, 60);
    let q = one_routed(&h.route("q", k[..40].to_vec())).unwrap();
    assert_eq!(q.cached.total(), 0);
    let a = h.route("r", k.clone());
    assert_eq!(held_of(&a).len(), 1, "{a:?}");
    let k2 = [k[..40].to_vec(), chain(99, 20)].concat();
    assert_eq!(held_of(&h.route("r2", k2)).len(), 1);
    assert_eq!(h.router.held(), 2);
    h.advance(0.3);
    let other = if q.replica.name == rn(0, 0) { rn(1, 0) } else { rn(0, 0) };
    busy(&mut h, &other, 400_000);
    let o = h.started("q");
    let ds = routed_of(&o);
    assert_eq!(ds.len(), 2, "both waiters are released: {o:?}");
    for d in &ds {
        assert_eq!((d.replica.name.clone(), d.cached.gpu), (q.replica.name.clone(), 40 * 64));
        assert!(d.held_ms >= 300);
    }
    assert_eq!(h.router.counters.hold_released, 2);
    assert_eq!(h.router.held(), 0);
}

#[test]
fn a_failed_predecessor_releases_the_hold() {
    let mut h = Harness::new(Config::default(), 1, 2);
    let k = chain(5, 40);
    one_routed(&h.route("q", k.clone())).unwrap();
    assert_eq!(held_of(&h.route("r", k.clone())).len(), 1);
    let o = h.finished_as("q", Outcome::Failed);
    let d = one_routed(&o).unwrap();
    assert_eq!((d.id.as_str(), d.cached.total()), ("r", 0));
    // `r` computes the prefix itself now, so a third request waits for it.
    assert_eq!(held_of(&h.route("s", k)).len(), 1);
}

#[test]
fn a_far_away_predecessor_is_not_waited_for() {
    let mut h = Harness::new(Config::default(), 1, 2);
    let k = chain(6, 40);
    // The predecessor sits behind a long queue: waiting costs more than
    // computing the prefix again elsewhere.
    busy(&mut h, &rn(0, 0), 2_000_000);
    let mut req = Harness::request("q", k.clone(), 40 * 64);
    req.candidates = vec![rn(0, 0)];
    one_routed(&h.route_req(req)).unwrap();
    let o = h.route("r", k);
    assert!(held_of(&o).is_empty(), "{o:?}");
    assert_eq!(one_routed(&o).unwrap().replica.name, rn(0, 1));
}

#[test]
fn a_request_waits_for_blocks_being_published() {
    let mut h = Harness::new(Config::default(), 2, 1);
    // Long enough that waiting a second beats computing it again.
    let k = chain(7, 1100);
    let q = one_routed(&h.route("q", k[..1000].to_vec())).unwrap();
    let qnode = if q.replica.name == rn(0, 0) { 0 } else { 1 };
    h.advance(1.0);
    h.started("q");
    busy(&mut h, &q.replica.name, 400_000);
    let o = h.route("r", k.clone());
    let held = held_of(&o);
    assert_eq!(held.len(), 1, "the other replica waits for publication: {o:?}");
    assert!((900..=1100).contains(&held[0].until_ms), "{held:?}");
    assert!(h.advance(0.5).is_empty());
    let o = h.publish(qnode, &k[..1000]);
    let d = one_routed(&o).unwrap();
    assert_ne!(d.replica.name, q.replica.name);
    assert_eq!((d.cached.total(), d.cached.remote), (1000 * 64, 1000 * 64));
    let g = gathers_of(&o);
    assert_eq!(g[0].1.sources.len(), 1);
    assert_eq!(g[0].1.sources[0].node, sim::node_name(qnode));
}

#[test]
fn uncacheable_requests_are_placed_by_load_only() {
    let mut h = Harness::new(Config::default(), 1, 2);
    let k = chain(8, 40);
    h.publish(0, &k);
    one_routed(&h.route("q", chain(9, 40))).unwrap();
    let mut req = Harness::request("u", chain(9, 40), 40 * 64);
    req.cacheable = false;
    let o = h.route_req(req);
    let d = one_routed(&o).unwrap();
    assert!(held_of(&o).is_empty() && gathers_of(&o).is_empty());
    assert_eq!(d.cached.total(), 0);
    // And it computes nothing others would wait for.
    let mut req = Harness::request("u2", chain(10, 40), 40 * 64);
    req.cacheable = false;
    one_routed(&h.route_req(req)).unwrap();
    assert!(held_of(&h.route("c", chain(10, 40))).is_empty());
    assert_eq!(h.router.counters.routed[0], 2);
}

#[test]
fn a_detached_replica_is_priced_without_its_pool() {
    let mut h = Harness::new(Config::default(), 1, 2);
    let k = chain(11, 40);
    h.publish(0, &k);
    h.set_attached(&rn(0, 1), false);
    let mut req = Harness::request("a", k.clone(), 40 * 64 + 10);
    req.candidates = vec![rn(0, 1)];
    let o = h.route_req(req);
    let d = one_routed(&o).unwrap();
    assert_eq!((d.cached.total(), d.gathering), (0, false));
    assert!(gathers_of(&o).is_empty());
    let d = one_routed(&h.route("b", k)).unwrap();
    assert_eq!(d.replica.name, rn(0, 0), "the attached replica loads the pool");
    let st = h.router.stats(h.now);
    assert_eq!(st.counters["kvpool_router_replica_state{replica=\"n0/r1\",state=\"detached\"}"], 1.0);
}

#[test]
fn reregistration_replaces_the_old_generation() {
    let mut h = Harness::new(Config::default(), 1, 2);
    let k = chain(12, 40);
    h.gpu_events(&rn(0, 0), vec![GpuEvent::Snapshot { group: 8, keys: KeyList(k.clone()) }]);
    let mut req = Harness::request("a", k.clone(), 40 * 64 + 10);
    req.candidates = vec![rn(0, 0)];
    one_routed(&h.route_req(req)).unwrap();
    assert_eq!(held_of(&h.route("b", [k.clone(), chain(13, 20)].concat())).len(), 0);
    assert_eq!(h.router.inflight(), 2);
    h.reregister(&rn(0, 0), true);
    let id = h.router.view.by_name(&rn(0, 0)).unwrap();
    let rep = h.router.view.rep(id);
    assert_eq!(rep.generation.0, 2);
    assert!(rep.gpu.is_empty() && rep.report.is_none());
    assert!(h.router.phase("a").is_none(), "bookings of the old generation are gone");
    assert_eq!(h.router.counters.reregistrations, 1);
    let d = one_routed(&h.route("c", k)).unwrap();
    assert_eq!((d.replica.generation.0, d.cached.gpu), (if d.replica.name == rn(0, 0) { 2 } else { 1 }, 0));
    for _ in 0..200 {
        h.reregister(&rn(0, 1), true);
    }
    assert_eq!(h.router.view.replica_slots(), 2);
}

/// `name` as registered on `node` in the harness, with its daemon-local
/// generation, attachment and registration time.
fn claim(h: &Harness, node: usize, name: &ReplicaName, generation: u64, attached: bool, since_ms: u64) -> ReplicaState {
    let spec = ReplicaSpec { name: name.clone(), node: sim::node_name(node), schema_fp: h.schema.fingerprint, gpu_capacity_blocks: 10_000, attrs: Default::default() };
    ReplicaState { spec, generation: ReplicaGeneration(generation), attached, since_ms }
}

fn placed(h: &Harness, name: &ReplicaName) -> Option<(NodeId, u64, bool)> {
    let r = h.router.view.by_name(name)?;
    let rep = h.router.view.rep(r);
    Some((rep.node, rep.generation.0, rep.attached))
}

#[test]
fn a_replica_moving_to_another_node_follows_its_attached_registration() {
    let mut h = Harness::new(Config::default(), 3, 1);
    let m = rn(0, 0);
    // Registered five times on n0; its engine restarts on n1, whose daemon
    // starts the name at generation 1.
    h.replicas[0][0] = claim(&h, 0, &m, 5, true, 1_000);
    h.send_replicas(0);
    assert_eq!(placed(&h, &m), Some((0, 5, true)));
    h.replicas[0][0] = claim(&h, 0, &m, 5, false, 2_000);
    h.send_replicas(0);
    let rereg = h.router.counters.reregistrations;
    let c = claim(&h, 1, &m, 1, true, 2_100);
    h.replicas[1].push(c);
    h.send_replicas(1);
    assert_eq!(placed(&h, &m), Some((1, 1, true)), "the attached registration replaces the old node's detached one");
    assert_eq!(h.router.counters.reregistrations, rereg + 1);
    // The old node's later frames do not take it back.
    h.send_replicas(0);
    assert_eq!(placed(&h, &m), Some((1, 1, true)));
    // A load report is taken from the node the replica is placed on only.
    let d = one_routed(&h.route("a", chain(30, 8))).unwrap();
    assert!(d.replica.name != m || d.replica.node == "n1", "{d:?}");

    // Both attached (n1's daemon has not seen the session close yet when
    // the engine registers on n2): the newer registration wins.
    let c = claim(&h, 2, &m, 1, true, 3_000);
    h.replicas[2].push(c);
    h.send_replicas(2);
    assert_eq!(placed(&h, &m), Some((2, 1, true)));
    // An older attached registration does not displace it.
    h.replicas[1].last_mut().unwrap().since_ms = 2_500;
    h.send_replicas(1);
    assert_eq!(placed(&h, &m), Some((2, 1, true)));
    // n2 detaches it while n1 is still attached: n1 is current again.
    h.replicas[2].last_mut().unwrap().attached = false;
    h.send_replicas(2);
    assert_eq!(placed(&h, &m), Some((1, 1, true)));
    // The current node drops it, or goes down: the best remaining
    // registration takes over, and none left removes it.
    h.replicas[1].pop();
    h.send_replicas(1);
    assert_eq!(placed(&h, &m), Some((2, 1, false)), "n2 detached later than n0");
    h.down(2);
    assert_eq!(placed(&h, &m), Some((0, 5, false)));
    h.replicas[0].remove(0);
    h.send_replicas(0);
    assert_eq!(placed(&h, &m), None);

    // Equal registrations pick the same node in any arrival order.
    let mut first = Vec::new();
    for order in [[0usize, 1], [1, 0]] {
        let mut h = Harness::new(Config::default(), 2, 0);
        let x = rn(5, 0);
        for n in order {
            h.replicas[n] = vec![claim(&h, n, &x, 3, true, 7)];
            h.send_replicas(n);
        }
        first.push(placed(&h, &x).unwrap().0);
    }
    assert_eq!(first, vec![0, 0], "the smaller node name");
}

#[test]
fn a_gap_in_deltas_buffered_during_a_snapshot_resyncs_at_once() {
    let mut h = Harness::new(Config::default(), 1, 1);
    let k = chain(31, 1);
    let shard = k[0].shard();
    let seq = h.shard_seq(0, shard as usize);
    let part = DirSnapshot { shard, seq, keys: KeyList::default(), last: false };
    assert!(h.feed(0, DaemonResponse::DirSnapshot(part)).is_empty());
    let d = |base: u64| DirDelta { shard, base_seq: base, seq: base + 1, present: KeyList(k.clone()), absent: KeyList::default() };
    assert!(h.feed(0, DaemonResponse::DirDelta(d(seq + 1))).is_empty(), "buffered");
    let last = DirSnapshot { shard, seq, keys: KeyList::default(), last: true };
    let reqs = daemon_reqs(&h.feed(0, DaemonResponse::DirSnapshot(last)));
    assert_eq!(reqs.len(), 1, "{reqs:?}");
    assert!(matches!(&reqs[0], (0, DaemonRequest::Resync(r)) if r.shard == shard));
}

#[test]
fn reports_reconcile_bookings() {
    let mut h = Harness::new(Config::default(), 1, 1);
    let r0 = rn(0, 0);
    let k = chain(14, 40);
    one_routed(&h.route("chatcmpl-1", k.clone())).unwrap();
    h.publish(0, &k[..10]);
    // Engines append suffixes to the frontend's id.
    h.report(&r0, vec![QueuedRequest("chatcmpl-1-abc".into(), 40 * 64 + 10, 0)], vec![], 0, 0, (0, 0.0), TransferCounters::default());
    assert_eq!(h.router.phase("chatcmpl-1"), Some(Phase::Queued));
    h.report(&r0, vec![], vec![QueuedRequest("chatcmpl-1-abc".into(), 40 * 64 + 10, 640)], 0, 0, (0, 0.0), TransferCounters::default());
    assert_eq!(h.router.phase("chatcmpl-1"), Some(Phase::Prefilling));
    // Gone from both queues: it started.
    h.report(&r0, vec![], vec![], 1, 3000, (0, 0.0), TransferCounters::default());
    assert_eq!(h.router.phase("chatcmpl-1"), Some(Phase::Decoding));
    assert_eq!(h.router.counters.implicit_starts, 1);
    let st = h.router.stats(h.now);
    assert_eq!(st.counters["kvpool_router_gpu_view_error_tokens_count"], 1.0);
}

#[test]
fn prefill_rates_and_bandwidths_are_calibrated_from_reports() {
    let mut h = Harness::new(Config::default(), 2, 1);
    let r0 = rn(0, 0);
    for i in 1..=200u64 {
        h.advance(0.05);
        let x = TransferCounters { h2d_bytes: i * 100_000_000, h2d_busy_us: i * 20_000, ..Default::default() };
        h.report(&r0, vec![], vec![], 0, 0, (8192, 400.0), x);
        h.node_stats(0, kvpool_proto::stream::XferStat { bytes: i * 1_000_000_000, ops: i, busy_us: i * 100_000, failures: 0 }, 0);
    }
    let st = h.router.stats(h.now);
    let rate = st.counters["kvpool_router_calibrated_prefill_tokens_per_second{replica=\"n0/r0\"}"];
    assert!((rate - 8192.0 / 0.4 * (1.0 + 4096.0 / 262_144.0)).abs() / rate < 0.02, "{rate}");
    let h2d = st.counters["kvpool_router_calibrated_bandwidth_bytes_per_second{node=\"n0\",path=\"h2d\"}"];
    assert!((h2d - 5e9).abs() / 5e9 < 0.05, "{h2d}");
    let rdma = st.counters["kvpool_router_calibrated_bandwidth_bytes_per_second{node=\"n0\",path=\"rdma\"}"];
    assert!((rdma - 10e9).abs() / 10e9 < 0.05, "{rdma}");
}

#[test]
fn directory_gaps_are_resynchronised_per_shard() {
    let mut h = Harness::new(Config::default(), 1, 1);
    let k = chain(15, 200);
    let shard = k[0].shard() as usize;
    h.publish(0, &k[..100]);
    h.lose_delta(0, shard);
    let o = h.publish(0, &k);
    let reqs = daemon_reqs(&o);
    assert_eq!(reqs.len(), 1, "only the shard with the gap: {reqs:?}");
    assert!(matches!(&reqs[0], (0, DaemonRequest::Resync(r)) if r.shard as usize == shard));
    assert_eq!(h.router.view.nodes[0].dir_resyncs, 1);
    let o = h.snapshot(0, shard as u16, &k);
    assert!(o.is_empty());
    assert!(h.router.view.dir_holders(k[0]).is_some_and(|s| s.contains(0)));
    // A reset from the daemon is not a gap.
    h.feed(0, DaemonResponse::DirReset(kvpool_proto::stream::DirReset { shard: shard as u16, reason: ResetReason::Backlog }));
    assert!(daemon_reqs(&h.heartbeat(0)).is_empty());
    h.snapshot(0, shard as u16, &k[..1]);
    assert!(h.router.view.dir_holders(k[0]).is_some_and(|s| s.contains(0)));
    assert_eq!(h.router.view.nodes[0].dir_resets[0], 1);
}

#[test]
fn route_errors() {
    let mut h = Harness::new(Config::default(), 1, 1);
    one_routed(&h.route("a", chain(16, 4))).unwrap();
    let e = errors_of(&h.route("a", chain(16, 4)));
    assert!(matches!(e.as_slice(), [WireError::BadRequest { .. }]), "{e:?}");
    let mut req = Harness::request("b", chain(16, 4), 300);
    req.schema = "other".into();
    assert!(matches!(errors_of(&h.route_req(req)).as_slice(), [WireError::SchemaMismatch { .. }]));
    let mut req = Harness::request("c", chain(16, 4), 300);
    req.candidates = vec![sim::name("n9/r9")];
    assert!(matches!(errors_of(&h.route_req(req)).as_slice(), [WireError::Gone]));
    let mut req = Harness::request("d", chain(16, 4), 300);
    req.input = RouteInput::Keys { group: 9, keys: KeyList(chain(16, 4)) };
    assert!(matches!(errors_of(&h.route_req(req)).as_slice(), [WireError::BadRequest { .. }]));
    h.down(0);
    assert!(matches!(errors_of(&h.route("e", chain(16, 4))).as_slice(), [WireError::Gone]), "a lost node's replicas are not candidates");
    assert_eq!(h.router.inflight(), 0, "and their bookings are gone");
}

#[test]
fn a_cancelled_hold_closes_its_stream() {
    let mut h = Harness::new(Config::default(), 1, 2);
    let k = chain(17, 40);
    one_routed(&h.route("q", k.clone())).unwrap();
    assert_eq!(held_of(&h.route("r", k.clone())).len(), 1);
    let o = h.finished("r");
    assert!(matches!(errors_of(&o).as_slice(), [WireError::Gone]));
    assert_eq!((h.router.held(), h.router.counters.hold_cancelled), (0, 1));
    // A closed connection drops its holds without replies.
    assert_eq!(held_of(&h.route("s", k)).len(), 1);
    h.router.conn_closed(h.now, 1);
    assert_eq!(h.router.held(), 0);
}

#[test]
fn stats_use_the_registry_names() {
    let mut h = Harness::new(Config::default(), 1, 1);
    one_routed(&h.route("a", chain(18, 4))).unwrap();
    h.router.observe_route_seconds(0.0002);
    let st = h.router.stats(h.now);
    for name in [
        concat!("kvpool_router_info{role=\"primary\",version=\"", env!("CARGO_PKG_VERSION"), "\"}"),
        "kvpool_router_active",
        "kvpool_router_route_seconds_count",
        "kvpool_router_routes_total{cacheable=\"true\",result=\"routed\"}",
        "kvpool_router_prompt_tokens_total",
        "kvpool_router_cached_tokens_total{tier=\"gpu\"}",
        "kvpool_router_inflight",
        "kvpool_router_held",
        "kvpool_router_hold_seconds_count",
        "kvpool_router_hold_expired_total",
        "kvpool_router_gathers_total{result=\"ok\"}",
        "kvpool_router_gather_blocks_total{kind=\"pull\"}",
        "kvpool_router_calibrated_bandwidth_bytes_per_second{node=\"n0\",path=\"rdma\"}",
        "kvpool_router_calibrated_prefill_tokens_per_second{replica=\"n0/r0\"}",
        "kvpool_router_estimated_ttft_seconds{replica=\"n0/r0\"}",
        "kvpool_router_ttft_error_seconds_count",
        "kvpool_router_replica_state{replica=\"n0/r0\",state=\"attached\"}",
        "kvpool_router_replica_generation{replica=\"n0/r0\"}",
        "kvpool_router_replica_reregistrations_total",
        "kvpool_router_gpu_view_mode{mode=\"speculative\",replica=\"n0/r0\"}",
        "kvpool_router_gpu_event_gaps_total{replica=\"n0/r0\"}",
        "kvpool_router_gpu_view_error_tokens_count",
        "kvpool_router_gpu_visibility_blocks_total",
        "kvpool_router_directory_entries{node=\"n0\"}",
        "kvpool_router_dir_resyncs_total{node=\"n0\"}",
        "kvpool_router_daemon_connected{node=\"n0\"}",
    ] {
        assert!(st.counters.contains_key(name), "{name} missing");
    }
    assert_eq!(st.counters["kvpool_router_routes_total{cacheable=\"true\",result=\"routed\"}"], 1.0);
    assert_eq!(st.info["policy"], "ttft");
    assert!(h.router.exposition(h.now).text.contains("# TYPE kvpool_router_routes_total counter"));
}

#[test]
fn speculative_entries_follow_first_tokens_and_expire() {
    let cfg = Config { spec_ttl_s: 10.0, ..Config::default() };
    let mut h = Harness::new(cfg, 1, 2);
    let k = chain(19, 30);
    let q = one_routed(&h.route("q", k.clone())).unwrap();
    h.started("q");
    let id = h.router.view.by_name(&q.replica.name).unwrap();
    assert_eq!(h.router.view.rep(id).gpu.len(), 30);
    h.advance(11.0);
    assert!(h.router.view.rep(id).gpu.is_empty(), "speculative entries expire");
    assert_eq!(h.router.view.gpu_index_len(), 0);
}

/// Both replicas report GPU events (empty views).
fn events_harness() -> Harness {
    let mut h = Harness::new(Config::default(), 1, 2);
    for j in 0..2 {
        h.gpu_events(&rn(0, j), vec![GpuEvent::Snapshot { group: 8, keys: KeyList::default() }]);
    }
    h
}

fn gpu_len(h: &Harness, r: &ReplicaName) -> usize {
    h.router.view.rep(h.router.view.by_name(r).unwrap()).gpu.len()
}

#[test]
fn a_completed_prompt_is_visible_on_its_replica_before_its_events_arrive() {
    let mut h = events_harness();
    let k = chain(30, 20);
    let d = one_routed(&h.route("t1", k.clone())).unwrap();
    let r = d.replica.name.clone();
    h.started("t1");
    // A decode longer than the first-token window.
    h.advance(h.router.cfg.spec_confirm_s + 0.5);
    assert_eq!(gpu_len(&h, &r), 0);
    h.finished("t1");
    assert_eq!(gpu_len(&h, &r), 20);
    assert_eq!(h.router.counters.gpu_visibility_blocks, 20);
    let next = [k.clone(), chain(31, 4)].concat();
    let d = one_routed(&h.route("t2", next.clone())).unwrap();
    assert_eq!((d.replica.name.clone(), d.cached.gpu), (r.clone(), 20 * 64), "the next turn follows the prompt");
    h.finished_as("t2", Outcome::Cancelled);
    // No `stored` event: the window closes.
    h.advance(h.router.cfg.gpu_visibility_s + 0.1);
    assert_eq!(gpu_len(&h, &r), 0);
    assert_eq!(h.router.view.gpu_index_len(), 0);
    assert_eq!(one_routed(&h.route("t3", next)).unwrap().cached.gpu, 0);
}

#[test]
fn stored_events_confirm_a_completed_prompt() {
    let mut h = events_harness();
    let k = chain(32, 20);
    let r = one_routed(&h.route("t1", k.clone())).unwrap().replica.name;
    h.started("t1");
    h.finished("t1");
    h.gpu_events(&r, vec![GpuEvent::Stored { group: 8, parent: BlockKey::NONE, keys: KeyList(k.clone()) }]);
    h.advance(h.router.cfg.spec_confirm_s + h.router.cfg.gpu_visibility_s + 1.0);
    let g = &h.router.view.rep(h.router.view.by_name(&r).unwrap()).gpu;
    assert_eq!((g.len(), g.confirmed_len()), (20, 20));
    let d = one_routed(&h.route("t2", k)).unwrap();
    assert_eq!((d.replica.name, d.cached.gpu), (r, 20 * 64));
}

#[test]
fn failed_cancelled_and_held_requests_add_nothing_at_finish() {
    let mut h = events_harness();
    let k = chain(33, 40);
    let r = one_routed(&h.route("q", k.clone())).unwrap().replica.name;
    assert_eq!(held_of(&h.route("w", k.clone())).len(), 1);
    // The held request ends: the stream closes, nothing joins a GPU view.
    assert!(matches!(errors_of(&h.finished("w")).as_slice(), [WireError::Gone]));
    h.finished_as("q", Outcome::Failed);
    let mut req = Harness::request("c", chain(34, 10), 10 * 64);
    req.candidates = vec![r.clone()];
    one_routed(&h.route_req(req)).unwrap();
    h.finished_as("c", Outcome::Cancelled);
    assert_eq!((gpu_len(&h, &rn(0, 0)), gpu_len(&h, &rn(0, 1))), (0, 0));
    assert_eq!(h.router.counters.gpu_visibility_blocks, 0);
    assert_eq!(one_routed(&h.route("s", k)).unwrap().cached.gpu, 0);
}

#[test]
fn sim_restarts() {
    sim::restarts(300).unwrap();
}

#[test]
fn sim_multimodal() {
    sim::multimodal().unwrap();
}

#[test]
fn sim_scale_small() {
    sim::scale(8, 32, 100, 300, 32).unwrap();
}

#[test]
fn sim_gpu_gap() {
    sim::gpu_gap().unwrap();
}

#[test]
fn sim_expiry() {
    sim::expiry().unwrap();
}

#[test]
fn sim_failover() {
    sim::failover().unwrap();
}

#[test]
fn sim_agentic_small() {
    let p = sim::AgenticParams { sessions: 12, duration_s: 90.0, warmup_s: 20.0, first_prompt_mean: 20_000.0, ..Default::default() };
    let r = sim::agentic(&p, Policy::Ttft).unwrap();
    assert!(r.requests > 20 && r.hit_rate > 0.5, "{r:?}");
}

#[test]
fn a_report_older_than_a_requests_start_or_end_does_not_queue_it_again() {
    let mut h = Harness::new(Config::default(), 1, 1);
    let idle = one_routed(&h.route("probe-0", chain(42, 4))).unwrap().est_ttft_ms;
    h.finished("probe-0");
    let d = one_routed(&h.route("x", chain(41, 40))).unwrap();
    let r = d.replica.name.clone();
    let queued = one_routed(&h.route("probe-q", chain(46, 4))).unwrap().est_ttft_ms;
    h.finished("probe-q");
    assert!(queued > idle + 1.0, "x is ahead while it is booked: {queued} vs {idle}");
    // The replica reported the prompt prefilling just before its first token.
    h.report(&r, vec![], vec![QueuedRequest("x-0".into(), 40 * 64, 0)], 0, 0, (0, 0.0), TransferCounters::default());
    h.started("x");
    h.finished("x");
    let after_end = one_routed(&h.route("probe-1", chain(43, 4))).unwrap();
    assert!(after_end.est_ttft_ms <= idle + 1.0, "a finished prompt is not ahead of new requests: {} vs {idle}", after_end.est_ttft_ms);
    h.finished("probe-1");
    // A report sent before the end but received after it lists it again.
    h.report(&r, vec![], vec![QueuedRequest("x-0".into(), 40 * 64, 0)], 0, 0, (0, 0.0), TransferCounters::default());
    let d = one_routed(&h.route("probe-2", chain(44, 4))).unwrap();
    assert!(d.est_ttft_ms <= idle + 1.0, "a late report of a finished request: {} vs {idle}", d.est_ttft_ms);
    // Work of requests the router does not know still counts.
    busy(&mut h, &r, 40 * 64);
    h.finished("probe-2");
    let d = one_routed(&h.route("probe-3", chain(45, 4))).unwrap();
    assert!(d.est_ttft_ms > idle + 1.0, "{d:?}");
}

fn lookup_of<'a>(r: &'a LookupReply, name: &ReplicaName) -> &'a ReplicaLookup {
    r.replicas.iter().find(|x| &x.name == name).expect("replica in the lookup")
}

#[test]
fn a_lookup_reports_what_a_route_would_reuse_and_changes_nothing() {
    let mut h = Harness::new(Config::default(), 2, 1);
    let k = chain(80, 12);
    h.publish(0, &k[..10]);
    busy(&mut h, &rn(0, 0), 200_000);
    h.collect();
    let r = h.lookup(k.clone(), 12 * 64 + 10).unwrap();
    assert_eq!((r.prompt_tokens, r.hit_tokens, r.replicas.len()), (778, 640, 2));
    let (a, b) = (lookup_of(&r, &rn(0, 0)), lookup_of(&r, &rn(1, 0)));
    assert_eq!((a.hit_tokens, b.hit_tokens), (640, 640), "pullable blocks count on every node");
    assert!(a.attached && b.attached);
    assert!(a.queued_tokens > 100_000 && b.queued_tokens == 0, "{} {}", a.queued_tokens, b.queued_tokens);
    assert_eq!((a.waiting, b.waiting), (1, 0));
    assert!(h.collect().is_empty(), "no gather, no reply");
    assert_eq!((h.router.inflight(), h.router.held(), h.router.counters.lookups), (0, 0, 1));
    assert_eq!(h.router.counters.routed, [0, 0]);
    // The route afterwards sees the same prefix.
    let d = one_routed(&h.route("r", k)).unwrap();
    assert_eq!((d.replica.name.clone(), d.cached.total()), (rn(1, 0), 640));
}

#[test]
fn a_lookup_does_not_make_a_standby_active() {
    let mut h = Harness::new(Config { standby: true, ..Config::default() }, 1, 1);
    let k = chain(81, 8);
    h.publish(0, &k);
    assert!(!h.router.is_active(h.now));
    let r = h.lookup(k, 8 * 64 + 1).unwrap();
    assert_eq!(r.hit_tokens, 512);
    assert!(!h.router.is_active(h.now));
}

#[test]
fn lookup_hits_are_capped_and_short_ones_dropped() {
    let mut h = Harness::new(Config::default(), 1, 1);
    let k = chain(82, 8);
    h.publish(0, &k);
    assert_eq!(h.lookup(k.clone(), 8 * 64).unwrap().hit_tokens, 8 * 64 - 1, "the last prompt token is always computed");
    let short = chain(83, 4);
    h.publish(0, &short[..2]);
    assert_eq!(h.lookup(short, 4 * 64).unwrap().hit_tokens, 0, "128 tokens are under min_useful_hit_tokens");
    assert_eq!(h.lookup(chain(84, 4), 0).unwrap().prompt_tokens, 256, "prompt from the keys");
}

#[test]
fn lookup_errors() {
    let mut h = Harness::new(Config::default(), 1, 1);
    let mut req = LookupRequest {
        schema: "nope".into(),
        tenant: Vec::new(),
        adapter: None,
        input: RouteInput::Keys { group: 8, keys: KeyList(chain(85, 2)) },
        prompt_tokens: 0,
        extra_block_hashes: Vec::new(),
        candidates: Vec::new(),
    };
    assert!(matches!(h.router.lookup(h.now, req.clone(), None), Err(WireError::SchemaMismatch { .. })));
    req.schema = "dsv41-flash-tp4".into();
    req.input = RouteInput::Keys { group: 3, keys: KeyList(chain(85, 2)) };
    assert!(matches!(h.router.lookup(h.now, req, None), Err(WireError::BadRequest { .. })));
    assert_eq!((h.router.counters.lookups, h.router.counters.lookup_errors), (0, 2));
}
