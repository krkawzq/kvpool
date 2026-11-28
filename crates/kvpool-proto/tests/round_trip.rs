use std::collections::BTreeMap;
use std::fmt::Debug;
use std::io::{Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::net::UnixStream;

use kvpool_core::pool::{SegmentInfo, SlotClass};
use kvpool_core::*;
use kvpool_proto::frame::*;
use kvpool_proto::front::*;
use kvpool_proto::hello::*;
use kvpool_proto::peer::*;
use kvpool_proto::session::*;
use kvpool_proto::stream::*;
use kvpool_proto::*;
use serde::de::DeserializeOwned;
use serde::Serialize;

fn keys(n: u128) -> KeyList {
    KeyList((1..=n).map(|i| BlockKey(i * 0x1_0000_0000_0000_0001 + u128::MAX / 3)).collect())
}

fn schema() -> Schema {
    Schema {
        name: "dsv41-flash-tp4".into(),
        fingerprint: 0xd5f41a64,
        block_tokens: 64,
        min_useful_hit_tokens: 192,
        groups: vec![GroupSpec {
            id: 8,
            kind: GroupKind::Full,
            bytes_per_block: 116_928,
            replication: Replication::Replicated { ranks: 4 },
            cacheable: true,
            block_tokens: None,
        }],
    }
}

fn name(s: &str) -> ReplicaName {
    ReplicaName::new(s).unwrap()
}

fn spec() -> ReplicaSpec {
    let mut attrs = BTreeMap::new();
    attrs.insert("dynamo.instance_id".into(), "7668681961336819045".into());
    attrs.insert("dp_rank".into(), "0".into());
    ReplicaSpec { name: name("n0/r1"), node: "n0".into(), schema_fp: 0xd5f41a64, gpu_capacity_blocks: 140_000, attrs }
}

fn load() -> LoadReport {
    LoadReport {
        replica: name("n0/r1"),
        seq: 9,
        at_ms: 1_764_000_000_000,
        waiting: vec![QueuedRequest("chatcmpl-1".into(), 100_000, 0)],
        prefilling: vec![QueuedRequest("chatcmpl-2".into(), 2048, 1024)],
        decoding: 2,
        decoding_kv_tokens: 50_000,
        kv_usage: 0.25,
        step_tokens: 4096,
        step_ms: 110.5,
        step_prefill_tokens: 4000,
        transfer: TransferCounters { h2d_bytes: 1 << 40, h2d_busy_us: 5, h2d_jobs: 3, d2h_bytes: 7, d2h_busy_us: 8, d2h_jobs: 1, h2d_failures: 2, d2h_failures: 4 },
    }
}

/// Encodes `msg` in a frame, feeds the bytes to a decoder one at a time and
/// checks that exactly the same message comes out.
fn round_trip<T: Serialize + DeserializeOwned + PartialEq + Debug>(flags: Flags, req_id: u64, msg: &T) {
    let bytes = encode_frame(flags, req_id, msg).unwrap();
    assert_eq!(u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize, bytes.len() - HEADER_LEN);
    let mut d = FrameDecoder::new();
    let mut got = None;
    for b in &bytes {
        assert!(got.is_none());
        d.push(std::slice::from_ref(b));
        got = d.next_frame().unwrap();
    }
    let frame = got.expect("a whole frame");
    assert_eq!((frame.flags, frame.req_id), (flags, req_id));
    let back: T = frame.decode().unwrap();
    assert_eq!(&back, msg);
    let blocking = read_frame(&mut &bytes[..]).unwrap().unwrap();
    assert_eq!(blocking, frame);
}

#[test]
fn every_daemon_request_round_trips() {
    let mut hello = Hello::new(Role::Scheduler, "vllm/n0-r1/scheduler");
    hello.numa = Some(1);
    hello.schema = Some(schema());
    let ops = vec![
        Op::Query { group: 8, keys: keys(3), prefetch: true, notify: 7 },
        Op::Acquire { group: 8, lease: LeaseId(1), keys: keys(2), ttl_ms: 30_000, notify: true },
        Op::LeaseState { lease: LeaseId(1) },
        Op::Extend { lease: LeaseId(1), ttl_ms: 1000 },
        Op::Release { lease: LeaseId(1), from: 1 },
        Op::Reserve { group: 8, reservation: ReservationId(4), keys: keys(2), parents: keys(2), ttl_ms: 5000 },
        Op::Commit { reservation: ReservationId(4), ok: true, failed: vec![1] },
        Op::Touch { group: 8, keys: keys(5) },
        Op::PinPrefix { group: 8, keys: keys(1), ttl_ms: 60_000 },
        Op::RegisterReplica { spec: spec() },
        Op::ReportLoad { report: load() },
        Op::GpuEvents {
            events: vec![
                GpuEvent::Stored { group: 8, parent: BlockKey::NONE, keys: keys(2) },
                GpuEvent::Removed { group: 8, keys: keys(1) },
                GpuEvent::Cleared,
                GpuEvent::Snapshot { group: 8, keys: keys(3) },
            ],
        },
        Op::Ping,
    ];
    let reqs = vec![
        DaemonRequest::Hello(hello),
        DaemonRequest::Batch(Batch { epoch: Some(PoolEpoch(77)), ops }),
        DaemonRequest::Stats,
        DaemonRequest::NetHello(NetHello { node: "n1".into(), rails: 8 }),
        DaemonRequest::PeerAcquire(PeerAcquire { lease: LeaseId(3), keys: keys(1024), ttl_ms: 2000 }),
        DaemonRequest::PeerRelease(PeerRelease { lease: LeaseId(3), read_bytes: 1024 * 116_928 }),
        DaemonRequest::Subscribe(Subscribe { subscriber: "router-a".into(), directory: true, telemetry: true, shards: Some(vec![0, 63]) }),
        DaemonRequest::Resync(Resync { shard: 17 }),
        DaemonRequest::GpuResync(GpuResync { replica: ReplicaName::new("n0/r1").unwrap() }),
        DaemonRequest::Gather(Gather {
            group: 8,
            keys: keys(4),
            parents: keys(4),
            sources: vec![GatherSource { node: "n1".into(), addr: "10.0.0.2:7701".into(), from: 0, to: 4 }],
            promote: true,
            request_id: Some("chatcmpl-1".into()),
        }),
        DaemonRequest::Ping,
    ];
    for (i, r) in reqs.iter().enumerate() {
        round_trip(Flags::NONE, i as u64 + 1, r);
    }
}

#[test]
fn every_daemon_response_round_trips() {
    let pool = PoolInfo {
        epoch: PoolEpoch(5),
        schema_fp: 0xd5f41a64,
        header_bytes: 512,
        classes: vec![SlotClass {
            id: ClassId(0),
            slot_bytes: 122_880,
            data_bytes: 116_928,
            nslots: 1000,
            groups: vec![8],
            segments: vec![SegmentInfo { numa: 0, first_slot: 0, nslots: 500, fd_index: 0 }, SegmentInfo { numa: 1, first_slot: 500, nslots: 500, fd_index: 1 }],
        }],
    };
    let results = vec![
        OpResult::Ok,
        OpResult::Prefix(PrefixState { ready: 10, pending: 4, eta_ms: 3, tiers: TierCounts { gpu: 0, host: 10, disk: 1, remote: 3 }, busy_retry_ms: 5 }),
        OpResult::Lease(LeaseView { lease: LeaseId(1), epoch: PoolEpoch(5), ready: 2, pending: 1, slots: vec![9, 10], expires_in_ms: 29_000 }),
        OpResult::Reserved(ReservedView { reservation: ReservationId(4), epoch: PoolEpoch(5), slots: vec![Some(3), None], present: 1, full: 0 }),
        OpResult::Committed { published: 2 },
        OpResult::Registered { generation: ReplicaGeneration(3) },
        OpResult::Pinned { count: 1 },
        OpResult::Pong,
        OpResult::Error(WireError::Busy { retry_after_ms: 2 }),
        OpResult::Error(WireError::EpochChanged { current: PoolEpoch(6) }),
        OpResult::Error(WireError::Gone),
    ];
    let state = ReplicaState { spec: spec(), generation: ReplicaGeneration(2), attached: false, since_ms: 12 };
    let mut counters = BTreeMap::new();
    counters.insert("kvpool_daemon_lease_expired_total".to_string(), 3.0);
    let resps = vec![
        DaemonResponse::Hello(HelloReply {
            proto_major: PROTO_MAJOR,
            proto_minor: PROTO_MINOR,
            server: ServerKind::Daemon,
            server_name: "kvpool-node".into(),
            node: "n0".into(),
            session: SessionId(42),
            pool: Some(pool),
            limits: Limits::default(),
            active: false,
        }),
        DaemonResponse::Batch(BatchReply { results }),
        DaemonResponse::Stats(StatsReply { counters, info: BTreeMap::from([("version".into(), env!("CARGO_PKG_VERSION").into())]) }),
        DaemonResponse::NetHello(NetHelloReply {
            node: "n1".into(),
            epoch: PoolEpoch(5),
            rails: vec![RailInfo { device: "mlx5_0".into(), metadata: vec![1, 2, 3] }],
            classes: vec![PeerClass {
                class: ClassId(0),
                slot_bytes: 122_880,
                data_bytes: 116_928,
                nslots: 10,
                segments: vec![RemoteSegment { numa: 0, first_slot: 0, nslots: 10, addr: 0x7f00_0000_0000, len: 1_228_800 }],
            }],
        }),
        DaemonResponse::PeerGrant(PeerGrant {
            lease: LeaseId(3),
            epoch: PoolEpoch(5),
            slots: vec![PeerSlot { class: ClassId(0), slot: 7, generation: 9 }],
            ttl_ms: 2000,
            promoting: 4,
            retry_after_ms: 12,
        }),
        DaemonResponse::PeerReleased(PeerReleased { intact: false }),
        DaemonResponse::Gathered(Gathered { promoting: 1, pulling: 3, rejected: 0 }),
        DaemonResponse::Ok,
        DaemonResponse::Pong,
        DaemonResponse::Error(WireError::VersionMismatch { expected: 2, got: 1 }),
        DaemonResponse::Error(WireError::SchemaMismatch { reason: "fingerprint".into() }),
        DaemonResponse::DirSnapshot(DirSnapshot { shard: 3, seq: 100, keys: keys(50), last: true }),
        DaemonResponse::DirDelta(DirDelta { shard: 3, base_seq: 100, seq: 104, present: keys(3), absent: keys(1) }),
        DaemonResponse::DirReset(DirReset { shard: 3, reason: ResetReason::Backlog }),
        DaemonResponse::SnapshotsDone,
        DaemonResponse::Heartbeat(Heartbeat { node: "n0".into(), epoch: PoolEpoch(5), at_ms: 1, seqs: vec![0; 64] }),
        DaemonResponse::Replicas(Replicas { node: "n0".into(), replicas: vec![state] }),
        DaemonResponse::ReplicaLoad(load()),
        DaemonResponse::GpuEvents(GpuEvents {
            replica: name("n0/r1"),
            generation: ReplicaGeneration(2),
            seq: 11,
            events: vec![GpuEvent::Stored { group: 8, parent: BlockKey(5), keys: keys(2) }],
        }),
        DaemonResponse::NodeStats(NodeStats {
            node: "n0".into(),
            epoch: PoolEpoch(5),
            at_ms: 3,
            classes: vec![ClassUsage { class: ClassId(0), host_slots: 10, host_free: 4, disk_slots: 100, disk_free: 50 }],
            promote: XferStat { bytes: 1, ops: 2, busy_us: 3, failures: 0 },
            writeback: XferStat::default(),
            rdma_pull: XferStat { bytes: 9, ops: 1, busy_us: 1, failures: 1 },
            rdma_granted_bytes: 10,
            rdma_read_bytes: 9,
            rails_up: 7,
            rails_total: 8,
            devices_up: 2,
            devices_total: 2,
        }),
        DaemonResponse::Event(SessionEvent::LeaseUpdate(LeaseView {
            lease: LeaseId(1),
            epoch: PoolEpoch(5),
            ready: 3,
            pending: 0,
            slots: vec![1, 2, 3],
            expires_in_ms: 1,
        })),
        DaemonResponse::Event(SessionEvent::LeaseLost { lease: LeaseId(1), error: WireError::Expired }),
        DaemonResponse::Event(SessionEvent::QueryReady { notify: 7, prefix: PrefixState { ready: 4, ..Default::default() } }),
        DaemonResponse::Event(SessionEvent::ReservationLost { reservation: ReservationId(4), error: WireError::Expired }),
        DaemonResponse::Event(SessionEvent::GpuResyncRequested),
    ];
    for (i, r) in resps.iter().enumerate() {
        let flags = if matches!(r, DaemonResponse::Event(_)) { Flags::EVENT } else { Flags::REPLY | Flags::MORE };
        let id = if flags.is_event() { 0 } else { i as u64 + 1 };
        round_trip(flags, id, r);
    }
}

#[test]
fn every_front_message_round_trips() {
    let reqs = [
        FrontRequest::Hello(Hello::new(Role::Frontend, "dynamo-frontend")),
        FrontRequest::Route(RouteRequest {
            id: "chatcmpl-1".into(),
            schema: "dsv41-flash-tp4".into(),
            tenant: b"salt".to_vec(),
            adapter: Some(serde_bytes::ByteBuf::from(b"lora\x00/p".to_vec())),
            input: RouteInput::Tokens { tokens: TokenList(vec![0, 1, u32::MAX]) },
            prompt_tokens: 3,
            extra_block_hashes: vec![BlockExtra { block: 1, hash: u128::MAX - 1 }],
            cacheable: true,
            candidates: vec![name("n0/r0"), name("n1/r3")],
            session: Some("s".into()),
        }),
        FrontRequest::Route(RouteRequest {
            id: "chatcmpl-2".into(),
            schema: "dsv41-flash-tp4".into(),
            tenant: Vec::new(),
            adapter: None,
            input: RouteInput::Keys { group: 8, keys: keys(3) },
            prompt_tokens: 200,
            extra_block_hashes: Vec::new(),
            cacheable: false,
            candidates: Vec::new(),
            session: None,
        }),
        FrontRequest::Lookup(LookupRequest {
            schema: "dsv41-flash-tp4".into(),
            tenant: b"salt".to_vec(),
            adapter: None,
            input: RouteInput::Tokens { tokens: TokenList(vec![7, 8, 9]) },
            prompt_tokens: 0,
            extra_block_hashes: Vec::new(),
            candidates: vec![name("n0/r0")],
        }),
        FrontRequest::Started { id: "chatcmpl-1".into() },
        FrontRequest::Finished { id: "chatcmpl-1".into(), outcome: Outcome::Cancelled },
        FrontRequest::Stats,
        FrontRequest::Ping,
    ];
    for (i, r) in reqs.iter().enumerate() {
        round_trip(Flags::NONE, i as u64 + 1, r);
    }
    let resps = [
        FrontResponse::Held(Held { id: "chatcmpl-1".into(), until_ms: 900 }),
        FrontResponse::Routed(Routed {
            id: "chatcmpl-1".into(),
            replica: RoutedReplica { name: name("n0/r1"), node: "n0".into(), generation: ReplicaGeneration(4), attrs: spec().attrs },
            cached: CachedTokens { gpu: 64_000, host: 128, disk: 0, remote: 640 },
            prompt_tokens: 100_000,
            held_ms: 12,
            est_ttft_ms: 850.5,
            keys: Some(keys(2)),
            gathering: true,
        }),
        FrontResponse::Lookup(LookupReply {
            prompt_tokens: 100_000,
            hit_tokens: 64_000,
            replicas: vec![ReplicaLookup {
                name: name("n0/r1"),
                attached: true,
                hit_tokens: 64_000,
                gpu_tokens: 1_024,
                queued_tokens: 30_000,
                inflight: 3,
                waiting: 1,
                prefilling: 1,
                decoding: 12,
                decoding_kv_tokens: 900_000,
                kv_usage: 0.42,
            }],
        }),
        FrontResponse::Ok,
        FrontResponse::Pong,
        FrontResponse::Stats(StatsReply::default()),
        FrontResponse::Error(WireError::Overloaded { retry_after_ms: 10 }),
    ];
    for (i, r) in resps.iter().enumerate() {
        round_trip(Flags::REPLY, i as u64 + 1, r);
    }
}

#[test]
fn replies_multiplex_out_of_order() {
    let mut stream = Vec::new();
    for id in [3u64, 1, 2] {
        let msg = DaemonResponse::Batch(BatchReply { results: vec![OpResult::Committed { published: id as u32 }] });
        stream.extend(encode_frame(Flags::REPLY, id, &msg).unwrap());
    }
    stream.extend(encode_frame(Flags::EVENT, 0, &DaemonResponse::Event(SessionEvent::QueryReady { notify: 1, prefix: PrefixState::default() })).unwrap());
    let mut d = FrameDecoder::new();
    let mut seen = Vec::new();
    for chunk in stream.chunks(7) {
        d.push(chunk);
        while let Some(f) = d.next_frame().unwrap() {
            match f.decode::<DaemonResponse>().unwrap() {
                DaemonResponse::Batch(b) => {
                    assert_eq!(b.results, vec![OpResult::Committed { published: f.req_id as u32 }], "a reply belongs to its req_id");
                    seen.push(f.req_id);
                }
                DaemonResponse::Event(_) => assert!(f.flags.is_event() && f.req_id == 0),
                other => panic!("unexpected {other:?}"),
            }
        }
    }
    assert_eq!(seen, vec![3, 1, 2]);
    assert_eq!(d.pending(), 0);
}

#[test]
fn framing_rejects_bad_headers() {
    assert!(read_frame(&mut &b""[..]).unwrap().is_none());
    assert!(matches!(read_frame(&mut &[1u8, 0, 0][..]), Err(FrameError::Truncated)));
    let mut h = FrameHeader { len: (MAX_FRAME + 1) as u32, flags: Flags::REPLY, req_id: 1 }.encode();
    assert!(matches!(read_frame(&mut &h[..]), Err(FrameError::TooLarge(_))));
    h = FrameHeader { len: 0, flags: Flags(0x100), req_id: 1 }.encode();
    assert!(matches!(FrameHeader::decode(&h), Err(FrameError::BadFlags(0x100))));
    h = FrameHeader { len: 0, flags: Flags::EVENT, req_id: 5 }.encode();
    assert!(FrameHeader::decode(&h).is_err(), "events carry req_id 0");
    let ok = encode_frame(Flags::REPLY, 1, &DaemonResponse::Ok).unwrap();
    assert!(matches!(read_frame(&mut &ok[..ok.len() - 1]), Err(FrameError::Truncated)));
    let junk = encode_frame(Flags::NONE, 1, &"not a request").unwrap();
    assert!(read_frame(&mut &junk[..]).unwrap().unwrap().decode::<DaemonRequest>().is_err());

    #[derive(Serialize)]
    struct Unknown {
        op: &'static str,
    }
    let f = encode_frame(Flags::NONE, 1, &Unknown { op: "lookup" }).unwrap();
    assert!(read_frame(&mut &f[..]).unwrap().unwrap().decode::<DaemonRequest>().is_err(), "v1 ops are not accepted");
}

#[test]
fn hello_checks_version_and_schema() {
    let mut h = Hello::new(Role::Scheduler, "s");
    assert!(matches!(h.check_schema(&schema()), Err(WireError::SchemaMismatch { .. })), "schedulers must declare a schema");
    h.schema = Some(schema());
    h.check_version().unwrap();
    h.check_schema(&schema()).unwrap();
    let mut other = schema();
    other.fingerprint ^= 1;
    assert!(matches!(h.check_schema(&other), Err(WireError::SchemaMismatch { reason }) if reason.contains("fingerprint")));
    h.proto_major = 1;
    assert_eq!(h.check_version(), Err(WireError::VersionMismatch { expected: 2, got: 1 }));
    assert!(Hello::new(Role::Router, "r").check_schema(&schema()).is_ok());

    assert!(DaemonRequest::Gather(Gather { group: 8, keys: keys(1), parents: keys(1), sources: vec![], promote: false, request_id: None })
        .allowed_for(Role::Router));
    assert!(!DaemonRequest::Batch(Batch { epoch: None, ops: vec![] }).allowed_for(Role::Peer));
    assert!(!DaemonRequest::PeerAcquire(PeerAcquire { lease: LeaseId(1), keys: keys(1), ttl_ms: 1 }).allowed_for(Role::Scheduler));
}

#[test]
fn error_codes_are_stable() {
    assert_eq!(WireError::Busy { retry_after_ms: 1 }.code() as u16, 1);
    assert_eq!(WireError::Internal { message: String::new() }.code() as u16, 10);
    assert_eq!(ErrorCode::Detached as u16, 101);
    assert_eq!(WireError::Overloaded { retry_after_ms: 9 }.retry_after_ms(), Some(9));
    assert_eq!(WireError::Gone.retry_after_ms(), None);
    assert_eq!(WireError::from(IndexError::Expired), WireError::Expired);
}

#[test]
fn a_prefix_without_a_busy_retry_decodes_as_not_busy() {
    #[derive(Serialize)]
    struct Before {
        ready: u32,
        pending: u32,
        eta_ms: u32,
        tiers: TierCounts,
    }
    let body = rmp_serde::to_vec_named(&Before { ready: 3, pending: 1, eta_ms: 2, tiers: TierCounts { host: 3, remote: 1, ..Default::default() } }).unwrap();
    let p: PrefixState = rmp_serde::from_slice(&body).unwrap();
    assert_eq!((p.ready, p.pending, p.eta_ms, p.busy_retry_ms), (3, 1, 2, 0));
}

#[test]
fn descriptors_travel_with_their_frame() {
    let (tx, rx) = UnixStream::pair().unwrap();
    let mut pipe = [-1; 2];
    assert_eq!(unsafe { libc::pipe2(pipe.as_mut_ptr(), libc::O_CLOEXEC) }, 0);
    let (r, w) = unsafe { (OwnedFd::from_raw_fd(pipe[0]), OwnedFd::from_raw_fd(pipe[1])) };
    send_frame_with_fds(&tx, Flags::REPLY, 9, &DaemonResponse::Ok, &[w.as_raw_fd()]).unwrap();
    send_frame_with_fds(&tx, Flags::REPLY, 10, &DaemonResponse::Pong, &[]).unwrap();
    let (f, fds) = recv_frame_with_fds(&rx).unwrap().unwrap();
    assert!(f.flags.contains(Flags::FDS) && f.req_id == 9);
    assert_eq!(f.decode::<DaemonResponse>().unwrap(), DaemonResponse::Ok);
    assert_eq!(fds.len(), 1);
    drop(w);
    std::fs::File::from(fds.into_iter().next().unwrap()).write_all(b"x").unwrap();
    let mut buf = [0u8; 1];
    std::fs::File::from(r).read_exact(&mut buf).unwrap();
    assert_eq!(&buf, b"x", "the received descriptor is the pipe's write end");
    let (f, fds) = recv_frame_with_fds(&rx).unwrap().unwrap();
    assert!(fds.is_empty() && f.decode::<DaemonResponse>().unwrap() == DaemonResponse::Pong);
    drop(tx);
    assert!(recv_frame_with_fds(&rx).unwrap().is_none(), "clean end of stream");
}
