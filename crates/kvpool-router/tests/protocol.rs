//! The router process against fake daemons and a fake frontend that speak
//! only `kvpool-proto`.

use std::collections::BTreeMap;
use std::io::{BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossbeam_channel::{unbounded, Receiver, Sender};
use kvpool_core::{BlockKey, GpuEvent, KeyList, LoadReport, QueuedRequest, ReplicaGeneration, ReplicaSpec, SessionId, TransferCounters, SHARDS};
use kvpool_proto::frame::{read_frame, write_frame, Flags, Frame};
use kvpool_proto::front::{Outcome, RouteInput, RouteRequest, Routed, TokenList};
use kvpool_proto::hello::{Hello, HelloReply, Limits, Role, ServerKind, PROTO_MAJOR, PROTO_MINOR};
use kvpool_proto::stream::{DirDelta, DirSnapshot, GpuEvents, ReplicaState, Replicas};
use kvpool_proto::{DaemonRequest, DaemonResponse, FrontRequest, FrontResponse, WireError};
use kvpool_router::sim::{chain, name, test_schema};
use kvpool_router::{Config, Service, ServiceConfig};
use parking_lot::Mutex;

struct FakeDaemon {
    addr: String,
    stream: Sender<DaemonResponse>,
    got: Receiver<DaemonRequest>,
    seqs: Vec<u64>,
}

fn replica(node: &str, r: &str) -> ReplicaState {
    let mut attrs = BTreeMap::new();
    attrs.insert("dynamo.instance_id".to_string(), format!("{node}-{r}"));
    ReplicaState {
        spec: ReplicaSpec { name: name(&format!("{node}/{r}")), node: node.into(), schema_fp: test_schema().fingerprint, gpu_capacity_blocks: 10_000, attrs },
        generation: ReplicaGeneration(1),
        attached: true,
        since_ms: 0,
    }
}

/// A daemon peer port: answers hello and subscribe, streams what the test
/// pushes, records the router's requests and acknowledges them.
fn fake_daemon(node: &'static str, replicas: Vec<ReplicaState>) -> FakeDaemon {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap().to_string();
    let (stx, srx) = unbounded::<DaemonResponse>();
    let (gtx, grx) = unbounded::<DaemonRequest>();
    std::thread::spawn(move || {
        let (s, _) = l.accept().unwrap();
        s.set_nodelay(true).unwrap();
        let w = Arc::new(Mutex::new(s.try_clone().unwrap()));
        let mut r = BufReader::new(s);
        let f = read_frame(&mut r).unwrap().unwrap();
        let DaemonRequest::Hello(h) = f.decode::<DaemonRequest>().unwrap() else { panic!("hello first") };
        assert_eq!(h.role, Role::Router);
        let reply = HelloReply { proto_major: PROTO_MAJOR, proto_minor: PROTO_MINOR, server: ServerKind::Daemon, server_name: "fake".into(), node: node.into(), session: SessionId(1), pool: None, limits: Limits::default(), active: false };
        write_frame(&mut *w.lock(), Flags::REPLY, f.req_id, &DaemonResponse::Hello(reply)).unwrap();
        let f = read_frame(&mut r).unwrap().unwrap();
        let DaemonRequest::Subscribe(sub) = f.decode::<DaemonRequest>().unwrap() else { panic!("subscribe second") };
        assert!(sub.directory && sub.telemetry);
        let sub_id = f.req_id;
        let more = Flags::REPLY | Flags::MORE;
        {
            let mut w = w.lock();
            for shard in 0..SHARDS {
                write_frame(&mut *w, more, sub_id, &DaemonResponse::DirSnapshot(DirSnapshot { shard, seq: 0, keys: KeyList::default(), last: true })).unwrap();
            }
            write_frame(&mut *w, more, sub_id, &DaemonResponse::Replicas(Replicas { node: node.into(), replicas })).unwrap();
            write_frame(&mut *w, more, sub_id, &DaemonResponse::SnapshotsDone).unwrap();
        }
        let w2 = w.clone();
        std::thread::spawn(move || {
            for m in srx {
                if write_frame(&mut *w2.lock(), more, sub_id, &m).is_err() {
                    return;
                }
            }
        });
        while let Ok(Some(f)) = read_frame(&mut r) {
            let req: DaemonRequest = f.decode().unwrap();
            let resp = match &req {
                DaemonRequest::Gather(g) => DaemonResponse::Gathered(kvpool_proto::stream::Gathered { promoting: 0, pulling: g.keys.len() as u32, rejected: 0 }),
                _ => DaemonResponse::Ok,
            };
            write_frame(&mut *w.lock(), Flags::REPLY, f.req_id, &resp).unwrap();
            let _ = gtx.send(req);
        }
    });
    FakeDaemon { addr, stream: stx, got: grx, seqs: vec![0; SHARDS as usize] }
}

impl FakeDaemon {
    fn publish(&mut self, keys: &[BlockKey]) {
        let mut by: Vec<Vec<BlockKey>> = vec![Vec::new(); SHARDS as usize];
        for k in keys {
            by[k.shard() as usize].push(*k);
        }
        for (s, ks) in by.into_iter().enumerate().filter(|(_, v)| !v.is_empty()) {
            let base = self.seqs[s];
            self.seqs[s] += 1;
            self.stream.send(DaemonResponse::DirDelta(DirDelta { shard: s as u16, base_seq: base, seq: base + 1, present: KeyList(ks), absent: KeyList::default() })).unwrap();
        }
    }

    fn expect(&self, what: &str, f: impl Fn(&DaemonRequest) -> bool) -> DaemonRequest {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.got.recv_timeout(left) {
                Ok(r) if f(&r) => return r,
                Ok(_) => continue,
                Err(_) => panic!("daemon never received {what}"),
            }
        }
    }
}

struct Front<S: Read + Write> {
    s: S,
    next: u64,
}

impl<S: Read + Write> Front<S> {
    fn send(&mut self, req: &FrontRequest) -> u64 {
        self.next += 1;
        write_frame(&mut self.s, Flags::NONE, self.next, req).unwrap();
        self.next
    }

    fn recv(&mut self) -> (Frame, FrontResponse) {
        let f = read_frame(&mut self.s).unwrap().expect("router closed the connection");
        let m = f.decode().unwrap();
        (f, m)
    }

    fn call(&mut self, req: &FrontRequest) -> FrontResponse {
        let id = self.send(req);
        loop {
            let (f, m) = self.recv();
            if f.req_id == id && !f.flags.has_more() {
                return m;
            }
        }
    }

    fn hello(&mut self) -> HelloReply {
        match self.call(&FrontRequest::Hello(Hello::new(Role::Frontend, "test-frontend"))) {
            FrontResponse::Hello(h) => h,
            other => panic!("{other:?}"),
        }
    }

    fn routed(&mut self, req: RouteRequest) -> Routed {
        match self.call(&FrontRequest::Route(req)) {
            FrontResponse::Routed(r) => r,
            other => panic!("{other:?}"),
        }
    }

    fn stat(&mut self, key: &str) -> Option<f64> {
        match self.call(&FrontRequest::Stats) {
            FrontResponse::Stats(s) => s.counters.get(key).copied(),
            other => panic!("{other:?}"),
        }
    }

    fn wait_stat(&mut self, key: &str, want: f64) {
        let deadline = Instant::now() + Duration::from_secs(15);
        while self.stat(key) != Some(want) {
            assert!(Instant::now() < deadline, "{key} never became {want}");
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

fn request(id: &str, keys: Vec<BlockKey>) -> RouteRequest {
    RouteRequest {
        id: id.into(),
        schema: test_schema().name,
        tenant: Vec::new(),
        adapter: None,
        prompt_tokens: keys.len() as u32 * 64 + 10,
        input: RouteInput::Keys { group: 8, keys: KeyList(keys) },
        extra_block_hashes: Vec::new(),
        cacheable: true,
        candidates: Vec::new(),
        session: None,
    }
}

fn start(daemons: &[&FakeDaemon], dir: &std::path::Path) -> Service {
    Service::start(ServiceConfig {
        router: Config { name: "test-router".into(), ..Config::default() },
        schemas: vec![test_schema()],
        daemons: daemons.iter().map(|d| (d.addr.clone(), d.addr.clone())).collect(),
        unix: Some(dir.join("router.sock")),
        tcp: Some("127.0.0.1:0".into()),
        metrics: Some("127.0.0.1:0".into()),
        limits: Limits::default(),
    })
    .unwrap()
}

#[test]
fn routes_holds_and_replies_out_of_order() {
    let dir = tempfile::tempdir().unwrap();
    let mut d0 = fake_daemon("n0", vec![replica("n0", "r0"), replica("n0", "r1")]);
    let svc = start(&[&d0], dir.path());
    let mut fe = Front { s: UnixStream::connect(svc.unix_path.as_ref().unwrap()).unwrap(), next: 0 };
    let hello = fe.hello();
    assert_eq!((hello.server, hello.server_name.as_str(), hello.active), (ServerKind::Router, "test-router", false));
    fe.wait_stat("kvpool_router_replica_generation{replica=\"n0/r1\"}", 1.0);

    // Pool blocks are reused.
    let k = chain(1, 40);
    d0.publish(&k[..30]);
    fe.wait_stat("kvpool_router_directory_entries{node=\"n0\"}", 30.0);
    let r = fe.routed(request("a", k.clone()));
    assert_eq!((r.cached.host, r.cached.total()), (30 * 64, 30 * 64));
    assert_eq!(r.replica.node, "n0");
    assert_eq!(r.replica.attrs["dynamo.instance_id"], format!("n0-{}", r.replica.name.as_str().split('/').nth(1).unwrap()));
    assert!(matches!(fe.call(&FrontRequest::Finished { id: "a".into(), outcome: Outcome::Completed }), FrontResponse::Ok));

    // Tokens input: the router computes and returns the route-group keys.
    let tokens: Vec<u32> = (0..1000).collect();
    let mut req = request("t", Vec::new());
    req.input = RouteInput::Tokens { tokens: TokenList(tokens.clone()) };
    req.prompt_tokens = 0;
    let r = fe.routed(req);
    assert_eq!(r.keys.unwrap().0, test_schema().keys(8, b"", None, &tokens, &[]).unwrap());
    assert_eq!(r.prompt_tokens, 1000);
    assert!(matches!(fe.call(&FrontRequest::Finished { id: "t".into(), outcome: Outcome::Cancelled }), FrontResponse::Ok));

    // A held route is answered after a later one on the same connection.
    let x = chain(2, 40);
    let p = fe.routed(request("p", x.clone()));
    let held_id = fe.send(&FrontRequest::Route(request("w", x.clone())));
    let (f, m) = fe.recv();
    assert_eq!(f.req_id, held_id);
    assert!(f.flags.has_more() && matches!(m, FrontResponse::Held(_)), "{m:?}");
    let mut o = request("o", chain(3, 10));
    o.candidates = vec![if p.replica.name == name("n0/r0") { name("n0/r1") } else { name("n0/r0") }];
    let other = fe.send(&FrontRequest::Route(o));
    let (f, m) = fe.recv();
    assert!(f.req_id == other && matches!(m, FrontResponse::Routed(_)), "the later route overtakes: {m:?}");
    let started = fe.send(&FrontRequest::Started { id: "p".into() });
    let mut got = Vec::new();
    while got.len() < 2 {
        let (f, m) = fe.recv();
        got.push((f.req_id, m));
    }
    assert!(got.iter().any(|(id, m)| *id == started && matches!(m, FrontResponse::Ok)));
    let w = got.iter().find_map(|(id, m)| match m {
        FrontResponse::Routed(r) if *id == held_id => Some(r.clone()),
        _ => None,
    });
    let w = w.expect("held route answered after the predecessor's first token");
    assert_eq!(w.cached.gpu, 40 * 64);

    // Stats over the frontend port, metrics over HTTP.
    assert_eq!(fe.stat("kvpool_router_routes_total{cacheable=\"true\",result=\"held\"}"), Some(1.0));
    assert_eq!(fe.stat("kvpool_router_active"), Some(1.0));
    let mut http = TcpStream::connect(svc.metrics_addr.unwrap()).unwrap();
    http.write_all(b"GET /metrics HTTP/1.1\r\nHost: x\r\n\r\n").unwrap();
    let mut body = String::new();
    http.read_to_string(&mut body).unwrap();
    assert!(body.starts_with("HTTP/1.1 200"), "{body}");
    assert!(body.contains(concat!("kvpool_router_info{role=\"primary\",version=\"", env!("CARGO_PKG_VERSION"), "\"} 1")), "{body}");
    assert!(body.contains("# TYPE kvpool_router_route_seconds histogram"));
    svc.shutdown();
}

#[test]
fn gathers_and_resyncs_reach_the_daemons() {
    let dir = tempfile::tempdir().unwrap();
    let mut d0 = fake_daemon("n0", vec![replica("n0", "r0")]);
    let d1 = fake_daemon("n1", vec![replica("n1", "r0")]);
    let svc = start(&[&d0, &d1], dir.path());
    let mut fe = Front { s: TcpStream::connect(svc.tcp_addr.unwrap()).unwrap(), next: 0 };
    fe.hello();
    fe.wait_stat("kvpool_router_daemon_connected{node=\"n1\"}", 1.0);
    fe.wait_stat("kvpool_router_replica_generation{replica=\"n1/r0\"}", 1.0);
    let k = chain(5, 50);
    let busy = LoadReport {
        replica: name("n0/r0"),
        seq: 1,
        at_ms: 0,
        waiting: vec![QueuedRequest("foreign".into(), 400_000, 0)],
        prefilling: vec![],
        decoding: 0,
        decoding_kv_tokens: 0,
        kv_usage: 0.5,
        step_tokens: 0,
        step_ms: 0.0,
        step_prefill_tokens: 0,
        transfer: TransferCounters::default(),
    };
    d0.stream.send(DaemonResponse::ReplicaLoad(busy)).unwrap();
    // Same stream: once the deltas are counted the report was applied too.
    d0.publish(&k);
    fe.wait_stat("kvpool_router_directory_entries{node=\"n0\"}", 50.0);
    let r = fe.routed(request("g", k.clone()));
    assert_eq!((r.replica.name.as_str(), r.cached.remote, r.gathering), ("n1/r0", 50 * 64, true));
    let DaemonRequest::Gather(g) = d1.expect("gather", |r| matches!(r, DaemonRequest::Gather(_))) else { unreachable!() };
    assert_eq!(g.keys.0, k);
    assert_eq!((g.sources.len(), g.sources[0].addr.as_str(), g.sources[0].node.as_str()), (1, d0.addr.as_str(), "n0"));
    assert_eq!(g.request_id.as_deref(), Some("g"));
    fe.wait_stat("kvpool_router_gathers_total{result=\"ok\"}", 1.0);

    // A directory gap on one shard: resync of that shard only.
    d1.stream.send(DaemonResponse::DirDelta(DirDelta { shard: 7, base_seq: 5, seq: 6, present: KeyList::default(), absent: KeyList::default() })).unwrap();
    let DaemonRequest::Resync(rs) = d1.expect("resync", |r| matches!(r, DaemonRequest::Resync(_))) else { unreachable!() };
    assert_eq!(rs.shard, 7);
    // A GPU event gap: gpu_resync for that replica.
    let ev = |seq| GpuEvents { replica: name("n1/r0"), generation: ReplicaGeneration(1), seq, events: vec![GpuEvent::Snapshot { group: 8, keys: KeyList::default() }] };
    d1.stream.send(DaemonResponse::GpuEvents(ev(1))).unwrap();
    d1.stream.send(DaemonResponse::GpuEvents(GpuEvents { events: vec![], ..ev(3) })).unwrap();
    let DaemonRequest::GpuResync(gr) = d1.expect("gpu_resync", |r| matches!(r, DaemonRequest::GpuResync(_))) else { unreachable!() };
    assert_eq!(gr.replica, name("n1/r0"));
    fe.wait_stat("kvpool_router_gpu_event_gaps_total{replica=\"n1/r0\"}", 1.0);
    svc.shutdown();
}

#[test]
fn hello_comes_first_and_versions_must_match() {
    let dir = tempfile::tempdir().unwrap();
    let d0 = fake_daemon("n0", vec![replica("n0", "r0")]);
    let svc = start(&[&d0], dir.path());
    let mut fe = Front { s: UnixStream::connect(svc.unix_path.as_ref().unwrap()).unwrap(), next: 0 };
    assert!(matches!(fe.call(&FrontRequest::Stats), FrontResponse::Error(WireError::BadRequest { .. })));
    fe.hello();
    assert!(matches!(fe.call(&FrontRequest::Ping), FrontResponse::Pong));
    assert!(matches!(fe.call(&FrontRequest::Hello(Hello::new(Role::Frontend, "again"))), FrontResponse::Error(WireError::BadRequest { .. })));

    let mut old = Front { s: TcpStream::connect(svc.tcp_addr.unwrap()).unwrap(), next: 0 };
    let mut h = Hello::new(Role::Frontend, "v1");
    h.proto_major = 1;
    match old.call(&FrontRequest::Hello(h)) {
        FrontResponse::Error(WireError::VersionMismatch { expected: 2, got: 1 }) => {}
        other => panic!("{other:?}"),
    }
    assert!(read_frame(&mut old.s).unwrap().is_none(), "the router closes after a version mismatch");
    svc.shutdown();
}

/// The SDK's `RouterClient` against the router: holds (announced by `held`
/// frames) are waited through and answered after the predecessor's first
/// token; `finished` for a held request reaches the router, which closes the
/// route with `gone`, and the waiting `route` call fails with `Gone` instead
/// of falling back.
#[test]
fn router_client_waits_through_holds_and_cancels_held_routes() {
    use kvpool_sdk::{DecisionSource, LeastInflight, RouteInput as ClientInput, RouteRequest as ClientRequest, RouterClient, RouterConfig, SdkError};

    let dir = tempfile::tempdir().unwrap();
    let mut d0 = fake_daemon("n0", vec![replica("n0", "r0"), replica("n0", "r1")]);
    let svc = start(&[&d0], dir.path());
    let mut fe = Front { s: UnixStream::connect(svc.unix_path.as_ref().unwrap()).unwrap(), next: 0 };
    fe.hello();
    fe.wait_stat("kvpool_router_replica_generation{replica=\"n0/r1\"}", 1.0);
    d0.publish(&chain(9, 1));

    let mut cfg = RouterConfig::new(vec![svc.unix_path.as_ref().unwrap().display().to_string().parse().unwrap()], "test-client");
    cfg.timeout = Duration::from_millis(500);
    cfg.schemas = vec![test_schema()];
    let client = Arc::new(RouterClient::new(cfg, Box::new(LeastInflight::new())).unwrap());
    let req = |id: &str, keys: &[BlockKey]| ClientRequest {
        id: id.into(),
        schema: test_schema().name,
        tenant: Vec::new(),
        adapter: None,
        input: ClientInput::Keys { group: 8, keys: keys.to_vec() },
        prompt_tokens: keys.len() as u32 * 64 + 10,
        extra_block_hashes: Vec::new(),
        cacheable: true,
        candidates: vec![name("n0/r0"), name("n0/r1")],
        session: None,
    };
    let x = chain(20, 40);
    let p = client.route(req("p", &x)).unwrap();
    assert_eq!(p.source, DecisionSource::Router { endpoint: 0 });

    // Held behind `p`, released by its first token.
    let c = client.clone();
    let xw = x.clone();
    let w = std::thread::spawn(move || c.route(req("w", &xw)));
    fe.wait_stat("kvpool_router_held", 1.0);
    client.started("p");
    let w = w.join().unwrap().unwrap();
    assert_eq!((w.replica.clone(), w.source.clone()), (p.replica.clone(), DecisionSource::Router { endpoint: 0 }));
    assert!(w.held_ms > 0 && w.cached.gpu == 40 * 64, "{w:?}");

    // Held behind `q`, then finished while held.
    let y = chain(21, 40);
    client.route(req("q", &y)).unwrap();
    let c = client.clone();
    let yh = y.clone();
    let h = std::thread::spawn(move || c.route(req("h", &yh)));
    fe.wait_stat("kvpool_router_held", 1.0);
    let t = Instant::now();
    client.finished("h", Outcome::Cancelled);
    let r = h.join().unwrap();
    assert!(matches!(r, Err(SdkError::Wire(WireError::Gone))), "{r:?}");
    assert!(t.elapsed() < Duration::from_secs(5));
    fe.wait_stat("kvpool_router_held", 0.0);
    assert_eq!(fe.stat("kvpool_router_hold_cancelled_total"), Some(1.0));
    let m = client.metrics();
    assert!(m.iter().filter(|(k, _)| k.starts_with("kvpool_sdk_route_fallback_total")).all(|(_, v)| *v == 0.0), "no fallback placement: {m:?}");
    for id in ["p", "w", "q"] {
        client.finished(id, Outcome::Completed);
    }
    fe.wait_stat("kvpool_router_inflight", 0.0);
    client.close();
    svc.shutdown();
}
