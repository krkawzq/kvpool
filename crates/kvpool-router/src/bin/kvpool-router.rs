//! kvpool-router: places every request of the deployment over the kvpool
//! cache topology (`docs/router.md`).
//!
//! Threads: one core thread owns the placement state and handles every event
//! in arrival order; each frontend connection has a reader (decodes frames
//! and computes block keys) and a writer; each node daemon has a subscription
//! follower and a gather sender.

use std::collections::{HashMap, HashSet};
use std::io::BufReader;
use std::net::{TcpStream, ToSocketAddrs};
use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use clap::Parser;
use crossbeam_channel::{unbounded, Receiver, RecvTimeoutError, Sender};
use kvpool_router::keys::{decode_short_keys, decode_tokens, encode_keys, request_salt, KeyLayout};
use kvpool_router::wire::{
    read_frame, write_frame, DaemonFrame, DaemonRequest, FrontReply, FrontRequest, GatherSource, NodeCounters, ReplicaInfo, ReplicaLoad,
};
use kvpool_router::{Action, Clock, Config, GatherPlan, MonotonicClock, Policy, RouteRequest, Router};
use tracing::{debug, info, warn};

#[derive(Parser, Debug)]
#[command(version, about)]
struct Args {
    /// Unix socket for the frontend.
    #[arg(long, default_value = "/tmp/kvpool-router.sock")]
    socket: PathBuf,
    /// Comma-separated node daemon peer ports: ADDR, or ADDR=PEER_ADDR when
    /// the router reaches a daemon at another address than the daemons use
    /// for each other (e.g. 127.0.0.1:7701=10.102.210.17:7701 for the local
    /// node).
    #[arg(long, value_delimiter = ',', required = true)]
    daemons: Vec<String>,
    /// Model/layout fingerprint (hex), as given to the daemons.
    #[arg(long, value_parser = parse_hex)]
    fingerprint: u64,
    #[arg(long, default_value_t = 64)]
    block_tokens: usize,
    /// Pooled KV cache group.
    #[arg(long, default_value_t = 8)]
    group: u32,
    /// KV bytes per block.
    #[arg(long, default_value_t = 116_928)]
    block_bytes: u64,
    /// full, load-only or kv-tokens.
    #[arg(long, default_value = "full", value_parser = parse_policy)]
    policy: Policy,
    /// RDMA capacity per node and direction, GB/s.
    #[arg(long, default_value_t = 200.0)]
    nic_gbps: f64,
    /// Rate of a single cross-node pull on idle links, GB/s.
    #[arg(long, default_value_t = 36.0)]
    pull_gbps: f64,
    /// Placement cost of loading 1K cached tokens from the node pool instead
    /// of finding them on the replica's GPU (measured 0.9 ms). The default
    /// matches the GPU cost, so cache location decides only through link
    /// headroom.
    #[arg(long, default_value_t = 0.1)]
    pool_load_ms_per_ktok: f64,
    /// Decode term: seconds per million KV tokens a replica decodes.
    #[arg(long, default_value_t = 0.25)]
    decode_s_per_mtok: f64,
    /// GPU KV capacity of replicas that register without one.
    #[arg(long, default_value_t = 9_000_000)]
    default_gpu_kv_tokens: u64,
    /// Name this router subscribes under.
    #[arg(long, default_value = "kvpool-router")]
    name: String,
    /// Seconds between info summaries.
    #[arg(long, default_value_t = 10)]
    summary_secs: u64,
}

fn parse_hex(s: &str) -> Result<u64> {
    Ok(u64::from_str_radix(s.trim_start_matches("0x"), 16)?)
}

fn parse_policy(s: &str) -> Result<Policy, String> {
    s.parse()
}

/// Everything the core thread reacts to.
enum Event {
    Open { conn: u64, reply: Sender<FrontReply> },
    Closed { conn: u64 },
    Route { conn: u64, req: RouteRequest },
    Started { request_id: String },
    Finished { request_id: String },
    Stats { conn: u64 },
    NodeUp { node: usize },
    NodeDown { node: usize },
    Dir { node: usize, present: Vec<u64>, absent: Vec<u64>, snapshot_done: bool },
    Replicas { node: usize, list: Vec<ReplicaInfo> },
    Load { load: ReplicaLoad },
    Counters { node: usize, counters: NodeCounters },
    Gathered { node: usize, ok: bool, pulling: u32 },
}

struct GatherJob {
    at: Instant,
    request: DaemonRequest,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt().with_env_filter(tracing_subscriber::EnvFilter::try_from_env("KVPOOL_LOG").unwrap_or_else(|_| "info".into())).init();
    let a = Args::parse();
    anyhow::ensure!(a.block_tokens > 0, "--block-tokens must be positive");
    anyhow::ensure!(a.nic_gbps > 0.0 && a.pull_gbps > 0.0, "bandwidths must be positive");
    let layout = KeyLayout { fingerprint: a.fingerprint, block_tokens: a.block_tokens, group: a.group };
    let cfg = Config {
        policy: a.policy,
        block_tokens: a.block_tokens as u32,
        block_bytes: a.block_bytes,
        nic_bytes_per_s: a.nic_gbps * 1e9,
        pull_bytes_per_s: a.pull_gbps * 1e9,
        decode_s_per_mtok: a.decode_s_per_mtok,
        default_gpu_kv_tokens: a.default_gpu_kv_tokens,
        pool_load_s_per_ktok: a.pool_load_ms_per_ktok / 1000.0,
        ..Config::default()
    };
    let mut nodes = Vec::new();
    for d in &a.daemons {
        let (addr, peer) = d.split_once('=').unwrap_or((d.as_str(), d.as_str()));
        anyhow::ensure!(!addr.is_empty() && !peer.is_empty(), "--daemons expects ADDR or ADDR=PEER_ADDR");
        nodes.push((addr.to_string(), peer.to_string()));
    }
    anyhow::ensure!(!nodes.is_empty() && nodes.len() <= kvpool_router::view::MAX_NODES, "1..=64 daemons");
    info!(policy = %cfg.policy, daemons = nodes.len(), fingerprint = format!("{:#x}", layout.fingerprint), block_tokens = layout.block_tokens, group = layout.group, "starting");

    let (tx, rx) = unbounded::<Event>();
    let mut gather_tx = Vec::new();
    for (i, (addr, _)) in nodes.iter().enumerate() {
        let (gtx, grx) = unbounded::<GatherJob>();
        gather_tx.push(gtx);
        let (events, addr2, name) = (tx.clone(), addr.clone(), a.name.clone());
        std::thread::Builder::new().name(format!("sub-{i}")).spawn(move || follow(i, &addr2, &name, &events))?;
        let (events, addr2) = (tx.clone(), addr.clone());
        std::thread::Builder::new().name(format!("gather-{i}")).spawn(move || gather_worker(i, &addr2, &grx, &events))?;
    }
    let listener = bind(&a.socket)?;
    let layout = Arc::new(layout);
    let events = tx.clone();
    std::thread::Builder::new().name("accept".into()).spawn(move || accept(listener, layout, events))?;
    drop(tx);

    let core = Core {
        router: Router::new(cfg, nodes),
        clock: MonotonicClock::new(),
        conns: HashMap::new(),
        owner: HashMap::new(),
        routed: HashMap::new(),
        gather_tx,
        summary_every: Duration::from_secs(a.summary_secs.max(1)),
        gathers_ok: 0,
        gathers_failed: 0,
    };
    core.run(rx);
    Ok(())
}

fn bind(path: &Path) -> Result<UnixListener> {
    if path.exists() {
        anyhow::ensure!(std::fs::symlink_metadata(path)?.file_type().is_socket(), "refusing to remove a non-socket path");
        anyhow::ensure!(UnixStream::connect(path).is_err(), "router socket is already in use");
        std::fs::remove_file(path)?;
    }
    let listener = UnixListener::bind(path).with_context(|| format!("bind {}", path.display()))?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    info!(socket = %path.display(), "listening for the frontend");
    Ok(listener)
}

struct Core {
    router: Router,
    clock: MonotonicClock,
    conns: HashMap<u64, Sender<FrontReply>>,
    /// Request id -> connection awaiting its placement.
    owner: HashMap<String, u64>,
    /// Connection -> its placed, unfinished requests.
    routed: HashMap<u64, HashSet<String>>,
    gather_tx: Vec<Sender<GatherJob>>,
    summary_every: Duration,
    gathers_ok: u64,
    gathers_failed: u64,
}

impl Core {
    fn run(mut self, rx: Receiver<Event>) {
        let mut next_summary = Instant::now() + self.summary_every;
        let mut last = self.router.counters.clone();
        loop {
            let now = self.clock.now();
            let wait = self.router.next_deadline().map_or(0.05, |d| (d - now).clamp(0.0, 0.05));
            match rx.recv_timeout(Duration::from_secs_f64(wait)) {
                Ok(ev) => self.handle(ev),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
            let now = self.clock.now();
            let actions = self.router.tick(now);
            self.execute(actions);
            if Instant::now() >= next_summary {
                next_summary = Instant::now() + self.summary_every;
                self.summary(&last);
                last = self.router.counters.clone();
            }
        }
    }

    fn handle(&mut self, ev: Event) {
        let now = self.clock.now();
        match ev {
            Event::Open { conn, reply } => {
                self.conns.insert(conn, reply);
            }
            Event::Closed { conn } => {
                self.conns.remove(&conn);
                let waiting: Vec<String> = self.owner.iter().filter(|(_, c)| **c == conn).map(|(id, _)| id.clone()).collect();
                let placed = self.routed.remove(&conn).unwrap_or_default();
                let mut actions = Vec::new();
                for id in waiting.iter().chain(placed.iter()) {
                    self.owner.remove(id);
                    actions.extend(self.router.finished(now, id));
                }
                self.execute(actions);
            }
            Event::Route { conn, req } => {
                self.owner.insert(req.request_id.clone(), conn);
                let actions = self.router.route(now, req);
                self.execute(actions);
            }
            Event::Started { request_id } => {
                let actions = self.router.started(now, &request_id);
                self.execute(actions);
            }
            Event::Finished { request_id } => {
                for set in self.routed.values_mut() {
                    set.remove(&request_id);
                }
                self.owner.remove(&request_id);
                let actions = self.router.finished(now, &request_id);
                self.execute(actions);
            }
            Event::Stats { conn } => {
                let stats = self.router.stats(now);
                if let Some(tx) = self.conns.get(&conn) {
                    let _ = tx.send(FrontReply::Stats(stats));
                }
            }
            Event::NodeUp { node } => self.router.view.nodes[node].up = true,
            Event::NodeDown { node } => {
                if self.router.view.nodes[node].up {
                    warn!(daemon = self.router.view.nodes[node].addr, "daemon subscription lost; its blocks are forgotten");
                }
                let actions = self.router.node_down(now, node);
                self.execute(actions);
            }
            Event::Dir { node, present, absent, snapshot_done } => {
                let first = snapshot_done && !self.router.view.nodes[node].snapshot_done;
                self.router.view.apply_dir(node, &present, &absent, snapshot_done);
                if first {
                    let n = &self.router.view.nodes[node];
                    info!(daemon = n.addr, blocks = n.blocks, directory = self.router.view.directory_len(), "directory snapshot received");
                }
            }
            Event::Replicas { node, list } => {
                info!(daemon = self.router.view.nodes[node].addr, replicas = ?list.iter().map(|r| (&r.engine_id, r.instance_id, r.dp_rank)).collect::<Vec<_>>(), "replicas registered");
                let actions = self.router.set_replicas(now, node, &list);
                self.execute(actions);
            }
            Event::Load { load } => {
                let actions = self.router.replica_load(now, &load);
                self.execute(actions);
            }
            Event::Counters { node, counters } => self.router.view.node_counters(node, &counters, now),
            Event::Gathered { node, ok, pulling } => {
                if ok {
                    self.gathers_ok += 1;
                    debug!(node, pulling, "gather started");
                } else {
                    self.gathers_failed += 1;
                }
            }
        }
    }

    fn reply(&mut self, request_id: &str, msg: FrontReply, done: bool) {
        let conn = if done { self.owner.remove(request_id) } else { self.owner.get(request_id).copied() };
        if let Some(tx) = conn.and_then(|c| self.conns.get(&c)) {
            let _ = tx.send(msg);
        }
    }

    fn execute(&mut self, actions: Vec<Action>) {
        for action in actions {
            match action {
                Action::Routed(d) => {
                    debug!(
                        request_id = d.request_id,
                        replica = d.engine_id,
                        instance_id = d.instance_id,
                        node = d.node,
                        prompt = d.prompt_tokens,
                        cached = d.cached_tokens,
                        gpu = d.gpu_tokens,
                        local = d.local_tokens,
                        remote = d.remote_tokens,
                        held_ms = d.held_ms,
                        queue_ms = (d.queue_s * 1e3) as u64,
                        wait_ms = (d.wait_s * 1e3) as u64,
                        load_ms = (d.load_s * 1e3) as u64,
                        decode_ms = (d.decode_s * 1e3) as u64,
                        candidates = d.candidates,
                        "routed"
                    );
                    match self.owner.remove(&d.request_id) {
                        Some(conn) if self.conns.contains_key(&conn) => {
                            self.routed.entry(conn).or_default().insert(d.request_id.clone());
                            let msg = FrontReply::Routed {
                                request_id: d.request_id,
                                instance_id: d.instance_id,
                                dp_rank: d.dp_rank,
                                cached_tokens: d.cached_tokens,
                                held_ms: d.held_ms,
                            };
                            let _ = self.conns[&conn].send(msg);
                        }
                        // The frontend is gone: nothing will run or finish it.
                        _ => {
                            let now = self.clock.now();
                            let more = self.router.finished(now, &d.request_id);
                            self.execute(more);
                        }
                    }
                }
                Action::Held { request_id, until_ms } => {
                    debug!(request_id, until_ms, "held");
                    self.reply(&request_id.clone(), FrontReply::Held { request_id, until_ms }, false);
                }
                Action::Rejected { request_id, message } => {
                    debug!(request_id, message, "rejected");
                    self.reply(&request_id.clone(), FrontReply::Error { request_id, message }, true);
                }
                Action::Gather(plan) => self.gather(plan),
            }
        }
    }

    fn gather(&mut self, plan: GatherPlan) {
        let view = &self.router.view;
        let sources = plan.sources.iter().map(|s| GatherSource(view.nodes[s.node].peer_addr.clone(), s.from, s.to)).collect();
        let request = DaemonRequest::Gather { keys: encode_keys(&plan.keys), parents: encode_keys(&plan.parents), sources };
        let _ = self.gather_tx[plan.node].send(GatherJob { at: Instant::now(), request });
    }

    fn summary(&self, last: &kvpool_router::router::Counters) {
        let now = self.clock.now();
        let s = self.router.stats(now);
        let c = &s.counters;
        let replicas: Vec<String> = s
            .replicas
            .iter()
            .filter(|r| r.registered)
            .map(|r| format!("{}:{:.2}s/{}/{:.0}k", r.engine_id, r.queue_s, r.inflight, r.prefill_tok_s / 1e3))
            .collect();
        let nodes: Vec<String> =
            s.nodes.iter().map(|n| format!("{}:{}:rx{:.1}/tx{:.1}", n.addr, if n.snapshot_done { "up" } else { "down" }, n.rx_gbps, n.tx_gbps)).collect();
        info!(
            routed = c.routed - last.routed,
            held = c.held - last.held,
            expired = c.hold_expired - last.hold_expired,
            rejected = c.rejected - last.rejected,
            cached_pct =
                if c.prompt_tokens > last.prompt_tokens { 100 * (c.cached_tokens - last.cached_tokens) / (c.prompt_tokens - last.prompt_tokens) } else { 0 },
            pulled_blocks = c.pulled_blocks - last.pulled_blocks,
            gathers_ok = self.gathers_ok,
            gathers_failed = self.gathers_failed,
            inflight = s.inflight,
            held_now = s.held,
            directory = s.directory_entries,
            replicas = replicas.join(" "),
            nodes = nodes.join(" "),
            "summary"
        );
    }
}

fn accept(listener: UnixListener, layout: Arc<KeyLayout>, events: Sender<Event>) {
    let mut next = 0u64;
    for conn in listener.incoming() {
        let conn = match conn {
            Ok(c) => c,
            Err(e) => {
                warn!(error = %e, "accept failed");
                continue;
            }
        };
        next += 1;
        let (id, layout, events) = (next, layout.clone(), events.clone());
        if let Err(e) = std::thread::Builder::new().name("front".into()).spawn(move || serve_frontend(id, conn, &layout, &events)) {
            warn!(error = %e, "cannot start a connection thread");
        }
    }
}

fn serve_frontend(conn: u64, stream: UnixStream, layout: &KeyLayout, events: &Sender<Event>) {
    let (reply_tx, reply_rx) = unbounded::<FrontReply>();
    let Ok(mut writer) = stream.try_clone() else { return };
    if events.send(Event::Open { conn, reply: reply_tx.clone() }).is_err() {
        return;
    }
    let writer_thread = std::thread::Builder::new().name("front-w".into()).spawn(move || {
        for msg in reply_rx {
            if let Err(e) = write_frame(&mut writer, &msg) {
                debug!(conn, error = %e, "frontend write failed");
                let _ = writer.shutdown(std::net::Shutdown::Both);
                break;
            }
        }
    });
    let mut reader = BufReader::with_capacity(1 << 20, stream);
    loop {
        let req = match read_frame::<FrontRequest, _>(&mut reader) {
            Ok(Some(r)) => r,
            Ok(None) => break,
            Err(e) => {
                debug!(conn, error = %e, "bad frontend frame; closing");
                let _ = reply_tx.send(FrontReply::Error { request_id: String::new(), message: format!("{e:#}") });
                break;
            }
        };
        let ev = match req {
            FrontRequest::Route { request_id, token_ids, salt, lora, lora_path, session: _, candidates } => {
                let tokens = match decode_tokens(&token_ids) {
                    Ok(t) => t,
                    Err(e) => {
                        let _ = reply_tx.send(FrontReply::Error { request_id, message: format!("{e:#}") });
                        continue;
                    }
                };
                // Without the adapter path the replicas' namespace is unknown;
                // such a request is placed by load alone.
                let keys = match (&lora, &lora_path) {
                    (Some(_), None) => Vec::new(),
                    _ => layout.keys(&request_salt(salt.as_deref(), lora.as_deref().zip(lora_path.as_deref())), &tokens),
                };
                let prompt_tokens = tokens.len().min(u32::MAX as usize) as u32;
                Event::Route { conn, req: RouteRequest { request_id, keys, prompt_tokens, candidates } }
            }
            FrontRequest::Started { request_id } => Event::Started { request_id },
            FrontRequest::Finished { request_id } => Event::Finished { request_id },
            FrontRequest::Stats => Event::Stats { conn },
        };
        if events.send(ev).is_err() {
            break;
        }
    }
    drop(reply_tx);
    let _ = events.send(Event::Closed { conn });
    if let Ok(t) = writer_thread {
        let _ = t.join();
    }
}

fn connect(addr: &str) -> Result<TcpStream> {
    let mut last = anyhow::anyhow!("{addr} resolved to no endpoints");
    for endpoint in addr.to_socket_addrs()? {
        match TcpStream::connect_timeout(&endpoint, Duration::from_secs(5)) {
            Ok(c) => {
                c.set_nodelay(true)?;
                return Ok(c);
            }
            Err(e) => last = e.into(),
        }
    }
    Err(last)
}

/// Keeps a telemetry subscription to one daemon, reconnecting every second.
fn follow(node: usize, addr: &str, name: &str, events: &Sender<Event>) {
    let mut reported = false;
    loop {
        let result = subscribe_once(node, addr, name, events, &mut reported);
        if events.send(Event::NodeDown { node }).is_err() {
            return;
        }
        if let Err(e) = result {
            if !reported {
                warn!(daemon = addr, error = %e, "daemon subscription failed; retrying every second");
                reported = true;
            }
        }
        std::thread::sleep(Duration::from_secs(1));
    }
}

fn subscribe_once(node: usize, addr: &str, name: &str, events: &Sender<Event>, reported: &mut bool) -> Result<()> {
    let mut conn = connect(addr)?;
    // Daemons send at least one frame per second.
    conn.set_read_timeout(Some(Duration::from_secs(15)))?;
    write_frame(&mut conn, &DaemonRequest::Subscribe { node: name.to_string(), telemetry: true })?;
    let mut r = BufReader::with_capacity(1 << 20, conn);
    let mut first = true;
    loop {
        let frame = read_frame::<DaemonFrame, _>(&mut r)?;
        if first {
            first = false;
            *reported = false;
            info!(daemon = addr, "daemon subscription established");
            if events.send(Event::NodeUp { node }).is_err() {
                return Ok(());
            }
        }
        let ev = match frame {
            Some(DaemonFrame::DirDelta { present, absent, snapshot_done }) => {
                Event::Dir { node, present: decode_short_keys(&present)?, absent: decode_short_keys(&absent)?, snapshot_done }
            }
            Some(DaemonFrame::Replicas { replicas, .. }) => Event::Replicas { node, list: replicas },
            Some(DaemonFrame::ReplicaLoad(load)) => Event::Load { load },
            Some(DaemonFrame::NodeStats(counters)) => Event::Counters { node, counters },
            Some(DaemonFrame::Error { message }) => bail!("daemon refused the subscription: {message}"),
            Some(_) => continue,
            None => bail!("daemon closed the subscription"),
        };
        if events.send(ev).is_err() {
            return Ok(());
        }
    }
}

/// Sends gather plans to one daemon over a persistent connection. A plan
/// that waited too long is dropped: by then the replica's own lookup has
/// asked for the blocks.
fn gather_worker(node: usize, addr: &str, jobs: &Receiver<GatherJob>, events: &Sender<Event>) {
    const STALE: Duration = Duration::from_secs(2);
    let mut conn: Option<TcpStream> = None;
    let mut retry_at = Instant::now();
    let mut reported = false;
    for job in jobs {
        if job.at.elapsed() > STALE {
            let _ = events.send(Event::Gathered { node, ok: false, pulling: 0 });
            continue;
        }
        if conn.is_none() {
            if Instant::now() < retry_at {
                let _ = events.send(Event::Gathered { node, ok: false, pulling: 0 });
                continue;
            }
            match connect(addr).and_then(|c| {
                c.set_read_timeout(Some(Duration::from_secs(5)))?;
                Ok(c)
            }) {
                Ok(c) => conn = Some(c),
                Err(e) => {
                    if !reported {
                        warn!(daemon = addr, error = %e, "cannot reach the daemon for gathers");
                        reported = true;
                    }
                    retry_at = Instant::now() + Duration::from_secs(1);
                    let _ = events.send(Event::Gathered { node, ok: false, pulling: 0 });
                    continue;
                }
            }
        }
        let c = conn.as_mut().expect("connected");
        let result = write_frame(c, &job.request).and_then(|_| read_frame::<DaemonFrame, _>(c));
        let (ok, pulling) = match result {
            Ok(Some(DaemonFrame::Gathered { pulling, .. })) => {
                reported = false;
                (true, pulling)
            }
            Ok(Some(DaemonFrame::Error { message })) => {
                if !reported {
                    warn!(daemon = addr, message, "daemon rejected a gather");
                    reported = true;
                }
                (false, 0)
            }
            other => {
                if !reported {
                    warn!(daemon = addr, reply = ?other.as_ref().map(|f| format!("{f:?}")), "gather connection failed");
                    reported = true;
                }
                conn = None;
                retry_at = Instant::now() + Duration::from_secs(1);
                (false, 0)
            }
        };
        if events.send(Event::Gathered { node, ok, pulling }).is_err() {
            return;
        }
    }
}
