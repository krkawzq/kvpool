//! Connection server (package C1): the Unix session socket and the TCP peer
//! port, the hello exchange, request dispatch and per-connection writers.
//!
//! Every connection has a reader thread and a writer thread. The reader
//! decodes frames, checks the hello, the role and the in-flight limit, and
//! dispatches: session batches run on the reader in arrival order (a
//! session's ops stay ordered), quick requests too, and requests that may
//! take longer (stats, peer reads, gathers) run on a shared worker pool, so
//! their replies can overtake each other. All replies, stream frames and
//! events go through the session's outbox to the writer. When the
//! connection ends, the session's leases, reservations, peer leases and
//! subscriptions are released.
//!
//! The TCP port accepts routers, peers and tools only (scheduler and worker
//! sessions need the Unix socket, workers for the pool descriptors), and
//! only from loopback, configured peers and trusted hosts unless any host is
//! allowed: the peer protocol exposes registered host memory.

use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::net::{IpAddr, Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use crossbeam_channel::{unbounded, Sender};
use kvpool_proto::frame::{read_frame, send_frame_with_fds, write_frame};
use kvpool_proto::hello::Role;
use kvpool_proto::{DaemonRequest, DaemonResponse, Flags, WireError};
use parking_lot::Mutex;
use tracing::{debug, info, warn};

use crate::node::{role_name, Node};
use crate::session::{ConnSink, Out, Session, Transport};

enum Stream {
    Unix(UnixStream),
    Tcp(TcpStream),
}

impl Stream {
    fn try_clone(&self) -> std::io::Result<Stream> {
        Ok(match self {
            Stream::Unix(s) => Stream::Unix(s.try_clone()?),
            Stream::Tcp(s) => Stream::Tcp(s.try_clone()?),
        })
    }

    fn shutdown(&self) {
        self.shutdown_side(Shutdown::Both);
    }

    fn shutdown_side(&self, side: Shutdown) {
        let _ = match self {
            Stream::Unix(s) => s.shutdown(side),
            Stream::Tcp(s) => s.shutdown(side),
        };
    }
}

impl Read for Stream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Stream::Unix(s) => s.read(buf),
            Stream::Tcp(s) => s.read(buf),
        }
    }
}

impl Write for Stream {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Stream::Unix(s) => s.write(buf),
            Stream::Tcp(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Stream::Unix(s) => s.flush(),
            Stream::Tcp(s) => s.flush(),
        }
    }
}

type Job = Box<dyn FnOnce() + Send>;

struct Connection {
    stream: Stream,
    peer: bool,
}

struct Ctx {
    node: Arc<Node>,
    stop: AtomicBool,
    conns: Mutex<HashMap<u64, Connection>>,
    next_conn: AtomicU64,
    pool: Mutex<Option<Sender<Job>>>,
    /// `None` accepts any TCP peer.
    allowed: Option<HashSet<IpAddr>>,
}

impl Ctx {
    fn spawn_job(&self, job: Job) {
        match self.pool.lock().as_ref() {
            Some(tx) => {
                let _ = tx.send(job);
            }
            None => job(),
        }
    }
}

pub struct Server {
    ctx: Arc<Ctx>,
    accept: Vec<std::thread::JoinHandle<()>>,
    workers: Vec<std::thread::JoinHandle<()>>,
    pub socket: PathBuf,
    /// Bound TCP peer port, if enabled.
    pub peer_addr: Option<SocketAddr>,
    pub metrics_addr: Option<SocketAddr>,
}

/// Binds the configured endpoints and starts serving.
pub fn start(node: Arc<Node>) -> Result<Server> {
    let cfg = node.config();
    let socket = cfg.socket.clone();
    let unix = bind_unix(&socket)?;
    let tcp = if cfg.peer_listen.is_empty() {
        None
    } else {
        Some(TcpListener::bind(&cfg.peer_listen).with_context(|| format!("bind peer port {}", cfg.peer_listen))?)
    };
    let peer_addr = tcp.as_ref().map(|l| l.local_addr()).transpose()?;
    let metrics_addr = if cfg.metrics_listen.is_empty() {
        None
    } else {
        let n = Arc::downgrade(&node);
        Some(crate::metrics::serve(&cfg.metrics_listen, Arc::new(move || n.upgrade().map(|n| n.render_metrics()).unwrap_or_default()))?)
    };
    let allowed = if cfg.allow_any_host { None } else { Some(allowed_ips(&cfg.net.peers, &cfg.trusted_hosts)) };
    let (tx, rx) = unbounded::<Job>();
    let mut workers = Vec::new();
    for i in 0..cfg.server_threads {
        let rx = rx.clone();
        workers.push(std::thread::Builder::new().name(format!("srv-{i}")).spawn(move || {
            for job in rx {
                job();
            }
        })?);
    }
    let ctx = Arc::new(Ctx { node, stop: AtomicBool::new(false), conns: Mutex::new(HashMap::new()), next_conn: AtomicU64::new(1), pool: Mutex::new(Some(tx)), allowed });
    let mut accept = Vec::new();
    {
        let ctx = ctx.clone();
        accept.push(std::thread::Builder::new().name("accept-unix".into()).spawn(move || accept_unix(ctx, unix))?);
    }
    if let Some(l) = tcp {
        let ctx = ctx.clone();
        accept.push(std::thread::Builder::new().name("accept-tcp".into()).spawn(move || accept_tcp(ctx, l))?);
    }
    info!(socket = %socket.display(), peer = ?peer_addr, metrics = ?metrics_addr, "serving");
    Ok(Server { ctx, accept, workers, socket, peer_addr, metrics_addr })
}

impl Server {
    /// Serves until the process ends.
    pub fn wait(mut self) {
        for t in self.accept.drain(..) {
            let _ = t.join();
        }
    }

    /// Stops accepting, lets already granted peer reads finish, then closes
    /// every connection and waits for its session to finish.
    pub fn shutdown(mut self) {
        self.ctx.node.begin_draining();
        self.ctx.stop.store(true, Ordering::Release);
        for t in self.accept.drain(..) {
            let _ = t.join();
        }
        for c in self.ctx.conns.lock().values().filter(|c| !c.peer) {
            c.stream.shutdown();
        }
        self.ctx.node.wait_peer_reads();
        for c in self.ctx.conns.lock().values() {
            // Peer releases are handled on the reader. Let its writer
            // flush the last reply before closing the connection.
            c.stream.shutdown_side(if c.peer { Shutdown::Read } else { Shutdown::Both });
        }
        let deadline = Instant::now() + Duration::from_secs(10);
        while !self.ctx.conns.lock().is_empty() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        for c in self.ctx.conns.lock().values() {
            c.stream.shutdown();
        }
        self.ctx.pool.lock().take();
        for t in self.workers.drain(..) {
            let _ = t.join();
        }
        let _ = std::fs::remove_file(&self.socket);
    }
}

fn bind_unix(path: &Path) -> Result<UnixListener> {
    if let Ok(meta) = std::fs::symlink_metadata(path) {
        anyhow::ensure!(meta.file_type().is_socket(), "{} exists and is not a socket", path.display());
        anyhow::ensure!(UnixStream::connect(path).is_err(), "{} is in use by another daemon", path.display());
        std::fs::remove_file(path)?;
    }
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let l = UnixListener::bind(path).with_context(|| format!("bind {}", path.display()))?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    Ok(l)
}

fn allowed_ips(peers: &[String], trusted: &[String]) -> HashSet<IpAddr> {
    let mut out = HashSet::new();
    for h in peers.iter().chain(trusted) {
        let target = if h.parse::<SocketAddr>().is_ok() || h.rsplit_once(':').is_some_and(|(_, p)| p.parse::<u16>().is_ok()) { h.clone() } else { format!("{h}:0") };
        match target.to_socket_addrs() {
            Ok(addrs) => out.extend(addrs.map(|a| a.ip().to_canonical())),
            Err(e) => warn!(host = %h, error = %e, "cannot resolve allowed host"),
        }
    }
    out
}

/// Waits until `fd` is readable or 100 ms passed.
fn wait_readable(fd: RawFd) {
    let mut p = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
    // SAFETY: polls one valid descriptor.
    unsafe { libc::poll(&mut p, 1, 100) };
}

fn accept_unix(ctx: Arc<Ctx>, l: UnixListener) {
    let _ = l.set_nonblocking(true);
    while !ctx.stop.load(Ordering::Acquire) {
        match l.accept() {
            Ok((s, _)) => {
                let _ = s.set_nonblocking(false);
                spawn_conn(&ctx, Stream::Unix(s), Transport::Unix);
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => wait_readable(l.as_raw_fd()),
            Err(e) => {
                warn!(error = %e, "accept failed");
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
}

fn accept_tcp(ctx: Arc<Ctx>, l: TcpListener) {
    let _ = l.set_nonblocking(true);
    while !ctx.stop.load(Ordering::Acquire) {
        match l.accept() {
            Ok((s, addr)) => {
                let ip = addr.ip().to_canonical();
                if ctx.allowed.as_ref().is_some_and(|a| !ip.is_loopback() && !a.contains(&ip)) {
                    warn!(peer = %addr, "refused connection from an unconfigured host");
                    continue;
                }
                let _ = s.set_nonblocking(false);
                let _ = s.set_nodelay(true);
                spawn_conn(&ctx, Stream::Tcp(s), Transport::Tcp);
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => wait_readable(l.as_raw_fd()),
            Err(e) => {
                warn!(error = %e, "accept failed");
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
}

fn spawn_conn(ctx: &Arc<Ctx>, stream: Stream, transport: Transport) {
    let id = ctx.next_conn.fetch_add(1, Ordering::Relaxed);
    match stream.try_clone() {
        Ok(c) => {
            ctx.conns.lock().insert(id, Connection { stream: c, peer: false });
        }
        Err(e) => {
            warn!(error = %e, "cannot track connection");
            return;
        }
    }
    let ctx2 = ctx.clone();
    let spawned = std::thread::Builder::new().name("conn".into()).spawn(move || {
        if let Err(e) = serve_conn(&ctx2, id, stream, transport) {
            debug!(error = %e, "connection ended with an error");
        }
        ctx2.conns.lock().remove(&id);
    });
    if let Err(e) = spawned {
        warn!(error = %e, "cannot start connection thread");
        ctx.conns.lock().remove(&id);
    }
}

/// Requests carry no flags but `FDS` (descriptors sent by a client are
/// not used and are closed on receipt).
fn is_request(f: Flags) -> bool {
    f.0 & !Flags::FDS.0 == 0
}

fn reply_now(stream: &mut Stream, req_id: u64, msg: &DaemonResponse) -> Result<()> {
    write_frame(stream, Flags::REPLY, req_id, msg)?;
    Ok(())
}

/// Runs the hello exchange; `None` when the connection is to be closed.
fn hello(ctx: &Ctx, stream: &mut Stream, transport: Transport) -> Result<Option<(Arc<Session>, crossbeam_channel::Receiver<Out>)>> {
    let node = &ctx.node;
    loop {
        let Some(frame) = read_frame(stream)? else { return Ok(None) };
        if !is_request(frame.flags) {
            return Ok(None);
        }
        let req: DaemonRequest = match frame.decode() {
            Ok(r) => r,
            Err(e) => {
                reply_now(stream, frame.req_id, &DaemonResponse::Error(WireError::bad_request(format!("undecodable request: {e}"))))?;
                continue;
            }
        };
        let DaemonRequest::Hello(h) = req else {
            reply_now(stream, frame.req_id, &DaemonResponse::Error(WireError::bad_request("the first request must be hello")))?;
            continue;
        };
        node.metrics.requests.add("hello", 1);
        let refuse = |stream: &mut Stream, e: WireError| -> Result<Option<_>> {
            reply_now(stream, frame.req_id, &DaemonResponse::Error(e))?;
            Ok(None)
        };
        if let Err(e) = h.check_version() {
            return refuse(stream, e);
        }
        if let Err(e) = h.check_schema(&node.schema) {
            return refuse(stream, e);
        }
        match (h.role, transport) {
            (Role::Frontend, _) => return refuse(stream, WireError::bad_request("frontends talk to a router, not a daemon")),
            (Role::Scheduler | Role::Worker, Transport::Tcp) => return refuse(stream, WireError::bad_request("scheduler and worker sessions use the Unix socket")),
            _ => {}
        }
        if h.role == Role::Worker && h.populate {
            if let Err(err) = node.try_populate() {
                let message = format!("host pool population failed: {err:#}");
                warn!(client = %h.client_name, error = %message, "worker hello rejected");
                return refuse(stream, WireError::internal(message));
            }
        }
        let (s, rx) = node.open_session(h.role, h.client_name.clone(), h.numa, transport);
        let reply = DaemonResponse::Hello(node.hello_reply(&s));
        let fds = if h.role == Role::Worker && h.want_pool_fds { node.host.fds() } else { Vec::new() };
        match stream {
            Stream::Unix(u) if !fds.is_empty() => send_frame_with_fds(u, Flags::REPLY, frame.req_id, &reply, &fds)?,
            _ => reply_now(stream, frame.req_id, &reply)?,
        }
        debug!(session = s.id.0, role = role_name(s.role), client = %s.client_name, "session started");
        return Ok(Some((s, rx)));
    }
}

fn serve_conn(ctx: &Arc<Ctx>, id: u64, mut stream: Stream, transport: Transport) -> Result<()> {
    let Some((s, rx)) = hello(ctx, &mut stream, transport)? else {
        stream.shutdown();
        return Ok(());
    };
    if s.role == Role::Peer {
        if let Some(c) = ctx.conns.lock().get_mut(&id) {
            c.peer = true;
        }
    }
    let mut wstream = stream.try_clone()?;
    let out = s.out.clone();
    let writer = std::thread::Builder::new().name("conn-w".into()).spawn(move || {
        for item in rx {
            match item {
                Out::Frame(bytes) => {
                    out.written();
                    if wstream.write_all(&bytes).is_err() {
                        out.close();
                        wstream.shutdown();
                        break;
                    }
                }
                Out::Close => break,
            }
        }
    })?;
    let r = read_loop(ctx, &mut stream, &s);
    ctx.node.close_session(&s);
    let _ = writer.join();
    stream.shutdown();
    r
}

fn finish(s: &Session, req_id: u64, msg: DaemonResponse) {
    let _ = s.out.reply(req_id, &msg);
    s.state.lock().outstanding.remove(&req_id);
}

fn request_name(r: &DaemonRequest) -> &'static str {
    match r {
        DaemonRequest::Hello(_) => "hello",
        DaemonRequest::Batch(_) => "batch",
        DaemonRequest::Stats => "stats",
        DaemonRequest::NetHello(_) => "net_hello",
        DaemonRequest::PeerAcquire(_) => "peer_acquire",
        DaemonRequest::PeerRelease(_) => "peer_release",
        DaemonRequest::Subscribe(_) => "subscribe",
        DaemonRequest::Resync(_) => "resync",
        DaemonRequest::Gather(_) => "gather",
        DaemonRequest::GpuResync(_) => "gpu_resync",
        DaemonRequest::Ping => "ping",
    }
}

fn read_loop(ctx: &Arc<Ctx>, stream: &mut Stream, s: &Arc<Session>) -> Result<()> {
    let node = &ctx.node;
    let max_inflight = node.limits().max_inflight as usize;
    loop {
        if s.out.is_closed() {
            return Ok(());
        }
        let Some(frame) = read_frame(stream)? else { return Ok(()) };
        if !is_request(frame.flags) {
            anyhow::bail!("request frame with flags {:#x}", frame.flags.0);
        }
        let req_id = frame.req_id;
        let req: DaemonRequest = match frame.decode() {
            Ok(r) => r,
            Err(e) => {
                let _ = s.out.reply(req_id, &DaemonResponse::Error(WireError::bad_request(format!("undecodable request: {e}"))));
                continue;
            }
        };
        let name = request_name(&req);
        node.metrics.requests.add(name, 1);
        let admitted = {
            let mut st = s.state.lock();
            if st.outstanding.contains(&req_id) {
                Err(WireError::bad_request(format!("req_id {req_id} is already in flight")))
            } else if st.outstanding.len() >= max_inflight {
                Err(WireError::Overloaded { retry_after_ms: 1 })
            } else {
                st.outstanding.insert(req_id);
                Ok(())
            }
        };
        if let Err(e) = admitted {
            node.metrics.op_errors.add(vec![("op", name.into()), ("code", crate::node::error_code(&e).into())], 1);
            let _ = s.out.reply(req_id, &DaemonResponse::Error(e));
            continue;
        }
        if !req.allowed_for(s.role) {
            let e = WireError::bad_request(format!("{name} is not allowed for a {} session", role_name(s.role)));
            node.metrics.op_errors.add(vec![("op", name.into()), ("code", "bad_request".into())], 1);
            finish(s, req_id, DaemonResponse::Error(e));
            continue;
        }
        dispatch(ctx, s, req_id, req);
    }
}

fn unsupported() -> DaemonResponse {
    DaemonResponse::Error(WireError::Unsupported { what: "network plane".into() })
}

fn dispatch(ctx: &Arc<Ctx>, s: &Arc<Session>, req_id: u64, req: DaemonRequest) {
    let node = &ctx.node;
    match req {
        DaemonRequest::Hello(_) => finish(s, req_id, DaemonResponse::Error(WireError::bad_request("hello was already accepted"))),
        DaemonRequest::Ping => finish(s, req_id, DaemonResponse::Pong),
        DaemonRequest::Batch(b) => {
            let r = match node.batch(s, b) {
                Ok(r) => DaemonResponse::Batch(r),
                Err(e) => DaemonResponse::Error(e),
            };
            finish(s, req_id, r);
        }
        DaemonRequest::GpuResync(g) => {
            let r = match node.gpu_resync(&g.replica) {
                Ok(()) => DaemonResponse::Ok,
                Err(e) => DaemonResponse::Error(e),
            };
            finish(s, req_id, r);
        }
        DaemonRequest::Subscribe(sub) => {
            let Some(remote) = node.remote() else { return finish(s, req_id, unsupported()) };
            let sink = Arc::new(ConnSink { out: s.out.clone(), req_id });
            match remote.subscribe(s.id, sub, sink) {
                // The stream is the reply; its req_id stays in flight.
                Ok(id) => s.state.lock().subscriptions.push(id),
                Err(e) => finish(s, req_id, DaemonResponse::Error(e)),
            }
        }
        DaemonRequest::Resync(r) => {
            let Some(remote) = node.remote() else { return finish(s, req_id, unsupported()) };
            let sub = s.state.lock().subscriptions.last().copied();
            let resp = match sub {
                None => DaemonResponse::Error(WireError::bad_request("resync without a subscription on this connection")),
                Some(id) => match remote.resync(id, r) {
                    Ok(()) => DaemonResponse::Ok,
                    Err(e) => DaemonResponse::Error(e),
                },
            };
            finish(s, req_id, resp);
        }
        DaemonRequest::Stats => {
            let (n, s) = (node.clone(), s.clone());
            ctx.spawn_job(Box::new(move || finish(&s, req_id, DaemonResponse::Stats(n.stats_reply()))));
        }
        DaemonRequest::Gather(g) => {
            let (n, s) = (node.clone(), s.clone());
            ctx.spawn_job(Box::new(move || {
                let r = match n.gather(g) {
                    Ok(g) => DaemonResponse::Gathered(g),
                    Err(e) => DaemonResponse::Error(e),
                };
                finish(&s, req_id, r);
            }));
        }
        req @ (DaemonRequest::NetHello(_) | DaemonRequest::PeerAcquire(_) | DaemonRequest::PeerRelease(_)) => {
            // Serialize lease operations with the connection's session
            // close, including when the server stops reading requests.
            let r = match node.remote() {
                Some(remote) => remote.handle_peer(s.id, req),
                None => unsupported(),
            };
            finish(s, req_id, r);
        }
    }
}
