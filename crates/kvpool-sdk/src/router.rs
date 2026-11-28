//! `RouterClient`: the frontend's placement client.
//!
//! Endpoints are tried in order: the first is the primary. A request that
//! gets no first answer (`routed` or `held`) within `timeout` counts as a
//! failure of that endpoint; after `failover_after` consecutive failures the
//! client switches to the next endpoint and probes the earlier ones every
//! `probe_interval`, switching back once one answers. An endpoint that
//! cannot be connected to is skipped at once (and retried by the probe). A
//! request the routers cannot answer in time is placed by the [`Fallback`]
//! among its candidates, so `route` only fails when there is nothing to
//! choose from.
//!
//! Keys are computed here, once, when the request's schema is configured
//! (`RouterConfig::schemas`), and travel with the route request; the
//! decision returns them for the engine side. Token input of other schemas
//! is forwarded for the router to hash.
//!
//! A route abandoned after its deadline may still be answered; the client
//! then tells the router the request was cancelled, so the router does not
//! count work the fallback placed elsewhere.
//!
//! Thread model: `RouterClient` is `Send + Sync`; `route` blocks the calling
//! thread (up to `timeout`, plus the hold the router announces) and is meant
//! to be called from a worker thread (the Python binding releases the GIL;
//! `kvpool.aio` wraps it for asyncio). Each connected endpoint has a reader
//! thread; a probe thread runs while the client is open. Connecting (with
//! hello) runs on a thread of its own, one attempt per endpoint at a time;
//! callers needing that endpoint wait for the attempt until their own
//! deadline, so concurrent routes to a stalled router each give up after
//! their own timeout rather than one after another. The fallback is called
//! on the routing thread.

use std::collections::{BTreeMap, HashMap};
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crossbeam_channel::{unbounded, Receiver, RecvTimeoutError, Sender};
use parking_lot::{Condvar, Mutex};

use kvpool_core::{BlockExtra, BlockKey, KeyList, ReplicaName, Schema};
use kvpool_proto::frame::{encode_frame, read_frame, write_frame};
use kvpool_proto::front::{self, CachedTokens, Outcome, ReplicaLookup, Routed, TokenList};
use kvpool_proto::hello::{Hello, Role};
use kvpool_proto::{Flags, FrontRequest, FrontResponse, WireError};

use crate::metrics::Registry;
use crate::SdkError;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Endpoint {
    /// `[label:]/abs/path` — a Unix socket; the label (e.g. the node name)
    /// is informational.
    Unix { label: Option<String>, path: PathBuf },
    /// `host:port`.
    Tcp { addr: String },
}

impl FromStr for Endpoint {
    type Err = SdkError;

    fn from_str(s: &str) -> Result<Self, SdkError> {
        if s.starts_with('/') {
            return Ok(Endpoint::Unix { label: None, path: s.into() });
        }
        match s.split_once(':') {
            Some((label, path)) if path.starts_with('/') && !label.is_empty() => Ok(Endpoint::Unix { label: Some(label.into()), path: path.into() }),
            Some((host, port)) if !host.is_empty() && port.parse::<u16>().is_ok() => Ok(Endpoint::Tcp { addr: s.into() }),
            _ => Err(SdkError::Config(format!("invalid router endpoint {s:?}: use /path, label:/path or host:port"))),
        }
    }
}

impl std::fmt::Display for Endpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Endpoint::Unix { label: Some(l), path } => write!(f, "{l}:{}", path.display()),
            Endpoint::Unix { label: None, path } => write!(f, "{}", path.display()),
            Endpoint::Tcp { addr } => f.write_str(addr),
        }
    }
}

#[derive(Clone, Debug)]
pub struct RouterConfig {
    pub endpoints: Vec<Endpoint>,
    pub timeout: Duration,
    pub failover_after: u32,
    pub probe_interval: Duration,
    pub client_name: String,
    /// Schemas whose keys this client computes from token input; token
    /// input of other schemas goes to the router unchanged.
    pub schemas: Vec<Schema>,
}

impl RouterConfig {
    pub fn new(endpoints: Vec<Endpoint>, client_name: impl Into<String>) -> Self {
        RouterConfig {
            endpoints,
            timeout: Duration::from_millis(50),
            failover_after: 2,
            probe_interval: Duration::from_secs(1),
            client_name: client_name.into(),
            schemas: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RouteInput {
    Tokens(Vec<u32>),
    Keys { group: u32, keys: Vec<BlockKey> },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouteRequest {
    pub id: String,
    pub schema: String,
    pub tenant: Vec<u8>,
    pub adapter: Option<Vec<u8>>,
    pub input: RouteInput,
    pub prompt_tokens: u32,
    pub extra_block_hashes: Vec<BlockExtra>,
    pub cacheable: bool,
    /// Reachable replicas; empty means any (then the fallback has nothing to
    /// choose from).
    pub candidates: Vec<ReplicaName>,
    pub session: Option<String>,
}

/// A prompt to look up: how long a prefix the router's replicas can reuse
/// and how busy they are. Changes nothing on the router.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LookupRequest {
    pub schema: String,
    pub tenant: Vec<u8>,
    pub adapter: Option<Vec<u8>>,
    pub input: RouteInput,
    /// 0: taken from the input.
    pub prompt_tokens: u32,
    pub extra_block_hashes: Vec<BlockExtra>,
    /// Replicas to report; empty means all of the schema.
    pub candidates: Vec<ReplicaName>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LookupResult {
    pub prompt_tokens: u32,
    /// The longest prefix an attached replica can reuse.
    pub hit_tokens: u32,
    pub replicas: Vec<ReplicaLookup>,
    /// Endpoint that answered.
    pub endpoint: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FallbackReason {
    Timeout,
    Unreachable,
    Rejected(WireError),
    /// No router endpoint is configured.
    NoRouter,
}

impl FallbackReason {
    pub fn label(&self) -> &'static str {
        match self {
            FallbackReason::Timeout => "timeout",
            FallbackReason::Unreachable => "unreachable",
            FallbackReason::Rejected(_) => "rejected",
            FallbackReason::NoRouter => "no_router",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecisionSource {
    Router { endpoint: usize },
    Fallback(FallbackReason),
}

#[derive(Clone, Debug, PartialEq)]
pub struct RouteDecision {
    pub id: String,
    pub replica: ReplicaName,
    /// Unknown for fallback decisions.
    pub node: Option<String>,
    pub attrs: BTreeMap<String, String>,
    pub cached: CachedTokens,
    pub held_ms: u32,
    pub est_ttft_ms: Option<f32>,
    /// Route-group keys, computed here or by the router.
    pub keys: Option<Vec<BlockKey>>,
    pub source: DecisionSource,
}

/// Placement when no router answers. Implementations must be cheap and
/// thread-safe; `started`/`finished` let stateful policies track load.
pub trait Fallback: Send + Sync {
    fn pick(&self, req: &RouteRequest, candidates: &[ReplicaName]) -> Option<ReplicaName>;
    fn started(&self, id: &str, replica: &ReplicaName) {
        let _ = (id, replica);
    }
    fn finished(&self, id: &str) {
        let _ = id;
    }
}

#[derive(Default)]
struct InflightCounts {
    by_id: HashMap<String, ReplicaName>,
    counts: HashMap<ReplicaName, u32>,
}

/// Fewest requests routed and not yet finished (by this client), ties by
/// candidate order.
#[derive(Default)]
pub struct LeastInflight {
    state: Mutex<InflightCounts>,
}

impl LeastInflight {
    pub fn new() -> Self {
        Self::default()
    }

    /// Requests currently counted against `replica`.
    pub fn inflight(&self, replica: &ReplicaName) -> u32 {
        self.state.lock().counts.get(replica).copied().unwrap_or(0)
    }
}

impl Fallback for LeastInflight {
    fn pick(&self, _req: &RouteRequest, candidates: &[ReplicaName]) -> Option<ReplicaName> {
        let st = self.state.lock();
        // `min_by_key` keeps the first of equal minima: ties go by order.
        candidates.iter().min_by_key(|c| st.counts.get(*c).copied().unwrap_or(0)).cloned()
    }

    fn started(&self, id: &str, replica: &ReplicaName) {
        let mut st = self.state.lock();
        if let Some(prev) = st.by_id.insert(id.to_string(), replica.clone()) {
            if let Some(c) = st.counts.get_mut(&prev) {
                *c = c.saturating_sub(1);
            }
        }
        *st.counts.entry(replica.clone()).or_insert(0) += 1;
    }

    fn finished(&self, id: &str) {
        let mut st = self.state.lock();
        if let Some(r) = st.by_id.remove(id) {
            if let Some(c) = st.counts.get_mut(&r) {
                *c = c.saturating_sub(1);
                if *c == 0 {
                    st.counts.remove(&r);
                }
            }
        }
    }
}

/// Uniformly random candidate.
pub struct Random {
    state: AtomicU64,
}

impl Random {
    pub fn new(seed: u64) -> Self {
        // xorshift needs a non-zero state.
        Random { state: AtomicU64::new((seed ^ 0x9e37_79b9_7f4a_7c15) | 1) }
    }

    fn next(&self) -> u64 {
        let step = |mut x: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let prev = self.state.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |x| Some(step(x))).unwrap_or(1);
        step(prev).wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
}

impl Fallback for Random {
    fn pick(&self, _req: &RouteRequest, candidates: &[ReplicaName]) -> Option<ReplicaName> {
        if candidates.is_empty() {
            return None;
        }
        Some(candidates[(self.next() % candidates.len() as u64) as usize].clone())
    }
}

// ---- connections -----------------------------------------------------------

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
        let _ = match self {
            Stream::Unix(s) => s.shutdown(std::net::Shutdown::Both),
            Stream::Tcp(s) => s.shutdown(std::net::Shutdown::Both),
        };
    }

    fn set_timeouts(&self, read: Option<Duration>, write: Option<Duration>) -> std::io::Result<()> {
        match self {
            Stream::Unix(s) => {
                s.set_read_timeout(read)?;
                s.set_write_timeout(write)
            }
            Stream::Tcp(s) => {
                s.set_read_timeout(read)?;
                s.set_write_timeout(write)
            }
        }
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
        Ok(())
    }
}

type Answer = (Flags, FrontResponse);

#[derive(Default)]
struct Waiters {
    waiting: HashMap<u64, Sender<Answer>>,
    /// Routes given up on, by request id, still to be cancelled when answered.
    abandoned: HashMap<u64, String>,
}

struct Conn {
    writer: Mutex<Stream>,
    waiters: Mutex<Waiters>,
    alive: AtomicBool,
}

impl Conn {
    fn send(&self, frame: &[u8]) -> bool {
        if !self.alive.load(Ordering::Acquire) {
            return false;
        }
        let mut w = self.writer.lock();
        if w.write_all(frame).is_err() {
            self.alive.store(false, Ordering::Release);
            w.shutdown();
            return false;
        }
        true
    }

    fn kill(&self) {
        self.alive.store(false, Ordering::Release);
        self.writer.lock().shutdown();
    }
}

fn open_stream(ep: &Endpoint, timeout: Duration) -> std::io::Result<Stream> {
    match ep {
        Endpoint::Unix { path, .. } => Ok(Stream::Unix(UnixStream::connect(path)?)),
        Endpoint::Tcp { addr } => {
            let mut last = std::io::Error::new(std::io::ErrorKind::NotFound, format!("{addr} resolves to no address"));
            for a in addr.to_socket_addrs()? {
                match TcpStream::connect_timeout(&a, timeout) {
                    Ok(s) => {
                        let _ = s.set_nodelay(true);
                        return Ok(Stream::Tcp(s));
                    }
                    Err(e) => last = e,
                }
            }
            Err(last)
        }
    }
}

fn reader_main(conn: Arc<Conn>, mut stream: Stream, next_req: Arc<AtomicU64>) {
    while let Ok(Some(frame)) = read_frame(&mut stream) {
        let Ok(msg) = frame.decode::<FrontResponse>() else {
            tracing::warn!("kvpool: undecodable frame from router");
            continue;
        };
        let more = frame.flags.has_more();
        let mut w = conn.waiters.lock();
        if let Some(tx) = w.waiting.get(&frame.req_id) {
            let _ = tx.send((frame.flags, msg));
            if !more {
                w.waiting.remove(&frame.req_id);
            }
        } else if let Some(id) = w.abandoned.get(&frame.req_id).cloned() {
            if !more {
                w.abandoned.remove(&frame.req_id);
            }
            drop(w);
            if matches!(msg, FrontResponse::Routed(_)) {
                let req = FrontRequest::Finished { id, outcome: Outcome::Cancelled };
                if let Ok(f) = encode_frame(Flags::NONE, next_req.fetch_add(1, Ordering::Relaxed), &req) {
                    conn.send(&f);
                }
            }
        }
    }
    conn.alive.store(false, Ordering::Release);
    let mut w = conn.waiters.lock();
    w.waiting.clear();
    w.abandoned.clear();
}

// ---- client ----------------------------------------------------------------

struct Selector {
    /// Endpoint requests go to; `None` while none is reachable.
    active: Option<usize>,
    failures: u32,
}

struct EndpointState {
    slot: Mutex<Slot>,
    /// Signalled when a connection attempt ends.
    attempted: Condvar,
    /// Connecting failed; skipped by routes until then (the probe retries).
    down_until: Mutex<Option<Instant>>,
}

#[derive(Default)]
struct Slot {
    conn: Option<Arc<Conn>>,
    /// A connection attempt (connect and hello) runs on its own thread.
    connecting: bool,
    /// Attempts ended so far.
    attempts: u64,
}

enum ConnectError {
    /// The attempt failed (logged by the attempt).
    Failed,
    /// The caller's deadline passed while an attempt was still running.
    Pending,
}

struct Inner {
    cfg: RouterConfig,
    fallback: Box<dyn Fallback>,
    schemas: HashMap<String, Schema>,
    eps: Vec<EndpointState>,
    sel: Mutex<Selector>,
    /// Live request id -> endpoint its route was sent to.
    inflight: Mutex<HashMap<String, Option<usize>>>,
    /// Routes awaiting their answer (possibly held): request id -> endpoint
    /// and whether `finished` arrived meanwhile.
    routing: Mutex<HashMap<String, (usize, bool)>>,
    next_req: Arc<AtomicU64>,
    closed: Mutex<bool>,
    closed_cv: Condvar,
    metrics: Registry,
}

enum Exchange {
    Routed(Box<Routed>, Duration),
    Rejected(WireError),
    Timeout,
    Broken,
}

impl Inner {
    fn is_closed(&self) -> bool {
        *self.closed.lock()
    }

    /// The endpoint's live connection. Without one, a single attempt
    /// connects (with hello) on a thread of its own; every caller, the one
    /// that started it included, waits for that attempt until its own
    /// `deadline`, so a router that accepts but stalls delays each caller
    /// by at most its deadline instead of queueing them behind each other.
    /// A failed attempt marks the endpoint unreachable (`from_probe`: only
    /// down until the next probe).
    fn connection(self: &Arc<Self>, idx: usize, deadline: Instant, from_probe: bool) -> Result<Arc<Conn>, ConnectError> {
        let ep = &self.eps[idx];
        let mut s = ep.slot.lock();
        if let Some(c) = s.conn.as_ref().filter(|c| c.alive.load(Ordering::Acquire)) {
            return Ok(c.clone());
        }
        s.conn = None;
        let seen = s.attempts;
        if !s.connecting {
            let inner = self.clone();
            std::thread::Builder::new()
                .name("kvpool-router-cn".into())
                .spawn(move || inner.connect_main(idx, from_probe))
                .map_err(|e| {
                    tracing::warn!(error = %e, "kvpool: cannot start a router connection attempt");
                    ConnectError::Failed
                })?;
            s.connecting = true;
        }
        while s.attempts == seen {
            if ep.attempted.wait_until(&mut s, deadline).timed_out() && s.attempts == seen {
                return Err(ConnectError::Pending);
            }
        }
        match s.conn.as_ref() {
            Some(c) => Ok(c.clone()),
            None => Err(ConnectError::Failed),
        }
    }

    /// One connection attempt to endpoint `idx`; publishes its outcome.
    fn connect_main(self: Arc<Self>, idx: usize, from_probe: bool) {
        let result = self.handshake(idx);
        let ep = &self.eps[idx];
        let failed = {
            let mut s = ep.slot.lock();
            s.connecting = false;
            s.attempts += 1;
            let failed = match result {
                // `close` takes the connections after setting `closed`, so
                // one installed after that check is still killed.
                Ok(c) if self.is_closed() => {
                    c.kill();
                    Some("client closed".to_string())
                }
                Ok(c) => {
                    s.conn = Some(c);
                    None
                }
                Err(e) => Some(e),
            };
            ep.attempted.notify_all();
            failed
        };
        match failed {
            None => *ep.down_until.lock() = None,
            Some(e) => {
                tracing::debug!(endpoint = %self.cfg.endpoints[idx], error = %e, "kvpool: router unreachable");
                if from_probe {
                    *ep.down_until.lock() = Some(Instant::now() + self.cfg.probe_interval);
                } else {
                    self.mark_unreachable(idx);
                }
            }
        }
    }

    /// Connects to endpoint `idx` and says hello; every step is bounded by
    /// the route timeout.
    fn handshake(&self, idx: usize) -> Result<Arc<Conn>, String> {
        let timeout = self.cfg.timeout.max(Duration::from_millis(1));
        let mut stream = open_stream(&self.cfg.endpoints[idx], timeout).map_err(|e| e.to_string())?;
        stream.set_timeouts(Some(timeout), Some(timeout)).map_err(|e| e.to_string())?;
        let hello = FrontRequest::Hello(Hello::new(Role::Frontend, self.cfg.client_name.clone()));
        let req_id = self.next_req.fetch_add(1, Ordering::Relaxed);
        write_frame(&mut stream, Flags::NONE, req_id, &hello).map_err(|e| e.to_string())?;
        let frame = loop {
            match read_frame(&mut stream).map_err(|e| e.to_string())? {
                None => return Err("router closed the connection during hello".into()),
                Some(f) if f.req_id == req_id && f.flags.is_reply() => break f,
                Some(_) => continue,
            }
        };
        match frame.decode::<FrontResponse>().map_err(|e| e.to_string())? {
            FrontResponse::Hello(_) => {}
            FrontResponse::Error(e) => return Err(e.to_string()),
            other => return Err(format!("unexpected hello answer {other:?}")),
        }
        // Writes keep a deadline so a stalled router cannot hold the caller.
        stream.set_timeouts(None, Some(timeout.max(Duration::from_millis(100)))).map_err(|e| e.to_string())?;
        let reader = stream.try_clone().map_err(|e| e.to_string())?;
        let conn = Arc::new(Conn { writer: Mutex::new(stream), waiters: Mutex::new(Waiters::default()), alive: AtomicBool::new(true) });
        let (c, next) = (conn.clone(), self.next_req.clone());
        std::thread::Builder::new().name("kvpool-router-rd".into()).spawn(move || reader_main(c, reader, next)).map_err(|e| e.to_string())?;
        Ok(conn)
    }

    fn is_down(&self, idx: usize, now: Instant) -> bool {
        self.eps[idx].down_until.lock().is_some_and(|t| t > now)
    }

    fn set_active(&self, sel: &mut Selector, active: Option<usize>) {
        if sel.active != active {
            if sel.active.is_some() && active.is_some() {
                self.metrics.inc("kvpool_sdk_router_failovers_total", &[]);
            }
            tracing::info!(from = ?sel.active, to = ?active, "kvpool: router endpoint switch");
            sel.active = active;
        }
        sel.failures = 0;
        self.metrics.set("kvpool_sdk_router_active_endpoint", &[], active.map_or(-1.0, |a| a as f64));
    }

    /// `idx` cannot be connected to: skip it and move on to the next one
    /// that is not known to be down.
    fn mark_unreachable(&self, idx: usize) {
        let now = Instant::now();
        *self.eps[idx].down_until.lock() = Some(now + self.cfg.probe_interval);
        let mut sel = self.sel.lock();
        if sel.active == Some(idx) || sel.active.is_none() {
            let n = self.eps.len();
            let next = (1..n).map(|k| (idx + k) % n).find(|&j| !self.is_down(j, now));
            self.set_active(&mut sel, next);
        }
    }

    /// `idx` did not answer in time.
    fn record_timeout(&self, idx: usize) {
        let mut sel = self.sel.lock();
        if sel.active != Some(idx) {
            return;
        }
        sel.failures += 1;
        if sel.failures >= self.cfg.failover_after.max(1) && self.eps.len() > 1 {
            let next = (idx + 1) % self.eps.len();
            self.set_active(&mut sel, Some(next));
        }
    }

    fn record_answer(&self, idx: usize) {
        let mut sel = self.sel.lock();
        if sel.active == Some(idx) {
            sel.failures = 0;
        } else if sel.active.is_none() {
            self.set_active(&mut sel, Some(idx));
        }
    }

    fn exchange(&self, conn: &Conn, wire: &FrontRequest, request_id: &str, start: Instant) -> Exchange {
        let req_id = self.next_req.fetch_add(1, Ordering::Relaxed);
        let Ok(frame) = encode_frame(Flags::NONE, req_id, wire) else {
            return Exchange::Rejected(WireError::bad_request("route request cannot be encoded"));
        };
        let (tx, rx): (Sender<Answer>, Receiver<Answer>) = unbounded();
        conn.waiters.lock().waiting.insert(req_id, tx);
        if !conn.send(&frame) {
            conn.waiters.lock().waiting.remove(&req_id);
            return Exchange::Broken;
        }
        let mut deadline = start + self.cfg.timeout;
        let mut held_at: Option<Instant> = None;
        let handle = |msg: FrontResponse, held_at: &mut Option<Instant>, deadline: &mut Instant| -> Option<Exchange> {
            match msg {
                FrontResponse::Held(h) => {
                    let now = Instant::now();
                    held_at.get_or_insert(now);
                    *deadline = now + Duration::from_millis(h.until_ms as u64) + self.cfg.timeout;
                    None
                }
                FrontResponse::Routed(r) => Some(Exchange::Routed(Box::new(r), held_at.map_or(Duration::ZERO, |t| t.elapsed()))),
                FrontResponse::Error(e) => Some(Exchange::Rejected(e)),
                other => Some(Exchange::Rejected(WireError::internal(format!("unexpected route answer {other:?}")))),
            }
        };
        loop {
            match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
                Ok((_, msg)) => {
                    if let Some(x) = handle(msg, &mut held_at, &mut deadline) {
                        return x;
                    }
                }
                Err(RecvTimeoutError::Timeout) => {
                    {
                        let mut w = conn.waiters.lock();
                        if w.waiting.remove(&req_id).is_some() {
                            w.abandoned.insert(req_id, request_id.to_string());
                        }
                    }
                    // An answer may have arrived between the timeout and the removal.
                    while let Ok((_, msg)) = rx.try_recv() {
                        if let Some(x @ (Exchange::Routed(..) | Exchange::Rejected(_))) = handle(msg, &mut held_at, &mut deadline) {
                            conn.waiters.lock().abandoned.remove(&req_id);
                            return x;
                        }
                    }
                    return Exchange::Timeout;
                }
                Err(RecvTimeoutError::Disconnected) => return Exchange::Broken,
            }
        }
    }

    /// Sends `wire` and waits for its single answer until `deadline`.
    fn exchange_once(&self, conn: &Conn, wire: &FrontRequest, deadline: Instant) -> Result<FrontResponse, Exchange> {
        let req_id = self.next_req.fetch_add(1, Ordering::Relaxed);
        let Ok(frame) = encode_frame(Flags::NONE, req_id, wire) else {
            return Err(Exchange::Rejected(WireError::bad_request("request cannot be encoded")));
        };
        let (tx, rx): (Sender<Answer>, Receiver<Answer>) = unbounded();
        conn.waiters.lock().waiting.insert(req_id, tx);
        if !conn.send(&frame) {
            conn.waiters.lock().waiting.remove(&req_id);
            return Err(Exchange::Broken);
        }
        match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok((_, msg)) => Ok(msg),
            Err(RecvTimeoutError::Timeout) => {
                conn.waiters.lock().waiting.remove(&req_id);
                // An answer may have arrived between the timeout and the removal.
                rx.try_recv().map(|(_, msg)| msg).map_err(|_| Exchange::Timeout)
            }
            Err(RecvTimeoutError::Disconnected) => Err(Exchange::Broken),
        }
    }

    fn probe(self: &Arc<Self>, idx: usize) -> bool {
        let deadline = Instant::now() + self.cfg.timeout.max(Duration::from_millis(10));
        let conn = match self.connection(idx, deadline, true) {
            Ok(c) => c,
            Err(ConnectError::Failed) => {
                *self.eps[idx].down_until.lock() = Some(Instant::now() + self.cfg.probe_interval);
                return false;
            }
            Err(ConnectError::Pending) => return false,
        };
        let req_id = self.next_req.fetch_add(1, Ordering::Relaxed);
        let Ok(frame) = encode_frame(Flags::NONE, req_id, &FrontRequest::Ping) else { return false };
        let (tx, rx) = unbounded();
        conn.waiters.lock().waiting.insert(req_id, tx);
        if !conn.send(&frame) {
            return false;
        }
        let ok = matches!(rx.recv_timeout(self.cfg.timeout.max(Duration::from_millis(10))), Ok((_, FrontResponse::Pong)));
        conn.waiters.lock().waiting.remove(&req_id);
        if !ok {
            conn.kill();
        }
        ok
    }

    fn probe_main(self: Arc<Self>) {
        loop {
            {
                let mut closed = self.closed.lock();
                if !*closed {
                    self.closed_cv.wait_for(&mut closed, self.cfg.probe_interval);
                }
                if *closed {
                    return;
                }
            }
            let active = self.sel.lock().active;
            let upto = active.unwrap_or(self.eps.len());
            for i in 0..upto {
                if self.probe(i) {
                    let mut sel = self.sel.lock();
                    // Routing may have moved meanwhile; only move towards the primary.
                    if sel.active.is_none_or(|a| i < a) {
                        self.set_active(&mut sel, Some(i));
                    }
                    break;
                }
            }
        }
    }

    fn fire(&self, idx: Option<usize>, req: &FrontRequest) {
        let Some(idx) = idx else { return };
        let conn = self.eps[idx].slot.lock().conn.clone();
        if let Some(conn) = conn {
            if let Ok(f) = encode_frame(Flags::NONE, self.next_req.fetch_add(1, Ordering::Relaxed), req) {
                conn.send(&f);
            }
        }
    }
}

pub struct RouterClient {
    inner: Arc<Inner>,
    probe: Mutex<Option<JoinHandle<()>>>,
}

impl RouterClient {
    pub fn new(cfg: RouterConfig, fallback: Box<dyn Fallback>) -> Result<Self, SdkError> {
        if cfg.timeout.is_zero() {
            return Err(SdkError::Config("router timeout must be positive".into()));
        }
        let mut schemas = HashMap::new();
        for s in &cfg.schemas {
            s.validate().map_err(|e| SdkError::Config(e.to_string()))?;
            if schemas.insert(s.name.clone(), s.clone()).is_some() {
                return Err(SdkError::Config(format!("schema {:?} configured twice", s.name)));
            }
        }
        let eps = cfg.endpoints.iter().map(|_| EndpointState { slot: Mutex::new(Slot::default()), attempted: Condvar::new(), down_until: Mutex::new(None) }).collect();
        let active = (!cfg.endpoints.is_empty()).then_some(0);
        let inner = Arc::new(Inner {
            fallback,
            schemas,
            eps,
            sel: Mutex::new(Selector { active, failures: 0 }),
            inflight: Mutex::new(HashMap::new()),
            routing: Mutex::new(HashMap::new()),
            next_req: Arc::new(AtomicU64::new(1)),
            closed: Mutex::new(false),
            closed_cv: Condvar::new(),
            metrics: Registry::default(),
            cfg,
        });
        inner.metrics.set("kvpool_sdk_router_active_endpoint", &[], active.map_or(-1.0, |a| a as f64));
        let probe = if inner.eps.is_empty() {
            None
        } else {
            let p = inner.clone();
            Some(std::thread::Builder::new().name("kvpool-router-pb".into()).spawn(move || p.probe_main())?)
        };
        Ok(RouterClient { inner, probe: Mutex::new(probe) })
    }

    /// Places one request. Token input of a schema in
    /// `RouterConfig::schemas` is keyed here and sent as keys; token input
    /// of any other schema is sent unchanged, with its extra block hashes,
    /// for the router to key; key input is sent as given.
    ///
    /// Fails with `NoCandidates` only when the routers cannot answer and the
    /// request names no candidates (or the fallback declines), and with
    /// `Config` when a configured schema cannot key the request (no route
    /// group, invalid extras), and with `Wire(Gone)` when `finished(id)` is
    /// called while the route waits (held).
    pub fn route(&self, req: RouteRequest) -> Result<RouteDecision, SdkError> {
        let inner = &self.inner;
        if inner.is_closed() {
            return Err(SdkError::Closed);
        }
        let start = Instant::now();
        let schema = inner.schemas.get(&req.schema);
        let (input, local_keys) = match (&req.input, schema) {
            (RouteInput::Tokens(tokens), Some(s)) => {
                let g = s.route_group().ok_or_else(|| SdkError::Config(format!("schema {:?} has no route group", s.name)))?.id;
                if req.cacheable {
                    let keys = s.keys(g, &req.tenant, req.adapter.as_deref(), tokens, &req.extra_block_hashes).map_err(|e| SdkError::Config(e.to_string()))?;
                    (front::RouteInput::Keys { group: g, keys: KeyList::from(keys.as_slice()) }, Some(keys))
                } else {
                    (front::RouteInput::Keys { group: g, keys: KeyList::default() }, None)
                }
            }
            (RouteInput::Tokens(tokens), None) => (front::RouteInput::Tokens { tokens: TokenList(tokens.clone()) }, None),
            (RouteInput::Keys { group, keys }, _) => (front::RouteInput::Keys { group: *group, keys: KeyList::from(keys.as_slice()) }, Some(keys.clone())),
        };
        let extras = if matches!(input, front::RouteInput::Tokens { .. }) { req.extra_block_hashes.clone() } else { Vec::new() };
        let wire = FrontRequest::Route(front::RouteRequest {
            id: req.id.clone(),
            schema: req.schema.clone(),
            tenant: req.tenant.clone(),
            adapter: req.adapter.clone().map(serde_bytes::ByteBuf::from),
            input,
            prompt_tokens: req.prompt_tokens,
            extra_block_hashes: extras,
            cacheable: req.cacheable,
            candidates: req.candidates.clone(),
            session: req.session.clone(),
        });

        let n = inner.eps.len();
        let mut reason = if n == 0 { FallbackReason::NoRouter } else { FallbackReason::Unreachable };
        let mut tried_at: Option<usize> = None;
        let first = inner.sel.lock().active;
        if let Some(first) = first {
            for k in 0..n {
                let idx = (first + k) % n;
                if inner.is_down(idx, Instant::now()) || start.elapsed() >= inner.cfg.timeout {
                    continue;
                }
                let conn = match inner.connection(idx, start + inner.cfg.timeout, false) {
                    Ok(c) => c,
                    Err(ConnectError::Failed) => {
                        inner.mark_unreachable(idx);
                        continue;
                    }
                    Err(ConnectError::Pending) => {
                        reason = FallbackReason::Timeout;
                        break;
                    }
                };
                tried_at = Some(idx);
                inner.routing.lock().insert(req.id.clone(), (idx, false));
                let answer = inner.exchange(&conn, &wire, &req.id, start);
                let finished = inner.routing.lock().remove(&req.id).is_some_and(|r| r.1);
                if finished {
                    // `finished` reached the router while this route was
                    // waiting (typically held): the router ends the route
                    // with `gone`, or has already released a placement that
                    // raced it. Nothing is placed, by the router or the fallback.
                    match answer {
                        Exchange::Routed(..) => {
                            inner.record_answer(idx);
                            // The `finished` may have overtaken the route.
                            inner.fire(Some(idx), &FrontRequest::Finished { id: req.id.clone(), outcome: Outcome::Cancelled });
                        }
                        Exchange::Rejected(_) => inner.record_answer(idx),
                        Exchange::Timeout | Exchange::Broken => {}
                    }
                    return Err(SdkError::Wire(WireError::Gone));
                }
                match answer {
                    Exchange::Routed(r, held) => {
                        inner.record_answer(idx);
                        let total = start.elapsed();
                        inner.metrics.observe("kvpool_sdk_route_seconds", &[], total.saturating_sub(held));
                        if !held.is_zero() {
                            inner.metrics.observe("kvpool_sdk_route_hold_seconds", &[], held);
                        }
                        let r = *r;
                        let d = RouteDecision {
                            id: req.id.clone(),
                            replica: r.replica.name,
                            node: Some(r.replica.node),
                            attrs: r.replica.attrs,
                            cached: r.cached,
                            held_ms: r.held_ms,
                            est_ttft_ms: Some(r.est_ttft_ms),
                            keys: local_keys.or_else(|| r.keys.map(KeyList::into_inner)),
                            source: DecisionSource::Router { endpoint: idx },
                        };
                        inner.fallback.started(&d.id, &d.replica);
                        inner.inflight.lock().insert(d.id.clone(), Some(idx));
                        return Ok(d);
                    }
                    Exchange::Rejected(e) => {
                        inner.record_answer(idx);
                        reason = FallbackReason::Rejected(e);
                        break;
                    }
                    Exchange::Timeout => {
                        inner.record_timeout(idx);
                        reason = FallbackReason::Timeout;
                        break;
                    }
                    Exchange::Broken => {
                        inner.eps[idx].slot.lock().conn.take();
                        inner.mark_unreachable(idx);
                    }
                }
            }
        }

        inner.metrics.inc("kvpool_sdk_route_fallback_total", &[("reason", reason.label())]);
        if req.candidates.is_empty() {
            return Err(SdkError::NoCandidates);
        }
        let replica = inner.fallback.pick(&req, &req.candidates).ok_or(SdkError::NoCandidates)?;
        inner.metrics.observe("kvpool_sdk_route_seconds", &[], start.elapsed());
        inner.fallback.started(&req.id, &replica);
        inner.inflight.lock().insert(req.id.clone(), tried_at);
        Ok(RouteDecision {
            id: req.id,
            replica,
            node: None,
            attrs: BTreeMap::new(),
            cached: CachedTokens::default(),
            held_ms: 0,
            est_ttft_ms: None,
            keys: local_keys,
            source: DecisionSource::Fallback(reason),
        })
    }

    /// Asks the routers how long a prefix of the prompt their replicas can
    /// reuse, and how busy each replica is. Endpoints are chosen, failed
    /// over and timed out as for `route`; nothing falls back.
    ///
    /// Token input of a configured schema is keyed here. Fails with
    /// `Timeout` when no router answers within `timeout`, `Wire(e)` when the
    /// router refuses (a router without lookups answers `BadRequest`), and
    /// `Config` when there is no endpoint or the input cannot be keyed.
    pub fn lookup(&self, req: LookupRequest) -> Result<LookupResult, SdkError> {
        let inner = &self.inner;
        if inner.is_closed() {
            return Err(SdkError::Closed);
        }
        let start = Instant::now();
        let mut prompt = req.prompt_tokens;
        if let (0, RouteInput::Tokens(t)) = (prompt, &req.input) {
            prompt = t.len() as u32;
        }
        let input = match (&req.input, inner.schemas.get(&req.schema)) {
            (RouteInput::Tokens(tokens), Some(s)) => {
                let g = s.route_group().ok_or_else(|| SdkError::Config(format!("schema {:?} has no route group", s.name)))?.id;
                let keys = s.keys(g, &req.tenant, req.adapter.as_deref(), tokens, &req.extra_block_hashes).map_err(|e| SdkError::Config(e.to_string()))?;
                front::RouteInput::Keys { group: g, keys: KeyList::from(keys.as_slice()) }
            }
            (RouteInput::Tokens(tokens), None) => front::RouteInput::Tokens { tokens: TokenList(tokens.clone()) },
            (RouteInput::Keys { group, keys }, _) => front::RouteInput::Keys { group: *group, keys: KeyList::from(keys.as_slice()) },
        };
        let extras = if matches!(input, front::RouteInput::Tokens { .. }) { req.extra_block_hashes.clone() } else { Vec::new() };
        let wire = FrontRequest::Lookup(front::LookupRequest {
            schema: req.schema.clone(),
            tenant: req.tenant.clone(),
            adapter: req.adapter.clone().map(serde_bytes::ByteBuf::from),
            input,
            prompt_tokens: prompt,
            extra_block_hashes: extras,
            candidates: req.candidates.clone(),
        });
        let n = inner.eps.len();
        if n == 0 {
            return Err(SdkError::Config("no router endpoint is configured".into()));
        }
        let deadline = start + inner.cfg.timeout;
        let result = (|| {
            let Some(first) = inner.sel.lock().active else { return Err(SdkError::Timeout) };
            for k in 0..n {
                let idx = (first + k) % n;
                if inner.is_down(idx, Instant::now()) || Instant::now() >= deadline {
                    continue;
                }
                let conn = match inner.connection(idx, deadline, false) {
                    Ok(c) => c,
                    Err(ConnectError::Failed) => {
                        inner.mark_unreachable(idx);
                        continue;
                    }
                    Err(ConnectError::Pending) => return Err(SdkError::Timeout),
                };
                match inner.exchange_once(&conn, &wire, deadline) {
                    Ok(FrontResponse::Lookup(r)) => {
                        inner.record_answer(idx);
                        return Ok(LookupResult { prompt_tokens: r.prompt_tokens, hit_tokens: r.hit_tokens, replicas: r.replicas, endpoint: idx });
                    }
                    Ok(FrontResponse::Error(e)) => {
                        inner.record_answer(idx);
                        return Err(SdkError::Wire(e));
                    }
                    Ok(other) => {
                        inner.record_answer(idx);
                        return Err(SdkError::Wire(WireError::internal(format!("unexpected lookup answer {other:?}"))));
                    }
                    Err(Exchange::Timeout) => {
                        inner.record_timeout(idx);
                        return Err(SdkError::Timeout);
                    }
                    Err(Exchange::Rejected(e)) => return Err(SdkError::Wire(e)),
                    Err(Exchange::Broken | Exchange::Routed(..)) => {
                        inner.eps[idx].slot.lock().conn.take();
                        inner.mark_unreachable(idx);
                    }
                }
            }
            Err(SdkError::Timeout)
        })();
        let label = match &result {
            Ok(_) => "ok",
            Err(SdkError::Timeout) => "timeout",
            Err(_) => "error",
        };
        inner.metrics.inc("kvpool_sdk_lookups_total", &[("result", label)]);
        if result.is_ok() {
            inner.metrics.observe("kvpool_sdk_lookup_seconds", &[], start.elapsed());
        }
        result
    }

    /// First output token of `id`. Fire-and-forget.
    pub fn started(&self, id: &str) {
        let idx = self.inner.inflight.lock().get(id).copied().flatten();
        self.inner.fire(idx, &FrontRequest::Started { id: id.to_string() });
    }

    /// End of `id` (also for requests still held). Fire-and-forget. For a
    /// route still waiting for its answer, the router is told on that
    /// route's endpoint and the waiting `route` call fails with `Gone`.
    pub fn finished(&self, id: &str, outcome: Outcome) {
        let routing = self.inner.routing.lock().get_mut(id).map(|r| {
            r.1 = true;
            r.0
        });
        if let Some(idx) = routing {
            self.inner.fire(Some(idx), &FrontRequest::Finished { id: id.to_string(), outcome });
            return;
        }
        let idx = self.inner.inflight.lock().remove(id).flatten();
        self.inner.fallback.finished(id);
        self.inner.fire(idx, &FrontRequest::Finished { id: id.to_string(), outcome });
    }

    /// Index of the endpoint currently used, if any is reachable.
    pub fn active_endpoint(&self) -> Option<usize> {
        self.inner.sel.lock().active
    }

    /// SDK metrics of this client (`docs/metrics.md`), keyed by series.
    pub fn metrics(&self) -> BTreeMap<String, f64> {
        self.inner.metrics.export()
    }

    pub fn close(&self) {
        {
            let mut closed = self.inner.closed.lock();
            if *closed {
                return;
            }
            *closed = true;
            self.inner.closed_cv.notify_all();
        }
        for ep in &self.inner.eps {
            if let Some(c) = ep.slot.lock().conn.take() {
                c.kill();
            }
        }
        if let Some(t) = self.probe.lock().take() {
            let _ = t.join();
        }
    }
}

impl Drop for RouterClient {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoints_parse() {
        assert_eq!("/tmp/r.sock".parse::<Endpoint>().unwrap(), Endpoint::Unix { label: None, path: "/tmp/r.sock".into() });
        assert_eq!(
            "n0:/tmp/kvpool-router.sock".parse::<Endpoint>().unwrap(),
            Endpoint::Unix { label: Some("n0".into()), path: "/tmp/kvpool-router.sock".into() }
        );
        assert_eq!("n1:7801".parse::<Endpoint>().unwrap(), Endpoint::Tcp { addr: "n1:7801".into() });
        assert!("n1".parse::<Endpoint>().is_err());
        assert!("n1:x".parse::<Endpoint>().is_err());
    }

    fn name(s: &str) -> ReplicaName {
        ReplicaName::new(s).unwrap()
    }

    fn req(id: &str) -> RouteRequest {
        RouteRequest {
            id: id.into(),
            schema: "s".into(),
            tenant: Vec::new(),
            adapter: None,
            input: RouteInput::Tokens(Vec::new()),
            prompt_tokens: 0,
            extra_block_hashes: Vec::new(),
            cacheable: true,
            candidates: Vec::new(),
            session: None,
        }
    }

    #[test]
    fn least_inflight_counts_started_and_finished() {
        let f = LeastInflight::new();
        let c = [name("a"), name("b"), name("c")];
        assert_eq!(f.pick(&req("1"), &c), Some(name("a")), "ties by order");
        f.started("1", &name("a"));
        f.started("2", &name("b"));
        assert_eq!(f.pick(&req("3"), &c), Some(name("c")));
        f.started("3", &name("c"));
        f.started("4", &name("a"));
        assert_eq!(f.pick(&req("5"), &c), Some(name("b")));
        f.finished("4");
        f.finished("1");
        assert_eq!(f.inflight(&name("a")), 0);
        assert_eq!(f.pick(&req("5"), &c), Some(name("a")));
        f.finished("unknown");
        assert_eq!(f.pick(&req("5"), &[]), None);
    }

    #[test]
    fn random_spreads_over_candidates() {
        let f = Random::new(7);
        let c = [name("a"), name("b"), name("c")];
        let mut seen = std::collections::HashSet::new();
        for i in 0..200 {
            seen.insert(f.pick(&req(&i.to_string()), &c).unwrap());
        }
        assert_eq!(seen.len(), 3);
        assert_eq!(f.pick(&req("x"), &[]), None);
    }
}
