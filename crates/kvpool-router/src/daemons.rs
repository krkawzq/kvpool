//! Daemon links: one connection per daemon peer port, kept up with
//! backoff. On each connection the router says `hello` (role `router`),
//! subscribes to the directory and telemetry, and sends its requests
//! (`resync`, `gather`, `gpu_resync`) on the same connection. Stream frames
//! and replies go to the core tagged with the connection's number, so frames
//! of a dead connection never mix with its successor's.

use std::collections::HashMap;
use std::io::BufReader;
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Result};
use crossbeam_channel::{bounded, select, unbounded, Receiver, Sender};
use kvpool_proto::frame::{read_frame, write_frame, Flags};
use kvpool_proto::hello::{Hello, HelloReply, Role, ServerKind};
use kvpool_proto::stream::Subscribe;
use kvpool_proto::{DaemonRequest, DaemonResponse, WireError};
use parking_lot::Mutex;
use tracing::{debug, info, warn};

use crate::placement::DaemonReq;
use crate::service::Event;
use crate::view::NodeId;

const SUBSCRIPTION: u64 = 2;
const HELLO: u64 = 1;
/// Daemons send a heartbeat every second; this much silence is a dead link.
const READ_TIMEOUT: Duration = Duration::from_secs(10);

pub enum DaemonEvent {
    Up { node: NodeId, conn: u64, reply: HelloReply },
    Down { node: NodeId, conn: u64 },
    Frame { node: NodeId, conn: u64, resp: DaemonResponse },
    Reply { node: NodeId, kind: DaemonReq, resp: DaemonResponse },
}

pub struct DaemonLink {
    pub tx: Sender<DaemonRequest>,
    pub connected: Arc<AtomicBool>,
}

fn kind_of(req: &DaemonRequest) -> DaemonReq {
    match req {
        DaemonRequest::Gather(_) => DaemonReq::Gather,
        DaemonRequest::Resync(_) => DaemonReq::Resync,
        DaemonRequest::GpuResync(_) => DaemonReq::GpuResync,
        _ => DaemonReq::Other,
    }
}

pub fn spawn(node: NodeId, addr: String, name: String, events: Sender<Event>, stop: Arc<AtomicBool>) -> Result<DaemonLink> {
    let (tx, rx) = unbounded::<DaemonRequest>();
    let connected = Arc::new(AtomicBool::new(false));
    let c = connected.clone();
    std::thread::Builder::new().name(format!("daemon-{node}")).spawn(move || run(node, &addr, &name, &events, &rx, &c, &stop))?;
    Ok(DaemonLink { tx, connected })
}

fn connect(addr: &str) -> Result<TcpStream> {
    let mut last = anyhow::anyhow!("{addr} resolved to no address");
    for a in addr.to_socket_addrs()? {
        match TcpStream::connect_timeout(&a, Duration::from_secs(3)) {
            Ok(s) => {
                s.set_nodelay(true)?;
                return Ok(s);
            }
            Err(e) => last = e.into(),
        }
    }
    Err(last)
}

fn handshake(s: &mut TcpStream, name: &str) -> Result<HelloReply> {
    let mut hello = Hello::new(Role::Router, name);
    hello.node = Some(name.to_string());
    write_frame(s, Flags::NONE, HELLO, &DaemonRequest::Hello(hello))?;
    s.set_read_timeout(Some(Duration::from_secs(5)))?;
    let Some(f) = read_frame(s)? else { bail!("daemon closed the connection during hello") };
    match f.decode::<DaemonResponse>()? {
        DaemonResponse::Hello(r) if r.server == ServerKind::Daemon => Ok(r),
        DaemonResponse::Hello(r) => bail!("{:?} server at a daemon address", r.server),
        DaemonResponse::Error(e) => bail!("daemon refused hello: {e}"),
        other => bail!("unexpected hello reply {other:?}"),
    }
}

fn drop_requests(node: NodeId, rx: &Receiver<DaemonRequest>, events: &Sender<Event>) {
    while let Ok(req) = rx.try_recv() {
        let kind = kind_of(&req);
        if kind == DaemonReq::Gather {
            let resp = DaemonResponse::Error(WireError::internal("daemon not connected"));
            let _ = events.send(Event::Daemon(DaemonEvent::Reply { node, kind, resp }));
        }
    }
}

fn run(node: NodeId, addr: &str, name: &str, events: &Sender<Event>, rx: &Receiver<DaemonRequest>, connected: &AtomicBool, stop: &AtomicBool) {
    let mut conn_no = 0u64;
    let mut backoff = Duration::from_millis(100);
    let mut reported = false;
    while !stop.load(Ordering::Relaxed) {
        conn_no += 1;
        let mut was_up = false;
        let r = session(node, conn_no, addr, name, events, rx, connected, stop, &mut was_up);
        if was_up {
            reported = false;
            backoff = Duration::from_millis(100);
        }
        if let Err(e) = r {
            if was_up {
                warn!(daemon = addr, error = %e, "daemon subscription lost; reconnecting");
            } else if !reported {
                warn!(daemon = addr, error = %e, "cannot reach the daemon; retrying");
                reported = true;
            }
        }
        connected.store(false, Ordering::Relaxed);
        drop_requests(node, rx, events);
        std::thread::sleep(backoff);
        backoff = (backoff * 2).min(Duration::from_secs(2));
    }
}

#[allow(clippy::too_many_arguments)]
fn session(
    node: NodeId,
    conn: u64,
    addr: &str,
    name: &str,
    events: &Sender<Event>,
    rx: &Receiver<DaemonRequest>,
    connected: &AtomicBool,
    stop: &AtomicBool,
    was_up: &mut bool,
) -> Result<()> {
    let mut s = connect(addr)?;
    let reply = handshake(&mut s, name)?;
    let sub = Subscribe { subscriber: name.to_string(), directory: true, telemetry: true, shards: None };
    write_frame(&mut s, Flags::NONE, SUBSCRIPTION, &DaemonRequest::Subscribe(sub))?;
    s.set_read_timeout(Some(READ_TIMEOUT))?;
    info!(daemon = addr, node = reply.node, "daemon subscription established");
    if events.send(Event::Daemon(DaemonEvent::Up { node, conn, reply })).is_err() {
        return Ok(());
    }
    connected.store(true, Ordering::Relaxed);
    *was_up = true;
    let pending: Arc<Mutex<HashMap<u64, DaemonReq>>> = Arc::default();
    let (done_tx, done_rx) = bounded::<String>(1);
    let reader = {
        let (s, events, pending) = (s.try_clone()?, events.clone(), pending.clone());
        std::thread::Builder::new().name(format!("daemon-{node}-r")).spawn(move || {
            let why = read_loop(node, conn, s, &events, &pending);
            let _ = done_tx.send(why);
        })?
    };
    let mut next_id = SUBSCRIPTION + 1;
    let result = loop {
        select! {
            recv(rx) -> req => {
                let Ok(req) = req else { break Ok(()) };
                let kind = kind_of(&req);
                pending.lock().insert(next_id, kind);
                if let Err(e) = write_frame(&mut s, Flags::NONE, next_id, &req) {
                    break Err(anyhow::anyhow!("write: {e}"));
                }
                next_id += 1;
            }
            recv(done_rx) -> why => break Err(anyhow::anyhow!("{}", why.unwrap_or_default())),
            default(Duration::from_millis(500)) => {
                if stop.load(Ordering::Relaxed) {
                    break Ok(());
                }
            }
        }
    };
    connected.store(false, Ordering::Relaxed);
    let _ = s.shutdown(std::net::Shutdown::Both);
    let _ = reader.join();
    let _ = events.send(Event::Daemon(DaemonEvent::Down { node, conn }));
    // Requests in flight on the dead connection get no reply.
    for (_, kind) in pending.lock().drain() {
        if kind == DaemonReq::Gather {
            let resp = DaemonResponse::Error(WireError::internal("daemon connection lost"));
            let _ = events.send(Event::Daemon(DaemonEvent::Reply { node, kind, resp }));
        }
    }
    result
}

fn read_loop(node: NodeId, conn: u64, s: TcpStream, events: &Sender<Event>, pending: &Mutex<HashMap<u64, DaemonReq>>) -> String {
    let mut r = BufReader::with_capacity(1 << 20, s);
    loop {
        let f = match read_frame(&mut r) {
            Ok(Some(f)) => f,
            Ok(None) => return "daemon closed the connection".into(),
            Err(e) => return format!("read: {e}"),
        };
        if f.flags.is_event() {
            continue;
        }
        let resp = match f.decode::<DaemonResponse>() {
            Ok(r) => r,
            Err(e) => {
                debug!(node, error = %e, "undecodable daemon frame skipped");
                continue;
            }
        };
        let ev = if f.req_id == SUBSCRIPTION {
            if let DaemonResponse::Error(e) = &resp {
                return format!("daemon refused the subscription: {e}");
            }
            DaemonEvent::Frame { node, conn, resp }
        } else {
            let kind = if f.flags.has_more() { pending.lock().get(&f.req_id).copied() } else { pending.lock().remove(&f.req_id) };
            DaemonEvent::Reply { node, kind: kind.unwrap_or(DaemonReq::Other), resp }
        };
        if events.send(Event::Daemon(ev)).is_err() {
            return "router stopped".into();
        }
    }
}
