//! Frontend port (Unix socket and/or TCP). One connection multiplexes many
//! requests: each reader thread decodes frames, hashes `tokens` inputs (of
//! routes and lookups) into
//! route-group keys (off the core thread) and forwards requests to the core;
//! replies leave through the connection's writer thread in whatever order
//! the core produces them (a held route answers after later ones).

use std::io::{BufReader, BufWriter, Read, Write};
use std::net::{SocketAddr, TcpListener};
use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use crossbeam_channel::{unbounded, Receiver, Sender};
use kvpool_proto::frame::{encode_frame, read_frame, Flags};
use kvpool_proto::hello::Role;
use kvpool_proto::{FrontRequest, FrontResponse, WireError};
use tracing::{debug, info, warn};

use crate::config::SchemaInfo;
use crate::placement::{lookup_keys, route_keys};
use crate::service::Event;

static NEXT_CONN: AtomicU64 = AtomicU64::new(1);

/// A frame to write: flags, `req_id`, body.
pub struct WriterMsg {
    pub flags: Flags,
    pub req_id: u64,
    pub msg: FrontResponse,
}

pub fn bind_unix(path: &Path) -> Result<UnixListener> {
    if path.exists() {
        anyhow::ensure!(std::fs::symlink_metadata(path)?.file_type().is_socket(), "refusing to remove non-socket {}", path.display());
        anyhow::ensure!(UnixStream::connect(path).is_err(), "router socket {} is already in use", path.display());
        std::fs::remove_file(path)?;
    }
    let l = UnixListener::bind(path).with_context(|| format!("bind {}", path.display()))?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o660))?;
    Ok(l)
}

pub fn spawn_unix(path: PathBuf, events: Sender<Event>, schemas: Arc<Vec<SchemaInfo>>, stop: Arc<AtomicBool>) -> Result<PathBuf> {
    let l = bind_unix(&path)?;
    l.set_nonblocking(true)?;
    info!(socket = %path.display(), "frontend port (unix)");
    let p = path.clone();
    std::thread::Builder::new().name("front-unix".into()).spawn(move || {
        while !stop.load(Ordering::Relaxed) {
            match l.accept() {
                Ok((s, _)) => {
                    let _ = s.set_nonblocking(false);
                    match s.try_clone() {
                        Ok(w) => spawn_conn(s, w, events.clone(), schemas.clone()),
                        Err(e) => warn!(error = %e, "cannot clone a frontend connection"),
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(10)),
                Err(e) => warn!(error = %e, "accept failed"),
            }
        }
        let _ = std::fs::remove_file(&p);
    })?;
    Ok(path)
}

pub fn spawn_tcp(addr: &str, events: Sender<Event>, schemas: Arc<Vec<SchemaInfo>>, stop: Arc<AtomicBool>) -> Result<SocketAddr> {
    let l = TcpListener::bind(addr).with_context(|| format!("bind {addr}"))?;
    l.set_nonblocking(true)?;
    let local = l.local_addr()?;
    info!(addr = %local, "frontend port (tcp)");
    std::thread::Builder::new().name("front-tcp".into()).spawn(move || {
        while !stop.load(Ordering::Relaxed) {
            match l.accept() {
                Ok((s, _)) => {
                    let _ = s.set_nonblocking(false);
                    let _ = s.set_nodelay(true);
                    match s.try_clone() {
                        Ok(w) => spawn_conn(s, w, events.clone(), schemas.clone()),
                        Err(e) => warn!(error = %e, "cannot clone a frontend connection"),
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(10)),
                Err(e) => warn!(error = %e, "accept failed"),
            }
        }
    })?;
    Ok(local)
}

trait Shutdown {
    fn shut(&self);
}

impl Shutdown for UnixStream {
    fn shut(&self) {
        let _ = self.shutdown(std::net::Shutdown::Both);
    }
}

impl Shutdown for std::net::TcpStream {
    fn shut(&self) {
        let _ = self.shutdown(std::net::Shutdown::Both);
    }
}

fn spawn_conn<S: Read + Write + Shutdown + Send + 'static>(reader: S, writer: S, events: Sender<Event>, schemas: Arc<Vec<SchemaInfo>>) {
    let conn = NEXT_CONN.fetch_add(1, Ordering::Relaxed);
    let (wtx, wrx) = unbounded::<WriterMsg>();
    if events.send(Event::ConnOpen { conn, writer: wtx.clone() }).is_err() {
        return;
    }
    let spawned = std::thread::Builder::new().name("front-w".into()).spawn(move || write_loop(conn, writer, wrx));
    if spawned.is_err() {
        let _ = events.send(Event::ConnClosed { conn });
        return;
    }
    let ev = events.clone();
    if std::thread::Builder::new().name("front-r".into()).spawn(move || read_loop(conn, reader, wtx, ev, schemas)).is_err() {
        let _ = events.send(Event::ConnClosed { conn });
    }
}

fn write_loop<S: Write + Shutdown>(conn: u64, stream: S, rx: Receiver<WriterMsg>) {
    let mut w = BufWriter::with_capacity(1 << 16, stream);
    while let Ok(first) = rx.recv() {
        let mut next = Some(first);
        while let Some(m) = next {
            let ok = match encode_frame(m.flags, m.req_id, &m.msg) {
                Ok(bytes) => w.write_all(&bytes).is_ok(),
                Err(e) => {
                    warn!(conn, error = %e, "cannot encode a reply");
                    true
                }
            };
            if !ok {
                w.get_ref().shut();
                return;
            }
            next = rx.try_recv().ok();
        }
        if w.flush().is_err() {
            w.get_ref().shut();
            return;
        }
    }
}

fn reply(w: &Sender<WriterMsg>, req_id: u64, msg: FrontResponse) {
    let _ = w.send(WriterMsg { flags: Flags::REPLY, req_id, msg });
}

fn read_loop<S: Read + Shutdown>(conn: u64, stream: S, w: Sender<WriterMsg>, events: Sender<Event>, schemas: Arc<Vec<SchemaInfo>>) {
    let mut r = BufReader::with_capacity(1 << 20, stream);
    let mut hello = false;
    loop {
        let frame = match read_frame(&mut r) {
            Ok(Some(f)) => f,
            Ok(None) => break,
            Err(e) => {
                debug!(conn, error = %e, "frontend connection lost framing; closing");
                break;
            }
        };
        if frame.flags != Flags::NONE {
            debug!(conn, flags = frame.flags.0, "request frames carry no flags; closing");
            break;
        }
        let req: FrontRequest = match frame.decode() {
            Ok(r) => r,
            Err(e) => {
                reply(&w, frame.req_id, FrontResponse::Error(WireError::bad_request(e.to_string())));
                continue;
            }
        };
        if !hello {
            match &req {
                FrontRequest::Hello(h) => {
                    if let Err(e) = h.check_version() {
                        reply(&w, frame.req_id, FrontResponse::Error(e));
                        break;
                    }
                    if !matches!(h.role, Role::Frontend | Role::Tool) {
                        reply(&w, frame.req_id, FrontResponse::Error(WireError::bad_request(format!("role {:?} cannot use the router frontend port", h.role))));
                        break;
                    }
                    hello = true;
                }
                _ => {
                    reply(&w, frame.req_id, FrontResponse::Error(WireError::bad_request("the first request must be hello")));
                    continue;
                }
            }
        } else if matches!(req, FrontRequest::Hello(_)) {
            reply(&w, frame.req_id, FrontResponse::Error(WireError::bad_request("hello was already sent")));
            continue;
        }
        if matches!(req, FrontRequest::Ping) {
            reply(&w, frame.req_id, FrontResponse::Pong);
            continue;
        }
        let keys = match &req {
            FrontRequest::Route(rq) => schemas.iter().find(|s| s.schema.name == rq.schema).and_then(|info| route_keys(info, rq)),
            FrontRequest::Lookup(rq) => schemas.iter().find(|s| s.schema.name == rq.schema).and_then(|info| lookup_keys(info, rq)),
            _ => None,
        };
        if events.send(Event::Front { conn, req_id: frame.req_id, req, keys }).is_err() {
            break;
        }
    }
    // Dropping both halves closes the socket once the writer has sent
    // what is queued (e.g. the error that ended the connection).
    let _ = events.send(Event::ConnClosed { conn });
}
