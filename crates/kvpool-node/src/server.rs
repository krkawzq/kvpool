//! Unix-socket control server: one thread and one session per connection.
//! A session's pins and unfinished stores are released when it disconnects.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixListener;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use kvpool_core::header::HEADER_BYTES;
use tracing::{debug, info, warn};

use crate::node::Node;
use crate::proto::{decode_keys, encode_keys, read_frame, write_frame, Reply, Request};

/// Accepts peer daemons on `addr`; they use the same protocol as local clients.
pub fn serve_peers(node: Arc<Node>, addr: &str) -> Result<()> {
    let listener = TcpListener::bind(addr)?;
    info!(addr, "listening for peers");
    std::thread::Builder::new().name("peers".into()).spawn(move || {
        for conn in listener.incoming() {
            let Ok(conn) = conn else { continue };
            let _ = conn.set_nodelay(true);
            let node = node.clone();
            let _ = std::thread::Builder::new().name("peer".into()).spawn(move || {
                let session = node.new_session();
                if let Err(e) = handle(&node, session, conn) {
                    debug!(session, error = %e, "peer connection ended with error");
                }
                node.close_session(session);
            });
        }
    })?;
    Ok(())
}

pub fn serve(node: Arc<Node>, path: &Path) -> Result<()> {
    if path.exists() {
        std::fs::remove_file(path)?;
    }
    let listener = UnixListener::bind(path)?;
    info!(socket = %path.display(), "listening");
    for conn in listener.incoming() {
        let conn = match conn {
            Ok(c) => c,
            Err(e) => {
                warn!(error = %e, "accept failed");
                continue;
            }
        };
        let node = node.clone();
        std::thread::Builder::new().name("conn".into()).spawn(move || {
            let session = node.new_session();
            if let Err(e) = handle(&node, session, conn) {
                debug!(session, error = %e, "connection ended with error");
            }
            node.close_session(session);
        })?;
    }
    Ok(())
}

fn handle<S: Read + Write + AsRawFd>(node: &Arc<Node>, session: u64, mut conn: S) -> Result<()> {
    while let Some(req) = read_frame::<Request, _>(&mut conn)? {
        if let Request::Subscribe { node: peer } = &req {
            info!(session, peer, "directory subscriber connected");
            return stream_presence(node, &mut conn);
        }
        let mut fd = None;
        let reply = match dispatch(node, session, req, &mut fd) {
            Ok(r) => r,
            Err(e) => Reply::Error { message: format!("{e:#}") },
        };
        write_frame(&mut conn, &reply, fd)?;
    }
    Ok(())
}

/// Sends this node's block presence to a subscribed peer: the snapshot in
/// bounded frames, then changes as they happen, until the peer goes away.
fn stream_presence<S: Write + AsRawFd>(node: &Arc<Node>, conn: &mut S) -> Result<()> {
    const PER_FRAME: usize = 1 << 20;
    let (snapshot, rx) = node.subscribe();
    let chunks: Vec<&[kvpool_core::BlockKey]> = if snapshot.is_empty() { vec![&[][..]] } else { snapshot.chunks(PER_FRAME).collect() };
    let last = chunks.len() - 1;
    for (i, c) in chunks.into_iter().enumerate() {
        let frame = Reply::DirDelta { present: encode_keys(c), absent: Vec::new(), snapshot_done: i == last };
        write_frame(conn, &frame, None)?;
    }
    loop {
        // Batch whatever piled up while the previous frame was being sent.
        let first = rx.recv()?;
        let (mut present, mut absent) = (first.present.clone(), first.absent.clone());
        while let Ok(d) = rx.try_recv() {
            present.extend_from_slice(&d.present);
            absent.extend_from_slice(&d.absent);
            if present.len() + absent.len() > PER_FRAME {
                break;
            }
        }
        write_frame(conn, &Reply::DirDelta { present: encode_keys(&present), absent: encode_keys(&absent), snapshot_done: false }, None)?;
    }
}

fn dispatch(node: &Arc<Node>, session: u64, req: Request, fd: &mut Option<i32>) -> Result<Reply> {
    Ok(match req {
        Request::Hello { client } => {
            debug!(session, client, "hello");
            *fd = Some(node.host.fd());
            Reply::Hello {
                session,
                slot_bytes: node.cfg.slot_bytes as u64,
                nslots: node.cfg.host_slots,
                data_len: node.cfg.data_len as u32,
                header_bytes: HEADER_BYTES as u32,
                fingerprint: node.cfg.fingerprint,
            }
        }
        Request::Lookup { keys } => {
            let (hits, host_hits) = node.lookup(&decode_keys(&keys)?);
            Reply::Lookup { hits, host_hits }
        }
        Request::Acquire { keys, wait_ms } => {
            let keys = decode_keys(&keys)?;
            let (mut slots, mut ready_prefix) = node.acquire(session, &keys);
            if wait_ms > 0 && (ready_prefix as usize) < keys.len() {
                node.wait_ready(&keys, Duration::from_millis(wait_ms as u64));
                (slots, ready_prefix) = node.poll(&keys);
            }
            Reply::Slots { slots, ready_prefix }
        }
        Request::Poll { keys } => {
            let (slots, ready_prefix) = node.poll(&decode_keys(&keys)?);
            Reply::Slots { slots, ready_prefix }
        }
        Request::Release { keys } => {
            node.release(session, &decode_keys(&keys)?);
            Reply::Ok
        }
        Request::Store { keys, parents } => {
            let keys = decode_keys(&keys)?;
            let parents = decode_keys(&parents)?;
            anyhow::ensure!(keys.len() == parents.len(), "keys and parents differ in length");
            let blocks: Vec<_> = keys.into_iter().zip(parents).collect();
            let (slots, ready_prefix) = node.store(session, &blocks);
            Reply::Slots { slots, ready_prefix }
        }
        Request::Commit { keys, ok } => {
            node.commit(session, &decode_keys(&keys)?, ok);
            Reply::Ok
        }
        Request::Touch { keys } => {
            node.touch(&decode_keys(&keys)?);
            Reply::Ok
        }
        Request::NetHello { node: peer } => {
            debug!(session, peer, "net hello");
            node.net.as_ref().context("this daemon has no RDMA rails")?.hello(&node.host)?
        }
        Request::Fetch { peer, keys, parents, wait_ms } => {
            let keys = decode_keys(&keys)?;
            let parents = decode_keys(&parents)?;
            anyhow::ensure!(keys.len() == parents.len(), "keys and parents differ in length");
            let blocks: Vec<_> = keys.iter().copied().zip(parents).collect();
            let started = node.fetch(&peer, &blocks)?;
            let ready_prefix = node.wait_present(&keys, Duration::from_millis(wait_ms as u64));
            Reply::Fetched { started, ready_prefix }
        }
        Request::Subscribe { .. } => unreachable!("handled before dispatch"),
        Request::Stats => Reply::Stats(node.stats()),
        Request::TakeEvents => Reply::Events { events: node.take_events() },
    })
}
