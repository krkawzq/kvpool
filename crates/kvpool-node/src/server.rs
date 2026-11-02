//! Unix-socket control server: one thread and one session per connection.
//! A session's pins and unfinished stores are released when it disconnects.

use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use kvpool_core::header::HEADER_BYTES;
use tracing::{debug, info, warn};

use crate::node::Node;
use crate::proto::{decode_keys, read_frame, write_frame, Reply, Request};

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

fn handle(node: &Arc<Node>, session: u64, mut conn: UnixStream) -> Result<()> {
    while let Some(req) = read_frame::<Request>(&mut conn)? {
        let mut fd = None;
        let reply = match dispatch(node, session, req, &mut fd) {
            Ok(r) => r,
            Err(e) => Reply::Error { message: format!("{e:#}") },
        };
        write_frame(&mut conn, &reply, fd)?;
    }
    Ok(())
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
        Request::Stats => Reply::Stats(node.stats()),
        Request::TakeEvents => Reply::Events { events: node.take_events() },
    })
}
