//! Unix-socket control server: one thread and one session per connection.
//! A session's pins and unfinished stores are released when it disconnects.

use std::io::{Read, Write};
use std::net::{IpAddr, TcpListener, ToSocketAddrs};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::os::unix::net::UnixListener;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use kvpool_core::header::HEADER_BYTES;
use tracing::{debug, info, warn};

use crate::node::Node;
use crate::proto::{decode_keys, encode_keys, read_frame, write_frame, Reply, Request};

struct Session<'a> {
    node: &'a Node,
    id: u64,
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        self.node.close_session(self.id);
    }
}

/// Accepts peer daemons on `addr`; they use the same protocol as local clients.
pub fn serve_peers(node: Arc<Node>, addr: &str) -> Result<()> {
    // NIXL metadata grants access to registered memory. Only explicitly
    // configured cluster peer addresses may obtain it over the network.
    let mut allowed = std::collections::HashSet::<IpAddr>::new();
    for peer in &node.cfg.peers {
        allowed.extend(peer.to_socket_addrs()?.map(|a| a.ip().to_canonical()));
    }
    let listener = TcpListener::bind(addr)?;
    info!(addr, "listening for peers");
    std::thread::Builder::new().name("peers".into()).spawn(move || {
        for conn in listener.incoming() {
            let Ok(conn) = conn else { continue };
            let Ok(remote) = conn.peer_addr() else { continue };
            let ip = remote.ip().to_canonical();
            if !ip.is_loopback() && !allowed.contains(&ip) {
                warn!(peer = %remote, "refused unconfigured peer address");
                continue;
            }
            let _ = conn.set_nodelay(true);
            let _ = conn.set_write_timeout(Some(Duration::from_secs(5)));
            let node = node.clone();
            let _ = std::thread::Builder::new().name("peer".into()).spawn(move || {
                let session = node.new_session();
                if let Err(e) = handle(&node, session, conn, true) {
                    debug!(session, error = %e, "peer connection ended with error");
                }
            });
        }
    })?;
    Ok(())
}

pub fn serve(node: Arc<Node>, path: &Path) -> Result<()> {
    if path.exists() {
        anyhow::ensure!(std::fs::symlink_metadata(path)?.file_type().is_socket(), "refusing to remove a non-socket path");
        anyhow::ensure!(std::os::unix::net::UnixStream::connect(path).is_err(), "control socket is already in use");
        std::fs::remove_file(path)?;
    }
    let listener = UnixListener::bind(path)?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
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
            if let Err(e) = handle(&node, session, conn, false) {
                debug!(session, error = %e, "connection ended with error");
            }
        })?;
    }
    Ok(())
}

fn handle<S: Read + Write + AsRawFd>(node: &Arc<Node>, session: u64, mut conn: S, peer: bool) -> Result<()> {
    let _session = Session { node, id: session };
    loop {
        if peer {
            // Idle pooled connections can persist, but an abandoned remote
            // read lease cannot pin host slots indefinitely.
            let timeout = libc::timeval { tv_sec: if node.session_has_pins(session) { 15 } else { 0 }, tv_usec: 0 };
            let rc = unsafe {
                libc::setsockopt(
                    conn.as_raw_fd(),
                    libc::SOL_SOCKET,
                    libc::SO_RCVTIMEO,
                    (&timeout as *const libc::timeval).cast(),
                    std::mem::size_of_val(&timeout) as libc::socklen_t,
                )
            };
            if rc != 0 {
                return Err(std::io::Error::last_os_error().into());
            }
        }
        let Some(req) = read_frame::<Request, _>(&mut conn)? else { break };
        // Remote holders expose read leases and directory data, never local
        // writable memfds or operations that publish client-provided KV bytes.
        if peer
            && !matches!(
                &req,
                Request::NetHello { .. }
                    | Request::Subscribe { .. }
                    | Request::Acquire { .. }
                    | Request::Poll { .. }
                    | Request::Release { .. }
                    | Request::Stats
            )
        {
            write_frame(&mut conn, &Reply::Error { message: "operation requires the local control socket".into() }, None)?;
            continue;
        }
        if let Request::Subscribe { node: peer } = &req {
            if node.session_has_pins(session) {
                write_frame(&mut conn, &Reply::Error { message: "release read and write leases before subscribing".into() }, None)?;
                continue;
            }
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
        let delta = match rx.recv_timeout(Duration::from_secs(1)) {
            Ok(d) => d,
            Err(crossbeam_channel::RecvTimeoutError::Timeout) => Default::default(),
            Err(e) => return Err(e.into()),
        };
        // Keep delta order: grouping all additions before all removals can
        // erase a block that was removed and then stored again.
        for present in delta.present.chunks(PER_FRAME) {
            write_frame(conn, &Reply::DirDelta { present: encode_keys(present), absent: Vec::new(), snapshot_done: false }, None)?;
        }
        if delta.present.is_empty() && delta.absent.is_empty() {
            write_frame(conn, &Reply::DirDelta { present: Vec::new(), absent: Vec::new(), snapshot_done: false }, None)?;
        }
        for absent in delta.absent.chunks(PER_FRAME) {
            write_frame(conn, &Reply::DirDelta { present: Vec::new(), absent: encode_keys(absent), snapshot_done: false }, None)?;
        }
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
            anyhow::ensure!(wait_ms <= 10_000, "wait_ms exceeds the 10000 ms limit");
            let keys = decode_keys(&keys)?;
            let (mut slots, mut ready_prefix) = node.acquire(session, &keys);
            if wait_ms > 0 && (ready_prefix as usize) < keys.len() {
                node.wait_ready(&keys, Duration::from_millis(wait_ms as u64));
                (slots, ready_prefix) = node.poll(session, &keys);
            }
            Reply::Slots { slots, ready_prefix }
        }
        Request::Poll { keys } => {
            let (slots, ready_prefix) = node.poll(session, &decode_keys(&keys)?);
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
            anyhow::ensure!(wait_ms <= 10_000, "wait_ms exceeds the 10000 ms limit");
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::net::UnixStream;

    #[test]
    fn session_unwind_releases_writes_and_read_pins() {
        let dir = tempfile::tempdir().unwrap();
        let node = crate::node::tests::test_node(dir.path());
        let ready = kvpool_core::BlockKey(1);
        node.store(1, &[(ready, kvpool_core::BlockKey::NONE)]);
        node.commit(1, &[ready], true);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _session = Session { node: &node, id: 7 };
            node.acquire(7, &[ready]);
            node.store(7, &[(kvpool_core::BlockKey(2), ready)]);
            panic!("connection handler failure");
        }));
        assert!(result.is_err());
        assert!(!node.session_has_pins(7));
        assert_eq!(node.stats().host_used, 1);
    }

    #[test]
    fn peer_transport_cannot_publish_data_or_receive_a_writable_memfd() {
        let dir = tempfile::tempdir().unwrap();
        let node = crate::node::tests::test_node(dir.path());
        let (mut client, server) = UnixStream::pair().unwrap();
        let n = node.clone();
        let worker = std::thread::spawn(move || handle(&n, 7, server, true).unwrap());
        for req in [
            Request::Hello { client: "remote".into() },
            Request::Store { keys: vec![0; 16], parents: vec![0; 16] },
            Request::Commit { keys: vec![0; 16], ok: true },
            Request::Fetch { peer: "127.0.0.1:1".into(), keys: vec![], parents: vec![], wait_ms: 0 },
            Request::TakeEvents,
            Request::Acquire { keys: vec![0; 16], wait_ms: u32::MAX },
        ] {
            write_frame(&mut client, &req, None).unwrap();
            let (reply, fd) = crate::proto::read_frame_with_fd::<Reply>(&mut client).unwrap();
            assert!(matches!(reply, Reply::Error { .. }));
            assert!(fd.is_none());
        }
        write_frame(&mut client, &Request::Stats, None).unwrap();
        assert!(matches!(read_frame::<Reply, _>(&mut client).unwrap(), Some(Reply::Stats(_))));
        assert_eq!(node.stats().blocks, 0);
        drop(client);
        worker.join().unwrap();
    }
}
