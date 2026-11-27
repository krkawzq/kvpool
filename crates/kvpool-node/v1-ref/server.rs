//! Unix-socket control server: one thread and one session per connection.
//! A session's pins and unfinished stores are released when it disconnects.

use std::io::{Read, Write};
use std::net::{IpAddr, TcpListener, ToSocketAddrs};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::os::unix::net::UnixListener;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use kvpool_core::header::HEADER_BYTES;
use tracing::{debug, info, warn};

use crate::dir::Delta;
use crate::node::Node;
use crate::proto::{decode_keys, encode_keys, read_frame, write_frame, write_frame_fds, Reply, Request};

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
                    | Request::Gather { .. }
                    | Request::Acquire { .. }
                    | Request::Poll { .. }
                    | Request::Release { .. }
                    | Request::Stats
            )
        {
            write_frame(&mut conn, &Reply::Error { message: "operation requires the local control socket".into() }, None)?;
            continue;
        }
        if let Request::Subscribe { node: peer, telemetry } = &req {
            if node.session_has_pins(session) {
                write_frame(&mut conn, &Reply::Error { message: "release read and write leases before subscribing".into() }, None)?;
                continue;
            }
            info!(session, peer, telemetry, "directory subscriber connected");
            return stream_presence(node, &mut conn, *telemetry);
        }
        // A peer's pull reads every slot its acquire was granted.
        let remote_read = peer && matches!(req, Request::Acquire { .. });
        let mut fds = Vec::new();
        let reply = match dispatch(node, session, req, &mut fds) {
            Ok(r) => r,
            Err(e) => Reply::Error { message: format!("{e:#}") },
        };
        if let (true, Reply::Slots { slots, .. }) = (remote_read, &reply) {
            node.note_remote_read(slots.iter().filter(|&&s| s >= 0).count());
        }
        write_frame_fds(&mut conn, &reply, &fds)?;
    }
    Ok(())
}

/// Sends this node's block presence to a subscriber: the snapshot in
/// bounded frames, then changes as they happen, until it goes away. A
/// telemetry subscriber (a router) also gets the registered replicas first
/// and after every change, each replica's latest load at most every
/// `LOAD_INTERVAL`, and the node's counters every `STATS_INTERVAL`; those
/// frames are its heartbeat, so it gets no empty directory frames.
fn stream_presence<S: Write + AsRawFd>(node: &Arc<Node>, conn: &mut S, telemetry: bool) -> Result<()> {
    // Watching starts before the first replicas frame, so no change is missed.
    let watch = telemetry.then(|| node.watch_telemetry());
    let mut replicas_sent = 0;
    if telemetry {
        replicas_sent = send_replicas(node, conn)?;
    }
    let (snapshot, rx) = node.subscribe();
    let chunks: Vec<&[kvpool_core::BlockKey]> = if snapshot.is_empty() { vec![&[][..]] } else { snapshot.chunks(PER_FRAME).collect() };
    let last = chunks.len() - 1;
    for (i, c) in chunks.into_iter().enumerate() {
        let frame = Reply::DirDelta { present: encode_keys(c), absent: Vec::new(), snapshot_done: i == last };
        write_frame(conn, &frame, None)?;
    }
    drop(snapshot);
    let Some(watch) = watch else {
        loop {
            let delta = match rx.recv_timeout(Duration::from_secs(1)) {
                Ok(d) => d,
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => Default::default(),
                Err(e) => return Err(e.into()),
            };
            write_delta(conn, &delta, true)?;
        }
    };
    const LOAD_INTERVAL: Duration = Duration::from_millis(20);
    const STATS_INTERVAL: Duration = Duration::from_secs(1);
    // Engine id -> when its last load frame was sent and the version it carried.
    let mut sent: std::collections::HashMap<String, (Instant, u64)> = Default::default();
    let mut next_stats = Instant::now();
    loop {
        if node.replicas_version() != replicas_sent {
            replicas_sent = send_replicas(node, conn)?;
        }
        let now = Instant::now();
        let loads = node.loads();
        let mut wake_at = None::<Instant>;
        for load in &loads {
            let engine = &load.report.engine_id;
            match sent.get(engine) {
                Some(&(_, version)) if version >= load.version => continue,
                Some(&(at, _)) if now < at + LOAD_INTERVAL => {
                    wake_at = Some(wake_at.map_or(at + LOAD_INTERVAL, |w| w.min(at + LOAD_INTERVAL)));
                    continue;
                }
                _ => {}
            }
            write_frame(conn, &Reply::ReplicaLoad(load.report.as_ref().clone()), None)?;
            sent.insert(engine.clone(), (now, load.version));
        }
        if now >= next_stats {
            write_frame(conn, &node.node_stats(), None)?;
            sent.retain(|engine, _| loads.iter().any(|l| &l.report.engine_id == engine));
            next_stats = now + STATS_INTERVAL;
        }
        let wake_at = wake_at.map_or(next_stats, |w| w.min(next_stats));
        crossbeam_channel::select! {
            recv(rx) -> delta => write_delta(conn, &*delta?, false)?,
            recv(watch) -> woken => woken?,
            default(wake_at.saturating_duration_since(Instant::now())) => {}
        }
    }
}

const PER_FRAME: usize = 1 << 20;

/// Sends one presence change in bounded frames. With `heartbeat`, an empty
/// change is still sent as one empty frame.
fn write_delta<S: Write + AsRawFd>(conn: &mut S, delta: &Delta, heartbeat: bool) -> Result<()> {
    // Keep delta order: grouping all additions before all removals can
    // erase a block that was removed and then stored again.
    for present in delta.present.chunks(PER_FRAME) {
        write_frame(conn, &Reply::DirDelta { present: encode_keys(present), absent: Vec::new(), snapshot_done: false }, None)?;
    }
    if heartbeat && delta.present.is_empty() && delta.absent.is_empty() {
        write_frame(conn, &Reply::DirDelta { present: Vec::new(), absent: Vec::new(), snapshot_done: false }, None)?;
    }
    for absent in delta.absent.chunks(PER_FRAME) {
        write_frame(conn, &Reply::DirDelta { present: Vec::new(), absent: encode_keys(absent), snapshot_done: false }, None)?;
    }
    Ok(())
}

/// Sends the registered replicas and returns the version they reflect.
fn send_replicas<S: Write + AsRawFd>(node: &Arc<Node>, conn: &mut S) -> Result<u64> {
    let (version, replicas) = node.replicas();
    write_frame(conn, &Reply::Replicas { node: node.cfg.node_name.clone(), replicas }, None)?;
    Ok(version)
}

fn dispatch(node: &Arc<Node>, session: u64, req: Request, fds: &mut Vec<RawFd>) -> Result<Reply> {
    Ok(match req {
        Request::Hello { client, populate } => {
            debug!(session, client, populate, "hello");
            if populate {
                node.populate_host();
            }
            *fds = node.host.fds();
            Reply::Hello {
                session,
                slot_bytes: node.cfg.slot_bytes as u64,
                nslots: node.cfg.host_slots,
                segment_slots: node.host.segment_slots(),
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
            let deadline = Instant::now() + Duration::from_millis(wait_ms as u64);
            while wait_ms > 0 && (ready_prefix as usize) < keys.len() && Instant::now() < deadline {
                if slots.iter().all(|&s| s >= 0 || s == crate::node::SLOT_GONE) { break; }
                node.wait_ready(&keys, deadline.saturating_duration_since(Instant::now()).min(Duration::from_millis(20)));
                for status in [crate::node::SLOT_BUSY, crate::node::SLOT_PENDING] {
                    let indices: Vec<_> = slots.iter().enumerate().filter(|(_, s)| **s == status).map(|(i, _)| i).collect();
                    if indices.is_empty() { continue; }
                    let retry: Vec<_> = indices.iter().map(|&i| keys[i]).collect();
                    let (updated, _) = if status == crate::node::SLOT_BUSY { node.acquire(session, &retry) } else { node.poll(session, &retry) };
                    for (i, value) in indices.into_iter().zip(updated) { slots[i] = value; }
                }
                ready_prefix = slots.iter().take_while(|&&s| s >= 0).count() as u32;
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
            node.start_rails();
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
            node.start_rails();
            node.net.get().context("RDMA rails are not ready yet; retry later")?.hello(&node.host)?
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
        Request::Gather { keys, parents, sources } => {
            let (promoting, pulling) = node.gather(&decode_keys(&keys)?, &decode_keys(&parents)?, &sources)?;
            Reply::Gathered { promoting, pulling }
        }
        Request::RegisterReplica(replica) => {
            node.register_replica(session, replica)?;
            Reply::Ok
        }
        Request::ReportLoad(report) => {
            node.report_load(session, report)?;
            Reply::Ok
        }
        Request::Subscribe { .. } => unreachable!("handled before dispatch"),
        Request::Stats => Reply::Stats(node.stats()),
        Request::TakeEvents => Reply::Events { events: node.take_events() },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::tests::{replica, report};
    use std::os::unix::net::UnixStream;

    #[test]
    fn native_ucx_fetch_slices_and_busy_acquire_preserve_every_cached_block() {
        use kvpool_core::BlockKey;
        use crate::node::{SLOT_BUSY, SLOT_GONE, SLOT_PENDING};
        use std::sync::atomic::{AtomicBool, Ordering};
        let source_dir = tempfile::tempdir().unwrap();
        let target_dir = tempfile::tempdir().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let make = |path: &Path, name: &str, peers: Vec<String>| {
            let mut cfg = crate::node::tests::test_config(path);
            cfg.node_name = name.into();
            cfg.host_slots = 128;
            cfg.disks.clear();
            cfg.rails = vec!["test-transport".into()];
            cfg.rails_at_start = false;
            cfg.peers = peers;
            cfg.concurrency.fetch_chunk_blocks = 2;
            cfg.concurrency.host_fill_reserved_gib = (8 * cfg.slot_bytes) as f64 / (1u64 << 30) as f64;
            let node = Node::open(cfg).unwrap();
            node.use_test_tcp(2);
            node
        };
        let source = make(source_dir.path(), "source-cpu", vec![]);
        let keys: Vec<_> = (1..=64).map(BlockKey).collect();
        let (slots, _) = source.store(700, &keys.iter().map(|&k| (k, BlockKey::NONE)).collect::<Vec<_>>());
        for (&key, &slot) in keys.iter().zip(&slots) {
            unsafe { source.host.slot_mut(slot as u32).fill(key.0 as u8) };
        }
        source.commit(700, &keys, true);
        let stopped = Arc::new(AtomicBool::new(false));
        let stop = stopped.clone();
        let server_source = source.clone();
        let server = std::thread::spawn(move || {
            let mut handlers = Vec::new();
            while !stop.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((connection, _)) => {
                        let node = server_source.clone();
                        handlers.push(std::thread::spawn(move || { let _ = handle(&node, node.new_session(), connection, true); }));
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(1)),
                    Err(error) => panic!("test listener: {error}"),
                }
            }
            for handler in handlers { handler.join().unwrap(); }
        });
        let target = make(target_dir.path(), "target-cpu", vec![address]);
        let deadline = Instant::now() + Duration::from_secs(10);
        while target.stats().directory_entries < keys.len() as u64 {
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::scope(|scope| {
            for part in keys.chunks(4) {
                let target = &target;
                scope.spawn(move || {
                    let session = target.new_session();
                    assert_eq!(target.lookup(part).0, part.len() as u32);
                    let (mut slots, _) = target.acquire(session, part);
                    while slots.iter().any(|&s| s < 0) {
                        assert!(!slots.contains(&SLOT_GONE));
                        assert!(Instant::now() < deadline);
                        for state in [SLOT_BUSY, SLOT_PENDING] {
                            let ids: Vec<_> = slots.iter().enumerate().filter(|(_, s)| **s == state).map(|(i, _)| i).collect();
                            let retry: Vec<_> = ids.iter().map(|&i| part[i]).collect();
                            if retry.is_empty() { continue; }
                            let (updated, _) = if state == SLOT_BUSY { target.acquire(session, &retry) } else { target.poll(session, &retry) };
                            for (i, slot) in ids.into_iter().zip(updated) { slots[i] = slot; }
                        }
                        std::thread::sleep(Duration::from_micros(100));
                    }
                    for (&key, &slot) in part.iter().zip(&slots) {
                        assert!(unsafe { target.host.slot(slot as u32) }[..target.cfg.data_len].iter().all(|&b| b == key.0 as u8));
                    }
                    target.release(session, part);
                });
            }
        });
        while target.stats().host_fill_reserved_bytes != 0 || target.stats().fetch_active != 0 {
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        let stats = target.stats();
        assert_eq!(stats.fetched_blocks, 64);
        assert_eq!(stats.fetch_failures, 0);
        assert!(stats.fetch_chunks >= 32);
        assert!(stats.host_fill_peak_bytes <= stats.host_fill_limit_bytes);
        drop(target);
        stopped.store(true, Ordering::Release);
        server.join().unwrap();
    }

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
            Request::Hello { client: "remote".into(), populate: true },
            Request::Store { keys: vec![0; 16], parents: vec![0; 16] },
            Request::Commit { keys: vec![0; 16], ok: true },
            Request::Fetch { peer: "127.0.0.1:1".into(), keys: vec![], parents: vec![], wait_ms: 0 },
            Request::TakeEvents,
            Request::Acquire { keys: vec![0; 16], wait_ms: u32::MAX },
            Request::RegisterReplica(replica("e0", 1)),
            Request::ReportLoad(report("e0", 1)),
        ] {
            write_frame(&mut client, &req, None).unwrap();
            let (reply, fds) = crate::proto::read_frame_with_fds::<Reply>(&mut client).unwrap();
            assert!(matches!(reply, Reply::Error { .. }));
            assert!(fds.is_empty());
        }
        write_frame(&mut client, &Request::Stats, None).unwrap();
        assert!(matches!(read_frame::<Reply, _>(&mut client).unwrap(), Some(Reply::Stats(_))));
        assert_eq!(node.stats().blocks, 0);
        assert!(node.replicas().1.is_empty() && node.loads().is_empty());
        drop(client);
        worker.join().unwrap();
    }

    fn next(conn: &mut UnixStream) -> Reply {
        read_frame::<Reply, _>(conn).unwrap().expect("stream ended")
    }

    /// Runs the peer transport for one connection; returns the client end.
    fn connect_peer(node: &Arc<Node>, session: u64) -> (UnixStream, std::thread::JoinHandle<()>) {
        let (client, server) = UnixStream::pair().unwrap();
        client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let n = node.clone();
        // The handler ends with an error once the client hangs up mid-stream.
        let worker = std::thread::spawn(move || drop(handle(&n, session, server, true)));
        (client, worker)
    }

    #[test]
    fn telemetry_subscribers_get_replicas_coalesced_loads_and_counters() {
        let dir = tempfile::tempdir().unwrap();
        let node = crate::node::tests::test_node(dir.path());
        node.register_replica(3, replica("e0", 10)).unwrap();
        node.report_load(4, report("e0", 1)).unwrap();
        let (mut router, worker) = connect_peer(&node, 7);
        write_frame(&mut router, &Request::Subscribe { node: "router".into(), telemetry: true }, None).unwrap();

        match next(&mut router) {
            Reply::Replicas { node: name, replicas } => {
                assert_eq!(name, node.cfg.node_name);
                assert_eq!(replicas, vec![replica("e0", 10)]);
            }
            r => panic!("expected the replicas first, got {r:?}"),
        }
        assert!(matches!(next(&mut router), Reply::DirDelta { snapshot_done: true, .. }));
        let (mut load, mut stats) = (None, None);
        while load.is_none() || stats.is_none() {
            match next(&mut router) {
                Reply::ReplicaLoad(l) => load = Some(l),
                Reply::NodeStats { host_slots, host_free, .. } => stats = Some((host_slots, host_free)),
                r => panic!("unexpected frame {r:?}"),
            }
        }
        let load = load.unwrap();
        assert_eq!((load.engine_id.as_str(), load.seq), ("e0", 1));
        assert!(load.at_ms > 0, "the daemon stamps arrival");
        assert_eq!(stats, Some((node.cfg.host_slots, node.cfg.host_slots)));

        // A burst far faster than the per-replica interval arrives as at most
        // a frame right away and one with the latest report after it.
        for seq in 2..=50 {
            node.report_load(4, report("e0", seq)).unwrap();
        }
        let mut frames = 0;
        loop {
            match next(&mut router) {
                Reply::ReplicaLoad(l) => {
                    frames += 1;
                    if l.seq == 50 {
                        break;
                    }
                }
                Reply::NodeStats { .. } => {}
                r => panic!("unexpected frame {r:?}"),
            }
        }
        assert!(frames <= 2, "{frames} load frames for one burst");

        // The worker's session ends: its replica is gone and the router is told.
        node.close_session(3);
        loop {
            match next(&mut router) {
                Reply::Replicas { replicas, .. } => {
                    assert!(replicas.is_empty());
                    break;
                }
                Reply::NodeStats { .. } | Reply::ReplicaLoad(_) => {}
                r => panic!("unexpected frame {r:?}"),
            }
        }
        drop(router);
        worker.join().unwrap();
    }

    #[test]
    fn peer_subscribers_get_directory_frames_only() {
        let dir = tempfile::tempdir().unwrap();
        let node = crate::node::tests::test_node(dir.path());
        let (mut peer, worker) = connect_peer(&node, 7);
        write_frame(&mut peer, &Request::Subscribe { node: "peer".into(), telemetry: false }, None).unwrap();
        assert!(matches!(next(&mut peer), Reply::DirDelta { snapshot_done: true, .. }));
        node.register_replica(3, replica("e0", 10)).unwrap();
        node.report_load(4, report("e0", 1)).unwrap();
        let key = kvpool_core::BlockKey(5);
        node.store(1, &[(key, kvpool_core::BlockKey::NONE)]);
        node.commit(1, &[key], true);
        // The block's host and disk copies arrive as deltas; once quiet, the
        // stream keeps beating with empty directory frames.
        let mut saw_key = false;
        loop {
            match next(&mut peer) {
                Reply::DirDelta { present, absent, snapshot_done: false } => {
                    if present.is_empty() && absent.is_empty() {
                        break;
                    }
                    saw_key |= decode_keys(&present).unwrap().contains(&key);
                }
                r => panic!("peers get directory frames only, got {r:?}"),
            }
        }
        assert!(saw_key);
        drop(peer);
        worker.join().unwrap();
    }

    #[test]
    fn peer_pulls_count_the_slots_they_are_granted_and_gather_is_allowed() {
        let dir = tempfile::tempdir().unwrap();
        let node = crate::node::tests::test_node(dir.path());
        let (ready, missing) = (kvpool_core::BlockKey(1), kvpool_core::BlockKey(2));
        node.store(1, &[(ready, kvpool_core::BlockKey::NONE)]);
        node.commit(1, &[ready], true);
        let (mut remote, worker) = connect_peer(&node, 7);
        let keys = encode_keys(&[ready, missing]);
        write_frame(&mut remote, &Request::Acquire { keys: keys.clone(), wait_ms: 0 }, None).unwrap();
        assert!(matches!(next(&mut remote), Reply::Slots { ready_prefix: 1, .. }));
        assert_eq!(node.stats().rdma_tx_bytes, node.cfg.slot_bytes as u64);
        write_frame(&mut remote, &Request::Release { keys }, None).unwrap();
        assert!(matches!(next(&mut remote), Reply::Ok));

        let one = encode_keys(&[ready]);
        write_frame(&mut remote, &Request::Gather { keys: one.clone(), parents: encode_keys(&[kvpool_core::BlockKey::NONE]), sources: vec![] }, None).unwrap();
        assert!(matches!(next(&mut remote), Reply::Gathered { promoting: 0, pulling: 0 }));
        let unknown = vec![("10.0.0.1:7701".to_string(), 0, 1)];
        write_frame(&mut remote, &Request::Gather { keys: one, parents: encode_keys(&[kvpool_core::BlockKey::NONE]), sources: unknown }, None).unwrap();
        assert!(matches!(next(&mut remote), Reply::Error { .. }), "only configured peers are pulled from");
        assert!(!node.session_has_pins(7));
        drop(remote);
        worker.join().unwrap();
    }
}
