//! Blocking client connection to a peer daemon's peer port, as role `peer`.
//! Every I/O or framing error is a transport failure of the peer; error
//! replies are returned to the caller, which classifies them.

use std::net::{Shutdown, TcpStream, ToSocketAddrs};
use std::time::Duration;

use anyhow::{bail, Context, Result};

use kvpool_proto::frame::{read_frame, write_frame, Frame};
use kvpool_proto::{DaemonRequest, DaemonResponse, Flags, Hello, HelloReply, Role};

pub(crate) struct Conn {
    stream: TcpStream,
    next_req: u64,
    pub hello: HelloReply,
}

impl Conn {
    /// Connects and says hello as `node`.
    pub fn open(addr: &str, node: &str, client: &str, connect_timeout: Duration, io_timeout: Duration) -> Result<Conn> {
        let mut last = None;
        let mut stream = None;
        for endpoint in addr.to_socket_addrs().with_context(|| format!("resolve {addr}"))? {
            match TcpStream::connect_timeout(&endpoint, connect_timeout) {
                Ok(s) => {
                    stream = Some(s);
                    break;
                }
                Err(e) => last = Some(e),
            }
        }
        let Some(stream) = stream else {
            return Err(last.map_or_else(|| anyhow::anyhow!("{addr} resolved to no endpoint"), anyhow::Error::from)).with_context(|| format!("connect to {addr}"));
        };
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(io_timeout))?;
        stream.set_write_timeout(Some(io_timeout))?;
        let mut hello = Hello::new(Role::Peer, client);
        hello.node = Some(node.to_string());
        let mut c = Conn { stream, next_req: 1, hello: placeholder_reply() };
        match c.call(&DaemonRequest::Hello(hello))? {
            DaemonResponse::Hello(h) => c.hello = h,
            DaemonResponse::Error(e) => bail!("{addr} refused hello: {e}"),
            r => bail!("{addr} answered hello with {}", kind(&r)),
        }
        Ok(c)
    }

    /// Sends a request without waiting; returns its `req_id`.
    pub fn send(&mut self, req: &DaemonRequest) -> Result<u64> {
        let id = self.next_req;
        self.next_req += 1;
        write_frame(&mut self.stream, Flags::NONE, id, req)?;
        Ok(id)
    }

    /// Reads the next frame (subscription streams).
    pub fn read(&mut self) -> Result<Frame> {
        read_frame(&mut self.stream)?.context("peer closed the connection")
    }

    /// One request and its reply; events and other streams' frames are
    /// skipped.
    pub fn call(&mut self, req: &DaemonRequest) -> Result<DaemonResponse> {
        let id = self.send(req)?;
        loop {
            let f = self.read()?;
            if f.flags.is_event() || f.req_id != id || !f.flags.is_reply() {
                continue;
            }
            return Ok(f.decode()?);
        }
    }

    /// A handle that can shut the connection down from another thread.
    pub fn closer(&self) -> Result<Closer> {
        Ok(Closer(self.stream.try_clone()?))
    }
}

pub(crate) struct Closer(TcpStream);

impl Closer {
    pub fn close(&self) {
        let _ = self.0.shutdown(Shutdown::Both);
    }
}

fn placeholder_reply() -> HelloReply {
    HelloReply {
        proto_major: 0,
        proto_minor: 0,
        server: kvpool_proto::hello::ServerKind::Daemon,
        server_name: String::new(),
        node: String::new(),
        session: kvpool_core::SessionId(0),
        pool: None,
        limits: Default::default(),
        active: false,
    }
}

/// Name of a response variant, for errors.
pub(crate) fn kind(r: &DaemonResponse) -> &'static str {
    match r {
        DaemonResponse::Hello(_) => "hello",
        DaemonResponse::Batch(_) => "batch",
        DaemonResponse::Stats(_) => "stats",
        DaemonResponse::NetHello(_) => "net_hello",
        DaemonResponse::PeerGrant(_) => "peer_grant",
        DaemonResponse::PeerReleased(_) => "peer_released",
        DaemonResponse::Gathered(_) => "gathered",
        DaemonResponse::Ok => "ok",
        DaemonResponse::Pong => "pong",
        DaemonResponse::Error(_) => "error",
        DaemonResponse::DirSnapshot(_) => "dir_snapshot",
        DaemonResponse::DirDelta(_) => "dir_delta",
        DaemonResponse::DirReset(_) => "dir_reset",
        DaemonResponse::SnapshotsDone => "snapshots_done",
        DaemonResponse::Heartbeat(_) => "heartbeat",
        DaemonResponse::Replicas(_) => "replicas",
        DaemonResponse::ReplicaLoad(_) => "replica_load",
        DaemonResponse::GpuEvents(_) => "gpu_events",
        DaemonResponse::NodeStats(_) => "node_stats",
        DaemonResponse::Event(_) => "event",
    }
}
