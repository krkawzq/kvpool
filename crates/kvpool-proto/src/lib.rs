//! kvpool wire protocol v2: the only definition of every message exchanged
//! by daemons, routers and SDK clients.
//!
//! - [`frame`]: framing, multiplexing flags, descriptor passing;
//! - [`hello`]: handshake and version/schema checks;
//! - [`session`]: batched cache operations and session events;
//! - [`peer`]: daemon-to-daemon RDMA reads;
//! - [`stream`]: directory and telemetry subscriptions, gather;
//! - [`front`]: frontend to router;
//! - [`error`]: error codes.
//!
//! Bodies are MessagePack maps with named fields; requests are tagged by
//! `op`, responses and events by `kind`. One request enum and one response
//! enum exist per endpoint: [`DaemonRequest`] / [`DaemonResponse`] for a
//! daemon's session socket and peer port, [`FrontRequest`] /
//! [`FrontResponse`] for a router's frontend port.

pub mod error;
pub mod frame;
pub mod front;
pub mod hello;
pub mod peer;
pub mod session;
pub mod stream;

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

pub use error::{ErrorCode, WireError};
pub use frame::{Flags, Frame, FrameDecoder, FrameError};
pub use hello::{Hello, HelloReply, Role, PROTO_MAJOR, PROTO_MINOR};
pub use kvpool_core::{BlockKey, KeyList};

use front::{Held, LookupReply, LookupRequest, Outcome, RouteRequest, Routed};
use peer::{NetHello, NetHelloReply, PeerAcquire, PeerGrant, PeerRelease, PeerReleased};
use session::{Batch, BatchReply, SessionEvent};
use stream::{DirDelta, DirReset, DirSnapshot, Gather, Gathered, GpuEvents, GpuResync, Heartbeat, NodeStats, Replicas, Resync, Subscribe};

/// Requests to a daemon, on its Unix session socket or its TCP peer port.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum DaemonRequest {
    Hello(Hello),
    Batch(Batch),
    /// Counters for tools; answered with `stats`.
    Stats,
    NetHello(NetHello),
    PeerAcquire(PeerAcquire),
    PeerRelease(PeerRelease),
    Subscribe(Subscribe),
    Resync(Resync),
    Gather(Gather),
    GpuResync(GpuResync),
    Ping,
}

impl DaemonRequest {
    /// Whether a session of `role` may send this request.
    pub fn allowed_for(&self, role: Role) -> bool {
        use DaemonRequest as R;
        match self {
            R::Hello(_) | R::Ping | R::Stats => true,
            R::Batch(_) => matches!(role, Role::Scheduler | Role::Worker),
            R::NetHello(_) | R::PeerAcquire(_) | R::PeerRelease(_) => role == Role::Peer,
            R::Subscribe(_) | R::Resync(_) => matches!(role, Role::Router | Role::Peer | Role::Tool),
            R::Gather(_) | R::GpuResync(_) => role == Role::Router,
        }
    }
}

/// Everything a daemon sends: replies (`REPLY`), stream frames
/// (`REPLY | MORE` on the subscription's `req_id`) and session events
/// (`EVENT`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DaemonResponse {
    Hello(HelloReply),
    Batch(BatchReply),
    Stats(StatsReply),
    NetHello(NetHelloReply),
    PeerGrant(PeerGrant),
    PeerReleased(PeerReleased),
    Gathered(Gathered),
    Ok,
    Pong,
    Error(WireError),
    // Subscription stream.
    DirSnapshot(DirSnapshot),
    DirDelta(DirDelta),
    DirReset(DirReset),
    /// Every shard requested by `subscribe` has had its first snapshot.
    SnapshotsDone,
    Heartbeat(Heartbeat),
    Replicas(Replicas),
    ReplicaLoad(kvpool_core::LoadReport),
    GpuEvents(GpuEvents),
    NodeStats(NodeStats),
    // Session events.
    Event(SessionEvent),
}

/// Requests to a router's frontend port.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum FrontRequest {
    Hello(Hello),
    Route(RouteRequest),
    Started { id: String },
    Finished { id: String, outcome: Outcome },
    /// Answered with `lookup`; see [`LookupRequest`].
    Lookup(LookupRequest),
    Stats,
    Ping,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FrontResponse {
    Hello(HelloReply),
    /// Intermediate (`REPLY | MORE`): the request waits for a prefix.
    Held(Held),
    Routed(Routed),
    Lookup(LookupReply),
    Ok,
    Pong,
    Stats(StatsReply),
    Error(WireError),
}

/// Counters and labels for tools (`tmp/kvpool_probe.py` and the like). The
/// names are those of the metrics registry (`docs/metrics.md`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StatsReply {
    pub counters: BTreeMap<String, f64>,
    pub info: BTreeMap<String, String>,
}
