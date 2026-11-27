//! Connection handshake, common to every kvpool endpoint.
//!
//! The first frame a client sends is `hello`; the server answers with
//! `hello` (accepted) or `error` and then closes the connection. Requests
//! before a successful hello are rejected with `bad_request`.

use serde::{Deserialize, Serialize};

use kvpool_core::pool::SlotClass;
use kvpool_core::{PoolEpoch, Schema, SessionId};

use crate::error::WireError;

/// Protocol major version. Peers with a different major are refused; there
/// is no compatibility mode.
pub const PROTO_MAJOR: u16 = 2;
/// Minor version: additive changes only (new optional fields, new ops a
/// server may answer with `unsupported`).
pub const PROTO_MINOR: u16 = 0;

/// What a client is; the server allows only the operations of its role.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// Engine scheduler: queries, leases, reservations, replica registration,
    /// load and GPU event reports.
    Scheduler,
    /// Engine worker: maps the host pool (`want_pool_fds`) for transfers.
    Worker,
    /// Serving frontend talking to a router.
    Frontend,
    /// Router talking to a daemon (subscribe, gather).
    Router,
    /// Another daemon (net_hello, peer reads, subscribe).
    Peer,
    /// Operator tools (stats, subscribe).
    Tool,
}

/// Kind of server answering a hello.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServerKind {
    Daemon,
    Router,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Hello {
    pub proto_major: u16,
    pub proto_minor: u16,
    pub role: Role,
    /// Free-form, for logs and metrics labels (e.g. `vllm/n0-r1/scheduler`).
    pub client_name: String,
    /// NUMA node of the client; host slots it writes are allocated there.
    #[serde(default)]
    pub numa: Option<u16>,
    /// Required for scheduler and worker sessions; checked against the
    /// daemon's schema (fingerprint and groups).
    #[serde(default)]
    pub schema: Option<Schema>,
    /// Worker sessions: attach the pool's memfd segments to the reply.
    #[serde(default)]
    pub want_pool_fds: bool,
    /// Worker sessions: touch every host page before replying, so the first
    /// transfers do not fault.
    #[serde(default)]
    pub populate: bool,
    /// Node name of the caller (peers and routers).
    #[serde(default)]
    pub node: Option<String>,
}

impl Hello {
    pub fn new(role: Role, client_name: impl Into<String>) -> Self {
        Hello {
            proto_major: PROTO_MAJOR,
            proto_minor: PROTO_MINOR,
            role,
            client_name: client_name.into(),
            numa: None,
            schema: None,
            want_pool_fds: false,
            populate: false,
            node: None,
        }
    }

    /// Server-side version check; a mismatch must be answered with the
    /// returned error and the connection closed.
    pub fn check_version(&self) -> Result<(), WireError> {
        if self.proto_major != PROTO_MAJOR {
            return Err(WireError::VersionMismatch { expected: PROTO_MAJOR, got: self.proto_major });
        }
        Ok(())
    }

    /// Server-side schema check against the schema the server serves.
    pub fn check_schema(&self, served: &Schema) -> Result<(), WireError> {
        match &self.schema {
            None if matches!(self.role, Role::Scheduler | Role::Worker) => {
                Err(WireError::SchemaMismatch { reason: "scheduler and worker sessions must declare a schema".into() })
            }
            None => Ok(()),
            Some(s) => {
                s.validate().map_err(|e| WireError::SchemaMismatch { reason: e.to_string() })?;
                s.check_compatible(served).map_err(|e| WireError::SchemaMismatch { reason: e.to_string() })
            }
        }
    }
}

/// Limits the server enforces; clients size their batches by them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Limits {
    pub max_frame: u32,
    pub max_batch_ops: u32,
    pub max_keys_per_op: u32,
    pub max_ttl_ms: u32,
    /// Requests a connection may have outstanding; more are answered with
    /// `overloaded`.
    pub max_inflight: u32,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { max_frame: crate::frame::MAX_FRAME as u32, max_batch_ops: 4096, max_keys_per_op: 1 << 16, max_ttl_ms: 600_000, max_inflight: 256 }
    }
}

/// The host pool as announced to a session.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolInfo {
    pub epoch: PoolEpoch,
    pub schema_fp: u64,
    pub header_bytes: u32,
    /// With `want_pool_fds`, `SegmentInfo::fd_index` indexes the descriptors
    /// attached to this reply frame.
    pub classes: Vec<SlotClass>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HelloReply {
    pub proto_major: u16,
    pub proto_minor: u16,
    pub server: ServerKind,
    pub server_name: String,
    /// Daemon node name (empty for routers).
    pub node: String,
    pub session: SessionId,
    /// Daemon pool, for scheduler and worker sessions.
    #[serde(default)]
    pub pool: Option<PoolInfo>,
    pub limits: Limits,
    /// Router only: whether this instance is active, i.e. issues gather
    /// plans (see `docs/v2/contract.md`, router high availability).
    #[serde(default)]
    pub active: bool,
}
