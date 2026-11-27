//! Error codes. Every failure that crosses a process boundary is one of
//! these; there are no magic slot values.

use serde::{Deserialize, Serialize};

use kvpool_core::PoolEpoch;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
#[serde(tag = "code", rename_all = "snake_case")]
pub enum WireError {
    /// A resource this operation needs is momentarily taken (fill admission,
    /// promotion budget, a slot being filled). Retry the same operation after
    /// `retry_after_ms`; nothing was pinned or allocated.
    #[error("busy, retry after {retry_after_ms} ms")]
    Busy { retry_after_ms: u32 },
    /// The server sheds load (queues full). Treat the operation as a miss and
    /// slow down; retrying sooner than `retry_after_ms` will fail again.
    #[error("overloaded, retry after {retry_after_ms} ms")]
    Overloaded { retry_after_ms: u32 },
    /// The lease, reservation, block or replica does not exist (any more).
    #[error("gone")]
    Gone,
    /// The lease or reservation existed but its TTL passed; anything read
    /// under it must be discarded.
    #[error("expired")]
    Expired,
    /// The request refers to a pool epoch other than the server's current
    /// one. The client must remap the pool and drop every slot it holds.
    #[error("pool epoch changed, current {current}")]
    EpochChanged { current: PoolEpoch },
    /// The client's schema does not match the server's; never retried.
    #[error("schema mismatch: {reason}")]
    SchemaMismatch { reason: String },
    /// `hello.proto_major` differs from the server's; the connection closes.
    #[error("protocol major version {got} is not {expected}")]
    VersionMismatch { expected: u16, got: u16 },
    /// Malformed or contradictory request (unknown group, duplicate id,
    /// operation not allowed for the session's role, ...).
    #[error("bad request: {message}")]
    BadRequest { message: String },
    /// A known operation this server does not support (e.g. RDMA disabled).
    #[error("unsupported: {what}")]
    Unsupported { what: String },
    #[error("internal error: {message}")]
    Internal { message: String },
}

/// Numeric codes shared with the C ABI (`kvpool_status_t` in `kvpool.h`).
/// Values below 100 mirror `WireError`; 100 and up are produced locally by
/// the SDK and never travel on the wire.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ErrorCode {
    Ok = 0,
    Busy = 1,
    Overloaded = 2,
    Gone = 3,
    Expired = 4,
    EpochChanged = 5,
    SchemaMismatch = 6,
    VersionMismatch = 7,
    BadRequest = 8,
    Unsupported = 9,
    Internal = 10,
    /// The per-call deadline passed; the call was answered as a miss.
    Timeout = 100,
    /// The session is reconnecting; the call was answered as a miss.
    Detached = 101,
    /// The handle was closed by its owner.
    Closed = 102,
}

impl WireError {
    pub fn code(&self) -> ErrorCode {
        match self {
            WireError::Busy { .. } => ErrorCode::Busy,
            WireError::Overloaded { .. } => ErrorCode::Overloaded,
            WireError::Gone => ErrorCode::Gone,
            WireError::Expired => ErrorCode::Expired,
            WireError::EpochChanged { .. } => ErrorCode::EpochChanged,
            WireError::SchemaMismatch { .. } => ErrorCode::SchemaMismatch,
            WireError::VersionMismatch { .. } => ErrorCode::VersionMismatch,
            WireError::BadRequest { .. } => ErrorCode::BadRequest,
            WireError::Unsupported { .. } => ErrorCode::Unsupported,
            WireError::Internal { .. } => ErrorCode::Internal,
        }
    }

    /// Delay the caller should wait before retrying, if retrying makes sense.
    pub fn retry_after_ms(&self) -> Option<u32> {
        match self {
            WireError::Busy { retry_after_ms } | WireError::Overloaded { retry_after_ms } => Some(*retry_after_ms),
            _ => None,
        }
    }

    pub fn bad_request(message: impl Into<String>) -> Self {
        WireError::BadRequest { message: message.into() }
    }

    pub fn internal(message: impl Into<String>) -> Self {
        WireError::Internal { message: message.into() }
    }
}

impl From<kvpool_core::IndexError> for WireError {
    fn from(e: kvpool_core::IndexError) -> Self {
        use kvpool_core::IndexError as E;
        match e {
            E::Gone => WireError::Gone,
            E::Expired => WireError::Expired,
            E::Duplicate => WireError::bad_request("id already in use"),
            E::UnknownClass(c) => WireError::bad_request(format!("unknown slot class {c}")),
            E::Invalid(m) => WireError::BadRequest { message: m },
        }
    }
}
