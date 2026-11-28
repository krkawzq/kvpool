//! kvpool client SDK.
//!
//! - [`CacheSession`]: the engine scheduler's (and worker's) session with
//!   its node daemon: non-blocking queries, cross-step leases, batched
//!   deferred operations, a wakeup fd, background reconnection and pool
//!   epochs;
//! - [`RouterClient`]: the frontend's placement client with ordered
//!   endpoints and a pluggable [`Fallback`];
//! - [`keys`]: native key computation (re-exported from `kvpool-core`);
//! - [`capi`]: the C ABI declared in `include/kvpool.h`;
//! - `testing` (feature `testing`): in-process fake daemon and router built
//!   on `kvpool-proto`, for tests of the SDK and of its users.

pub mod capi;
pub mod error;
pub mod keys;
mod metrics;
pub mod pool;
pub mod router;
pub mod session;
mod sys;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
#[cfg(test)]
mod tests;

pub use error::SdkError;
pub use pool::PoolHandle;
pub use router::{DecisionSource, Endpoint, Fallback, FallbackReason, LeastInflight, LookupRequest, LookupResult, Random, RouteDecision, RouteInput, RouteRequest, RouterClient, RouterConfig};
pub use session::{
    AcquireOptions, Batch, BatchItem, BatchResult, CacheSession, CallStatus, Lease, LeaseSnapshot, Prefix, PrefixKind, QueryOptions, Reservation, SessionConfig, SessionState,
    SessionStats, Wakeup,
};
