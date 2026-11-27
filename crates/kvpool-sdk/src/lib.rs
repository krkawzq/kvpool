//! kvpool client SDK (package E implements the bodies).
//!
//! - [`CacheSession`]: the engine scheduler's (and worker's) session with
//!   its node daemon: non-blocking queries, cross-step leases, batched
//!   deferred operations, a wakeup fd, background reconnection and pool
//!   epochs;
//! - [`RouterClient`]: the frontend's placement client with ordered
//!   endpoints and a pluggable [`Fallback`];
//! - [`keys`]: native key computation (re-exported from `kvpool-core`);
//! - [`capi`]: the C ABI declared in `include/kvpool.h`.

pub mod capi;
pub mod error;
pub mod keys;
pub mod pool;
pub mod router;
pub mod session;

pub use error::SdkError;
pub use pool::PoolHandle;
pub use router::{Endpoint, Fallback, LeastInflight, Random, RouteDecision, RouteRequest, RouterClient, RouterConfig};
pub use session::{CacheSession, CallStatus, Lease, LeaseSnapshot, Prefix, PrefixKind, Reservation, SessionConfig, SessionState, Wakeup};
