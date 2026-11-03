//! kvpool-router: places every request of the deployment and owns the
//! cluster's KV-cache topology (design: `docs/router.md`).
//!
//! The library is the deterministic part that the service and the offline
//! simulator share:
//!
//! - [`keys`]: block keys of a request, by the replicas' rule;
//! - [`wire`]: framing and message shapes of the frontend and daemon links;
//! - [`gpu`]: the router's estimate of what each replica holds on its GPU;
//! - [`view`]: the cluster view (per-node directories, replicas, link load);
//! - [`router`]: in-flight bookkeeping, holds and the placement core.
//!
//! Nothing here reads a clock or does I/O: every entry point takes `now`
//! (seconds on any monotonic time line), so the simulator drives the same code
//! with virtual time.

pub mod config;
pub mod gpu;
pub mod keys;
pub mod router;
pub mod view;
pub mod wire;

pub use config::{Config, Policy};
pub use router::{Action, Decision, GatherPlan, RouteRequest, Router, Stripe};

/// Time source of the service; the placement core only ever sees its values.
pub trait Clock {
    fn now(&self) -> f64;
}

/// Seconds since the clock was created.
pub struct MonotonicClock(std::time::Instant);

impl MonotonicClock {
    pub fn new() -> Self {
        MonotonicClock(std::time::Instant::now())
    }
}

impl Default for MonotonicClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for MonotonicClock {
    fn now(&self) -> f64 {
        self.0.elapsed().as_secs_f64()
    }
}
