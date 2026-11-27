//! kvpool router (package D). Module plan:
//!
//! - [`config`]: priors and limits;
//! - [`view`]: cluster view — nodes, replicas by stable name and generation,
//!   per-shard directory with sequence tracking, dynamic holder bitsets;
//! - [`daemons`]: daemon subscriptions (hello, subscribe, gap resync) and
//!   gather requests;
//! - [`gpu`]: GPU prefix view from reported events, speculative fallback;
//! - [`calib`]: online calibration (EWMA) of transfer bandwidths and prefill
//!   rates from node stats and load reports;
//! - [`timers`]: timer heap and per-key wait table (holds, expiries);
//! - [`placement`]: TTFT scoring of every candidate, holds, gather plans,
//!   `cacheable = false` handling;
//! - [`front`]: frontend server (multiplexed, out-of-order replies);
//! - [`ha`]: primary/standby behaviour;
//! - [`sim`]: router-sim scenarios.
//!
//! The v1 implementation is kept under `v1-ref/` for reference only.

pub mod calib;
pub mod config;
pub mod daemons;
pub mod front;
pub mod gpu;
pub mod ha;
pub mod placement;
pub mod sim;
pub mod timers;
pub mod view;
