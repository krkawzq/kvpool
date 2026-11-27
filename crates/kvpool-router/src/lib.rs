//! kvpool router: places every request of a deployment by estimated time to
//! first token over the cluster's KV cache topology.
//!
//! - [`config`]: priors and limits;
//! - [`view`]: cluster view rebuilt from daemon subscriptions — nodes,
//!   replicas by stable name and generation, per-shard directory with
//!   sequence tracking, dynamic holder sets ([`bitset`]);
//! - [`gpu`]: GPU prefix view of a replica from its reported events, with
//!   speculation when it reports none;
//! - [`calib`]: online calibration of transfer bandwidths and prefill rates;
//! - [`timers`]: time, the timer heap and the per-key wait table;
//! - [`score`]: prefix scan and TTFT estimate of every candidate, gather stripes;
//! - [`placement`]: the deterministic scheduling core (holds, bookings,
//!   daemon frames, stats);
//! - [`ha`]: primary/standby behaviour;
//! - [`metrics`]: exposition (Prometheus and `stats`);
//! - [`front`], [`daemons`], [`service`]: frontend port, daemon links, and
//!   the process wiring them to the core;
//! - [`sim`]: simulated clusters and the router-sim scenarios.

pub mod bitset;
pub mod calib;
pub mod config;
pub mod daemons;
pub mod front;
pub mod gpu;
pub mod ha;
pub mod metrics;
pub mod placement;
pub mod score;
pub mod service;
pub mod sim;
pub mod timers;
pub mod view;

pub use config::{Config, Policy, SchemaInfo};
pub use placement::{Origin, Output, Phase, Router};
pub use service::{Service, ServiceConfig};
pub use timers::Time;
