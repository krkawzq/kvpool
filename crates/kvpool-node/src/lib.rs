//! kvpool node daemon.
//!
//! Module ownership (see `docs/v2/contract.md`, kvpool-node):
//!
//! - B0 (frozen): [`iface`], the contract between the two planes;
//! - C1 local plane: [`config`], [`node`], [`server`], [`session`],
//!   [`hostpool`], [`disk`], [`writeback`], [`promote`], [`telemetry`],
//!   [`metrics`], and `main.rs`;
//! - C2 network plane: [`net`] (rails, NIXL, pulls, peer handlers),
//!   [`dir`] (directory of peers' blocks), [`publish`] (subscription
//!   streams).
//!
//! The v1 implementation is kept under `v1-ref/` for reference only; it is
//! not compiled.

pub mod config;
pub mod dir;
pub mod disk;
pub mod hostpool;
pub mod iface;
pub mod metrics;
pub mod net;
pub mod node;
pub mod promote;
pub mod publish;
pub mod server;
pub mod session;
pub mod telemetry;
pub mod writeback;
