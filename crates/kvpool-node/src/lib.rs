//! kvpool node daemon.
//!
//! Module ownership (see `docs/contract.md`, kvpool-node):
//!
//! - B0 (frozen): [`iface`], the contract between the two planes;
//! - C1 local plane: [`config`], [`node`], [`server`], [`session`],
//!   [`hostpool`], [`disk`], [`writeback`], [`promote`], [`telemetry`],
//!   [`metrics`], [`slot`], and `main.rs`;
//! - C2 network plane: [`net`] (rails, NIXL, pulls, peer handlers),
//!   [`dir`] (directory of peers' blocks), [`publish`] (subscription
//!   streams).
//!
//! Start-up: [`node::Node::open`] builds the host pool, opens and recovers
//! the slot files, constructs the index and starts the network plane over
//! the node's [`iface::LocalPool`]; [`server::start`] then serves the Unix
//! session socket, the TCP peer port and the metrics port.

mod admission;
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
pub mod slot;
pub mod telemetry;
pub mod writeback;

#[cfg(test)]
mod tests;
