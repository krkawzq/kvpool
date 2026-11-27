//! Per-node KV block pool daemon: node state, device I/O, control protocol
//! and server. The binary in `main.rs` wires them together.

pub mod concurrency;
pub mod dir;
pub mod io;
pub mod net;
pub mod nixl;
pub mod node;
pub mod proto;
pub mod server;
pub mod telemetry;
