//! kvpool core: the pieces every component shares and nothing
//! backend-specific.
//!
//! - [`schema`]: the pool description adapters build from engine config;
//! - [`key`]: the block key rule (the only implementation);
//! - [`types`]: identifiers and records that also travel on the wire;
//! - [`pool`]: host pool geometry as clients map it;
//! - [`index`]: the [`index::BlockIndex`] contract of a node's placement state;
//! - [`sharded`]: the production [`index::BlockIndex`], [`ShardedIndex`];
//! - [`header`], [`alloc`]: slot header format and slot allocators.

pub mod alloc;
#[cfg(any(test, feature = "reference"))]
pub mod conformance;
pub mod header;
pub mod index;
pub mod key;
pub mod pool;
#[cfg(any(test, feature = "reference"))]
pub mod reference;
pub mod schema;
pub mod sharded;
pub mod types;

use std::path::Path;

pub use index::{BlockIndex, IndexConfig, IndexError, NowMs, SlotRef};
pub use key::{BlockExtra, BlockKey, KeyChain, KeyList, Namespace, SHARDS};
pub use pool::HostPoolView;
pub use schema::{GroupKind, GroupSpec, Replication, Schema, SchemaError};
pub use sharded::ShardedIndex;
pub use types::*;

pub const PAGE: usize = 4096;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{path}: {source}")]
    Io { path: String, source: std::io::Error },
    #[error("{0}: {1}")]
    Os(&'static str, std::io::Error),
    #[error("config: {0}")]
    Config(String),
}

impl Error {
    pub fn io(path: &Path, source: std::io::Error) -> Self {
        Error::Io { path: path.display().to_string(), source }
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Page-aligned heap buffer for O_DIRECT staging.
pub struct AlignedBuf {
    ptr: *mut u8,
    layout: std::alloc::Layout,
}

unsafe impl Send for AlignedBuf {}

impl AlignedBuf {
    pub fn new(len: usize) -> Self {
        let layout = std::alloc::Layout::from_size_align(len.max(PAGE), PAGE).expect("layout");
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "allocation of {len} bytes failed");
        AlignedBuf { ptr, layout }
    }

    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.layout.size()) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.ptr, self.layout) };
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn reference_index_meets_the_contract() {
        crate::conformance::run_all(&|cfg| Box::new(crate::reference::ReferenceIndex::new(cfg)));
    }

    #[test]
    fn sharded_index_meets_the_contract() {
        crate::conformance::run_all(&|cfg| Box::new(crate::sharded::ShardedIndex::new(cfg)));
    }
}
