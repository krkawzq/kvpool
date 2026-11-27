//! Worker-side mapping of the daemon's host pool.

use std::os::fd::OwnedFd;
use std::sync::Arc;

use kvpool_core::{HostPoolView, PoolEpoch};
use kvpool_proto::hello::PoolInfo;

use crate::SdkError;

/// The host pool of one daemon epoch, mapped shared and read-write. Cheap to
/// clone; the mapping is removed when the last clone and the last
/// [`HostPoolView`] taken from it are dropped, so in-flight transfers of an
/// old epoch never touch unmapped memory.
#[derive(Clone)]
pub struct PoolHandle {
    _inner: Arc<()>,
}

impl PoolHandle {
    /// Maps every segment of `info` from the descriptors received with the
    /// hello reply (`fds[segment.fd_index]`).
    pub fn attach(info: &PoolInfo, fds: Vec<OwnedFd>) -> Result<Self, SdkError> {
        let _ = (info, fds);
        todo!("package E")
    }

    pub fn epoch(&self) -> PoolEpoch {
        todo!("package E")
    }

    pub fn info(&self) -> &PoolInfo {
        todo!("package E")
    }

    /// Addresses of the mapping, for the transfer engine. The view keeps the
    /// mapping alive.
    pub fn view(&self) -> HostPoolView {
        todo!("package E")
    }
}
