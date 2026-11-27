//! Worker-side mapping of the daemon's host pool.

use std::os::fd::{AsRawFd, OwnedFd};
use std::sync::{Arc, Mutex};

use kvpool_core::pool::{MappedClass, MappedSegment};
use kvpool_core::{HostPoolView, PoolEpoch};
use kvpool_proto::hello::PoolInfo;

use crate::SdkError;

/// Bytes one `munmap` call removes. Unmapping holds the process's mmap lock
/// (for writing while the range is detached, then for reading while its
/// pages are zapped); in steps of this size no other thread's `mmap`,
/// `munmap` or page fault waits long for it.
const UNMAP_STEP: usize = 1 << 30;

/// Every `mmap` of one epoch; unmapped when the last owner reference goes.
struct Mapping {
    regions: Vec<(usize, usize)>,
}

/// Unmaps `regions` in `UNMAP_STEP` pieces.
///
/// # Safety
///
/// Each region must be a live mapping of exactly that range, used by no one
/// and unmapped by no one else.
unsafe fn unmap(regions: &[(usize, usize)]) {
    for &(addr, len) in regions {
        let mut off = 0;
        while off < len {
            let step = UNMAP_STEP.min(len - off);
            // SAFETY: a piece of a region the caller hands over; page-aligned
            // since `UNMAP_STEP` is a multiple of the page size.
            unsafe { libc::munmap((addr + off) as *mut libc::c_void, step) };
            off += step;
        }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        let regions = std::mem::take(&mut self.regions);
        if regions.is_empty() {
            return;
        }
        // The last user may be a thread the engine cannot afford to stall
        // (the remapping caller, a copy thread): a large populated mapping
        // takes seconds to unmap. Inline only if no thread can be started.
        let held = Arc::new(Mutex::new(Some(regions)));
        let theirs = held.clone();
        let spawned = std::thread::Builder::new().name("kvpool-munmap".into()).spawn(move || {
            if let Some(r) = theirs.lock().unwrap_or_else(|e| e.into_inner()).take() {
                // SAFETY: regions of successful mmaps whose last owner is
                // gone; taken out once, so unmapped once.
                unsafe { unmap(&r) }
            }
        });
        if spawned.is_err() {
            if let Some(r) = held.lock().unwrap_or_else(|e| e.into_inner()).take() {
                // SAFETY: as above.
                unsafe { unmap(&r) }
            }
        }
    }
}

struct Inner {
    info: PoolInfo,
    view: HostPoolView,
}

/// The host pool of one daemon epoch, mapped shared and read-write. Cheap to
/// clone; the mapping is removed when the last clone and the last
/// [`HostPoolView`] taken from it are dropped, so in-flight transfers of an
/// old epoch never touch unmapped memory.
#[derive(Clone)]
pub struct PoolHandle {
    inner: Arc<Inner>,
}

impl std::fmt::Debug for PoolHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PoolHandle").field("epoch", &self.inner.info.epoch).finish_non_exhaustive()
    }
}

impl PoolHandle {
    /// Maps every segment of `info` from the descriptors received with the
    /// hello reply (`fds[segment.fd_index]`), with `MAP_POPULATE`.
    pub fn attach(info: &PoolInfo, fds: Vec<OwnedFd>) -> Result<Self, SdkError> {
        Self::attach_with(info, fds, true)
    }

    /// `populate`: build the page tables of the mapping up front
    /// (`MAP_POPULATE`), allocating any page not allocated yet. Takes time
    /// proportional to the pool size; spares the first transfers a page
    /// fault per page.
    pub fn attach_with(info: &PoolInfo, fds: Vec<OwnedFd>, populate: bool) -> Result<Self, SdkError> {
        let mut mapping = Mapping { regions: Vec::new() };
        let mut classes = Vec::with_capacity(info.classes.len());
        for class in &info.classes {
            if class.slot_bytes == 0 || class.data_bytes > class.slot_bytes {
                return Err(SdkError::Config(format!("slot class {}: invalid slot geometry", class.id)));
            }
            let mut segments = Vec::with_capacity(class.segments.len());
            let mut next = 0u32;
            let mut sorted = class.segments.clone();
            sorted.sort_by_key(|s| s.first_slot);
            for seg in &sorted {
                if seg.first_slot != next {
                    return Err(SdkError::Config(format!("slot class {}: segments do not cover the slots contiguously", class.id)));
                }
                next = seg.first_slot + seg.nslots;
                let fd = fds
                    .get(seg.fd_index as usize)
                    .ok_or_else(|| SdkError::Config(format!("slot class {}: segment descriptor {} missing", class.id, seg.fd_index)))?;
                let len = seg.nslots as usize * class.slot_bytes as usize;
                let mut st: libc::stat = unsafe { std::mem::zeroed() };
                // SAFETY: fstat on a descriptor we own, into a valid stat buffer.
                if unsafe { libc::fstat(fd.as_raw_fd(), &mut st) } != 0 {
                    return Err(std::io::Error::last_os_error().into());
                }
                if (st.st_size as u64) < len as u64 {
                    return Err(SdkError::Config(format!("slot class {}: segment of {} bytes is shorter than {len}", class.id, st.st_size)));
                }
                let base = if len == 0 {
                    0
                } else {
                    let flags = libc::MAP_SHARED | if populate { libc::MAP_POPULATE } else { 0 };
                    // SAFETY: maps `len` bytes of a descriptor at least that
                    // long; the result is checked and owned by `mapping`.
                    let p = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, flags, fd.as_raw_fd(), 0) };
                    if p == libc::MAP_FAILED {
                        return Err(std::io::Error::last_os_error().into());
                    }
                    mapping.regions.push((p as usize, len));
                    p as u64
                };
                segments.push(MappedSegment { numa: seg.numa, first_slot: seg.first_slot, nslots: seg.nslots, base_ptr: base, len: len as u64 });
            }
            if next != class.nslots {
                return Err(SdkError::Config(format!("slot class {}: segments cover {next} of {} slots", class.id, class.nslots)));
            }
            classes.push(MappedClass {
                id: class.id,
                slot_bytes: class.slot_bytes,
                data_bytes: class.data_bytes,
                nslots: class.nslots,
                groups: class.groups.clone(),
                segments,
            });
        }
        // The descriptors are not needed once mapped; the mapping keeps the
        // memfd pages alive.
        drop(fds);
        let view = HostPoolView { epoch: info.epoch, classes, owner: Some(Arc::new(mapping)) };
        Ok(PoolHandle { inner: Arc::new(Inner { info: info.clone(), view }) })
    }

    pub fn epoch(&self) -> PoolEpoch {
        self.inner.info.epoch
    }

    pub fn info(&self) -> &PoolInfo {
        &self.inner.info
    }

    /// Addresses of the mapping, for the transfer engine. The view keeps the
    /// mapping alive.
    pub fn view(&self) -> HostPoolView {
        self.inner.view.clone()
    }

    /// Address of the first data byte of `slot` of `group`'s class.
    pub fn slot_addr(&self, group: u32, slot: u32) -> Option<u64> {
        self.inner.view.class_of_group(group)?.slot_addr(slot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kvpool_core::pool::{SegmentInfo, SlotClass};
    use kvpool_core::ClassId;
    use std::os::fd::FromRawFd;

    pub(crate) fn memfd(len: u64) -> OwnedFd {
        // SAFETY: creates and sizes an anonymous memory file we own.
        unsafe {
            let fd = libc::memfd_create(c"kvpool-test".as_ptr(), libc::MFD_CLOEXEC);
            assert!(fd >= 0);
            assert_eq!(libc::ftruncate(fd, len as i64), 0);
            OwnedFd::from_raw_fd(fd)
        }
    }

    #[test]
    fn segments_map_and_outlive_the_handle_through_views() {
        let class = SlotClass {
            id: ClassId(0),
            slot_bytes: 8192,
            data_bytes: 4096,
            nslots: 5,
            groups: vec![8],
            segments: vec![
                SegmentInfo { numa: 1, first_slot: 3, nslots: 2, fd_index: 1 },
                SegmentInfo { numa: 0, first_slot: 0, nslots: 3, fd_index: 0 },
            ],
        };
        let info = PoolInfo { epoch: PoolEpoch(4), schema_fp: 1, header_bytes: 512, classes: vec![class] };
        let h = PoolHandle::attach(&info, vec![memfd(3 * 8192), memfd(2 * 8192)]).unwrap();
        assert_eq!(h.epoch(), PoolEpoch(4));
        let a = h.slot_addr(8, 4).unwrap();
        let view = h.view();
        drop(h);
        // SAFETY: the view keeps the mapping alive.
        unsafe { *(a as *mut u8) = 7 };
        assert_eq!(view.class_of_group(8).unwrap().slot_numa(4), Some(1));
        assert!(PoolHandle::attach(&info, vec![memfd(3 * 8192)]).is_err(), "missing descriptor");
        assert!(PoolHandle::attach(&info, vec![memfd(8192), memfd(2 * 8192)]).is_err(), "short segment");
    }
}
