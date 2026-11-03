//! Node-level host pool: one shared-memory region of fixed slots.
//!
//! The region is a set of memfds (segments) mapped back to back, so it
//! disappears with the last process that holds it instead of leaking a file
//! under /dev/shm. The kernel serialises page-cache inserts per shmem file,
//! which caps allocating one large file at a few GiB/s; separate segments let
//! threads allocate the pool in parallel. Replica workers receive the fds over
//! the control socket and map them the same way; they register their own
//! mapping with CUDA and NIXL. The daemon keeps the only allocator.

use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::{Error, Result, PAGE};

/// Transparent huge page size on x86-64.
const HUGE: usize = 2 << 20;
/// Most segments one pool is split into; one SCM_RIGHTS message carries all fds.
pub const MAX_SEGMENTS: usize = 64;
/// Smallest segment worth a file of its own.
const MIN_SEGMENT_BYTES: usize = 1 << 30;
/// Slots per segment are a multiple of this, so every segment starts on a
/// huge page boundary (512 page-aligned slots span whole 2 MiB pages).
const SEGMENT_SLOT_ALIGN: u32 = (HUGE / PAGE) as u32;

pub struct HostPool {
    fds: Vec<OwnedFd>,
    base: *mut u8,
    slot_bytes: usize,
    nslots: u32,
    segment_slots: u32,
}

unsafe impl Send for HostPool {}
unsafe impl Sync for HostPool {}

/// Slots per segment the daemon uses for a pool of this geometry.
pub fn segment_slots(slot_bytes: usize, nslots: u32) -> u32 {
    let total = slot_bytes.saturating_mul(nslots as usize);
    let segments = (total / MIN_SEGMENT_BYTES).clamp(1, MAX_SEGMENTS) as u32;
    nslots.div_ceil(segments).next_multiple_of(SEGMENT_SLOT_ALIGN).min(nslots).max(1)
}

/// (byte offset, byte length) of every segment.
fn segments(slot_bytes: usize, nslots: u32, segment_slots: u32) -> Vec<(usize, usize)> {
    (0..nslots).step_by(segment_slots as usize).map(|first| (first as usize * slot_bytes, (segment_slots.min(nslots - first)) as usize * slot_bytes)).collect()
}

impl HostPool {
    /// Creates a pool of `nslots * slot_bytes` bytes. The mapping is 2 MiB
    /// aligned and advised for transparent huge pages, so where the kernel
    /// allows huge shmem pages the pool (and every process that maps it, pins
    /// it for CUDA or registers it for RDMA) works with 512x fewer pages.
    ///
    /// Memory is allocated on first touch unless `prefault_threads` is given;
    /// then every page is touched up front (see `prefault`).
    pub fn create(name: &str, slot_bytes: usize, nslots: u32, prefault_threads: Option<usize>) -> Result<Self> {
        Self::create_segmented(name, slot_bytes, nslots, segment_slots(slot_bytes, nslots), prefault_threads)
    }

    /// `create` with an explicit segment size (a multiple of 512 slots, or
    /// the whole pool).
    pub fn create_segmented(name: &str, slot_bytes: usize, nslots: u32, segment_slots: u32, prefault_threads: Option<usize>) -> Result<Self> {
        let size = pool_size(slot_bytes, nslots)?;
        if segment_slots == 0 || (segment_slots < nslots && segment_slots % SEGMENT_SLOT_ALIGN != 0) {
            return Err(Error::Config("host pool segments must be whole huge pages".into()));
        }
        let layout = segments(slot_bytes, nslots, segment_slots);
        let cname = std::ffi::CString::new(name).map_err(|e| Error::Config(e.to_string()))?;
        let mut fds = Vec::with_capacity(layout.len());
        for &(_, len) in &layout {
            let raw = unsafe { libc::memfd_create(cname.as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING) };
            if raw < 0 {
                return Err(Error::Os("memfd_create", std::io::Error::last_os_error()));
            }
            let fd = unsafe { OwnedFd::from_raw_fd(raw) };
            if unsafe { libc::ftruncate(raw, len as libc::off_t) } != 0 {
                return Err(Error::Os("size host pool", std::io::Error::last_os_error()));
            }
            // Every replica gets writable fds; resizing one would invalidate all mappings.
            let seals = libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;
            if unsafe { libc::fcntl(raw, libc::F_ADD_SEALS, seals) } < 0 {
                return Err(Error::Os("seal host pool size", std::io::Error::last_os_error()));
            }
            fds.push(fd);
        }
        let base = map(&fds, &layout, size, false)?;
        let pool = HostPool { fds, base, slot_bytes, nslots, segment_slots };
        if let Some(threads) = prefault_threads {
            pool.prefault(threads);
        }
        Ok(pool)
    }

    /// Maps a pool created by another process from its segment fds.
    pub fn attach(fds: Vec<OwnedFd>, slot_bytes: usize, nslots: u32, segment_slots: u32) -> Result<Self> {
        let size = pool_size(slot_bytes, nslots)?;
        if segment_slots == 0 {
            return Err(Error::Config("host pool segments must hold at least one slot".into()));
        }
        let layout = segments(slot_bytes, nslots, segment_slots);
        if layout.len() != fds.len() || fds.len() > MAX_SEGMENTS {
            return Err(Error::Config(format!("host pool has {} segment fds, its geometry needs {}", fds.len(), layout.len())));
        }
        for (fd, &(_, len)) in fds.iter().zip(&layout) {
            let mut stat: libc::stat = unsafe { std::mem::zeroed() };
            if unsafe { libc::fstat(fd.as_raw_fd(), &mut stat) } != 0 {
                return Err(Error::Os("stat host pool", std::io::Error::last_os_error()));
            }
            let seals = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_GET_SEALS) };
            let required = libc::F_SEAL_GROW | libc::F_SEAL_SHRINK;
            if stat.st_size != len as libc::off_t || seals < 0 || seals & required != required {
                return Err(Error::Config("host pool segments must match size-sealed memfds".into()));
            }
        }
        let base = map(&fds, &layout, size, true)?;
        Ok(HostPool { fds, base, slot_bytes, nslots, segment_slots })
    }

    /// Allocates every page now, one segment per thread at a time, so the
    /// per-file insert lock never has more than one writer.
    pub fn prefault(&self, threads: usize) {
        let layout = segments(self.slot_bytes, self.nslots, self.segment_slots);
        let next = AtomicUsize::new(0);
        let addr = self.base as usize;
        std::thread::scope(|s| {
            for _ in 0..threads.clamp(1, layout.len()) {
                s.spawn(|| {
                    while let Some(&(off, len)) = layout.get(next.fetch_add(1, Ordering::Relaxed)) {
                        for page in (off..off + len).step_by(PAGE) {
                            // Writing (not reading) allocates the page; the
                            // read keeps any data a worker already wrote.
                            unsafe {
                                let p = (addr + page) as *mut u8;
                                std::ptr::write_volatile(p, std::ptr::read_volatile(p));
                            }
                        }
                    }
                });
            }
        });
    }

    /// Segment fds in mapping order.
    pub fn fds(&self) -> Vec<RawFd> {
        self.fds.iter().map(AsRawFd::as_raw_fd).collect()
    }

    pub fn segment_slots(&self) -> u32 {
        self.segment_slots
    }

    pub fn base(&self) -> *mut u8 {
        self.base
    }

    pub fn len(&self) -> usize {
        self.slot_bytes * self.nslots as usize
    }

    pub fn is_empty(&self) -> bool {
        self.nslots == 0
    }

    pub fn nslots(&self) -> u32 {
        self.nslots
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub fn slot_ptr(&self, slot: u32) -> *mut u8 {
        assert!(slot < self.nslots, "host slot {slot} out of range");
        unsafe { self.base.add(slot as usize * self.slot_bytes) }
    }

    /// The whole slot as a byte slice. The caller must make sure nobody is
    /// writing the slot concurrently.
    ///
    /// # Safety
    /// No concurrent writer may hold the same slot.
    pub unsafe fn slot(&self, slot: u32) -> &[u8] {
        std::slice::from_raw_parts(self.slot_ptr(slot), self.slot_bytes)
    }

    /// # Safety
    /// The caller must own the slot exclusively.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slot_mut(&self, slot: u32) -> &mut [u8] {
        std::slice::from_raw_parts_mut(self.slot_ptr(slot), self.slot_bytes)
    }
}

fn pool_size(slot_bytes: usize, nslots: u32) -> Result<usize> {
    let size = slot_bytes.checked_mul(nslots as usize);
    if slot_bytes == 0 || slot_bytes % PAGE != 0 || nslots == 0 || size.is_none_or(|n| n > isize::MAX as usize - HUGE) {
        return Err(Error::Config("host pool needs nonzero page-aligned slots and a size within isize::MAX".into()));
    }
    Ok(size.unwrap())
}

impl Drop for HostPool {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.base as *mut libc::c_void, self.len()) };
    }
}

/// Maps the segments back to back at a 2 MiB aligned address (huge pages can
/// only be mapped at aligned addresses) and advises the kernel to back them
/// with huge pages. The advice is a no-op where shmem huge pages are disabled.
fn map(fds: &[OwnedFd], layout: &[(usize, usize)], size: usize, populate: bool) -> Result<*mut u8> {
    // Reserve size + 2 MiB of address space, then place the pool at the first
    // aligned address inside it and give back the unused ends.
    let span = size + HUGE;
    let reserve = unsafe { libc::mmap(std::ptr::null_mut(), span, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0) };
    if reserve == libc::MAP_FAILED {
        return Err(Error::Os("reserve host pool address space", std::io::Error::last_os_error()));
    }
    let start = reserve as usize;
    let aligned = start.div_ceil(HUGE) * HUGE;
    let flags = libc::MAP_SHARED | libc::MAP_FIXED | if populate { libc::MAP_POPULATE } else { 0 };
    for (fd, &(off, len)) in fds.iter().zip(layout) {
        let want = (aligned + off) as *mut libc::c_void;
        let p = unsafe { libc::mmap(want, len, libc::PROT_READ | libc::PROT_WRITE, flags, fd.as_raw_fd(), 0) };
        if p != want {
            let err = std::io::Error::last_os_error();
            unsafe { libc::munmap(reserve, span) };
            return Err(Error::Os("mmap host pool", err));
        }
    }
    unsafe {
        if aligned > start {
            libc::munmap(reserve, aligned - start);
        }
        let tail = aligned + size;
        if start + span > tail {
            libc::munmap(tail as *mut libc::c_void, start + span - tail);
        }
        libc::madvise(aligned as *mut libc::c_void, size, libc::MADV_HUGEPAGE);
    }
    Ok(aligned as *mut u8)
}

/// The kernel's policy for huge pages in shmem (the bracketed value of
/// /sys/kernel/mm/transparent_hugepage/shmem_enabled), if readable.
pub fn shmem_huge_policy() -> Option<String> {
    let s = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/shmem_enabled").ok()?;
    let start = s.find('[')? + 1;
    let end = s[start..].find(']')? + start;
    Some(s[start..end].to_string())
}

/// Bytes of shmem this process currently maps with huge pages.
pub fn shmem_huge_mapped_bytes() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/smaps_rollup").ok()?;
    let line = s.lines().find(|l| l.starts_with("ShmemPmdMapped:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clone_fds(pool: &HostPool) -> Vec<OwnedFd> {
        pool.fds.iter().map(|f| f.try_clone().unwrap()).collect()
    }

    #[test]
    fn attached_pool_cannot_be_resized_and_validates_its_geometry() {
        let pool = HostPool::create("sealed-test", PAGE, 2, Some(2)).unwrap();
        let fd = pool.fds()[0];
        assert_eq!(unsafe { libc::ftruncate(fd, PAGE as libc::off_t) }, -1);
        assert_eq!(std::io::Error::last_os_error().raw_os_error(), Some(libc::EPERM));
        assert_eq!(unsafe { libc::ftruncate(fd, (PAGE * 3) as libc::off_t) }, -1);
        assert!(HostPool::attach(clone_fds(&pool), PAGE, 3, pool.segment_slots()).is_err());
        assert!(HostPool::attach(clone_fds(&pool), PAGE, 2, 1).is_err(), "segment count must match");
        assert!(HostPool::attach(clone_fds(&pool), PAGE, 2, 0).is_err());
        let attached = HostPool::attach(clone_fds(&pool), PAGE, 2, pool.segment_slots()).unwrap();
        unsafe { attached.slot_mut(0)[0] = 17 };
        assert_eq!(unsafe { pool.slot(0)[0] }, 17);
        assert!(HostPool::create("zero", 0, 1, Some(1)).is_err());
        assert!(HostPool::create("overflow", usize::MAX - PAGE + 1, 2, Some(1)).is_err());
        let unsealed = tempfile::tempfile().unwrap();
        unsealed.set_len(PAGE as u64).unwrap();
        assert!(HostPool::attach(vec![unsealed.into()], PAGE, 1, 1).is_err());
    }

    #[test]
    fn segments_tile_the_pool_on_huge_page_boundaries() {
        for (slot_bytes, nslots) in [(118_784usize, 8_677_000u32), (118_784, 9_000), (PAGE, 1), (PAGE, 70_000_000)] {
            let per = segment_slots(slot_bytes, nslots);
            let layout = segments(slot_bytes, nslots, per);
            assert!(!layout.is_empty() && layout.len() <= MAX_SEGMENTS);
            assert_eq!(layout.iter().map(|s| s.1).sum::<usize>(), slot_bytes * nslots as usize);
            assert!(layout.iter().all(|&(off, _)| off % HUGE == 0));
            assert!(layout.windows(2).all(|w| w[0].0 + w[0].1 == w[1].0));
        }
        // About 1 TB splits into the most segments, each well over 1 GiB.
        assert_eq!(segments(118_784, 8_677_000, segment_slots(118_784, 8_677_000)).len(), MAX_SEGMENTS);
    }

    #[test]
    fn a_multi_segment_pool_is_one_contiguous_region() {
        let (slot_bytes, nslots) = (PAGE, 1025);
        assert!(HostPool::create_segmented("unaligned", slot_bytes, nslots, 100, None).is_err());
        let pool = HostPool::create_segmented("segments", slot_bytes, nslots, 512, None).unwrap();
        assert_eq!(pool.fds().len(), 3, "512 + 512 + 1 slots");
        let attached = HostPool::attach(clone_fds(&pool), slot_bytes, nslots, pool.segment_slots()).unwrap();
        for slot in [0, 511, 512, 1024] {
            unsafe { attached.slot_mut(slot)[slot_bytes - 1] = (slot % 251) as u8 + 1 };
        }
        pool.prefault(4);
        for slot in [0, 511, 512, 1024] {
            assert_eq!(unsafe { pool.slot(slot)[slot_bytes - 1] }, (slot % 251) as u8 + 1, "prefault keeps data already written");
        }
    }
}
