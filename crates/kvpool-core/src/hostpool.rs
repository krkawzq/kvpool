//! Node-level host pool: one shared-memory region of fixed slots.
//!
//! The region is a memfd, so it disappears with the last process that holds
//! it instead of leaking a file under /dev/shm. Replica workers receive the fd
//! over the control socket and map it themselves; they register their own
//! mapping with CUDA and NIXL. The daemon keeps the only allocator.

use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};

use crate::{Error, Result, PAGE};

pub struct HostPool {
    fd: OwnedFd,
    base: *mut u8,
    slot_bytes: usize,
    nslots: u32,
}

unsafe impl Send for HostPool {}
unsafe impl Sync for HostPool {}

impl HostPool {
    /// Creates `nslots * slot_bytes` bytes and faults every page in up front,
    /// using `threads` threads (tmpfs `fallocate` holds the inode lock, so it
    /// cannot be parallelised). The caller checks that the memory is
    /// available; touching beyond it would SIGBUS here, at startup, rather
    /// than under load.
    pub fn create(name: &str, slot_bytes: usize, nslots: u32, threads: usize) -> Result<Self> {
        if slot_bytes % PAGE != 0 {
            return Err(Error::Config(format!("slot size {slot_bytes} is not a multiple of {PAGE}")));
        }
        let size = slot_bytes * nslots as usize;
        let cname = std::ffi::CString::new(name).map_err(|e| Error::Config(e.to_string()))?;
        let raw = unsafe { libc::memfd_create(cname.as_ptr(), libc::MFD_CLOEXEC) };
        if raw < 0 {
            return Err(Error::Os("memfd_create", std::io::Error::last_os_error()));
        }
        let fd = unsafe { OwnedFd::from_raw_fd(raw) };
        if unsafe { libc::ftruncate(raw, size as libc::off_t) } != 0 {
            return Err(Error::Os("size host pool", std::io::Error::last_os_error()));
        }
        let base = map(raw, size, false)?;
        let per = size.div_ceil(threads.max(1)).div_ceil(PAGE) * PAGE;
        let addr = base as usize;
        std::thread::scope(|s| {
            for start in (0..size).step_by(per.max(PAGE)) {
                let end = (start + per).min(size);
                s.spawn(move || {
                    for off in (start..end).step_by(PAGE) {
                        // Writing (not reading) allocates the page.
                        unsafe { std::ptr::write_volatile((addr + off) as *mut u8, 0) };
                    }
                });
            }
        });
        Ok(HostPool { fd, base, slot_bytes, nslots })
    }

    /// Maps a pool created by another process from its fd.
    pub fn attach(fd: OwnedFd, slot_bytes: usize, nslots: u32) -> Result<Self> {
        let base = map(fd.as_raw_fd(), slot_bytes * nslots as usize, true)?;
        Ok(HostPool { fd, base, slot_bytes, nslots })
    }

    pub fn fd(&self) -> RawFd {
        self.fd.as_raw_fd()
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

impl Drop for HostPool {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.base as *mut libc::c_void, self.len()) };
    }
}

fn map(fd: RawFd, size: usize, populate: bool) -> Result<*mut u8> {
    let flags = libc::MAP_SHARED | if populate { libc::MAP_POPULATE } else { 0 };
    let p = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            size,
            libc::PROT_READ | libc::PROT_WRITE,
            flags,
            fd,
            0,
        )
    };
    if p == libc::MAP_FAILED {
        return Err(Error::Os("mmap host pool", std::io::Error::last_os_error()));
    }
    Ok(p as *mut u8)
}
