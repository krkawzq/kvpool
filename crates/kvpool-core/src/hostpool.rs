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
        let size = pool_size(slot_bytes, nslots)?;
        let cname = std::ffi::CString::new(name).map_err(|e| Error::Config(e.to_string()))?;
        let raw = unsafe { libc::memfd_create(cname.as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING) };
        if raw < 0 {
            return Err(Error::Os("memfd_create", std::io::Error::last_os_error()));
        }
        let fd = unsafe { OwnedFd::from_raw_fd(raw) };
        if unsafe { libc::ftruncate(raw, size as libc::off_t) } != 0 {
            return Err(Error::Os("size host pool", std::io::Error::last_os_error()));
        }
        // Every replica gets a writable fd; resizing it would invalidate all mappings.
        let seals = libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;
        if unsafe { libc::fcntl(raw, libc::F_ADD_SEALS, seals) } < 0 {
            return Err(Error::Os("seal host pool size", std::io::Error::last_os_error()));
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
        let size = pool_size(slot_bytes, nslots)?;
        let mut stat: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstat(fd.as_raw_fd(), &mut stat) } != 0 {
            return Err(Error::Os("stat host pool", std::io::Error::last_os_error()));
        }
        let seals = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_GET_SEALS) };
        let required = libc::F_SEAL_GROW | libc::F_SEAL_SHRINK;
        if stat.st_size != size as libc::off_t || seals < 0 || seals & required != required {
            return Err(Error::Config("host pool size must match a size-sealed memfd".into()));
        }
        let base = map(fd.as_raw_fd(), size, true)?;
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

fn pool_size(slot_bytes: usize, nslots: u32) -> Result<usize> {
    let size = slot_bytes.checked_mul(nslots as usize);
    if slot_bytes == 0 || slot_bytes % PAGE != 0 || nslots == 0 || size.is_none_or(|n| n > isize::MAX as usize) {
        return Err(Error::Config("host pool needs nonzero page-aligned slots and a size within isize::MAX".into()));
    }
    Ok(size.unwrap())
}

impl Drop for HostPool {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.base as *mut libc::c_void, self.len()) };
    }
}

fn map(fd: RawFd, size: usize, populate: bool) -> Result<*mut u8> {
    let flags = libc::MAP_SHARED | if populate { libc::MAP_POPULATE } else { 0 };
    let p = unsafe { libc::mmap(std::ptr::null_mut(), size, libc::PROT_READ | libc::PROT_WRITE, flags, fd, 0) };
    if p == libc::MAP_FAILED {
        return Err(Error::Os("mmap host pool", std::io::Error::last_os_error()));
    }
    Ok(p as *mut u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attached_pool_cannot_be_resized_and_validates_its_geometry() {
        let pool = HostPool::create("sealed-test", PAGE, 2, 2).unwrap();
        assert_eq!(unsafe { libc::ftruncate(pool.fd(), PAGE as libc::off_t) }, -1);
        assert_eq!(std::io::Error::last_os_error().raw_os_error(), Some(libc::EPERM));
        assert_eq!(unsafe { libc::ftruncate(pool.fd(), (PAGE * 3) as libc::off_t) }, -1);
        assert!(HostPool::attach(pool.fd.try_clone().unwrap(), PAGE, 3).is_err());
        let attached = HostPool::attach(pool.fd.try_clone().unwrap(), PAGE, 2).unwrap();
        unsafe { attached.slot_mut(0)[0] = 17 };
        assert_eq!(unsafe { pool.slot(0)[0] }, 17);
        assert!(HostPool::create("zero", 0, 1, 1).is_err());
        assert!(HostPool::create("overflow", usize::MAX - PAGE + 1, 2, 1).is_err());
        let unsealed = tempfile::tempfile().unwrap();
        unsealed.set_len(PAGE as u64).unwrap();
        assert!(HostPool::attach(unsealed.into(), PAGE, 1).is_err());
    }
}
