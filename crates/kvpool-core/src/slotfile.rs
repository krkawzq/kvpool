//! Preallocated slot file on one local filesystem, read and written with
//! O_DIRECT through io_uring.
//!
//! One file per storage device holds `nslots` fixed-size slots. The file is
//! fully allocated and zero-filled once, so later writes only overwrite data
//! in place and never change the extent layout. There is no fsync: the store
//! is a cache, and recovery validates every slot header.

use std::fs::{File, OpenOptions};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

use io_uring::{opcode, types, IoUring};
use parking_lot::Mutex;

use crate::{Error, Result, PAGE};

/// One slot-sized transfer between the file and a caller-owned buffer.
/// `buf` must be page aligned and stay valid until the call returns.
#[derive(Clone, Copy, Debug)]
pub struct SlotIo {
    pub slot: u32,
    /// Byte offset inside the slot; a multiple of the page size.
    pub offset: usize,
    pub buf: *mut u8,
    /// A multiple of the page size; `offset + len` stays inside the slot.
    pub len: usize,
}

impl SlotIo {
    pub fn whole(slot: u32, buf: *mut u8, slot_bytes: usize) -> Self {
        SlotIo { slot, offset: 0, buf, len: slot_bytes }
    }
}

unsafe impl Send for SlotIo {}

pub struct SlotFile {
    file: File,
    path: PathBuf,
    slot_bytes: usize,
    nslots: u32,
    rings: Vec<Mutex<IoUring>>,
    queue_depth: usize,
    /// The file was created by this open, so it holds no blocks yet.
    created: bool,
}

impl SlotFile {
    /// Opens `path`, allocating it when it is empty and rejecting a different
    /// nonzero size. With `prezero` a new file is also written once with zeros, which
    /// spares later writes the conversion of unwritten extents; without it a
    /// new file is ready at once and unwritten slots read back as zeros.
    /// `rings` independent submission rings let that many threads drive the
    /// device at once.
    pub fn open(path: &Path, slot_bytes: usize, nslots: u32, rings: usize, queue_depth: usize, prezero: bool) -> Result<Self> {
        if slot_bytes == 0 || slot_bytes % PAGE != 0 || slot_bytes > i32::MAX as usize || nslots == 0 {
            return Err(Error::Config(format!("slot size {slot_bytes} is not a multiple of {PAGE}")));
        }
        let size = slot_bytes as u64 * nslots as u64;
        let depth = queue_depth.checked_next_power_of_two().filter(|&n| n > 0 && n <= 32768);
        if size > i64::MAX as u64 || depth.is_none() || queue_depth == 0 || rings == 0 {
            return Err(Error::Config("invalid slot file size, ring count or queue depth".into()));
        }
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .custom_flags(libc::O_DIRECT | libc::O_NOFOLLOW)
            .open(path)
            .map_err(|e| Error::io(path, e))?;
        // An independent open file description must never write this pool concurrently.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            return Err(Error::io(path, std::io::Error::last_os_error()));
        }
        let current = file.metadata().map_err(|e| Error::io(path, e))?.len();
        if current != 0 && current != size {
            return Err(Error::Config(format!("{} has size {current}, expected {size}; refusing to truncate it", path.display())));
        }
        if current == 0 {
            let rc = unsafe { libc::fallocate(file.as_raw_fd(), 0, 0, size as libc::off_t) };
            if rc != 0 {
                return Err(Error::io(path, std::io::Error::last_os_error()));
            }
            if prezero {
                zero_fill(&file, path, size)?;
            }
        }
        let mut rs = Vec::with_capacity(rings);
        for _ in 0..rings.max(1) {
            let ring = IoUring::new(depth.unwrap() as u32).map_err(|e| Error::io(path, e))?;
            rs.push(Mutex::new(ring));
        }
        Ok(SlotFile { file, path: path.to_path_buf(), slot_bytes, nslots, rings: rs, queue_depth, created: current == 0 })
    }

    pub fn nslots(&self) -> u32 {
        self.nslots
    }

    /// Whether this open created the file; a new file has nothing to recover.
    pub fn created(&self) -> bool {
        self.created
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn rings(&self) -> usize {
        self.rings.len()
    }

    /// # Safety
    /// Every buffer must be writable and exclusively owned until this call returns.
    pub unsafe fn read(&self, ring: usize, ios: &[SlotIo]) -> Result<()> {
        self.submit(ring, ios, false)
    }

    /// # Safety
    /// Every buffer must remain readable and immutable until this call returns.
    pub unsafe fn write(&self, ring: usize, ios: &[SlotIo]) -> Result<()> {
        self.submit(ring, ios, true)
    }

    /// Keeps up to `queue_depth` operations in flight until every entry of
    /// `ios` has completed. Short transfers and errors fail the whole batch.
    fn submit(&self, ring: usize, ios: &[SlotIo], write: bool) -> Result<()> {
        for io in ios {
            let aligned = io.len % PAGE == 0 && io.offset % PAGE == 0 && io.buf as usize % PAGE == 0;
            if io.slot >= self.nslots || io.len == 0 || io.buf.is_null() || io.offset.checked_add(io.len).is_none_or(|end| end > self.slot_bytes) || !aligned {
                return Err(Error::Config(format!("bad slot io {io:?} on {}", self.path.display())));
            }
        }
        let mut ring = self.rings[ring % self.rings.len()].lock();
        let fd = types::Fd(self.file.as_raw_fd());
        let mut next = 0;
        let mut inflight = 0;
        let mut first_err: Option<Error> = None;
        while next < ios.len() || inflight > 0 {
            while next < ios.len() && inflight < self.queue_depth {
                let io = ios[next];
                let off = io.slot as u64 * self.slot_bytes as u64 + io.offset as u64;
                let entry = if write {
                    opcode::Write::new(fd, io.buf, io.len as u32).offset(off).build()
                } else {
                    opcode::Read::new(fd, io.buf, io.len as u32).offset(off).build()
                }
                .user_data(next as u64);
                // The queue has `queue_depth` entries and at most that many are in flight.
                unsafe { ring.submission().push(&entry).expect("submission queue full") };
                next += 1;
                inflight += 1;
            }
            if let Err(e) = ring.submit_and_wait(1) {
                if e.kind() != std::io::ErrorKind::Interrupted && e.raw_os_error() != Some(libc::EBUSY) {
                    // Returning would let callers reuse buffers still owned by the kernel.
                    // A failed ring cannot prove quiescence, so fail closed instead.
                    eprintln!("fatal io_uring submission error on {} with outstanding I/O: {e}", self.path.display());
                    std::process::abort();
                }
            }
            for cqe in ring.completion() {
                inflight -= 1;
                let io = ios[cqe.user_data() as usize];
                if cqe.result() != io.len as i32 && first_err.is_none() {
                    let what = if cqe.result() < 0 {
                        std::io::Error::from_raw_os_error(-cqe.result())
                    } else {
                        std::io::Error::other(format!("short transfer {} of {}", cqe.result(), io.len))
                    };
                    first_err = Some(Error::io(&self.path, what));
                }
            }
        }
        first_err.map_or(Ok(()), Err)
    }
}

fn zero_fill(file: &File, path: &Path, size: u64) -> Result<()> {
    let chunk = 8usize << 20;
    let buf = crate::AlignedBuf::new(chunk);
    let mut off = 0u64;
    while off < size {
        let n = chunk.min((size - off) as usize);
        let rc = unsafe { libc::pwrite(file.as_raw_fd(), buf.as_ptr() as *const libc::c_void, n, off as libc::off_t) };
        if rc != n as isize {
            return Err(Error::io(path, std::io::Error::last_os_error()));
        }
        off += n as u64;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AlignedBuf;

    #[test]
    fn refuses_concurrent_owners_and_size_changes_without_losing_data() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("slots.bin");
        let file = SlotFile::open(&path, PAGE, 4, 1, 2, false).unwrap();
        let mut buf = AlignedBuf::new(PAGE);
        buf.as_mut_slice().fill(0x5a);
        unsafe { file.write(0, &[SlotIo::whole(0, buf.as_ptr(), PAGE)]) }.unwrap();
        assert!(SlotFile::open(&path, PAGE, 4, 1, 2, false).is_err());
        drop(file);
        assert!(SlotFile::open(&path, PAGE, 8, 1, 2, false).is_err());
        assert_eq!(std::fs::metadata(&path).unwrap().len(), (4 * PAGE) as u64);
        let file = SlotFile::open(&path, PAGE, 4, 1, 2, false).unwrap();
        buf.as_mut_slice().fill(0);
        unsafe { file.read(0, &[SlotIo::whole(0, buf.as_ptr(), PAGE)]) }.unwrap();
        assert!(buf.as_slice().iter().all(|&b| b == 0x5a));
    }

    #[test]
    fn drains_failed_batches_before_reusing_the_ring() {
        let dir = tempfile::tempdir().unwrap();
        let file = SlotFile::open(&dir.path().join("slots.bin"), PAGE, 4, 1, 2, false).unwrap();
        let mut buf = AlignedBuf::new(4 * PAGE);
        buf.as_mut_slice().fill(0x37);
        let ios: Vec<_> = (0..4).map(|i| SlotIo::whole(i as u32, unsafe { buf.as_ptr().add(i * PAGE) }, PAGE)).collect();
        unsafe { file.write(0, &ios) }.unwrap();
        // Force an actual short direct read among successful requests.
        file.file.set_len((2 * PAGE) as u64).unwrap();
        assert!(unsafe { file.read(0, &ios) }.is_err());
        file.file.set_len((4 * PAGE) as u64).unwrap();
        unsafe { file.write(0, &ios) }.unwrap();
        buf.as_mut_slice().fill(0);
        unsafe { file.read(0, &ios) }.unwrap();
        assert!(buf.as_slice()[..2 * PAGE].iter().all(|&b| b == 0x37));
        for io in [SlotIo { offset: usize::MAX - PAGE + 1, ..ios[0] }, SlotIo { buf: std::ptr::null_mut(), ..ios[0] }] {
            assert!(unsafe { file.read(0, &[io]) }.is_err());
        }
        assert!(SlotFile::open(&dir.path().join("zero-depth.bin"), PAGE, 1, 1, 0, false).is_err());
    }
}
