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
}

impl SlotFile {
    /// Opens `path`, creating and zero-filling it when it is missing or has a
    /// different size. `rings` independent submission rings let that many
    /// threads drive the device at once.
    pub fn open(path: &Path, slot_bytes: usize, nslots: u32, rings: usize, queue_depth: usize) -> Result<Self> {
        if slot_bytes % PAGE != 0 {
            return Err(Error::Config(format!("slot size {slot_bytes} is not a multiple of {PAGE}")));
        }
        let size = slot_bytes as u64 * nslots as u64;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .custom_flags(libc::O_DIRECT)
            .open(path)
            .map_err(|e| Error::io(path, e))?;
        let current = file.metadata().map_err(|e| Error::io(path, e))?.len();
        if current != size {
            file.set_len(0).map_err(|e| Error::io(path, e))?;
            let rc = unsafe { libc::fallocate(file.as_raw_fd(), 0, 0, size as libc::off_t) };
            if rc != 0 {
                return Err(Error::io(path, std::io::Error::last_os_error()));
            }
            zero_fill(&file, path, size)?;
        }
        let mut rs = Vec::with_capacity(rings);
        for _ in 0..rings.max(1) {
            let ring = IoUring::new(queue_depth.next_power_of_two() as u32).map_err(|e| Error::io(path, e))?;
            rs.push(Mutex::new(ring));
        }
        Ok(SlotFile { file, path: path.to_path_buf(), slot_bytes, nslots, rings: rs, queue_depth })
    }

    pub fn nslots(&self) -> u32 {
        self.nslots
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

    pub fn read(&self, ring: usize, ios: &[SlotIo]) -> Result<()> {
        self.submit(ring, ios, false)
    }

    pub fn write(&self, ring: usize, ios: &[SlotIo]) -> Result<()> {
        self.submit(ring, ios, true)
    }

    /// Keeps up to `queue_depth` operations in flight until every entry of
    /// `ios` has completed. Short transfers and errors fail the whole batch.
    fn submit(&self, ring: usize, ios: &[SlotIo], write: bool) -> Result<()> {
        for io in ios {
            let aligned = io.len % PAGE == 0 && io.offset % PAGE == 0 && io.buf as usize % PAGE == 0;
            if io.slot >= self.nslots || io.offset + io.len > self.slot_bytes || !aligned {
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
            ring.submit_and_wait(1).map_err(|e| Error::io(&self.path, e))?;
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
