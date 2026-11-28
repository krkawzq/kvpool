//! Disk tier (package C1): slot files with O_DIRECT + io_uring, read
//! priority without write starvation, recovery scan into
//! `BlockIndex::recover`, device-level fault isolation (an I/O error takes
//! only that device offline).
//!
//! A device is a directory with one preallocated slot file per slot class
//! (`slots-c<class>.bin`) and a description of what the file holds
//! (`slots-c<class>.meta`: format, schema fingerprint and geometry). At
//! startup a file whose description matches is scanned (the last page of
//! every slot carries the header) and its valid blocks are handed to the
//! index; a file with another fingerprint or geometry, or without a
//! description, is rebuilt empty. There is no fsync: the tier is a cache and
//! recovery validates every header (and, on first promotion, the data).
//!
//! Every device runs several rings, one thread each. Reads (promotions, on a
//! request's critical path) are served first, but after `read_burst`
//! consecutive reads a ring takes a queued write, so write-back always
//! progresses. Host memory is registered as io_uring fixed buffers once the
//! host pool is populated (for pools up to `fixed_buffer_max_bytes`);
//! transfers from or into it then skip per-I/O page pinning. The first I/O
//! error (or a failed startup scan) marks the device offline: queued and
//! later jobs on it fail at once, other devices are unaffected.

use std::fs::{File, OpenOptions};
use std::io::Write as _;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use anyhow::{ensure, Context, Result};
use crossbeam_channel::{never, select_biased, unbounded, Receiver, Sender};
use io_uring::{opcode, types, IoUring};
use kvpool_core::header::SlotHeader;
use kvpool_core::index::RecoveredBlock;
use kvpool_core::pool::LOCKED_SPAN;
use kvpool_core::{AlignedBuf, BlockKey, ClassId, PAGE};
use tracing::{info, warn};

use crate::config::{ClassPlan, DiskSpec, IoConfig};

const META_FORMAT: u32 = 2;
/// Linux 5.15 limits IORING_REGISTER_BUFFERS to this many iovecs.
pub(crate) const MAX_FIXED_REGIONS: usize = 16_384;

/// One transfer between a slot file and memory. `buf` is page aligned and
/// stays valid (and, for reads, exclusive) until the job completes.
#[derive(Clone, Copy, Debug)]
pub struct SlotIo {
    pub slot: u32,
    /// Byte offset inside the slot; a multiple of the page size.
    pub offset: usize,
    pub buf: *mut u8,
    /// A multiple of the page size.
    pub len: usize,
}

// SAFETY: a SlotIo is an address range handed to the kernel; ownership rules
// are the submitter's (see `Device::submit`).
unsafe impl Send for SlotIo {}

#[derive(Debug, Clone, thiserror::Error)]
pub enum IoError {
    #[error("device {0} is offline")]
    Offline(u8),
    #[error("device {dev}: {message}")]
    Failed { dev: u8, message: String },
    /// The device's ring failed with transfers of the job outstanding: the
    /// kernel may still read or write the job's buffers. The device is
    /// offline; memory the job read into must never be reused.
    #[error("device {dev}: {message} (transfers outstanding)")]
    Stuck { dev: u8, message: String },
    /// A malformed request (a caller bug); the device stays up.
    #[error("invalid slot I/O: {0}")]
    Invalid(String),
}

pub type Done = Box<dyn FnOnce(Result<(), IoError>) + Send>;

struct Job {
    class: usize,
    ios: Vec<SlotIo>,
    done: Done,
}

struct SlotFile {
    file: File,
    path: PathBuf,
    slot_bytes: usize,
    nslots: u32,
}

/// Host regions registered as fixed buffers, published once.
#[derive(Default)]
pub struct FixedRegions {
    regions: OnceLock<Vec<(usize, usize)>>,
}

impl FixedRegions {
    pub fn set(&self, regions: Vec<(usize, usize)>) {
        self.init(|| regions);
    }

    fn init(&self, regions: impl FnOnce() -> Vec<(usize, usize)>) {
        self.regions.get_or_init(|| {
            let mut regions = regions();
            if regions.len() > MAX_FIXED_REGIONS || regions.iter().any(|&(_, len)| len > LOCKED_SPAN) {
                warn!(regions = regions.len(), "host fixed buffers exceed registration limits; using plain I/O");
                return Vec::new();
            }
            regions.sort_unstable();
            regions
        });
    }

    fn find(regions: &[(usize, usize)], addr: usize, len: usize) -> Option<u16> {
        let i = regions.partition_point(|r| r.0 + r.1 <= addr);
        let r = regions.get(i)?;
        (addr >= r.0 && addr + len <= r.0 + r.1 && i <= u16::MAX as usize).then_some(i as u16)
    }
}

struct Core {
    dev: u8,
    dir: PathBuf,
    files: Vec<SlotFile>,
    up: AtomicBool,
    read_errors: AtomicU64,
    write_errors: AtomicU64,
    /// Test hook: the next `n` jobs fail as if the device returned EIO.
    inject: AtomicU32,
    inject_stuck: AtomicU32,
    queue_depth: usize,
}

pub struct Device {
    core: Arc<Core>,
    pub weight: u32,
    reads: Option<Sender<Job>>,
    writes: Option<Sender<Job>>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

/// What a startup scan found in one slot file.
pub struct Recovery {
    pub class: ClassId,
    pub dev: u8,
    pub blocks: Vec<RecoveredBlock>,
    pub generations: Vec<u32>,
    /// The file was created or rebuilt, so it held nothing.
    pub rebuilt: bool,
}

pub struct DiskSet {
    devices: Vec<Device>,
    fixed: Arc<FixedRegions>,
}

impl DiskSet {
    /// Opens (creating or rebuilding as needed) and scans every slot file.
    pub fn open(specs: &[DiskSpec], plans: &[ClassPlan], fingerprint: u64, io: &IoConfig) -> Result<(DiskSet, Vec<Recovery>)> {
        ensure!(specs.len() <= u8::MAX as usize, "at most 255 disks");
        let fixed = Arc::new(FixedRegions::default());
        let mut cores = Vec::new();
        let mut recoveries = Vec::new();
        for (dev, spec) in specs.iter().enumerate() {
            let dev = dev as u8;
            std::fs::create_dir_all(&spec.dir).with_context(|| format!("create {}", spec.dir.display()))?;
            let mut files = Vec::new();
            for (ci, p) in plans.iter().enumerate() {
                ensure!(p.id.0 as usize == ci, "slot classes must be numbered from 0");
                let (file, rebuilt) = open_slot_file(&spec.dir, p, p.disk_slots[dev as usize], fingerprint)?;
                recoveries.push((dev, ci, rebuilt));
                files.push(file);
            }
            cores.push(Arc::new(Core {
                dev,
                dir: spec.dir.clone(),
                files,
                up: AtomicBool::new(true),
                read_errors: AtomicU64::new(0),
                write_errors: AtomicU64::new(0),
                inject: AtomicU32::new(0),
                inject_stuck: AtomicU32::new(0),
                queue_depth: io.queue_depth,
            }));
        }
        let started = std::time::Instant::now();
        let scans: Vec<Result<Recovery>> = std::thread::scope(|s| {
            let handles: Vec<_> = recoveries
                .iter()
                .map(|&(dev, ci, rebuilt)| {
                    let core = &cores[dev as usize];
                    let plan = &plans[ci];
                    s.spawn(move || -> Result<Recovery> {
                        let f = &core.files[ci];
                        if rebuilt {
                            return Ok(Recovery { class: plan.id, dev, blocks: Vec::new(), generations: vec![0; f.nslots as usize], rebuilt });
                        }
                        match scan(f, fingerprint, plan.data_bytes as usize, io.rings_per_device, io.queue_depth) {
                            Ok((blocks, generations)) => Ok(Recovery { class: plan.id, dev, blocks, generations, rebuilt }),
                            Err(e) => {
                                // A device that cannot be read is taken offline; the others serve.
                                warn!(dev, error = %format!("{e:#}"), "slot file scan failed; device offline");
                                core.read_errors.fetch_add(1, Ordering::Relaxed);
                                core.up.store(false, Ordering::Release);
                                Ok(Recovery { class: plan.id, dev, blocks: Vec::new(), generations: vec![0; f.nslots as usize], rebuilt: true })
                            }
                        }
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("scan thread panicked")).collect()
        });
        let recoveries = scans.into_iter().collect::<Result<Vec<_>>>()?;
        let found: usize = recoveries.iter().map(|r| r.blocks.len()).sum();
        if !specs.is_empty() {
            info!(devices = specs.len(), blocks = found, secs = started.elapsed().as_secs_f64(), "slot files recovered");
        }
        let devices = cores.into_iter().zip(specs).map(|(core, spec)| Device::start(core, spec.weight, io, fixed.clone())).collect::<Result<_>>()?;
        Ok((DiskSet { devices, fixed }, recoveries))
    }

    pub fn len(&self) -> usize {
        self.devices.len()
    }

    pub fn is_empty(&self) -> bool {
        self.devices.is_empty()
    }

    pub fn device(&self, dev: u8) -> Option<&Device> {
        self.devices.get(dev as usize)
    }

    pub fn devices(&self) -> &[Device] {
        &self.devices
    }

    pub fn devices_up(&self) -> u32 {
        self.devices.iter().filter(|d| d.is_up()).count() as u32
    }

    /// Host memory to register as fixed buffers (once; later calls are
    /// ignored). Rings register it before their next job.
    pub fn set_fixed_regions(&self, regions: Vec<(usize, usize)>) {
        self.fixed.set(regions);
    }

    pub(crate) fn offer_fixed_regions(&self, regions: impl FnOnce() -> Vec<(usize, usize)>) {
        self.fixed.init(regions);
    }

    /// Whether a nonempty fixed-buffer layout was offered to the rings.
    pub fn fixed_regions_set(&self) -> bool {
        self.fixed.regions.get().is_some_and(|r| !r.is_empty())
    }
}

impl Device {
    fn start(core: Arc<Core>, weight: u32, io: &IoConfig, fixed: Arc<FixedRegions>) -> Result<Device> {
        let (reads, read_rx) = unbounded::<Job>();
        let (writes, write_rx) = unbounded::<Job>();
        let mut threads = Vec::new();
        for ring in 0..io.rings_per_device {
            let (c, r, w, f) = (core.clone(), read_rx.clone(), write_rx.clone(), fixed.clone());
            let (burst, fixed_on) = (io.read_burst, io.fixed_buffers);
            threads.push(std::thread::Builder::new().name(format!("io-d{}-r{ring}", core.dev)).spawn(move || serve(c, r, w, burst, fixed_on.then_some(f)))?);
        }
        Ok(Device { core, weight, reads: Some(reads), writes: Some(writes), threads })
    }

    pub fn dev(&self) -> u8 {
        self.core.dev
    }

    pub fn dir(&self) -> &Path {
        &self.core.dir
    }

    pub fn is_up(&self) -> bool {
        self.core.up.load(Ordering::Acquire)
    }

    pub fn errors(&self) -> (u64, u64) {
        (self.core.read_errors.load(Ordering::Relaxed), self.core.write_errors.load(Ordering::Relaxed))
    }

    /// Slots of `class` on this device.
    pub fn nslots(&self, class: ClassId) -> u32 {
        self.core.files.get(class.0 as usize).map_or(0, |f| f.nslots)
    }

    /// Makes the next `n` jobs fail like an I/O error (fault injection).
    pub fn inject_failures(&self, n: u32) {
        self.core.inject.store(n, Ordering::Release);
    }

    /// Makes the next `n` jobs fail like a ring that broke with them in
    /// flight (fault injection; no I/O is issued).
    pub fn inject_stuck(&self, n: u32) {
        self.core.inject_stuck.store(n, Ordering::Release);
    }

    /// Queues one job; `done` runs exactly once, on an I/O thread (or here
    /// when the device is offline).
    ///
    /// # Safety
    /// Every buffer must stay valid until `done` runs; read destinations must
    /// be exclusive and write sources immutable until then.
    pub unsafe fn submit(&self, class: ClassId, ios: Vec<SlotIo>, write: bool, done: Done) {
        if !self.is_up() {
            done(Err(IoError::Offline(self.core.dev)));
            return;
        }
        let tx = if write { &self.writes } else { &self.reads };
        if let Some(tx) = tx {
            if let Err(e) = tx.send(Job { class: class.0 as usize, ios, done }) {
                (e.into_inner().done)(Err(IoError::Offline(self.core.dev)));
            }
        }
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        self.reads.take();
        self.writes.take();
        // The last owner may be an I/O completion running on one of these
        // threads; that thread exits on its own once the queues close.
        let me = std::thread::current().id();
        for t in self.threads.drain(..) {
            if t.thread().id() != me {
                let _ = t.join();
            }
        }
    }
}

fn serve(core: Arc<Core>, mut reads: Receiver<Job>, mut writes: Receiver<Job>, read_burst: usize, fixed: Option<Arc<FixedRegions>>) {
    let mut ring = match IoUring::new(core.queue_depth.next_power_of_two() as u32) {
        Ok(r) => Some(r),
        Err(e) => {
            warn!(dev = core.dev, error = %e, "io_uring unavailable; using synchronous I/O");
            None
        }
    };
    // Index into `fixed` regions once registered on this ring.
    let mut registered: Option<Vec<(usize, usize)>> = None;
    let mut tried = false;
    let (mut reads_open, mut writes_open) = (true, true);
    let mut consecutive_reads = 0;
    while reads_open || writes_open {
        let pending_write = if consecutive_reads >= read_burst { writes.try_recv().ok() } else { None };
        let (job, write) = if let Some(job) = pending_write {
            (job, true)
        } else {
            select_biased! {
                recv(reads) -> j => match j {
                    Ok(j) => (j, false),
                    Err(_) => { reads_open = false; reads = never(); continue; }
                },
                recv(writes) -> j => match j {
                    Ok(j) => (j, true),
                    Err(_) => { writes_open = false; writes = never(); continue; }
                },
            }
        };
        consecutive_reads = if write { 0 } else { (consecutive_reads + 1).min(read_burst) };
        if !tried {
            if let (Some(r), Some(regions)) = (ring.as_ref(), fixed.as_ref().and_then(|f| f.regions.get())) {
                tried = true;
                if !regions.is_empty() {
                    let iov: Vec<libc::iovec> = regions.iter().map(|&(a, l)| libc::iovec { iov_base: a as *mut libc::c_void, iov_len: l }).collect();
                    // SAFETY: the regions are host pool mappings that outlive the rings.
                    match unsafe { r.submitter().register_buffers(&iov) } {
                        Ok(()) => registered = Some(regions.clone()),
                        Err(e) => warn!(dev = core.dev, error = %e, "fixed buffers not registered; using plain I/O"),
                    }
                }
            }
        }
        let res = if !core.up.load(Ordering::Acquire) {
            Err(IoError::Offline(core.dev))
        } else if core.inject.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1)).is_ok() {
            Err(IoError::Failed { dev: core.dev, message: "injected I/O error".into() })
        } else if core.inject_stuck.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1)).is_ok() {
            Err(IoError::Stuck { dev: core.dev, message: "injected ring failure".into() })
        } else {
            run_job(&core, ring.as_mut(), registered.as_deref(), &job, write)
        };
        if let Err(IoError::Failed { message, .. } | IoError::Stuck { message, .. }) = &res {
            let counter = if write { &core.write_errors } else { &core.read_errors };
            counter.fetch_add(1, Ordering::Relaxed);
            if core.up.swap(false, Ordering::AcqRel) {
                warn!(dev = core.dev, dir = %core.dir.display(), error = %message, "device offline after an I/O error");
            }
        }
        (job.done)(res);
    }
}

fn run_job(core: &Core, ring: Option<&mut IoUring>, fixed: Option<&[(usize, usize)]>, job: &Job, write: bool) -> Result<(), IoError> {
    let f = core.files.get(job.class).ok_or_else(|| IoError::Invalid(format!("no slot file for class {}", job.class)))?;
    for io in &job.ios {
        let aligned = io.len % PAGE == 0 && io.offset % PAGE == 0 && io.buf as usize % PAGE == 0;
        if io.slot >= f.nslots || io.len == 0 || io.buf.is_null() || io.offset + io.len > f.slot_bytes || !aligned {
            return Err(IoError::Invalid(format!("{io:?} on {}", f.path.display())));
        }
    }
    let r = match ring {
        Some(ring) => ring_io(ring, f, fixed, &job.ios, write, core.queue_depth),
        None => sync_io(f, &job.ios, write).map_err(RingError::Io),
    };
    r.map_err(|e| match e {
        RingError::Io(e) => IoError::Failed { dev: core.dev, message: format!("{}: {e}", f.path.display()) },
        RingError::Broken(e) => IoError::Stuck { dev: core.dev, message: format!("{}: {e}", f.path.display()) },
    })
}

enum RingError {
    /// Every operation completed; one of them failed.
    Io(std::io::Error),
    /// The ring itself failed with operations in flight.
    Broken(std::io::Error),
}

/// Keeps up to `depth` operations in flight until all of `ios` completed.
fn ring_io(ring: &mut IoUring, f: &SlotFile, fixed: Option<&[(usize, usize)]>, ios: &[SlotIo], write: bool, depth: usize) -> Result<(), RingError> {
    let fd = types::Fd(f.file.as_raw_fd());
    let (mut next, mut inflight) = (0, 0);
    let mut first_err = None;
    while next < ios.len() || inflight > 0 {
        while next < ios.len() && inflight < depth {
            let io = ios[next];
            let off = io.slot as u64 * f.slot_bytes as u64 + io.offset as u64;
            let idx = fixed.and_then(|r| FixedRegions::find(r, io.buf as usize, io.len));
            let entry = match (write, idx) {
                (true, Some(i)) => opcode::WriteFixed::new(fd, io.buf, io.len as u32, i).offset(off).build(),
                (true, None) => opcode::Write::new(fd, io.buf, io.len as u32).offset(off).build(),
                (false, Some(i)) => opcode::ReadFixed::new(fd, io.buf, io.len as u32, i).offset(off).build(),
                (false, None) => opcode::Read::new(fd, io.buf, io.len as u32).offset(off).build(),
            }
            .user_data(next as u64);
            // SAFETY: at most `depth` entries are in flight and the queue holds
            // at least that many; buffers outlive the call (caller contract).
            unsafe { ring.submission().push(&entry).expect("submission queue full") };
            next += 1;
            inflight += 1;
        }
        if let Err(e) = ring.submit_and_wait(1) {
            if e.kind() != std::io::ErrorKind::Interrupted && e.raw_os_error() != Some(libc::EBUSY) {
                // A broken ring cannot prove it is quiescent: the caller
                // must not reuse what the kernel may still write.
                return Err(RingError::Broken(e));
            }
        }
        for cqe in ring.completion() {
            inflight -= 1;
            let io = ios[cqe.user_data() as usize];
            if cqe.result() != io.len as i32 && first_err.is_none() {
                first_err = Some(if cqe.result() < 0 {
                    std::io::Error::from_raw_os_error(-cqe.result())
                } else {
                    std::io::Error::other(format!("short transfer {} of {}", cqe.result(), io.len))
                });
            }
        }
    }
    first_err.map_or(Ok(()), |e| Err(RingError::Io(e)))
}

fn sync_io(f: &SlotFile, ios: &[SlotIo], write: bool) -> std::io::Result<()> {
    for io in ios {
        let off = (io.slot as u64 * f.slot_bytes as u64 + io.offset as u64) as libc::off_t;
        // SAFETY: the buffer is valid for `len` bytes (caller contract).
        let n = unsafe {
            if write {
                libc::pwrite(f.file.as_raw_fd(), io.buf as *const libc::c_void, io.len, off)
            } else {
                libc::pread(f.file.as_raw_fd(), io.buf as *mut libc::c_void, io.len, off)
            }
        };
        if n < 0 {
            return Err(std::io::Error::last_os_error());
        }
        if n as usize != io.len {
            return Err(std::io::Error::other(format!("short transfer {n} of {}", io.len)));
        }
    }
    Ok(())
}

fn meta_text(p: &ClassPlan, nslots: u32, fingerprint: u64) -> String {
    format!("format={META_FORMAT}\nfingerprint={fingerprint:#018x}\nclass={}\nslot_bytes={}\ndata_bytes={}\nnslots={nslots}\n", p.id, p.slot_bytes, p.data_bytes)
}

/// Opens one class's slot file; returns it and whether it was (re)built.
fn open_slot_file(dir: &Path, p: &ClassPlan, nslots: u32, fingerprint: u64) -> Result<(SlotFile, bool)> {
    let path = dir.join(format!("slots-c{}.bin", p.id));
    let meta_path = dir.join(format!("slots-c{}.meta", p.id));
    let slot_bytes = p.slot_bytes as usize;
    let size = slot_bytes as u64 * nslots as u64;
    ensure!(slot_bytes % PAGE == 0 && nslots > 0, "invalid slot file geometry for {}", path.display());
    let open = |direct: bool| {
        let mut o = OpenOptions::new();
        o.read(true).write(true).create(true).truncate(false).mode(0o600);
        o.custom_flags(libc::O_NOFOLLOW | if direct { libc::O_DIRECT } else { 0 });
        o.open(&path)
    };
    let file = match open(true) {
        Ok(f) => f,
        Err(e) if e.raw_os_error() == Some(libc::EINVAL) => {
            warn!(path = %path.display(), "filesystem refuses O_DIRECT; using buffered I/O");
            open(false).with_context(|| format!("open {}", path.display()))?
        }
        Err(e) => return Err(e).with_context(|| format!("open {}", path.display())),
    };
    // Two daemons must never write the same slot file.
    // SAFETY: flock on a descriptor this function owns.
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return Err(std::io::Error::last_os_error()).with_context(|| format!("lock {} (another daemon uses it?)", path.display()));
    }
    let want = meta_text(p, nslots, fingerprint);
    let current = file.metadata().with_context(|| format!("stat {}", path.display()))?.len();
    let matches = std::fs::read_to_string(&meta_path).is_ok_and(|m| m == want) && current == size;
    if !matches {
        if current != 0 {
            info!(path = %path.display(), "slot file belongs to another schema or geometry; rebuilding it");
        }
        let _ = std::fs::remove_file(&meta_path);
        file.set_len(0).with_context(|| format!("truncate {}", path.display()))?;
        // SAFETY: fallocate on the owned descriptor.
        if unsafe { libc::fallocate(file.as_raw_fd(), 0, 0, size as libc::off_t) } != 0 {
            let e = std::io::Error::last_os_error();
            if e.raw_os_error() != Some(libc::EOPNOTSUPP) {
                return Err(e).with_context(|| format!("allocate {}", path.display()));
            }
            file.set_len(size).with_context(|| format!("size {}", path.display()))?;
        }
        let tmp = meta_path.with_extension("meta.tmp");
        let mut m = File::create(&tmp).with_context(|| format!("write {}", tmp.display()))?;
        m.write_all(want.as_bytes())?;
        m.sync_all()?;
        std::fs::rename(&tmp, &meta_path)?;
    }
    Ok((SlotFile { file, path, slot_bytes, nslots }, !matches))
}

/// Blocks found in part of a file and `(slot, generation)` of every header.
type ScanPart = (Vec<RecoveredBlock>, Vec<(u32, u32)>);

/// Reads the last page of every slot; returns the valid blocks and the
/// generation every slot must continue from.
fn scan(f: &SlotFile, fingerprint: u64, data_bytes: usize, threads: usize, depth: usize) -> Result<(Vec<RecoveredBlock>, Vec<u32>)> {
    const BATCH: usize = 1024;
    let n = f.nslots as usize;
    let per = n.div_ceil(threads.max(1)).max(1);
    let parts: Vec<Result<ScanPart>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..n.div_ceil(per))
            .map(|t| {
                let range = t * per..((t + 1) * per).min(n);
                s.spawn(move || -> Result<ScanPart> {
                    let mut ring = IoUring::new(depth.next_power_of_two() as u32).ok();
                    let buf = AlignedBuf::new(BATCH * PAGE);
                    let tail = f.slot_bytes - PAGE;
                    let (mut blocks, mut gens) = (Vec::new(), Vec::new());
                    for start in range.clone().step_by(BATCH) {
                        let end = (start + BATCH).min(range.end);
                        // SAFETY: disjoint pages of a buffer this thread owns.
                        let ios: Vec<SlotIo> = (start..end).map(|s| SlotIo { slot: s as u32, offset: tail, buf: unsafe { buf.as_ptr().add((s - start) * PAGE) }, len: PAGE }).collect();
                        let r = match ring.as_mut() {
                            Some(r) => ring_io(r, f, None, &ios, false, depth),
                            None => sync_io(f, &ios, false).map_err(RingError::Io),
                        };
                        match r {
                            Ok(()) => {}
                            Err(RingError::Io(e)) => return Err(anyhow::Error::from(e).context(format!("scan {}", f.path.display()))),
                            Err(RingError::Broken(e)) => {
                                // The kernel may still write the buffer, so it
                                // is never freed.
                                std::mem::forget(buf);
                                anyhow::bail!("scan {}: {e} (reads outstanding)", f.path.display());
                            }
                        }
                        for io in &ios {
                            // SAFETY: the read completed into this page.
                            let page = unsafe { std::slice::from_raw_parts(io.buf, PAGE) };
                            if let Some(h) = SlotHeader::decode(page, fingerprint) {
                                let valid = h.data_len as usize == data_bytes && h.crc.is_some() && h.key != BlockKey::NONE;
                                if valid {
                                    blocks.push(RecoveredBlock { slot: io.slot, generation: h.generation, key: h.key, parent: h.parent });
                                    gens.push((io.slot, h.generation));
                                } else {
                                    // Never hand out a generation a stale header still names.
                                    gens.push((io.slot, h.generation.wrapping_add(1)));
                                }
                            }
                        }
                    }
                    Ok((blocks, gens))
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("scan thread panicked")).collect()
    });
    let mut blocks = Vec::new();
    let mut generations = vec![0u32; n];
    for p in parts {
        let (b, g) = p?;
        for (slot, gen) in g {
            generations[slot as usize] = gen;
        }
        blocks.extend(b);
    }
    Ok((blocks, generations))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::config::IoConfig;
    use kvpool_core::header::slot_bytes_for;

    /// A directory on a filesystem that supports O_DIRECT (`KVPOOL_TEST_DIR`).
    pub(crate) fn scratch() -> tempfile::TempDir {
        match std::env::var_os("KVPOOL_TEST_DIR") {
            Some(d) => {
                std::fs::create_dir_all(&d).unwrap();
                tempfile::tempdir_in(d).unwrap()
            }
            None => tempfile::tempdir().unwrap(),
        }
    }

    pub(crate) fn io() -> IoConfig {
        IoConfig { rings_per_device: 2, queue_depth: 8, read_burst: 4, fixed_buffers: true, fixed_buffer_max_bytes: 1 << 30 }
    }

    fn plan(data: u64, disk_slots: u32) -> ClassPlan {
        ClassPlan { id: ClassId(0), data_bytes: data, slot_bytes: slot_bytes_for(data as usize) as u64, groups: vec![0], host: vec![], disk_slots: vec![disk_slots] }
    }

    fn write_block(d: &Device, slot: u32, key: u128, gen: u32, data: u64, fp: u64) {
        let sb = slot_bytes_for(data as usize);
        let mut buf = AlignedBuf::new(sb);
        buf.as_mut_slice()[..data as usize].fill(key as u8);
        crate::slot::seal(buf.as_mut_slice(), fp, BlockKey(key), BlockKey(key - 1), gen, data as usize);
        let (tx, rx) = crossbeam_channel::bounded(1);
        // SAFETY: the buffer outlives the wait below.
        unsafe { d.submit(ClassId(0), vec![SlotIo { slot, offset: 0, buf: buf.as_ptr(), len: sb }], true, Box::new(move |r| tx.send(r).unwrap())) };
        rx.recv().unwrap().unwrap();
    }

    #[test]
    fn recovery_restores_blocks_and_a_new_fingerprint_rebuilds() {
        let dir = scratch();
        let spec = vec![DiskSpec { dir: dir.path().join("d0"), bytes: 1 << 20, weight: 1 }];
        let p = vec![plan(5000, 16)];
        {
            let (set, rec) = DiskSet::open(&spec, &p, 0xaa, &io()).unwrap();
            assert!(rec[0].rebuilt && rec[0].blocks.is_empty());
            let d = set.device(0).unwrap();
            write_block(d, 3, 10, 7, 5000, 0xaa);
            write_block(d, 9, 11, 2, 5000, 0xaa);
            write_block(d, 5, 12, 4, 5000, 0xbb);
        }
        {
            let (_set, rec) = DiskSet::open(&spec, &p, 0xaa, &io()).unwrap();
            let r = &rec[0];
            assert!(!r.rebuilt);
            let mut got: Vec<_> = r.blocks.iter().map(|b| (b.slot, b.generation, b.key.0, b.parent.0)).collect();
            got.sort();
            assert_eq!(got, vec![(3, 7, 10, 9), (9, 2, 11, 10)], "a foreign fingerprint's slot is not a block");
            assert_eq!((r.generations[3], r.generations[9], r.generations[5], r.generations[0]), (7, 2, 0, 0));
        }
        let (_set, rec) = DiskSet::open(&spec, &p, 0xcc, &io()).unwrap();
        assert!(rec[0].rebuilt && rec[0].blocks.is_empty(), "another schema rebuilds the file");
        drop(_set);
        let (_set, rec) = DiskSet::open(&spec, &[plan(5000, 32)], 0xcc, &io()).unwrap();
        assert!(rec[0].rebuilt, "another geometry rebuilds the file");
        assert!(DiskSet::open(&spec, &[plan(5000, 32)], 0xcc, &io()).is_err(), "the file is locked by the open set");
    }

    #[test]
    fn an_io_error_takes_only_its_device_offline() {
        let dir = scratch();
        let spec = vec![
            DiskSpec { dir: dir.path().join("d0"), bytes: 1 << 20, weight: 1 },
            DiskSpec { dir: dir.path().join("d1"), bytes: 1 << 20, weight: 1 },
        ];
        let p = vec![ClassPlan { disk_slots: vec![8, 8], ..plan(3000, 8) }];
        let (set, _) = DiskSet::open(&spec, &p, 1, &io()).unwrap();
        set.device(0).unwrap().inject_failures(1);
        let buf = AlignedBuf::new(PAGE);
        let run = |dev: u8| {
            let (tx, rx) = crossbeam_channel::bounded(1);
            // SAFETY: the buffer outlives the wait.
            unsafe { set.device(dev).unwrap().submit(ClassId(0), vec![SlotIo { slot: 0, offset: 0, buf: buf.as_ptr(), len: PAGE }], false, Box::new(move |r| tx.send(r).unwrap())) };
            rx.recv().unwrap()
        };
        assert!(matches!(run(0), Err(IoError::Failed { dev: 0, .. })));
        assert!(!set.device(0).unwrap().is_up());
        assert_eq!(set.device(0).unwrap().errors(), (1, 0));
        assert!(matches!(run(0), Err(IoError::Offline(0))), "later jobs fail at once");
        assert!(run(1).is_ok(), "the other device keeps serving");
        assert_eq!(set.devices_up(), 1);
    }

    #[test]
    fn reads_go_first_but_a_queued_write_is_not_starved() {
        let dir = scratch();
        let p = plan(3000, 1);
        let (file, _) = open_slot_file(dir.path(), &p, 1, 1).unwrap();
        let core = Arc::new(Core {
            dev: 0,
            dir: dir.path().into(),
            files: vec![file],
            up: AtomicBool::new(true),
            read_errors: AtomicU64::new(0),
            write_errors: AtomicU64::new(0),
            inject: AtomicU32::new(0),
            inject_stuck: AtomicU32::new(0),
            queue_depth: 4,
        });
        let (reads, read_rx) = unbounded();
        let (writes, write_rx) = unbounded();
        let burst = 3;
        let bufs = AlignedBuf::new((2 * burst + 1) * PAGE);
        let (tx, rx) = unbounded();
        for i in 0..2 * burst {
            let tx = tx.clone();
            let io = SlotIo { slot: 0, offset: 0, buf: unsafe { bufs.as_ptr().add(i * PAGE) }, len: PAGE };
            reads.send(Job { class: 0, ios: vec![io], done: Box::new(move |r| tx.send((false, r.is_ok())).unwrap()) }).unwrap();
        }
        let wtx = tx.clone();
        let io = SlotIo { slot: 0, offset: 0, buf: unsafe { bufs.as_ptr().add(2 * burst * PAGE) }, len: PAGE };
        writes.send(Job { class: 0, ios: vec![io], done: Box::new(move |r| wtx.send((true, r.is_ok())).unwrap()) }).unwrap();
        drop((reads, writes, tx));
        serve(core, read_rx, write_rx, burst, None);
        let order: Vec<(bool, bool)> = rx.iter().collect();
        assert!(order.iter().all(|o| o.1));
        let at = order.iter().position(|o| o.0).unwrap();
        assert_eq!(at, burst, "the write runs after one read burst, before the remaining reads");
    }

    #[test]
    fn fixed_buffers_are_used_for_registered_memory() {
        let dir = scratch();
        let spec = vec![DiskSpec { dir: dir.path().join("d0"), bytes: 1 << 20, weight: 1 }];
        let p = vec![plan(6000, 8)];
        let (set, _) = DiskSet::open(&spec, &p, 1, &io()).unwrap();
        let mut region = AlignedBuf::new(4 * PAGE);
        region.as_mut_slice().fill(0x3c);
        set.set_fixed_regions(vec![(region.as_ptr() as usize, 4 * PAGE)]);
        let d = set.device(0).unwrap();
        let (tx, rx) = crossbeam_channel::bounded(4);
        for slot in 0..4u32 {
            let tx = tx.clone();
            // SAFETY: the region outlives the waits below.
            let io = SlotIo { slot, offset: 0, buf: region.as_ptr(), len: 2 * PAGE };
            unsafe { d.submit(ClassId(0), vec![io], true, Box::new(move |r| tx.send(r).unwrap())) };
        }
        for _ in 0..4 {
            rx.recv().unwrap().unwrap();
        }
        let back = AlignedBuf::new(2 * PAGE);
        let (tx, rx) = crossbeam_channel::bounded(1);
        unsafe { d.submit(ClassId(0), vec![SlotIo { slot: 3, offset: 0, buf: back.as_ptr(), len: 2 * PAGE }], false, Box::new(move |r| tx.send(r).unwrap())) };
        rx.recv().unwrap().unwrap();
        assert!(back.as_slice().iter().all(|&b| b == 0x3c));
        assert_eq!(FixedRegions::find(&[(4096, 8192)], 4096, 8192), Some(0));
        assert_eq!(FixedRegions::find(&[(4096, 8192)], 8192, 8192), None);
    }

    #[test]
    fn fixed_buffer_offer_respects_the_kernel_limit() {
        let at_limit = FixedRegions::default();
        at_limit.set((0..MAX_FIXED_REGIONS).map(|i| (i * PAGE, PAGE)).collect());
        assert_eq!(at_limit.regions.get().unwrap().len(), MAX_FIXED_REGIONS);
        let over_limit = FixedRegions::default();
        over_limit.set((0..=MAX_FIXED_REGIONS).map(|i| (i * PAGE, PAGE)).collect());
        assert!(over_limit.regions.get().unwrap().is_empty());
    }
}
