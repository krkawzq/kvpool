//! Background write prefault of the mapped host pool.
//!
//! A worker maps the daemon's memfd segments `MAP_SHARED | MAP_POPULATE`.
//! For a shared mapping the populate pass takes read faults only, so every
//! page-table entry starts read-only and the first store into each 4 KiB
//! page takes a write-protect fault: a store job's CPU copy then runs at
//! page-fault speed. This thread makes the entries writable ahead of the
//! stores without changing a byte of the pool:
//!
//! - `madvise(MADV_POPULATE_WRITE)` where the kernel has it (Linux 5.14+):
//!   it simulates a write fault per page and never writes data;
//! - otherwise one atomic read-modify-write per page that stores back the
//!   value it read (`lock or byte [p], 0` on x86-64, an `ldxrb`/`stxrb`
//!   pair on aarch64). The instruction needs write access, so the kernel
//!   handles it as a write fault and makes the entry writable.
//!
//! The pool is live shared memory: the daemon, RDMA NICs, other workers and
//! this engine's copy threads may write any byte at any time. An atomic RMW
//! is indivisible with respect to every other access in the coherence
//! domain, including other cores' plain and non-temporal stores and
//! (cache-coherent) DMA writes: another writer's store lands either before
//! it (and is read and written back unchanged) or after it (and overwrites
//! the same old value). Either way the final contents are what they would
//! be without the touch, so no write is lost. A plain load-then-store would
//! not be safe: a store landing between the two would be overwritten.
//!
//! The touch is inline assembly rather than `AtomicU8::fetch_or(0)`: LLVM
//! lowers an idempotent atomic RMW on x86 into a fenced plain load, which
//! takes a read fault only and leaves the entry read-only.
//!
//! The thread runs at nice 19 rather than `SCHED_IDLE`: a fault or madvise
//! holds the process's `mmap_lock` for reading, and a thread that may be
//! starved while holding it would stall every `mmap`/`munmap` (and, behind
//! the waiting writer, every page fault) of the worker. Nice 19 still gives
//! it a bounded share of a busy CPU.
//!
//! Pacing: chunks of `CHUNK` bytes, spaced to `bytes_per_sec` while no job
//! is in flight and to a sixteenth of it while jobs are, so the prefault
//! never competes with foreground transfers for CPU or the page-table
//! locks. Segments are visited round-robin, a chunk each, in address order,
//! so the low slots of every class (which allocators hand out first) are
//! ready first. Pages the copy threads already made writable are not
//! tracked: touching a writable page costs one cache-line RMW and no fault.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use kvpool_core::HostPoolView;

use crate::{PrefaultMethod, PrefaultStats};

/// Bytes per prefault step: one `madvise` call, or this many pages touched
/// between pacing decisions.
pub(crate) const CHUNK: u64 = 1 << 20;
/// `MADV_POPULATE_WRITE` (Linux 5.14+).
const MADV_POPULATE_WRITE: libc::c_int = 23;
/// Rate divisor while jobs are in flight.
const BUSY_DIVISOR: u64 = 16;
/// Pages touched between checks of the stop flag.
const STOP_CHECK_PAGES: u64 = 64;
/// How far pacing may fall behind before it stops catching up.
const MAX_LAG: Duration = Duration::from_millis(10);
/// Pace while jobs are in flight when the idle pace is unlimited.
const UNLIMITED_BUSY_RATE: u64 = (4 << 30) / BUSY_DIVISOR;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// `madvise` when the kernel supports it, else the touch.
    Auto,
    /// Always the touch (tests the fallback on kernels with the madvise).
    #[cfg_attr(not(test), allow(dead_code))]
    Touch,
}

#[derive(Clone)]
pub(crate) struct Pacing {
    /// Idle pace; 0: unlimited.
    pub bytes_per_sec: u64,
    pub mode: Mode,
    /// Whether foreground jobs are in flight.
    pub busy: Arc<dyn Fn() -> bool + Send + Sync>,
}

#[derive(Default)]
struct Progress {
    bytes_total: AtomicU64,
    view_bytes: AtomicU64,
    done_bytes: AtomicU64,
    method: AtomicU8,
    complete: AtomicBool,
}

fn method_code(m: PrefaultMethod) -> u8 {
    match m {
        PrefaultMethod::Off => 0,
        PrefaultMethod::Pending => 1,
        PrefaultMethod::Madvise => 2,
        PrefaultMethod::Touch => 3,
        PrefaultMethod::Failed => 4,
    }
}

fn method_of(c: u8) -> PrefaultMethod {
    match c {
        1 => PrefaultMethod::Pending,
        2 => PrefaultMethod::Madvise,
        3 => PrefaultMethod::Touch,
        4 => PrefaultMethod::Failed,
        _ => PrefaultMethod::Off,
    }
}

#[derive(Default)]
struct Stop {
    stopped: Mutex<bool>,
    cv: Condvar,
}

impl Stop {
    fn is_set(&self) -> bool {
        *self.stopped.lock().unwrap()
    }

    fn set(&self) {
        *self.stopped.lock().unwrap() = true;
        self.cv.notify_all();
    }

    /// Sleeps until `deadline` or the stop; true when stopped.
    fn sleep_until(&self, deadline: Instant) -> bool {
        let mut s = self.stopped.lock().unwrap();
        loop {
            if *s {
                return true;
            }
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            s = self.cv.wait_timeout(s, deadline - now).unwrap().0;
        }
    }
}

struct Run {
    stop: Arc<Stop>,
    handle: JoinHandle<()>,
}

/// The prefault of the engine's current pool view; one thread per view.
pub(crate) struct Prefault {
    pacing: Option<Pacing>,
    progress: Arc<Progress>,
    run: Mutex<Option<Run>>,
}

impl Prefault {
    /// `None`: disabled; `start` and `restart` do nothing.
    pub fn new(pacing: Option<Pacing>) -> Prefault {
        Prefault { pacing, progress: Arc::default(), run: Mutex::new(None) }
    }

    /// Stops the run of the previous view (waiting for its thread, which
    /// then no longer holds that view) and starts one over `view()`, read
    /// under the run lock so concurrent restarts end on the latest view.
    pub fn restart(&self, view: impl FnOnce() -> Arc<HostPoolView>) {
        let Some(pacing) = self.pacing.clone() else { return };
        let mut run = self.run.lock().unwrap();
        if let Some(old) = run.take() {
            old.stop.set();
            let _ = old.handle.join();
        }
        let view = view();
        let p = &self.progress;
        let total: u64 = view.classes.iter().flat_map(|c| &c.segments).filter(|s| s.base_ptr != 0).map(|s| s.len).sum();
        p.view_bytes.store(total, Ordering::Release);
        p.done_bytes.store(0, Ordering::Release);
        p.complete.store(false, Ordering::Release);
        p.method.store(method_code(PrefaultMethod::Pending), Ordering::Release);
        let stop = Arc::new(Stop::default());
        let (progress, st) = (self.progress.clone(), stop.clone());
        let spawned = std::thread::Builder::new().name("kvpool-prefault".into()).spawn(move || prefault(&view, &pacing, &progress, &st));
        match spawned {
            Ok(handle) => *run = Some(Run { stop, handle }),
            // The pool still works, with a write fault per first-stored page.
            Err(_) => p.method.store(method_code(PrefaultMethod::Failed), Ordering::Release),
        }
    }

    /// Stops the current run and waits for its thread.
    pub fn stop(&self) {
        if let Some(old) = self.run.lock().unwrap().take() {
            old.stop.set();
            let _ = old.handle.join();
        }
    }

    pub fn stats(&self) -> PrefaultStats {
        let p = &self.progress;
        PrefaultStats {
            method: method_of(p.method.load(Ordering::Acquire)),
            bytes_total: p.bytes_total.load(Ordering::Acquire),
            view_bytes: p.view_bytes.load(Ordering::Acquire),
            done_bytes: p.done_bytes.load(Ordering::Acquire),
            complete: p.complete.load(Ordering::Acquire),
        }
    }
}

impl Drop for Prefault {
    fn drop(&mut self) {
        self.stop();
    }
}

pub(crate) fn page_size() -> u64 {
    // SAFETY: sysconf has no preconditions.
    let p = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if p > 0 {
        p as u64
    } else {
        4096
    }
}

fn lower_priority() {
    // SAFETY: plain syscalls on the calling thread; raising one's own nice
    // value needs no privilege, and failure only leaves the default nice.
    unsafe {
        let tid = libc::syscall(libc::SYS_gettid) as libc::id_t;
        libc::setpriority(libc::PRIO_PROCESS, tid, 19);
    }
}

/// Makes the PTE of the page holding `p` writable without changing memory
/// (see the module docs for why this is an atomic RMW in assembly).
///
/// # Safety
/// `p` must be mapped readable and writable for the duration of the call.
#[cfg(target_arch = "x86_64")]
unsafe fn touch(p: *mut u8) {
    std::arch::asm!("lock or byte ptr [{p}], 0", p = in(reg) p, options(nostack));
}

/// See the x86-64 version.
///
/// # Safety
/// `p` must be mapped readable and writable for the duration of the call.
#[cfg(target_arch = "aarch64")]
unsafe fn touch(p: *mut u8) {
    std::arch::asm!(
        "2:",
        "ldxrb {v:w}, [{p}]",
        "stxrb {s:w}, {v:w}, [{p}]",
        "cbnz {s:w}, 2b",
        p = in(reg) p,
        v = out(reg) _,
        s = out(reg) _,
        options(nostack),
    );
}

const HAVE_TOUCH: bool = cfg!(any(target_arch = "x86_64", target_arch = "aarch64"));

/// Touches every page of `[addr, addr + len)`; false when stopped midway.
///
/// # Safety
/// The range must stay mapped readable and writable.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
unsafe fn touch_range(addr: u64, len: u64, page: u64, stop: &Stop) -> bool {
    let mut off = 0;
    let mut n = 0;
    while off < len {
        touch((addr + off) as *mut u8);
        off += page;
        n += 1;
        if n % STOP_CHECK_PAGES == 0 && stop.is_set() {
            return false;
        }
    }
    true
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
unsafe fn touch_range(_: u64, _: u64, _: u64, _: &Stop) -> bool {
    false
}

enum Advice {
    Done,
    Unsupported,
    Retry,
    Failed,
}

/// # Safety
/// The range must be mapped.
unsafe fn populate_write(addr: u64, len: u64) -> Advice {
    if libc::madvise(addr as *mut libc::c_void, len as usize, MADV_POPULATE_WRITE) == 0 {
        return Advice::Done;
    }
    match std::io::Error::last_os_error().raw_os_error() {
        Some(libc::EINVAL) => Advice::Unsupported,
        Some(libc::EINTR) | Some(libc::EAGAIN) => Advice::Retry,
        _ => Advice::Failed,
    }
}

fn prefault(view: &HostPoolView, pacing: &Pacing, p: &Progress, stop: &Stop) {
    lower_priority();
    let page = page_size();
    // (base, len, next offset) of every mapped segment.
    let mut segs: Vec<(u64, u64, u64)> = view.classes.iter().flat_map(|c| &c.segments).filter(|s| s.base_ptr != 0 && s.len > 0).map(|s| (s.base_ptr, s.len, 0)).collect();
    let mut method = match pacing.mode {
        Mode::Auto => PrefaultMethod::Madvise,
        Mode::Touch => PrefaultMethod::Touch,
    };
    let mut announced = false;
    let mut next = Instant::now();
    let mut i = 0;
    while !segs.is_empty() {
        if stop.is_set() {
            return;
        }
        let (base, len, off) = segs[i];
        let n = CHUNK.min(len - off);
        let addr = base + off;
        // SAFETY: the view (and through its owner the mapping) is held for
        // the whole run, and every segment is mapped read-write.
        match method {
            PrefaultMethod::Madvise => match unsafe { populate_write(addr, n) } {
                Advice::Done => {}
                Advice::Unsupported => {
                    method = if HAVE_TOUCH { PrefaultMethod::Touch } else { PrefaultMethod::Failed };
                    if method == PrefaultMethod::Failed {
                        p.method.store(method_code(method), Ordering::Release);
                        return;
                    }
                    continue;
                }
                Advice::Retry => {
                    if stop.sleep_until(Instant::now() + Duration::from_millis(1)) {
                        return;
                    }
                    continue;
                }
                Advice::Failed => {
                    p.method.store(method_code(PrefaultMethod::Failed), Ordering::Release);
                    return;
                }
            },
            _ => {
                if !HAVE_TOUCH {
                    p.method.store(method_code(PrefaultMethod::Failed), Ordering::Release);
                    return;
                }
                if !unsafe { touch_range(addr, n, page, stop) } {
                    return;
                }
            }
        }
        if !announced {
            p.method.store(method_code(method), Ordering::Release);
            announced = true;
        }
        p.done_bytes.fetch_add(n, Ordering::AcqRel);
        p.bytes_total.fetch_add(n, Ordering::AcqRel);
        if off + n == len {
            segs.remove(i);
        } else {
            segs[i].2 = off + n;
            i += 1;
        }
        if i >= segs.len() {
            i = 0;
        }
        let rate = if (pacing.busy)() {
            if pacing.bytes_per_sec == 0 {
                UNLIMITED_BUSY_RATE
            } else {
                (pacing.bytes_per_sec / BUSY_DIVISOR).max(1)
            }
        } else {
            pacing.bytes_per_sec
        };
        if rate == 0 {
            continue;
        }
        let now = Instant::now();
        if next + MAX_LAG < now {
            next = now;
        }
        next += Duration::from_secs_f64(n as f64 / rate as f64);
        if next > now && stop.sleep_until(next) {
            return;
        }
    }
    p.method.store(method_code(method), Ordering::Release);
    p.complete.store(true, Ordering::Release);
}

#[cfg(test)]
mod tests {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::sync::atomic::AtomicU64;

    use kvpool_core::pool::{MappedClass, MappedSegment};
    use kvpool_core::{ClassId, PoolEpoch};

    use super::*;

    /// A memfd mapped twice, as the daemon (`daemon`, written first so every
    /// page exists) and a worker (`worker`, `MAP_SHARED | MAP_POPULATE`, as
    /// the SDK maps the pool) see it.
    struct Shm {
        fd: OwnedFd,
        daemon: *mut u8,
        worker: *mut u8,
        len: usize,
    }

    unsafe impl Send for Shm {}
    unsafe impl Sync for Shm {}

    fn map(fd: &OwnedFd, len: usize, flags: libc::c_int) -> *mut u8 {
        let p = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED | flags, fd.as_raw_fd(), 0) };
        assert_ne!(p, libc::MAP_FAILED, "{}", std::io::Error::last_os_error());
        p as *mut u8
    }

    impl Shm {
        fn new(len: usize) -> Shm {
            let fd = unsafe { libc::memfd_create(c"kvpool-prefault-test".as_ptr(), libc::MFD_CLOEXEC) };
            assert!(fd >= 0);
            let fd = unsafe { OwnedFd::from_raw_fd(fd) };
            assert_eq!(unsafe { libc::ftruncate(fd.as_raw_fd(), len as i64) }, 0);
            let daemon = map(&fd, len, 0);
            let words = unsafe { std::slice::from_raw_parts_mut(daemon as *mut u64, len / 8) };
            for (i, w) in words.iter_mut().enumerate() {
                *w = pattern(i);
            }
            let worker = map(&fd, len, libc::MAP_POPULATE);
            Shm { fd, daemon, worker, len }
        }

        /// A second worker mapping, as after a reconnect.
        fn remap_worker(&self) -> *mut u8 {
            map(&self.fd, self.len, libc::MAP_POPULATE)
        }

        /// Two classes; the second split in two segments.
        fn view(&self, base: *mut u8, epoch: u64, owner: Option<Arc<dyn std::any::Any + Send + Sync>>) -> HostPoolView {
            let b = base as u64;
            let q = (self.len / 4) as u64;
            let seg = |off: u64, len: u64, first: u32| MappedSegment { numa: 0, first_slot: first, nslots: (len / 4096) as u32, base_ptr: b + off, len };
            HostPoolView {
                epoch: PoolEpoch(epoch),
                classes: vec![
                    MappedClass { id: ClassId(0), slot_bytes: 4096, data_bytes: 4096, nslots: (2 * q / 4096) as u32, groups: vec![1], segments: vec![seg(0, 2 * q, 0)] },
                    MappedClass {
                        id: ClassId(1),
                        slot_bytes: 4096,
                        data_bytes: 4096,
                        nslots: (2 * q / 4096) as u32,
                        groups: vec![2],
                        segments: vec![seg(2 * q, q, 0), seg(3 * q, q, (q / 4096) as u32)],
                    },
                ],
                owner,
            }
        }
    }

    impl Drop for Shm {
        fn drop(&mut self) {
            unsafe {
                libc::munmap(self.daemon as *mut _, self.len);
                libc::munmap(self.worker as *mut _, self.len);
            }
        }
    }

    fn pattern(i: usize) -> u64 {
        (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x5555
    }

    fn pacing(bytes_per_sec: u64, mode: Mode) -> Pacing {
        Pacing { bytes_per_sec, mode, busy: Arc::new(|| false) }
    }

    fn wait_complete(p: &Prefault, limit: Duration) -> PrefaultStats {
        let t0 = Instant::now();
        loop {
            let s = p.stats();
            if s.complete || s.method == PrefaultMethod::Failed || t0.elapsed() > limit {
                return s;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn minor_faults() -> i64 {
        let mut u: libc::rusage = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut u) }, 0);
        u.ru_minflt
    }

    /// The contents stay bit for bit what the writers left: the pattern
    /// where nobody wrote, the last value where a concurrent writer did
    /// (atomic stores at the very bytes the touch hits, and non-temporal
    /// copies as the engine's store path does).
    #[test]
    fn prefault_keeps_contents_with_concurrent_writers() {
        for mode in [Mode::Touch, Mode::Auto] {
            let shm = Arc::new(Shm::new(64 << 20));
            let npages = shm.len / 4096;
            let words = shm.len / 8;
            let mut expected: Vec<u64> = (0..words).map(pattern).collect();
            let stop = Arc::new(AtomicBool::new(false));
            // Writer 1: the first word of every 7th page (the byte the touch
            // hits), through the worker mapping, in passes of rising values.
            let w1 = {
                let (shm, stop) = (shm.clone(), stop.clone());
                std::thread::spawn(move || {
                    let mut v = 0u64;
                    while !stop.load(Ordering::Relaxed) || v == 0 {
                        v += 1;
                        for pg in (0..npages).step_by(7) {
                            unsafe { AtomicU64::from_ptr(shm.worker.add(pg * 4096) as *mut u64) }.store(v << 20 | pg as u64, Ordering::Relaxed);
                        }
                    }
                    v
                })
            };
            // Writer 2: whole-page non-temporal copies into the other pages,
            // alternately through the daemon and the worker mapping.
            let w2 = {
                let (shm, stop) = (shm.clone(), stop.clone());
                std::thread::spawn(move || {
                    let src: Vec<u64> = (0..512).map(|i| 0xABCD_0000_0000 + i).collect();
                    let mut written = vec![false; npages];
                    let (mut pg, mut k) = (3usize, 0usize);
                    while !stop.load(Ordering::Relaxed) || k == 0 {
                        let base = if k % 2 == 0 { shm.daemon } else { shm.worker };
                        unsafe { crate::memcpy::copy(crate::memcpy::CopyKind::Nt, base.add(pg * 4096), src.as_ptr() as *const u8, 4096) };
                        written[pg] = true;
                        k += 1;
                        pg = (pg + 92) % npages;
                        if pg % 7 == 0 {
                            pg = (pg + 1) % npages;
                        }
                    }
                    crate::memcpy::fence();
                    written
                })
            };
            let pf = Prefault::new(Some(pacing(0, mode)));
            let view = Arc::new(shm.view(shm.worker, 1, None));
            pf.restart(|| view.clone());
            let st = wait_complete(&pf, Duration::from_secs(60));
            stop.store(true, Ordering::Relaxed);
            let v = w1.join().unwrap();
            for pg in (0..npages).step_by(7) {
                expected[pg * 512] = v << 20 | pg as u64;
            }
            for (pg, _) in w2.join().unwrap().iter().enumerate().filter(|(_, &w)| w) {
                for i in 0..512 {
                    expected[pg * 512 + i] = 0xABCD_0000_0000 + i as u64;
                }
            }
            assert!(st.complete, "{mode:?}: {st:?}");
            assert_eq!(st.done_bytes, shm.len as u64);
            assert_eq!(st.view_bytes, shm.len as u64);
            assert_eq!(st.bytes_total, shm.len as u64);
            if mode == Mode::Touch {
                assert_eq!(st.method, PrefaultMethod::Touch);
            } else {
                assert!(matches!(st.method, PrefaultMethod::Madvise | PrefaultMethod::Touch), "{st:?}");
            }
            let got = unsafe { std::slice::from_raw_parts(shm.worker as *const u64, words) };
            let bad = (0..words).filter(|&i| got[i] != expected[i]).count();
            assert_eq!(bad, 0, "{mode:?}: {bad} words changed");
        }
    }

    /// Restarting stops the old run promptly, releases its view and covers
    /// the new view from the start; `stop` ends the run too.
    #[test]
    fn restart_switches_views_and_releases_the_old_one() {
        let shm = Shm::new(32 << 20);
        let owner: Arc<dyn std::any::Any + Send + Sync> = Arc::new(());
        let weak = Arc::downgrade(&owner);
        let pf = Prefault::new(Some(pacing(4 << 20, Mode::Touch)));
        pf.restart(|| Arc::new(shm.view(shm.worker, 1, Some(owner))));
        std::thread::sleep(Duration::from_millis(100));
        let first = pf.stats();
        assert!(!first.complete && first.done_bytes > 0 && first.done_bytes < shm.len as u64, "{first:?}");
        let second = shm.remap_worker();
        let t0 = Instant::now();
        pf.restart(|| Arc::new(shm.view(second, 2, None)));
        assert!(t0.elapsed() < Duration::from_secs(1), "the old run stopped in {:?}", t0.elapsed());
        assert!(weak.upgrade().is_none(), "the old view is released");
        let s = pf.stats();
        assert_eq!(s.view_bytes, shm.len as u64);
        assert!(s.done_bytes < shm.len as u64);
        pf.stop();
        let stopped = pf.stats();
        assert!(!stopped.complete);
        assert!(stopped.bytes_total >= first.done_bytes + stopped.done_bytes);
        let fast = Prefault::new(Some(pacing(0, Mode::Auto)));
        fast.restart(|| Arc::new(shm.view(second, 2, None)));
        assert!(wait_complete(&fast, Duration::from_secs(60)).complete);
        unsafe { libc::munmap(second as *mut _, shm.len) };
    }

    /// The idle pace bounds the progress; while busy it drops to a
    /// sixteenth.
    #[test]
    fn pacing_follows_the_rate_and_backs_off_when_busy() {
        let shm = Shm::new(64 << 20);
        let busy = Arc::new(AtomicBool::new(false));
        let b = busy.clone();
        let rate = 32u64 << 20;
        let pf = Prefault::new(Some(Pacing { bytes_per_sec: rate, mode: Mode::Auto, busy: Arc::new(move || b.load(Ordering::Relaxed)) }));
        pf.restart(|| Arc::new(shm.view(shm.worker, 1, None)));
        std::thread::sleep(Duration::from_millis(500));
        let idle = pf.stats().done_bytes;
        assert!(idle >= rate / 4 && idle <= rate / 2 + 2 * CHUNK, "{idle} bytes in 0.5 s at {rate} B/s");
        busy.store(true, Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(50));
        let before = pf.stats().done_bytes;
        std::thread::sleep(Duration::from_millis(500));
        let during = pf.stats().done_bytes - before;
        assert!(during <= rate / 16 / 2 + 2 * CHUNK, "{during} bytes in 0.5 s while busy");
        pf.stop();
    }

    #[test]
    fn disabled_prefault_never_runs() {
        let shm = Shm::new(4 << 20);
        let pf = Prefault::new(None);
        pf.restart(|| Arc::new(shm.view(shm.worker, 1, None)));
        assert!(pf.run.lock().unwrap().is_none());
        assert_eq!(pf.stats(), PrefaultStats::default());
        assert_eq!(pf.stats().method, PrefaultMethod::Off);
    }

    /// After the prefault, first writes through a fresh mapping take no
    /// fault. A mapping without `MAP_POPULATE` checks that the counter sees
    /// a fault per page; the populated mapping without prefault shows
    /// whether this kernel maps shared populated pages read-only (it is
    /// printed, not asserted: kernels without write notification for shmem
    /// map them writable).
    #[test]
    fn prefault_removes_first_write_faults() {
        let len = 64usize << 20;
        let npages = (len / 4096) as i64;
        let shm = Shm::new(len);
        let write_all = |base: *mut u8| {
            let f0 = minor_faults();
            let t0 = Instant::now();
            for pg in 0..len / 4096 {
                unsafe { std::ptr::write_volatile(base.add(pg * 4096 + 8), 0x77) };
            }
            (minor_faults() - f0, t0.elapsed())
        };
        let unpopulated = map(&shm.fd, len, 0);
        let (control, _) = write_all(unpopulated);
        unsafe { libc::munmap(unpopulated as *mut _, len) };
        assert!(control >= npages / 2, "{control} faults writing {npages} unpopulated pages");
        let (cold, cold_t) = write_all(shm.worker);
        let mut results = vec![];
        for mode in [Mode::Auto, Mode::Touch] {
            let fresh = shm.remap_worker();
            let pf = Prefault::new(Some(pacing(0, mode)));
            let t0 = Instant::now();
            pf.restart(|| Arc::new(shm.view(fresh, 1, None)));
            let st = wait_complete(&pf, Duration::from_secs(60));
            let pf_t = t0.elapsed();
            assert!(st.complete, "{st:?}");
            let (warm, warm_t) = write_all(fresh);
            results.push((st.method, warm, warm_t, pf_t));
            assert!(warm < npages / 64, "{:?}: {warm} faults over {npages} pages after the prefault", st.method);
            unsafe { libc::munmap(fresh as *mut _, len) };
        }
        eprintln!("prefault faults: {npages} pages; unpopulated first write: {control} minflt; populated first write: {cold} minflt in {cold_t:?}; after prefault (method, minflt, write time, prefault time): {results:?}");
    }
}
