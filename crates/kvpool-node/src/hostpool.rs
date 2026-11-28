//! NUMA-partitioned host pool (package C1): memfd segments per NUMA node per
//! slot class, `mbind` and prefault, optional `MFD_HUGETLB`, descriptors for
//! worker sessions.
//!
//! Every class is split into the NUMA partitions of its [`ClassPlan`], and
//! every partition into one or more memfd segments (several per partition
//! let the pool be allocated in parallel: the kernel serialises page inserts
//! per shmem file). Each segment is mapped on its own, bound to its NUMA
//! node with `mbind` before any page exists, and sealed against resizing
//! because workers map the same descriptors. The daemon is the only
//! allocator; workers receive the descriptors in the hello reply.

use std::collections::BTreeMap;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};
use kvpool_core::index::SlotRef;
use kvpool_core::pool::{locked_spans, SegmentInfo, SlotClass, LOCKED_SPAN};
use kvpool_core::{ClassId, PAGE};
use parking_lot::Mutex;
use tracing::{info, warn};

use crate::config::{ClassPlan, HostConfig, HugeTlb, NumaPolicy};
use crate::disk::MAX_FIXED_REGIONS;
use crate::iface::HostSegment;

/// Most segments over all classes; one SCM_RIGHTS message carries them all.
pub const MAX_SEGMENTS: usize = 128;
/// Smallest segment worth a file of its own.
const MIN_SEGMENT_BYTES: u64 = 1 << 30;
/// Address alignment of 4 KiB-page segments, so transparent huge pages fit.
const THP: usize = 2 << 20;

const MFD_HUGE_SHIFT: u32 = 26;

pub struct Segment {
    pub numa: u16,
    pub first_slot: u32,
    pub nslots: u32,
    /// Bytes of the segment's slots.
    pub len: usize,
    map_len: usize,
    page: usize,
    base: *mut u8,
    fd: OwnedFd,
    /// Position in the descriptor list of the hello reply.
    pub fd_index: u32,
}

impl Drop for Segment {
    fn drop(&mut self) {
        // SAFETY: the segment owns this mapping.
        unsafe { unmap_spans(self.base, self.map_len, self.page) };
    }
}

pub struct ClassPool {
    pub id: ClassId,
    pub slot_bytes: u64,
    pub data_bytes: u64,
    pub nslots: u32,
    pub groups: Vec<u32>,
    /// Sorted by `first_slot`, covering `0..nslots`.
    pub segments: Vec<Segment>,
}

pub struct HostPool {
    classes: Vec<ClassPool>,
    /// Huge page size backing the pool, `None` for 4 KiB pages.
    huge_page: Option<usize>,
    populated: OnceLock<Duration>,
    populate_lock: Mutex<()>,
}

// SAFETY: the pool only hands out addresses of memory it owns until drop;
// synchronising access to slot contents is the index's job.
unsafe impl Send for HostPool {}
unsafe impl Sync for HostPool {}

impl ClassPool {
    fn segment_of(&self, slot: u32) -> Option<&Segment> {
        let i = self.segments.partition_point(|s| s.first_slot + s.nslots <= slot);
        self.segments.get(i).filter(|s| slot >= s.first_slot)
    }

    pub fn slot_ptr(&self, slot: u32) -> Option<*mut u8> {
        let s = self.segment_of(slot)?;
        // SAFETY: the offset lies inside the segment's mapping.
        Some(unsafe { s.base.add((slot - s.first_slot) as usize * self.slot_bytes as usize) })
    }

    pub fn slot_numa(&self, slot: u32) -> Option<u16> {
        self.segment_of(slot).map(|s| s.numa)
    }
}

struct SegmentPlan {
    class: usize,
    numa: u16,
    first_slot: u32,
    nslots: u32,
    len: usize,
}

pub(crate) struct HostLayout {
    segments: Vec<SegmentPlan>,
    huge_page: Option<usize>,
}

impl HostLayout {
    pub(crate) fn plan(plans: &[ClassPlan], cfg: &HostConfig) -> Result<Self> {
        let parts: usize = plans.iter().map(|p| p.host.len()).sum();
        ensure!(parts > 0 && parts <= MAX_SEGMENTS, "{parts} host partitions; at most {MAX_SEGMENTS}");
        let per_part_max = (MAX_SEGMENTS / parts).max(1) as u64;
        let mut segments = Vec::new();
        for (class, p) in plans.iter().enumerate() {
            let slot_bytes = usize::try_from(p.slot_bytes).context("host slot too large")?;
            ensure!(slot_bytes % PAGE == 0, "slot size {slot_bytes} is not page aligned");
            for part in &p.host {
                let bytes = p.slot_bytes.checked_mul(part.nslots as u64).context("host partition too large")?;
                let count = (bytes / MIN_SEGMENT_BYTES).clamp(1, per_part_max) as u32;
                let per = part.nslots.div_ceil(count).max(1);
                let mut first = part.first_slot;
                let end = part.first_slot + part.nslots;
                while first < end {
                    let nslots = per.min(end - first);
                    let len = slot_bytes.checked_mul(nslots as usize).filter(|&n| n <= isize::MAX as usize / 2).context("host segment too large")?;
                    segments.push(SegmentPlan { class, numa: part.numa, first_slot: first, nslots, len });
                    first += nslots;
                }
            }
        }
        ensure!(segments.len() <= MAX_SEGMENTS, "host pool needs {} segments; at most {MAX_SEGMENTS}", segments.len());
        let huge_page = choose_huge_page(cfg, &segments)?;
        Ok(Self { segments, huge_page })
    }

    pub(crate) fn mapped_bytes_by_numa(&self) -> Result<BTreeMap<u16, u64>> {
        let mut partitions = BTreeMap::<u16, u64>::new();
        let page = self.huge_page.unwrap_or(PAGE);
        for segment in &self.segments {
            let bytes = partitions.entry(segment.numa).or_default();
            *bytes = bytes.checked_add(segment.len.next_multiple_of(page) as u64).context("host partition too large")?;
        }
        Ok(partitions)
    }

    pub(crate) fn uses_hugetlb(&self) -> bool {
        self.huge_page.is_some()
    }
}

impl HostPool {
    pub fn create(plans: &[ClassPlan], cfg: &HostConfig) -> Result<Self> {
        Self::create_from_layout(plans, cfg, HostLayout::plan(plans, cfg)?)
    }

    pub(crate) fn create_from_layout(plans: &[ClassPlan], cfg: &HostConfig, layout: HostLayout) -> Result<Self> {
        let HostLayout { segments, huge_page } = layout;
        let mut classes: Vec<ClassPool> = plans
            .iter()
            .map(|p| ClassPool { id: p.id, slot_bytes: p.slot_bytes, data_bytes: p.data_bytes, nslots: p.host_slots(), groups: p.groups.clone(), segments: Vec::new() })
            .collect();
        for (fd_index, plan) in segments.iter().enumerate() {
            let class = &mut classes[plan.class];
            let seg = create_segment(plan, huge_page, cfg.memory_policy(), fd_index as u32)
                .with_context(|| format!("host segment {fd_index} (class {}, numa {})", class.id, plan.numa))?;
            class.segments.push(seg);
        }
        let pool = HostPool { classes, huge_page, populated: OnceLock::new(), populate_lock: Mutex::new(()) };
        info!(
            gib = pool.bytes() as f64 / (1u64 << 30) as f64,
            classes = pool.classes.len(),
            segments = segments.len(),
            huge_page = huge_page.unwrap_or(PAGE),
            "host pool mapped"
        );
        if cfg.prefault || huge_page.is_some() {
            // Huge pages are placed when first touched by this process, under
            // this mapping's NUMA policy, so they are allocated here.
            pool.try_populate()?;
        }
        Ok(pool)
    }

    pub fn classes(&self) -> &[ClassPool] {
        &self.classes
    }

    pub fn class(&self, id: ClassId) -> Option<&ClassPool> {
        self.classes.iter().find(|c| c.id == id)
    }

    pub fn huge_page(&self) -> Option<usize> {
        self.huge_page
    }

    pub fn bytes(&self) -> usize {
        self.classes.iter().flat_map(|c| &c.segments).map(|s| s.len).sum()
    }

    /// First byte of a slot, or `None` for an unknown class or slot.
    pub fn slot_ptr(&self, slot: SlotRef) -> Option<*mut u8> {
        self.class(slot.class)?.slot_ptr(slot.slot)
    }

    /// A whole slot.
    ///
    /// # Safety
    /// No one may write the slot while the slice lives.
    pub unsafe fn slot(&self, class: ClassId, slot: u32) -> Option<&[u8]> {
        let c = self.class(class)?;
        Some(std::slice::from_raw_parts(c.slot_ptr(slot)?, c.slot_bytes as usize))
    }

    /// A whole slot for writing.
    ///
    /// # Safety
    /// The caller must own the slot exclusively while the slice lives.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slot_mut(&self, class: ClassId, slot: u32) -> Option<&mut [u8]> {
        let c = self.class(class)?;
        Some(std::slice::from_raw_parts_mut(c.slot_ptr(slot)?, c.slot_bytes as usize))
    }

    pub fn host_segments(&self) -> Vec<HostSegment> {
        self.classes
            .iter()
            .flat_map(|c| c.segments.iter().map(move |s| HostSegment { class: c.id, numa: s.numa, first_slot: s.first_slot, nslots: s.nslots, base: s.base, len: s.len }))
            .collect()
    }

    /// Classes as announced in the hello reply.
    pub fn slot_classes(&self) -> Vec<SlotClass> {
        self.classes
            .iter()
            .map(|c| SlotClass {
                id: c.id,
                slot_bytes: c.slot_bytes,
                data_bytes: c.data_bytes,
                nslots: c.nslots,
                groups: c.groups.clone(),
                segments: c.segments.iter().map(|s| SegmentInfo { numa: s.numa, first_slot: s.first_slot, nslots: s.nslots, fd_index: s.fd_index }).collect(),
            })
            .collect()
    }

    /// Segment descriptors in `fd_index` order.
    pub fn fds(&self) -> Vec<RawFd> {
        let mut v: Vec<(u32, RawFd)> = self.classes.iter().flat_map(|c| &c.segments).map(|s| (s.fd_index, s.fd.as_raw_fd())).collect();
        v.sort();
        v.into_iter().map(|x| x.1).collect()
    }

    /// Slot-aligned `(address, length)` regions covering the pool. Empty
    /// when the pool cannot be registered as io_uring fixed buffers.
    pub fn fixed_regions(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for class in &self.classes {
            if class.segments.is_empty() {
                continue;
            }
            let slot_bytes = class.slot_bytes as usize;
            let span = LOCKED_SPAN / slot_bytes * slot_bytes;
            if span == 0 {
                warn!(class = %class.id, slot_bytes, "host slot exceeds the fixed buffer span; using plain I/O");
                return Vec::new();
            }
            for s in &class.segments {
                let count = s.len.div_ceil(span);
                if count > MAX_FIXED_REGIONS - out.len() {
                    warn!(limit = MAX_FIXED_REGIONS, "too many host fixed buffers; using plain I/O");
                    return Vec::new();
                }
                for off in (0..s.len).step_by(span) {
                    out.push((s.base as usize + off, span.min(s.len - off)));
                }
            }
        }
        out
    }

    pub fn is_populated(&self) -> bool {
        self.populated.get().is_some()
    }

    pub(crate) fn populate_seconds(&self) -> f64 {
        self.populated.get().map_or(0.0, Duration::as_secs_f64)
    }

    /// Allocates every page once, in parallel over segments; each thread
    /// runs on the CPUs of the segment's NUMA node. Concurrent callers wait
    /// for the first one.
    pub fn populate(&self) {
        if let Err(err) = self.try_populate() {
            warn!(error = %format_args!("{err:#}"), "host pool population failed");
        }
    }

    pub(crate) fn try_populate(&self) -> Result<()> {
        if self.is_populated() {
            return Ok(());
        }
        let _guard = self.populate_lock.lock();
        if self.is_populated() {
            return Ok(());
        }
        let started = Instant::now();
        let segs: Vec<_> = self.classes.iter().flat_map(|c| &c.segments).map(|s| (s.base as usize, s.map_len, s.page, s.numa, s.fd_index)).collect();
        let threads = std::thread::available_parallelism().map_or(8, |n| n.get()).min(32).min(segs.len()).max(1);
        let next = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            let mut workers = Vec::with_capacity(threads);
            for _ in 0..threads {
                workers.push(scope.spawn(|| {
                    while let Some(&(base, map_len, page, numa, fd_index)) = segs.get(next.fetch_add(1, Ordering::Relaxed)) {
                        bind_thread_to_node(numa);
                        for (offset, len) in locked_spans(map_len, page) {
                            if let Err(error) = populate_span((base + offset) as *mut u8, len, page) {
                                next.store(segs.len(), Ordering::Relaxed);
                                return Err(error).with_context(|| format!("MADV_POPULATE_WRITE on host segment {fd_index} (NUMA {numa}, offset {offset}, length {len})"));
                            }
                        }
                    }
                    Ok(())
                }));
            }
            for worker in workers {
                worker.join().expect("host population thread panicked")?;
            }
            Ok::<_, anyhow::Error>(())
        })?;
        let elapsed = started.elapsed();
        let _ = self.populated.set(elapsed);
        info!(gib = self.bytes() as f64 / (1u64 << 30) as f64, threads, secs = elapsed.as_secs_f64(), "host pool populated");
        Ok(())
    }
}

fn populate_span(base: *mut u8, len: usize, page: usize) -> std::io::Result<()> {
    // MADV_POPULATE_WRITE allocates writable pages without changing their
    // contents, including pages that workers may be writing concurrently.
    // SAFETY: the span is aligned and lies within a writable pool mapping.
    if unsafe { libc::madvise(base.cast(), len, libc::MADV_POPULATE_WRITE) } == 0 {
        return Ok(());
    }
    let error = std::io::Error::last_os_error();
    if error.raw_os_error() != Some(libc::EINVAL) {
        return Err(error);
    }
    for offset in (0..len).step_by(page) {
        // The CAS faults the page in for writing and preserves a concurrent
        // worker's store by writing back only the byte value it observed.
        // SAFETY: the byte lies within the span and is accessed atomically.
        let byte = unsafe { &*base.add(offset).cast::<AtomicU8>() };
        let value = byte.load(Ordering::Relaxed);
        let _ = byte.compare_exchange(value, value, Ordering::Relaxed, Ordering::Relaxed);
    }
    Ok(())
}

/// Picks the huge page size for the pool, `None` for 4 KiB pages.
fn choose_huge_page(cfg: &HostConfig, layout: &[SegmentPlan]) -> Result<Option<usize>> {
    let fits = |size: usize| {
        let mut need = BTreeMap::<Option<u16>, u64>::new();
        for segment in layout {
            let node = (cfg.memory_policy() == Some(NumaPolicy::Bind)).then_some(segment.numa);
            *need.entry(node).or_default() += segment.len.div_ceil(size) as u64;
        }
        need.iter().all(|(&numa, &pages)| free_huge_pages(size, numa) >= pages)
    };
    match cfg.hugetlb {
        HugeTlb::Off => Ok(None),
        HugeTlb::Size(size) => {
            if !fits(size) {
                bail!("not enough free {} KiB huge pages for the host pool", size >> 10);
            }
            Ok(Some(size))
        }
        HugeTlb::Auto => Ok([1usize << 30, 2 << 20].into_iter().find(|&s| fits(s))),
    }
}

/// Free huge pages of `size`, on `numa` when given.
pub fn free_huge_pages(size: usize, numa: Option<u16>) -> u64 {
    let kb = size >> 10;
    let path = match numa {
        Some(n) => format!("/sys/devices/system/node/node{n}/hugepages/hugepages-{kb}kB/free_hugepages"),
        None => format!("/sys/kernel/mm/hugepages/hugepages-{kb}kB/free_hugepages"),
    };
    std::fs::read_to_string(path).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0)
}

fn create_segment(plan: &SegmentPlan, huge_page: Option<usize>, policy: Option<NumaPolicy>, fd_index: u32) -> Result<Segment> {
    let SegmentPlan { numa, first_slot, nslots, len, .. } = *plan;
    let mut flags = libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING;
    if let Some(size) = huge_page {
        flags |= libc::MFD_HUGETLB | ((size.trailing_zeros()) << MFD_HUGE_SHIFT);
    }
    let name = std::ffi::CString::new(format!("kvpool-host-{fd_index}")).unwrap();
    // SAFETY: plain syscalls on a descriptor this function owns.
    let raw = unsafe { libc::memfd_create(name.as_ptr(), flags) };
    if raw < 0 {
        return Err(std::io::Error::last_os_error()).context("memfd_create");
    }
    let fd = unsafe { OwnedFd::from_raw_fd(raw) };
    let page = huge_page.unwrap_or(PAGE);
    let map_len = len.next_multiple_of(page);
    if unsafe { libc::ftruncate(raw, map_len as libc::off_t) } != 0 {
        return Err(std::io::Error::last_os_error()).context("size host segment");
    }
    // Workers map writable descriptors; resizing one would break every mapping.
    let seals = libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;
    if unsafe { libc::fcntl(raw, libc::F_ADD_SEALS, seals) } < 0 {
        return Err(std::io::Error::last_os_error()).context("seal host segment");
    }
    let base = if huge_page.is_some() {
        // The hugetlb filesystem supplies the alignment for its page size.
        map_shared(&fd, map_len, std::ptr::null_mut()).context("mmap hugetlb host segment")?
    } else {
        map_aligned(map_len, |addr| map_shared(&fd, map_len, addr))?
    };
    if let Some(policy) = policy {
        if let Err(e) = apply_memory_policy(base, map_len, numa, policy) {
            warn!(numa, ?policy, error = %e, "mbind failed; host pages follow the default policy");
        }
    }
    if huge_page.is_none() {
        // SAFETY: advice on this function's own mapping.
        unsafe { libc::madvise(base as *mut libc::c_void, map_len, libc::MADV_HUGEPAGE) };
    }
    Ok(Segment { numa, first_slot, nslots, len, map_len, page, base, fd, fd_index })
}

fn map_shared(fd: &OwnedFd, len: usize, addr: *mut libc::c_void) -> std::io::Result<*mut u8> {
    let flags = libc::MAP_SHARED | if addr.is_null() { 0 } else { libc::MAP_FIXED_NOREPLACE };
    // SAFETY: the file is owned by the caller and these flags cannot replace mappings.
    let ptr = unsafe { libc::mmap(addr, len, libc::PROT_READ | libc::PROT_WRITE, flags, fd.as_raw_fd(), 0) };
    if ptr == libc::MAP_FAILED {
        return Err(std::io::Error::last_os_error());
    }
    Ok(ptr.cast())
}

/// Maps a regular-page segment at a THP-aligned address.
fn map_aligned(len: usize, mut map_at: impl FnMut(*mut libc::c_void) -> std::io::Result<*mut u8>) -> Result<*mut u8> {
    // Concurrent mmap callers can take the hole before we claim it.
    for _ in 0..7 {
        let mapped = map_aligned_once(len, &mut map_at);
        if !matches!(&mapped, Err(err) if err.downcast_ref::<std::io::Error>().and_then(std::io::Error::raw_os_error) == Some(libc::EEXIST)) {
            return mapped;
        }
    }
    map_aligned_once(len, map_at)
}

fn map_aligned_once(len: usize, map_at: impl FnOnce(*mut libc::c_void) -> std::io::Result<*mut u8>) -> Result<*mut u8> {
    let span = len + THP;
    // SAFETY: the reservation and its flanks are private to this call.
    unsafe {
        let reserve = libc::mmap(std::ptr::null_mut(), span, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0);
        if reserve == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error()).context("reserve host segment address space");
        }
        let start = reserve as usize;
        let aligned = start.next_multiple_of(THP);
        let addr = aligned as *mut libc::c_void;
        // The center has no resident pages. Keep the flanks until mmap
        // finishes, and let NOREPLACE protect any new owner of the center.
        if libc::munmap(addr, len) != 0 {
            let e = std::io::Error::last_os_error();
            unmap_spans(reserve.cast(), span, PAGE);
            return Err(e).context("open aligned host segment address range");
        }
        let mapped = map_at(addr);
        if aligned > start {
            libc::munmap(reserve, aligned - start);
        }
        let tail = aligned + len;
        if start + span > tail {
            libc::munmap(tail as *mut libc::c_void, start + span - tail);
        }
        let ptr = mapped.context("mmap aligned host segment")?;
        if ptr.cast() != addr {
            // An older kernel may treat the requested address as a hint.
            unmap_spans(ptr, len, PAGE);
            return Err(std::io::Error::from_raw_os_error(libc::EEXIST)).context("mmap did not use the aligned host segment address");
        }
        Ok(ptr)
    }
}

/// # Safety
/// The caller must own the entire mapped range, aligned to `page`.
unsafe fn unmap_spans(base: *mut u8, len: usize, page: usize) {
    for (offset, span) in locked_spans(len, page) {
        // SAFETY: this page-aligned span remains mapped and owned by the caller.
        unsafe { libc::munmap(base.wrapping_add(offset).cast(), span) };
    }
}

const MPOL_BIND: libc::c_int = 2;
const MPOL_PREFERRED: libc::c_int = 1;

/// Binds the pages of `[addr, addr + len)` to NUMA node `numa`. For shmem
/// this sets the file's shared policy, so pages faulted through any mapping
/// (including workers') land on the node.
pub fn bind_memory(addr: *mut u8, len: usize, numa: u16) -> std::io::Result<()> {
    apply_memory_policy(addr, len, numa, NumaPolicy::Bind)
}

fn apply_memory_policy(addr: *mut u8, len: usize, numa: u16, policy: NumaPolicy) -> std::io::Result<()> {
    let mode = match policy {
        NumaPolicy::Bind => MPOL_BIND,
        NumaPolicy::Preferred => MPOL_PREFERRED,
    };
    let bits = std::mem::size_of::<libc::c_ulong>() * 8;
    let mut mask = vec![0 as libc::c_ulong; numa as usize / bits + 1];
    mask[numa as usize / bits] |= 1 << (numa as usize % bits);
    // SAFETY: mbind reads `mask` (maxnode bits) and changes only the policy.
    let rc = unsafe { libc::syscall(libc::SYS_mbind, addr as libc::c_ulong, len as libc::c_ulong, mode, mask.as_ptr(), (mask.len() * bits) as libc::c_ulong, 0 as libc::c_uint) };
    if rc != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// NUMA node of the page at `addr` (which must be allocated).
pub fn page_node(addr: *const u8) -> std::io::Result<u16> {
    const MPOL_F_NODE: libc::c_ulong = 1;
    const MPOL_F_ADDR: libc::c_ulong = 2;
    let mut node: libc::c_int = -1;
    // SAFETY: get_mempolicy writes one int.
    let rc = unsafe { libc::syscall(libc::SYS_get_mempolicy, &mut node as *mut libc::c_int, std::ptr::null_mut::<libc::c_ulong>(), 0 as libc::c_ulong, addr as libc::c_ulong, MPOL_F_NODE | MPOL_F_ADDR) };
    if rc != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(node as u16)
}

/// Runs the calling thread on the CPUs of `numa` (best effort).
fn bind_thread_to_node(numa: u16) {
    let Ok(s) = std::fs::read_to_string(format!("/sys/devices/system/node/node{numa}/cpulist")) else { return };
    let Some(cpus) = crate::config::parse_cpu_list(s.trim()) else { return };
    // SAFETY: a zeroed cpu_set_t is empty; CPU_SET stays within it.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for c in cpus.into_iter().filter(|&c| (c as usize) < libc::CPU_SETSIZE as usize) {
            libc::CPU_SET(c as usize, &mut set);
        }
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kvpool_core::index::HostPartition;

    fn plan(parts: &[(u16, u32)], slot_bytes: u64) -> ClassPlan {
        let mut host = Vec::new();
        let mut first = 0;
        for &(numa, n) in parts {
            host.push(HostPartition { numa, first_slot: first, nslots: n });
            first += n;
        }
        ClassPlan { id: ClassId(0), data_bytes: slot_bytes - 512, slot_bytes, groups: vec![0], host, disk_slots: vec![] }
    }

    fn cfg(mbind: bool) -> HostConfig {
        HostConfig { bytes: 0, numa: vec![], hugetlb: HugeTlb::Off, prefault: false, mbind, numa_policy: NumaPolicy::Bind }
    }

    #[test]
    fn failed_aligned_map_leaves_another_threads_mapping_intact() {
        let pool = HostPool::create(&[plan(&[(0, 1)], THP as u64)], &cfg(false)).unwrap();
        let fd = &pool.classes()[0].segments[0].fd;
        for errno in [libc::EEXIST, libc::ENOMEM] {
            let mut occupant = std::ptr::null_mut::<libc::c_void>();
            let error = map_aligned_once(THP, |addr| {
                // Simulate another thread taking the address before the fixed mapping.
                occupant = unsafe {
                    libc::mmap(addr, PAGE, libc::PROT_READ, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE, -1, 0)
                };
                assert_eq!(occupant, addr);
                if errno == libc::ENOMEM {
                    return Err(std::io::Error::from_raw_os_error(errno));
                }
                map_shared(fd, THP, addr)
            })
            .unwrap_err();
            assert_eq!(error.downcast_ref::<std::io::Error>().unwrap().raw_os_error(), Some(errno));
            let mut resident = 0;
            // SAFETY: mincore can check if the mapping survived without reading it.
            assert_eq!(unsafe { libc::mincore(occupant, PAGE, &mut resident) }, 0);
            assert_eq!(unsafe { libc::munmap(occupant, PAGE) }, 0);
        }
    }

    #[test]
    fn aligned_map_retries_a_conflicting_address() {
        let pool = HostPool::create(&[plan(&[(0, 1)], PAGE as u64)], &cfg(false)).unwrap();
        let fd = &pool.classes()[0].segments[0].fd;
        let mut calls = 0;
        let base = map_aligned(PAGE, |addr| {
            calls += 1;
            if calls == 1 {
                return Err(std::io::Error::from_raw_os_error(libc::EEXIST));
            }
            map_shared(fd, PAGE, addr)
        })
        .unwrap();
        assert!(calls >= 2);
        assert_eq!(base as usize % THP, 0);
        // SAFETY: map_aligned returned a mapped page owned by this test.
        unsafe { unmap_spans(base, PAGE, PAGE) };
    }

    #[test]
    fn fixed_regions_cover_whole_slots_within_the_span() {
        let slot_bytes = 24 << 20;
        let pool = HostPool::create(&[plan(&[(0, 5)], slot_bytes)], &cfg(false)).unwrap();
        let base = pool.classes()[0].segments[0].base as usize;
        assert_eq!(base % THP, 0);
        assert_eq!(pool.fixed_regions(), [(base, 48 << 20), (base + (48 << 20), 48 << 20), (base + (96 << 20), 24 << 20)]);

        let oversized = HostPool::create(&[plan(&[(0, 1)], (LOCKED_SPAN + PAGE) as u64)], &cfg(false)).unwrap();
        assert!(oversized.fixed_regions().is_empty());
    }

    #[test]
    fn segments_cover_every_class_and_are_sealed() {
        let plans = vec![plan(&[(0, 600), (0, 100)], 8192), ClassPlan { id: ClassId(1), groups: vec![1, 2], ..plan(&[(0, 3)], 4096) }];
        let pool = HostPool::create(&plans, &cfg(false)).unwrap();
        let classes = pool.slot_classes();
        assert_eq!(classes.len(), 2);
        assert_eq!(classes[0].nslots, 700);
        let fds = pool.fds();
        assert_eq!(fds.len(), classes.iter().map(|c| c.segments.len()).sum::<usize>());
        for c in &classes {
            let mut next = 0;
            for s in &c.segments {
                assert_eq!(s.first_slot, next);
                next += s.nslots;
            }
            assert_eq!(next, c.nslots);
        }
        // SAFETY: test-only exclusive access.
        unsafe {
            pool.slot_mut(ClassId(0), 699).unwrap()[8191] = 9;
            assert_eq!(pool.slot(ClassId(0), 699).unwrap()[8191], 9);
        }
        assert!(pool.slot_ptr(SlotRef { class: ClassId(0), slot: 700, generation: 0 }).is_none());
        assert!(pool.slot_ptr(SlotRef { class: ClassId(2), slot: 0, generation: 0 }).is_none());
        assert_eq!(unsafe { libc::ftruncate(fds[0], 4096) }, -1, "sealed against shrinking");
        assert_eq!(pool.host_segments().iter().map(|s| s.nslots).sum::<u32>(), 703);
        assert!(pool.fixed_regions().iter().all(|r| r.1 <= LOCKED_SPAN));
        pool.try_populate().unwrap();
        assert!(pool.is_populated());
        assert!(pool.populate_seconds() > 0.0);
        // SAFETY: test-only read.
        assert_eq!(unsafe { pool.slot(ClassId(0), 699).unwrap()[8191] }, 9, "populate keeps data");
    }

    #[test]
    fn populating_while_workers_store_keeps_their_bytes() {
        let pool = HostPool::create(&[plan(&[(0, 4096)], 4096)], &cfg(false)).unwrap();
        let seg = &pool.classes()[0].segments[0];
        let (base, len) = (seg.base as usize, seg.len);
        std::thread::scope(|s| {
            s.spawn(|| {
                for off in (0..len).step_by(PAGE) {
                    // SAFETY: inside the segment; every access to these bytes is atomic.
                    unsafe { &*((base + off) as *const AtomicU8) }.store(0xa5, Ordering::Relaxed);
                }
            });
            s.spawn(|| pool.try_populate().unwrap());
        });
        for off in (0..len).step_by(PAGE) {
            // SAFETY: as above.
            assert_eq!(unsafe { &*((base + off) as *const AtomicU8) }.load(Ordering::Relaxed), 0xa5, "store at {off} lost");
        }
    }

    #[test]
    fn partitions_are_bound_to_their_numa_nodes() {
        let nodes = crate::config::numa_nodes();
        let parts: Vec<(u16, u32)> = nodes.iter().take(2).map(|&n| (n, 2048)).collect();
        let pool = HostPool::create(&[plan(&parts, 4096)], &cfg(true)).unwrap();
        pool.try_populate().unwrap();
        for seg in &pool.classes()[0].segments {
            for off in [0, seg.len / 2, seg.len - 4096] {
                // SAFETY: inside the populated segment.
                let node = page_node(unsafe { seg.base.add(off) }).unwrap();
                assert_eq!(node, seg.numa, "page of segment {} at {off}", seg.fd_index);
            }
        }
        if nodes.len() < 2 {
            eprintln!("single NUMA node: binding checked on node {} only", nodes[0]);
        }
    }

    #[test]
    fn huge_pages_are_used_only_when_free() {
        let layout = vec![SegmentPlan { class: 0, numa: 0, first_slot: 0, nslots: 512, len: 2 << 20 }];
        let mut c = cfg(false);
        c.hugetlb = HugeTlb::Auto;
        let auto = choose_huge_page(&c, &layout).unwrap();
        assert_eq!(auto.is_some(), free_huge_pages(2 << 20, None) >= 1 || free_huge_pages(1 << 30, None) >= 1);
        c.hugetlb = HugeTlb::Size(1 << 30);
        assert_eq!(choose_huge_page(&c, &layout).is_ok(), free_huge_pages(1 << 30, None) >= 1);
    }
}
