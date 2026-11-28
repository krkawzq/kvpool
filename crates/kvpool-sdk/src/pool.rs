//! Worker-side mapping of the daemon's host pool.

use std::io;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use kvpool_core::pool::{locked_spans, MappedClass, MappedSegment, LOCKED_SPAN};
use kvpool_core::{HostPoolView, PoolEpoch};
use kvpool_proto::hello::PoolInfo;

use crate::SdkError;

/// Bytes one `munmap` call removes. Unmapping holds the process's mmap lock
/// (for writing while the range is detached, then for reading while its
/// pages are zapped); in steps of this size no other thread's `mmap`,
/// `munmap` or page fault waits long for it.
const UNMAP_STEP: usize = LOCKED_SPAN;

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

#[derive(Clone, Copy)]
struct PopulateSpan {
    base: usize,
    len: usize,
    fd: RawFd,
    offset: usize,
}

impl PopulateSpan {
    fn advise(self) -> io::Result<()> {
        // SAFETY: the mapping is still owned by attach and covers this span.
        if unsafe { libc::madvise(self.base as *mut libc::c_void, self.len, libc::MADV_POPULATE_WRITE) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    fn populate(self, advise: &impl Fn(Self) -> io::Result<()>) -> io::Result<()> {
        match advise(self) {
            Err(e) if e.raw_os_error() == Some(libc::EINVAL) => {
                // SAFETY: attach owns this span exclusively and keeps the fd
                // open. Replacing it preserves the shared file and offset.
                let p = unsafe {
                    libc::mmap(
                        self.base as *mut libc::c_void,
                        self.len,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_SHARED | libc::MAP_FIXED | libc::MAP_POPULATE,
                        self.fd,
                        self.offset as libc::off_t,
                    )
                };
                if p == libc::MAP_FAILED {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            }
            result => result,
        }
    }
}

fn populate_spans(spans: &[PopulateSpan], advise: impl Fn(PopulateSpan) -> io::Result<()> + Sync) -> Result<(), SdkError> {
    if spans.is_empty() {
        return Ok(());
    }
    let workers = std::thread::available_parallelism().map_or(1, usize::from).min(16).min(spans.len());
    let next = AtomicUsize::new(0);
    let failed = OnceLock::new();
    std::thread::scope(|scope| {
        for _ in 0..workers {
            if let Err(e) = std::thread::Builder::new().name("kvpool-populate".into()).spawn_scoped(scope, || {
                while failed.get().is_none() {
                    let Some(span) = spans.get(next.fetch_add(1, Ordering::Relaxed)) else { break };
                    if let Err(e) = span.populate(&advise) {
                        let _ = failed.set(e);
                        break;
                    }
                }
            }) {
                let _ = failed.set(e);
                break;
            }
        }
    });
    // All workers have joined before attach can publish or unmap these spans.
    failed.into_inner().map_or(Ok(()), |e| Err(e.into()))
}

fn mapping_page_size(fd: RawFd) -> Result<usize, SdkError> {
    let mut st: libc::statfs = unsafe { std::mem::zeroed() };
    // SAFETY: fstatfs writes to a valid statfs buffer for this descriptor.
    if unsafe { libc::fstatfs(fd, &mut st) } != 0 {
        return Err(io::Error::last_os_error().into());
    }
    // HugeTLB mmap and munmap require the file's huge page alignment, even
    // when the logical slot bytes end partway through the last huge page.
    let page = if st.f_type == libc::HUGETLBFS_MAGIC { st.f_bsize } else { unsafe { libc::sysconf(libc::_SC_PAGESIZE) } } as usize;
    if !page.is_power_of_two() || page > LOCKED_SPAN {
        return Err(SdkError::Config(format!("unsupported pool mapping page size {page}")));
    }
    Ok(page)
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
    /// hello reply (`fds[segment.fd_index]`), and populates its pages.
    pub fn attach(info: &PoolInfo, fds: Vec<OwnedFd>) -> Result<Self, SdkError> {
        Self::attach_with(info, fds, true)
    }

    /// `populate`: build the page tables of the shared mapping in parallel
    /// before returning, allocating pages that are not yet resident.
    pub fn attach_with(info: &PoolInfo, fds: Vec<OwnedFd>, populate: bool) -> Result<Self, SdkError> {
        Self::attach_impl(info, fds, populate, PopulateSpan::advise)
    }

    fn attach_impl(info: &PoolInfo, fds: Vec<OwnedFd>, populate: bool, advise: impl Fn(PopulateSpan) -> io::Result<()> + Sync) -> Result<Self, SdkError> {
        let mut mapping = Mapping { regions: Vec::new() };
        let mut spans = Vec::new();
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
                    let fd = fd.as_raw_fd();
                    let page = mapping_page_size(fd)?;
                    let map_len = len.next_multiple_of(page);
                    // SAFETY: the file covers the logical bytes and the
                    // result is checked and owned by `mapping`.
                    let p = unsafe { libc::mmap(std::ptr::null_mut(), map_len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0) };
                    if p == libc::MAP_FAILED {
                        return Err(io::Error::last_os_error().into());
                    }
                    mapping.regions.push((p as usize, map_len));
                    if populate {
                        spans.extend(locked_spans(map_len, page).map(|(offset, len)| PopulateSpan { base: p as usize + offset, len, fd, offset }));
                    }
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
        if let Err(e) = populate_spans(&spans, advise) {
            // SAFETY: population workers have joined, and none of the
            // mappings have been published. Roll back before retrying.
            unsafe { unmap(&std::mem::take(&mut mapping.regions)) };
            return Err(e);
        }
        // The mapping keeps the memfd pages alive after population.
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
    use std::fs::File;
    use std::os::fd::FromRawFd;
    use std::os::unix::fs::FileExt;
    use std::sync::atomic::AtomicBool;
    use std::sync::mpsc;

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

    #[test]
    fn populate_preserves_every_byte_across_segments_and_spans() {
        const SLOT: usize = 2 << 20;
        let boundary = (LOCKED_SPAN / SLOT) as u32;
        let class = SlotClass {
            id: ClassId(0),
            slot_bytes: SLOT as u64,
            data_bytes: SLOT as u64 - 512,
            nslots: boundary + 3,
            groups: vec![8],
            segments: vec![
                SegmentInfo { numa: 1, first_slot: boundary + 1, nslots: 2, fd_index: 1 },
                SegmentInfo { numa: 0, first_slot: 0, nslots: boundary + 1, fd_index: 0 },
            ],
        };
        let info = PoolInfo { epoch: PoolEpoch(4), schema_fp: 1, header_bytes: 512, classes: vec![class] };
        let files = [File::from(memfd((LOCKED_SPAN + SLOT) as u64)), File::from(memfd((2 * SLOT) as u64))];
        let patterns = [vec![0x51; SLOT], vec![0x72; SLOT], vec![0x93; SLOT], vec![0xB4; SLOT]];
        for slot in 0..boundary {
            files[0].write_all_at(&patterns[0], slot as u64 * SLOT as u64).unwrap();
        }
        files[0].write_all_at(&patterns[1], LOCKED_SPAN as u64).unwrap();
        files[1].write_all_at(&patterns[2], 0).unwrap();
        files[1].write_all_at(&patterns[3], SLOT as u64).unwrap();

        for fallback in [false, true] {
            let fds = files.iter().map(|file| file.try_clone().unwrap().into()).collect();
            let handled = AtomicUsize::new(0);
            let handle = PoolHandle::attach_impl(&info, fds, true, |span| {
                handled.fetch_add(1, Ordering::Relaxed);
                if fallback { Err(io::Error::from_raw_os_error(libc::EINVAL)) } else { span.advise() }
            })
            .unwrap();
            assert_eq!(handled.load(Ordering::Relaxed), 3);
            for slot in 0..boundary + 3 {
                let pattern = if slot < boundary { 0 } else { (slot - boundary + 1) as usize };
                let expected = &patterns[pattern];
                let addr = handle.slot_addr(8, slot).unwrap();
                // SAFETY: the handle owns the whole initialized slot.
                let bytes = unsafe { std::slice::from_raw_parts(addr as *const u8, SLOT) };
                assert!(bytes == expected, "slot {slot}, fallback={fallback}");
            }
        }
    }

    #[test]
    fn populate_keeps_writes_through_the_shared_file() {
        const LEN: usize = 32 << 20;
        const WRITE: usize = 1 << 20;
        let class = SlotClass {
            id: ClassId(0),
            slot_bytes: LEN as u64,
            data_bytes: LEN as u64 - 512,
            nslots: 1,
            groups: vec![8],
            segments: vec![SegmentInfo { numa: 0, first_slot: 0, nslots: 1, fd_index: 0 }],
        };
        let info = PoolInfo { epoch: PoolEpoch(4), schema_fp: 1, header_bytes: 512, classes: vec![class] };
        let file = File::from(memfd(LEN as u64));
        let (ready, first_write) = mpsc::sync_channel(1);
        let first_write = Mutex::new(first_write);
        let done = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let write_file = &file;
            let stop = &done;
            let writer = scope.spawn(move || {
                let mut expected = Vec::with_capacity(LEN);
                for offset in (0..LEN).step_by(WRITE) {
                    let value = 1 + (offset / WRITE) as u8;
                    write_file.write_all_at(&vec![value; WRITE], offset as u64).unwrap();
                    expected.resize(offset + WRITE, value);
                    if offset == 0 {
                        ready.send(()).unwrap();
                    }
                }
                // Keep writing across population of the same shmem pages.
                let mut value = 0x80;
                loop {
                    value ^= 1;
                    write_file.write_all_at(&vec![value; WRITE], 0).unwrap();
                    if stop.load(Ordering::Acquire) {
                        expected[..WRITE].fill(value);
                        return expected;
                    }
                }
            });
            let handle = PoolHandle::attach_impl(&info, vec![file.try_clone().unwrap().into()], true, |span| {
                first_write.lock().unwrap().recv().unwrap();
                span.advise()
            });
            done.store(true, Ordering::Release);
            let expected = writer.join().unwrap();
            let handle = handle.unwrap();
            // SAFETY: the completed writer and handle share the same file;
            // the handle still owns the entire slot.
            let bytes = unsafe { std::slice::from_raw_parts(handle.slot_addr(8, 0).unwrap() as *const u8, LEN) };
            assert!(bytes == expected);
        });
    }
}
