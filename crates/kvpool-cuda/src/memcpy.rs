//! Bulk CPU copies between the host pool and pinned staging.
//!
//! The destination of every copy is either pinned staging (read next by a
//! DMA engine) or a pool slot (not read again by this CPU soon), so the copy
//! uses non-temporal stores: no read-for-ownership of the destination and no
//! cache pollution, which roughly halves memory traffic per copied byte. The
//! source is the 4 KiB-paged pool, where the L2 streamer stops at every page
//! boundary; a software prefetch a few cache lines ahead keeps the loads
//! flowing across pages.
//!
//! Self-contained (std only) so the bench binary can include it with `#[path]`.

#![allow(dead_code)]

/// Copy strategy; `Nt` is what the engine uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyKind {
    /// `ptr::copy_nonoverlapping` (libc memcpy).
    Std,
    /// 32-byte non-temporal stores with software prefetch.
    Nt,
    /// Non-temporal stores without prefetch.
    NtNoPrefetch,
}

impl CopyKind {
    pub fn parse(s: &str) -> Option<CopyKind> {
        match s {
            "std" => Some(CopyKind::Std),
            "nt" => Some(CopyKind::Nt),
            "nt-nopf" => Some(CopyKind::NtNoPrefetch),
            _ => None,
        }
    }
}

/// Bytes the prefetch runs ahead of the loads.
const PREFETCH_AHEAD: usize = 1024;
/// Below this length a plain copy is as fast and avoids the fence cost.
const NT_MIN: usize = 2048;

/// Copies `len` bytes. After a batch of copies with `Nt*`, call [`fence`]
/// before another agent (a DMA engine, another thread) reads the data.
///
/// # Safety
/// `src` and `dst` must be valid for `len` bytes and must not overlap.
pub unsafe fn copy(kind: CopyKind, dst: *mut u8, src: *const u8, len: usize) {
    match kind {
        CopyKind::Std => std::ptr::copy_nonoverlapping(src, dst, len),
        CopyKind::Nt => copy_nt(dst, src, len, true),
        CopyKind::NtNoPrefetch => copy_nt(dst, src, len, false),
    }
}

/// Orders preceding non-temporal stores before later stores.
pub fn fence() {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_sfence()
    };
    #[cfg(not(target_arch = "x86_64"))]
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
}

#[cfg(target_arch = "x86_64")]
fn has_avx2() -> bool {
    use std::sync::OnceLock;
    static AVX2: OnceLock<bool> = OnceLock::new();
    *AVX2.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

#[cfg(target_arch = "x86_64")]
unsafe fn copy_nt(dst: *mut u8, src: *const u8, len: usize, prefetch: bool) {
    if len < NT_MIN || !has_avx2() {
        std::ptr::copy_nonoverlapping(src, dst, len);
        return;
    }
    if prefetch {
        copy_nt_avx2::<true>(dst, src, len)
    } else {
        copy_nt_avx2::<false>(dst, src, len)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_nt_avx2<const PF: bool>(dst: *mut u8, src: *const u8, len: usize) {
    use std::arch::x86_64::*;
    // Align the destination to 32 bytes for the streaming stores.
    let head = (32 - (dst as usize & 31)) & 31;
    std::ptr::copy_nonoverlapping(src, dst, head);
    let (mut d, mut s, mut n) = (dst.add(head), src.add(head), len - head);
    while n >= 128 {
        if PF {
            _mm_prefetch::<_MM_HINT_T0>(s.add(PREFETCH_AHEAD) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(s.add(PREFETCH_AHEAD + 64) as *const i8);
        }
        let a = _mm256_loadu_si256(s as *const __m256i);
        let b = _mm256_loadu_si256(s.add(32) as *const __m256i);
        let c = _mm256_loadu_si256(s.add(64) as *const __m256i);
        let e = _mm256_loadu_si256(s.add(96) as *const __m256i);
        _mm256_stream_si256(d as *mut __m256i, a);
        _mm256_stream_si256(d.add(32) as *mut __m256i, b);
        _mm256_stream_si256(d.add(64) as *mut __m256i, c);
        _mm256_stream_si256(d.add(96) as *mut __m256i, e);
        d = d.add(128);
        s = s.add(128);
        n -= 128;
    }
    while n >= 32 {
        _mm256_stream_si256(d as *mut __m256i, _mm256_loadu_si256(s as *const __m256i));
        d = d.add(32);
        s = s.add(32);
        n -= 32;
    }
    std::ptr::copy_nonoverlapping(s, d, n);
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn copy_nt(dst: *mut u8, src: *const u8, len: usize, _prefetch: bool) {
    std::ptr::copy_nonoverlapping(src, dst, len);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kind_copies_exactly() {
        let src: Vec<u8> = (0..70_000u32).map(|i| (i * 7 + i / 251) as u8).collect();
        for kind in [CopyKind::Std, CopyKind::Nt, CopyKind::NtNoPrefetch] {
            for (off_s, off_d, len) in [(0, 0, 0), (1, 3, 31), (5, 0, 2048), (7, 13, 4095), (0, 1, 65_000), (33, 64, 69_000 - 33)] {
                let mut dst = vec![0xAAu8; 70_100];
                unsafe { copy(kind, dst.as_mut_ptr().add(off_d), src.as_ptr().add(off_s), len) };
                fence();
                assert_eq!(&dst[off_d..off_d + len], &src[off_s..off_s + len], "{kind:?} {off_s} {off_d} {len}");
                assert!(dst[..off_d].iter().all(|&b| b == 0xAA));
                assert!(dst[off_d + len..].iter().all(|&b| b == 0xAA));
            }
        }
    }
}
