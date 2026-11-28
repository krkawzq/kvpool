//! Host pool geometry as clients see it.
//!
//! A daemon serves one or more slot classes. Each class is a set of memfd
//! segments (one or more per NUMA node) of equal-size slots; slot `s` of a
//! class lives in the segment whose `[first_slot, first_slot + nslots)`
//! contains it. Block data starts at offset 0 of the slot and the slot header
//! occupies the last [`crate::header::HEADER_BYTES`] bytes.
//!
//! `HostPoolView` carries mapped addresses as integers so that the transfer
//! engine and the bindings never depend on how the mapping was made. Whoever
//! maps the segments puts an owner object into `owner`; every clone of the
//! view keeps the mapping alive.

use std::any::Any;
use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::types::{ClassId, PoolEpoch};

/// Maximum bytes handled by one operation that holds the process's mmap lock.
pub const LOCKED_SPAN: usize = 1 << 30;

/// Splits `[0, len)` into ordered, contiguous `(offset, length)` spans to bound
/// the work done under the mmap lock by each call, such as page population.
/// Each span begins at an offset aligned to `align` and is at most
/// [`LOCKED_SPAN`] bytes long. The final span may be shorter or unaligned in length.
///
/// # Panics
///
/// Panics if `align` is not a power of two or exceeds [`LOCKED_SPAN`].
pub fn locked_spans(len: usize, align: usize) -> impl Iterator<Item = (usize, usize)> {
    assert!(align.is_power_of_two() && align <= LOCKED_SPAN, "alignment must be a power of two at most LOCKED_SPAN");
    (0..len).step_by(LOCKED_SPAN).map(move |offset| (offset, (len - offset).min(LOCKED_SPAN)))
}

/// One slot class as announced in the daemon's hello reply.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotClass {
    pub id: ClassId,
    /// Bytes per slot, page aligned, including the header.
    pub slot_bytes: u64,
    /// Data bytes per slot (the group's `bytes_per_block`).
    pub data_bytes: u64,
    pub nslots: u32,
    /// Schema groups stored in this class.
    pub groups: Vec<u32>,
    pub segments: Vec<SegmentInfo>,
}

/// One memfd segment of a class. In the hello reply, `fd_index` is the
/// position of the segment's descriptor in the SCM_RIGHTS list.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentInfo {
    pub numa: u16,
    pub first_slot: u32,
    pub nslots: u32,
    pub fd_index: u32,
}

/// A mapped segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MappedSegment {
    pub numa: u16,
    pub first_slot: u32,
    pub nslots: u32,
    /// Address of slot `first_slot`.
    pub base_ptr: u64,
    pub len: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MappedClass {
    pub id: ClassId,
    pub slot_bytes: u64,
    pub data_bytes: u64,
    pub nslots: u32,
    pub groups: Vec<u32>,
    /// Sorted by `first_slot`, covering `0..nslots` without gaps.
    pub segments: Vec<MappedSegment>,
}

#[derive(Clone)]
pub struct HostPoolView {
    pub epoch: PoolEpoch,
    pub classes: Vec<MappedClass>,
    /// Keeps the mapping alive; `None` only for views over memory the caller
    /// guarantees outlives every user (tests).
    pub owner: Option<Arc<dyn Any + Send + Sync>>,
}

impl fmt::Debug for HostPoolView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostPoolView").field("epoch", &self.epoch).field("classes", &self.classes).finish_non_exhaustive()
    }
}

impl MappedClass {
    /// Address of the first data byte of `slot`, or `None` out of range.
    pub fn slot_addr(&self, slot: u32) -> Option<u64> {
        let i = self.segments.partition_point(|s| s.first_slot + s.nslots <= slot);
        let seg = self.segments.get(i)?;
        (slot >= seg.first_slot && slot < seg.first_slot + seg.nslots).then(|| seg.base_ptr + (slot - seg.first_slot) as u64 * self.slot_bytes)
    }

    /// NUMA node holding `slot`.
    pub fn slot_numa(&self, slot: u32) -> Option<u16> {
        self.segments.iter().find(|s| slot >= s.first_slot && slot < s.first_slot + s.nslots).map(|s| s.numa)
    }
}

impl HostPoolView {
    pub fn class(&self, id: ClassId) -> Option<&MappedClass> {
        self.classes.iter().find(|c| c.id == id)
    }

    pub fn class_of_group(&self, group: u32) -> Option<&MappedClass> {
        self.classes.iter().find(|c| c.groups.contains(&group))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locked_spans_cover_aligned_ranges() {
        for align in [1, 4096, 2 << 20, LOCKED_SPAN] {
            assert!(locked_spans(0, align).next().is_none());
            for len in [1, align, LOCKED_SPAN - 1, LOCKED_SPAN, 2 * LOCKED_SPAN, 2 * LOCKED_SPAN + 17] {
                let mut end = 0;
                for (offset, span_len) in locked_spans(len, align) {
                    assert_eq!(offset, end);
                    assert_eq!(offset % align, 0);
                    assert!((1..=LOCKED_SPAN).contains(&span_len));
                    end += span_len;
                }
                assert_eq!(end, len);
            }
        }
    }

    #[test]
    fn locked_spans_reject_invalid_alignment() {
        for align in [0, 3, 2 * LOCKED_SPAN] {
            assert!(std::panic::catch_unwind(|| locked_spans(1, align)).is_err());
        }
    }

    #[test]
    fn slot_addresses_follow_segments() {
        let c = MappedClass {
            id: ClassId(0),
            slot_bytes: 4096,
            data_bytes: 3000,
            nslots: 10,
            groups: vec![8],
            segments: vec![
                MappedSegment { numa: 0, first_slot: 0, nslots: 6, base_ptr: 1 << 20, len: 6 * 4096 },
                MappedSegment { numa: 1, first_slot: 6, nslots: 4, base_ptr: 1 << 30, len: 4 * 4096 },
            ],
        };
        assert_eq!(c.slot_addr(0), Some(1 << 20));
        assert_eq!(c.slot_addr(5), Some((1 << 20) + 5 * 4096));
        assert_eq!(c.slot_addr(6), Some(1 << 30));
        assert_eq!(c.slot_addr(9), Some((1 << 30) + 3 * 4096));
        assert_eq!(c.slot_addr(10), None);
        assert_eq!(c.slot_numa(7), Some(1));
        let v = HostPoolView { epoch: PoolEpoch(3), classes: vec![c], owner: None };
        assert_eq!(v.class_of_group(8).unwrap().id, ClassId(0));
        assert!(v.class_of_group(9).is_none());
    }
}
