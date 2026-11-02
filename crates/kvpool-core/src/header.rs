//! Slot header: the last `HEADER_BYTES` of every slot. The block data starts
//! at offset 0, so a replica addresses block data exactly as it addresses
//! its own CPU offload rows (`slot * slot_bytes`).
//!
//! The same layout is used in the host pool and in slot files, so demotion
//! and promotion copy whole slots and remote readers can check what they
//! fetched. Any buffer that ends where a slot ends (the whole slot, or just
//! its last page during a recovery scan) carries the header at its end. A header is valid only if magic, version, fingerprint, length and
//! checksum all match; anything else is treated as a miss.

use crate::BlockKey;

pub const HEADER_BYTES: usize = 512;
const MAGIC: u64 = u64::from_le_bytes(*b"KVPOOL01");
const VERSION: u32 = 1;

/// Fixed little-endian layout; the remaining bytes up to `HEADER_BYTES` are zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotHeader {
    /// Identifies the model and KV layout (dtype, KV groups, block size).
    pub fingerprint: u64,
    pub key: BlockKey,
    /// Key of the preceding block in the token sequence, 0 for the first.
    pub parent: BlockKey,
    /// Generation of the slot-file slot the block was written back to. Recovery
    /// restores allocator generations from it; host copies are protected by
    /// pins instead, so the field carries no meaning there.
    pub generation: u32,
    pub data_len: u32,
    /// CRC-32 of the `data_len` data bytes that follow the header, when known.
    /// Blocks published from GPU memory get it on their first write-back, so
    /// storing never waits on checksumming.
    pub crc: Option<u32>,
}

impl SlotHeader {
    pub fn encode(&self, slot_tail: &mut [u8]) {
        let at = slot_tail.len() - HEADER_BYTES;
        let h = &mut slot_tail[at..];
        h.fill(0);
        h[0..8].copy_from_slice(&MAGIC.to_le_bytes());
        h[8..12].copy_from_slice(&VERSION.to_le_bytes());
        h[12..16].copy_from_slice(&self.generation.to_le_bytes());
        h[16..24].copy_from_slice(&self.fingerprint.to_le_bytes());
        h[24..40].copy_from_slice(&self.key.0.to_le_bytes());
        h[40..56].copy_from_slice(&self.parent.0.to_le_bytes());
        h[56..60].copy_from_slice(&self.data_len.to_le_bytes());
        h[60..64].copy_from_slice(&self.crc.unwrap_or(0).to_le_bytes());
        h[64..68].copy_from_slice(&u32::from(self.crc.is_some()).to_le_bytes());
        let own = crc32fast::hash(&h[0..68]);
        h[68..72].copy_from_slice(&own.to_le_bytes());
    }

    /// Parses a header without checking the data. Returns `None` for an empty
    /// slot or a header that is damaged, from another format version, or from
    /// another model or layout.
    pub fn decode(slot_tail: &[u8], fingerprint: u64) -> Option<SlotHeader> {
        let h = slot_tail.get(slot_tail.len().checked_sub(HEADER_BYTES)?..)?;
        let u32_at = |o: usize| u32::from_le_bytes(h[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(h[o..o + 8].try_into().unwrap());
        let u128_at = |o: usize| u128::from_le_bytes(h[o..o + 16].try_into().unwrap());
        if u64_at(0) != MAGIC || u32_at(8) != VERSION || u32_at(68) != crc32fast::hash(&h[0..68]) {
            return None;
        }
        let hdr = SlotHeader {
            generation: u32_at(12),
            fingerprint: u64_at(16),
            key: BlockKey(u128_at(24)),
            parent: BlockKey(u128_at(40)),
            data_len: u32_at(56),
            crc: (u32_at(64) & 1 == 1).then(|| u32_at(60)),
        };
        (hdr.fingerprint == fingerprint).then_some(hdr)
    }

    /// Checks the data bytes of a whole slot against the header checksum;
    /// a header without a checksum never matches.
    pub fn data_matches(&self, slot: &[u8]) -> bool {
        let end = self.data_len as usize;
        end + HEADER_BYTES <= slot.len() && self.crc == Some(crc32fast::hash(&slot[..end]))
    }
}

/// Smallest page-aligned slot holding `data_len` bytes and a header.
pub fn slot_bytes_for(data_len: usize) -> usize {
    (HEADER_BYTES + data_len).div_ceil(crate::PAGE) * crate::PAGE
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> SlotHeader {
        SlotHeader {
            fingerprint: 0xfeed,
            key: BlockKey(7 << 100 | 3),
            parent: BlockKey(5),
            generation: 9,
            data_len: 1000,
            crc: None,
        }
    }

    #[test]
    fn header_round_trips_and_checks_data() {
        let mut slot = vec![0u8; slot_bytes_for(1000)];
        slot[..1000].fill(0xab);
        let mut h = sample();
        h.crc = Some(crc32fast::hash(&slot[..1000]));
        h.encode(&mut slot);
        let back = SlotHeader::decode(&slot, 0xfeed).expect("valid header");
        assert_eq!(back, h);
        assert!(back.data_matches(&slot));
        let last_page = &slot[slot.len() - crate::PAGE..];
        assert_eq!(SlotHeader::decode(last_page, 0xfeed), Some(h), "readable from the last page alone");
        slot[10] ^= 1;
        assert!(!back.data_matches(&slot));
        let unchecked = SlotHeader { crc: None, ..h };
        unchecked.encode(&mut slot);
        assert_eq!(SlotHeader::decode(&slot, 0xfeed), Some(unchecked));
    }

    #[test]
    fn rejects_empty_damaged_and_foreign_headers() {
        let mut slot = vec![0u8; slot_bytes_for(1000)];
        assert!(SlotHeader::decode(&slot, 0xfeed).is_none());
        sample().encode(&mut slot);
        assert!(SlotHeader::decode(&slot, 0xbeef).is_none(), "other model or layout");
        let n = slot.len();
        slot[n - HEADER_BYTES + 30] ^= 1;
        assert!(SlotHeader::decode(&slot, 0xfeed).is_none(), "damaged header");
    }
}
