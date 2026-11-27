//! Slot contents the daemon writes and checks: the data checksum
//! ([`kvpool_core::header::checksum`], CRC-32C) and the slot header at the
//! end of every slot.
//!
//! The daemon is the only writer of host slot headers: a commit checksums the
//! data a session wrote and headers the slot before publishing it, a
//! promotion brings the header from disk, and a remote pull brings the
//! source's header. Every reader of a slot that crossed a process or device
//! boundary checks it with [`verify`].

use kvpool_core::header::{checksum, SlotHeader, HEADER_BYTES};
use kvpool_core::BlockKey;

/// Checksums the first `data_bytes` of `slot` and writes its header.
/// `slot` is the whole slot, exclusively owned by the caller.
pub fn seal(slot: &mut [u8], fingerprint: u64, key: BlockKey, parent: BlockKey, generation: u32, data_bytes: usize) {
    let crc = checksum(&slot[..data_bytes]);
    SlotHeader { fingerprint, key, parent, generation, data_len: data_bytes as u32, crc: Some(crc) }.encode(slot);
}

/// What a slot must contain to count as `key`.
#[derive(Clone, Copy, Debug)]
pub struct Expect {
    pub fingerprint: u64,
    pub key: BlockKey,
    pub data_bytes: usize,
    /// Required header generation (disk copies), if any.
    pub generation: Option<u32>,
    /// Check the data checksum as well as the header.
    pub check_data: bool,
}

/// Checks a whole slot; returns its header when it holds `expect.key`.
pub fn verify(slot: &[u8], expect: &Expect) -> Option<SlotHeader> {
    if slot.len() < expect.data_bytes + HEADER_BYTES {
        return None;
    }
    let h = SlotHeader::decode(slot, expect.fingerprint)?;
    if h.key != expect.key || h.data_len as usize != expect.data_bytes {
        return None;
    }
    if expect.generation.is_some_and(|g| g != h.generation) {
        return None;
    }
    if expect.check_data && h.crc != Some(checksum(&slot[..expect.data_bytes])) {
        return None;
    }
    Some(h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sealed_slots_verify_and_damage_is_detected() {
        let data_bytes = 5000;
        let mut slot = vec![0u8; kvpool_core::header::slot_bytes_for(data_bytes)];
        slot[..data_bytes].iter_mut().enumerate().for_each(|(i, b)| *b = i as u8);
        let key = BlockKey(42);
        seal(&mut slot, 0xfeed, key, BlockKey(7), 3, data_bytes);
        let exp = Expect { fingerprint: 0xfeed, key, data_bytes, generation: Some(3), check_data: true };
        let h = verify(&slot, &exp).expect("valid");
        assert_eq!((h.parent, h.crc), (BlockKey(7), Some(checksum(&slot[..data_bytes]))));
        assert!(verify(&slot, &Expect { key: BlockKey(43), ..exp }).is_none(), "other key");
        assert!(verify(&slot, &Expect { generation: Some(4), ..exp }).is_none(), "other generation");
        assert!(verify(&slot, &Expect { fingerprint: 1, ..exp }).is_none(), "other schema");
        slot[100] ^= 1;
        assert!(verify(&slot, &exp).is_none(), "damaged data");
        assert!(verify(&slot, &Expect { check_data: false, ..exp }).is_some(), "header alone still decodes");
    }
}
