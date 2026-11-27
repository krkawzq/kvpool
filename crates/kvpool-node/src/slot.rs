//! Slot contents the daemon writes and checks: the data checksum (CRC-32C,
//! Castagnoli) and the slot header at the end of every slot.
//!
//! The daemon is the only writer of host slot headers: a commit checksums the
//! data a session wrote and headers the slot before publishing it, a
//! promotion brings the header from disk, and a remote pull brings the
//! source's header. Every reader of a slot that crossed a process or device
//! boundary checks it with [`verify`].

use kvpool_core::header::{SlotHeader, HEADER_BYTES};
use kvpool_core::BlockKey;

/// CRC-32C of `data`, hardware accelerated where the CPU supports it.
pub fn crc32c(data: &[u8]) -> u32 {
    !crc32c_update(!0, data)
}

fn crc32c_update(crc: u32, data: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: the feature was detected at run time.
            return unsafe { crc32c_sse42(crc, data) };
        }
    }
    crc32c_soft(crc, data)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn crc32c_sse42(crc: u32, data: &[u8]) -> u32 {
    use std::arch::x86_64::{_mm_crc32_u64, _mm_crc32_u8};
    let mut c = crc as u64;
    let mut chunks = data.chunks_exact(8);
    for w in &mut chunks {
        c = _mm_crc32_u64(c, u64::from_le_bytes(w.try_into().unwrap()));
    }
    let mut c = c as u32;
    for &b in chunks.remainder() {
        c = _mm_crc32_u8(c, b);
    }
    c
}

const fn soft_table() -> [[u32; 256]; 8] {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { (c >> 1) ^ 0x82f6_3b78 } else { c >> 1 };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut i = 0;
    while i < 256 {
        let mut s = 1;
        while s < 8 {
            let prev = t[s - 1][i];
            t[s][i] = (prev >> 8) ^ t[0][(prev & 0xff) as usize];
            s += 1;
        }
        i += 1;
    }
    t
}

static SOFT: [[u32; 256]; 8] = soft_table();

fn crc32c_soft(crc: u32, data: &[u8]) -> u32 {
    let mut c = crc;
    let mut chunks = data.chunks_exact(8);
    for w in &mut chunks {
        let lo = c ^ u32::from_le_bytes(w[0..4].try_into().unwrap());
        let hi = u32::from_le_bytes(w[4..8].try_into().unwrap());
        c = SOFT[7][(lo & 0xff) as usize]
            ^ SOFT[6][((lo >> 8) & 0xff) as usize]
            ^ SOFT[5][((lo >> 16) & 0xff) as usize]
            ^ SOFT[4][(lo >> 24) as usize]
            ^ SOFT[3][(hi & 0xff) as usize]
            ^ SOFT[2][((hi >> 8) & 0xff) as usize]
            ^ SOFT[1][((hi >> 16) & 0xff) as usize]
            ^ SOFT[0][(hi >> 24) as usize];
    }
    for &b in chunks.remainder() {
        c = (c >> 8) ^ SOFT[0][((c ^ b as u32) & 0xff) as usize];
    }
    c
}

/// Checksums the first `data_bytes` of `slot` and writes its header.
/// `slot` is the whole slot, exclusively owned by the caller.
pub fn seal(slot: &mut [u8], fingerprint: u64, key: BlockKey, parent: BlockKey, generation: u32, data_bytes: usize) {
    let crc = crc32c(&slot[..data_bytes]);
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
    if expect.check_data && h.crc != Some(crc32c(&slot[..expect.data_bytes])) {
        return None;
    }
    Some(h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32c_matches_the_standard_check_values() {
        assert_eq!(crc32c(b"123456789"), 0xe306_9283);
        assert_eq!(crc32c(b""), 0);
        assert_eq!(crc32c(&[0u8; 32]), 0x8a91_36aa);
        let data: Vec<u8> = (0..10_007u32).map(|i| (i * 31 + 7) as u8).collect();
        for cut in [0, 1, 7, 8, 9, 4096, 10_007] {
            assert_eq!(!crc32c_soft(!0, &data[..cut]), crc32c(&data[..cut]), "length {cut}");
        }
    }

    #[test]
    fn sealed_slots_verify_and_damage_is_detected() {
        let data_bytes = 5000;
        let mut slot = vec![0u8; kvpool_core::header::slot_bytes_for(data_bytes)];
        slot[..data_bytes].iter_mut().enumerate().for_each(|(i, b)| *b = i as u8);
        let key = BlockKey(42);
        seal(&mut slot, 0xfeed, key, BlockKey(7), 3, data_bytes);
        let exp = Expect { fingerprint: 0xfeed, key, data_bytes, generation: Some(3), check_data: true };
        let h = verify(&slot, &exp).expect("valid");
        assert_eq!((h.parent, h.crc), (BlockKey(7), Some(crc32c(&slot[..data_bytes]))));
        assert!(verify(&slot, &Expect { key: BlockKey(43), ..exp }).is_none(), "other key");
        assert!(verify(&slot, &Expect { generation: Some(4), ..exp }).is_none(), "other generation");
        assert!(verify(&slot, &Expect { fingerprint: 1, ..exp }).is_none(), "other schema");
        slot[100] ^= 1;
        assert!(verify(&slot, &exp).is_none(), "damaged data");
        assert!(verify(&slot, &Expect { check_data: false, ..exp }).is_some(), "header alone still decodes");
    }
}
