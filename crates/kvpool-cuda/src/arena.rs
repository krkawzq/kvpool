//! First-fit allocator for the device gather areas.

use std::collections::BTreeMap;

const ALIGN: u64 = 256;

/// Free ranges of `[0, size)` keyed by offset; adjacent ranges coalesce.
pub struct Arena {
    size: u64,
    free: BTreeMap<u64, u64>,
}

impl Arena {
    pub fn new(size: u64) -> Arena {
        let mut free = BTreeMap::new();
        if size > 0 {
            free.insert(0, size);
        }
        Arena { size, free }
    }

    pub fn size(&self) -> u64 {
        self.size
    }

    /// Bytes a request of `len` occupies.
    pub fn rounded(len: u64) -> u64 {
        len.max(1).next_multiple_of(ALIGN)
    }

    /// Offset of a free range of `len` bytes (rounded up), if one exists.
    pub fn alloc(&mut self, len: u64) -> Option<u64> {
        let len = Self::rounded(len);
        let (&off, &flen) = self.free.iter().find(|(_, &l)| l >= len)?;
        self.free.remove(&off);
        if flen > len {
            self.free.insert(off + len, flen - len);
        }
        Some(off)
    }

    /// Returns `[off, off + len)` from an earlier `alloc(len)`.
    pub fn free(&mut self, off: u64, len: u64) {
        let mut off = off;
        let mut len = Self::rounded(len);
        if let Some((&p, &pl)) = self.free.range(..off).next_back() {
            debug_assert!(p + pl <= off, "double free");
            if p + pl == off {
                self.free.remove(&p);
                off = p;
                len += pl;
            }
        }
        if let Some(&nl) = self.free.get(&(off + len)) {
            self.free.remove(&(off + len));
            len += nl;
        }
        self.free.insert(off, len);
    }

    pub fn free_bytes(&self) -> u64 {
        self.free.values().sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocations_coalesce_back() {
        let mut a = Arena::new(4096);
        let x = a.alloc(1000).unwrap();
        let y = a.alloc(1000).unwrap();
        let z = a.alloc(1000).unwrap();
        assert_eq!((x, y, z), (0, 1024, 2048));
        assert_eq!(a.alloc(2000), None);
        a.free(y, 1000);
        assert_eq!(a.alloc(1024), Some(1024));
        a.free(1024, 1024);
        a.free(x, 1000);
        a.free(z, 1000);
        assert_eq!(a.free_bytes(), 4096);
        assert_eq!(a.alloc(4096), Some(0));
        assert_eq!(a.alloc(1), None);
        assert!(Arena::new(0).alloc(1).is_none());
    }
}
