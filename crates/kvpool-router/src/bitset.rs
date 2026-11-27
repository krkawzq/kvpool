//! Dynamic id sets for block holders (nodes of the directory, replicas of
//! the GPU view). Ids below 64 live inline, so the common deployment sizes
//! cost one word and no allocation; larger ids spill into a heap vector, so
//! there is no upper bound on nodes or replicas.

use std::fmt;

#[derive(Clone, Default, PartialEq, Eq)]
pub struct IdSet {
    lo: u64,
    /// Words 1.. (ids 64..); `None` when all of them are zero. Boxed so the
    /// whole set stays two words: the directory holds one per key.
    #[allow(clippy::box_collection)]
    hi: Option<Box<Vec<u64>>>,
}

impl IdSet {
    pub fn new() -> Self {
        IdSet::default()
    }

    pub fn single(id: u32) -> Self {
        let mut s = IdSet::new();
        s.insert(id);
        s
    }

    fn word(&self, w: usize) -> u64 {
        if w == 0 {
            self.lo
        } else {
            self.hi.as_ref().and_then(|h| h.get(w - 1).copied()).unwrap_or(0)
        }
    }

    fn words(&self) -> usize {
        1 + self.hi.as_ref().map_or(0, |h| h.len())
    }

    fn word_mut(&mut self, w: usize) -> &mut u64 {
        if w == 0 {
            return &mut self.lo;
        }
        let h = self.hi.get_or_insert_with(Default::default);
        if h.len() < w {
            h.resize(w, 0);
        }
        &mut h[w - 1]
    }

    fn trim(&mut self) {
        if let Some(h) = &mut self.hi {
            while h.last() == Some(&0) {
                h.pop();
            }
            if h.is_empty() {
                self.hi = None;
            }
        }
    }

    /// Adds `id`; true if it was absent.
    pub fn insert(&mut self, id: u32) -> bool {
        let (w, b) = (id as usize / 64, id % 64);
        let word = self.word_mut(w);
        let was = *word & (1 << b) != 0;
        *word |= 1 << b;
        !was
    }

    /// Removes `id`; true if it was present.
    pub fn remove(&mut self, id: u32) -> bool {
        let (w, b) = (id as usize / 64, id % 64);
        if self.word(w) & (1 << b) == 0 {
            return false;
        }
        *self.word_mut(w) &= !(1 << b);
        self.trim();
        true
    }

    pub fn contains(&self, id: u32) -> bool {
        self.word(id as usize / 64) & (1 << (id % 64)) != 0
    }

    pub fn is_empty(&self) -> bool {
        self.lo == 0 && self.hi.is_none()
    }

    pub fn len(&self) -> usize {
        (0..self.words()).map(|w| self.word(w).count_ones() as usize).sum()
    }

    pub fn clear(&mut self) {
        self.lo = 0;
        self.hi = None;
    }

    /// `self &= other`.
    pub fn intersect_with(&mut self, other: &IdSet) {
        self.lo &= other.lo;
        if let Some(h) = &mut self.hi {
            for (i, w) in h.iter_mut().enumerate() {
                *w &= other.word(i + 1);
            }
        }
        self.trim();
    }

    /// `self |= other`.
    pub fn union_with(&mut self, other: &IdSet) {
        self.lo |= other.lo;
        for w in 1..other.words() {
            let v = other.word(w);
            if v != 0 {
                *self.word_mut(w) |= v;
            }
        }
    }

    /// `self &= !other`.
    pub fn difference_with(&mut self, other: &IdSet) {
        self.lo &= !other.lo;
        if let Some(h) = &mut self.hi {
            for (i, w) in h.iter_mut().enumerate() {
                *w &= !other.word(i + 1);
            }
        }
        self.trim();
    }

    pub fn intersects(&self, other: &IdSet) -> bool {
        (0..self.words().min(other.words())).any(|w| self.word(w) & other.word(w) != 0)
    }

    /// `self & other` as a new set.
    pub fn and(&self, other: &IdSet) -> IdSet {
        let mut s = self.clone();
        s.intersect_with(other);
        s
    }

    /// Ids in increasing order.
    pub fn iter(&self) -> Iter<'_> {
        Iter { set: self, word: 0, bits: self.lo }
    }
}

pub struct Iter<'a> {
    set: &'a IdSet,
    word: usize,
    bits: u64,
}

impl Iterator for Iter<'_> {
    type Item = u32;

    fn next(&mut self) -> Option<u32> {
        loop {
            if self.bits != 0 {
                let b = self.bits.trailing_zeros();
                self.bits &= self.bits - 1;
                return Some(self.word as u32 * 64 + b);
            }
            self.word += 1;
            if self.word >= self.set.words() {
                return None;
            }
            self.bits = self.set.word(self.word);
        }
    }
}

impl fmt::Debug for IdSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set().entries(self.iter()).finish()
    }
}

impl FromIterator<u32> for IdSet {
    fn from_iter<I: IntoIterator<Item = u32>>(it: I) -> Self {
        let mut s = IdSet::new();
        for id in it {
            s.insert(id);
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sets_grow_past_64_and_shrink_back_inline() {
        let mut s = IdSet::new();
        assert!(s.insert(3) && s.insert(64) && s.insert(1000));
        assert!(!s.insert(64));
        assert_eq!(s.iter().collect::<Vec<_>>(), vec![3, 64, 1000]);
        assert_eq!(s.len(), 3);
        assert!(s.contains(1000) && !s.contains(999));
        assert!(s.remove(1000) && s.remove(64));
        assert!(s.hi.is_none(), "trailing zero words are dropped");
        assert_eq!(std::mem::size_of::<IdSet>(), 16);
    }

    #[test]
    fn set_algebra_spans_words() {
        let a: IdSet = [1, 70, 200].into_iter().collect();
        let b: IdSet = [70, 200, 300].into_iter().collect();
        assert_eq!(a.and(&b).iter().collect::<Vec<_>>(), vec![70, 200]);
        let mut u = a.clone();
        u.union_with(&b);
        assert_eq!(u.len(), 4);
        let mut d = u.clone();
        d.difference_with(&a);
        assert_eq!(d.iter().collect::<Vec<_>>(), vec![300]);
        assert!(a.intersects(&b) && !d.intersects(&a));
        let mut e = a.clone();
        e.intersect_with(&IdSet::single(1));
        assert_eq!(e, IdSet::single(1));
        assert!(e.hi.is_none());
    }
}
