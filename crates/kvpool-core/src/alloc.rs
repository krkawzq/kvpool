//! Fixed-slot allocator with per-slot generations.
//!
//! The generation increases every time a slot is handed out, so a location
//! (slot, generation) names one specific use of a slot. Slot headers carry the
//! generation, which lets a reader reject data from a slot that was reused.

#[derive(Debug)]
pub struct SlotAllocator {
    free: Vec<u32>,
    gens: Vec<u32>,
}

impl SlotAllocator {
    pub fn new(nslots: u32) -> Self {
        // Pop from the end, so low slot numbers are used first.
        SlotAllocator { free: (0..nslots).rev().collect(), gens: vec![0; nslots as usize] }
    }

    pub fn capacity(&self) -> u32 {
        self.gens.len() as u32
    }

    pub fn free(&self) -> u32 {
        self.free.len() as u32
    }

    pub fn used(&self) -> u32 {
        self.capacity() - self.free()
    }

    /// Returns a slot and its new generation.
    pub fn alloc(&mut self) -> Option<(u32, u32)> {
        let slot = self.free.pop()?;
        let g = &mut self.gens[slot as usize];
        *g = g.wrapping_add(1);
        Some((slot, *g))
    }

    pub fn release(&mut self, slot: u32) {
        debug_assert!(!self.free.contains(&slot), "double free of slot {slot}");
        self.free.push(slot);
    }

    pub fn generation(&self, slot: u32) -> u32 {
        self.gens[slot as usize]
    }

    /// Rebuilds the allocator after a recovery scan. `gens` holds the last
    /// generation seen in every slot header (0 when none), `in_use` the slots
    /// that hold a valid block.
    pub fn recovered(gens: Vec<u32>, in_use: &[bool]) -> Self {
        assert_eq!(gens.len(), in_use.len());
        let free = (0..gens.len() as u32).rev().filter(|&s| !in_use[s as usize]).collect();
        SlotAllocator { free, gens }
    }
}
