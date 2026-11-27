//! Chunk planning: how a job's bytes are cut into staging chunks, which host
//! ranges each chunk copies, and which device copy descriptors it runs.
//!
//! A job is a byte stream: the sections of its slots back to back, each in
//! the frozen slot layout (tensor-major, then the slot's GPU blocks). A
//! chunk is a contiguous range of that stream of at most `chunk_bytes`
//! bytes (data chunks) whose descriptors fit the chunk's descriptor area.
//! Chunk boundaries fall anywhere, also inside a page; descriptors and host
//! pieces are clipped to them.

use crate::{padded_shard_slots, shard_range, TensorLayout};

/// One device copy run, as read by `kvpool_copy` (`kernels.cu`):
/// `len` bytes from `src_base + src` to `dst_base + dst`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Desc {
    pub src: u64,
    pub dst: u64,
    pub len: u32,
    pub pad: u32,
}

pub const DESC_BYTES: u64 = std::mem::size_of::<Desc>() as u64;

/// Descriptors of adjacent runs are merged up to this length; longer runs
/// would leave too few CTAs to spread over the SMs.
const MERGE_MAX: u64 = 256 << 10;

/// A host range and its place in the chunk's staging data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub host: u64,
    /// Offset within the chunk's data.
    pub off: u64,
    pub len: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanKind {
    /// Host -> staging -> scatter into GPU blocks.
    Load,
    /// Gather from GPU blocks -> staging -> host.
    Store,
    /// Host -> staging -> a contiguous device range (no descriptors).
    Stage,
    /// A gathered device buffer -> GPU blocks (descriptors only, no data).
    Scatter,
}

#[derive(Clone, Copy, Debug)]
struct Tensor {
    base: u64,
    stride: u64,
    page: u64,
    offset: u64,
    /// Offset of this tensor's pages within a section.
    prefix: u64,
}

/// Where slot `j` of a gathered buffer starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatherGeom {
    pub total: u32,
    pub ranks: u32,
    pub section: u64,
}

impl GatherGeom {
    pub fn shard_slots(&self) -> u32 {
        padded_shard_slots(self.total, self.ranks)
    }

    pub fn shard_bytes(&self) -> u64 {
        self.shard_slots() as u64 * self.section
    }

    pub fn bytes(&self) -> u64 {
        self.ranks as u64 * self.shard_bytes()
    }

    /// Rank whose shard holds slot `j`.
    pub fn rank_of(&self, j: u32) -> u32 {
        let base = self.total / self.ranks;
        let extra = self.total % self.ranks;
        let big = extra * (base + 1);
        if j < big {
            j / (base + 1)
        } else {
            extra + (j - big) / base
        }
    }

    pub fn slot_offset(&self, j: u32) -> u64 {
        let r = self.rank_of(j);
        let start = shard_range(self.total, self.ranks, r).start;
        r as u64 * self.shard_bytes() + (j - start) as u64 * self.section
    }
}

/// One planned chunk.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChunkPlan {
    /// Stream offset of the chunk's first byte.
    pub start: u64,
    /// Data bytes (0 for scatter chunks).
    pub len: u64,
    pub pieces: Vec<Piece>,
    pub ndesc: u32,
}

/// Cuts one job into chunks, front to back.
pub struct Planner {
    kind: PlanKind,
    tensors: Vec<Tensor>,
    bps: u32,
    section: u64,
    /// Host address of each slot's section (load, store, stage).
    hosts: Vec<u64>,
    /// `bps` GPU blocks per slot (load, store, scatter).
    blocks: Vec<u32>,
    gather: Option<GatherGeom>,
    nslots: u32,
    // Cursor: the page (slot, tensor, block) and the byte within it.
    slot: u32,
    tensor: usize,
    block: u32,
    within: u64,
    pos: u64,
}

impl Planner {
    pub fn new(kind: PlanKind, tensors: &[TensorLayout], bps: u32, hosts: Vec<u64>, blocks: Vec<u32>, gather: Option<GatherGeom>) -> Planner {
        let mut prefix = 0;
        let tensors: Vec<Tensor> = tensors
            .iter()
            .map(|t| {
                let x = Tensor { base: t.base_ptr, stride: t.block_stride_bytes, page: t.page_bytes, offset: t.page_offset, prefix };
                prefix += bps as u64 * t.page_bytes;
                x
            })
            .collect();
        let nslots = match kind {
            PlanKind::Scatter => blocks.len() as u32 / bps.max(1),
            _ => hosts.len() as u32,
        };
        Planner { kind, tensors, bps, section: prefix, hosts, blocks, gather, nslots, slot: 0, tensor: 0, block: 0, within: 0, pos: 0 }
    }

    pub fn kind(&self) -> PlanKind {
        self.kind
    }

    pub fn total_bytes(&self) -> u64 {
        self.nslots as u64 * self.section
    }

    pub fn done(&self) -> bool {
        self.pos >= self.total_bytes()
    }

    fn has_data(&self) -> bool {
        self.kind != PlanKind::Scatter
    }

    fn has_descs(&self) -> bool {
        self.kind != PlanKind::Stage
    }

    /// Plans the next chunk, writing its descriptors to `descs` (whose length
    /// is the descriptor capacity). `None` once the job is fully planned.
    pub fn next_chunk(&mut self, chunk_bytes: u64, descs: &mut [Desc]) -> Option<ChunkPlan> {
        if self.done() {
            return None;
        }
        let start = self.pos;
        let limit = if self.has_data() { (start + chunk_bytes).min(self.total_bytes()) } else { self.total_bytes() };
        let mut ndesc = 0usize;
        if !self.has_descs() {
            self.pos = limit;
        } else {
            while self.pos < limit {
                let t = self.tensors[self.tensor];
                let take = (t.page - self.within).min(limit - self.pos);
                let blk = self.blocks[(self.slot * self.bps + self.block) as usize] as u64;
                let gpu = t.base + blk * t.stride + t.offset + self.within;
                let rel = match (self.kind, self.gather) {
                    (PlanKind::Scatter, Some(g)) => g.slot_offset(self.slot) + t.prefix + self.block as u64 * t.page + self.within,
                    _ => self.pos - start,
                };
                let (src, dst) = if self.kind == PlanKind::Store { (gpu, rel) } else { (rel, gpu) };
                let merged = ndesc > 0 && {
                    let p = &mut descs[ndesc - 1];
                    if p.src + p.len as u64 == src && p.dst + p.len as u64 == dst && p.len as u64 + take <= MERGE_MAX {
                        p.len += take as u32;
                        true
                    } else {
                        false
                    }
                };
                if !merged {
                    if ndesc == descs.len() {
                        break;
                    }
                    // A single run never exceeds MERGE_MAX either.
                    let take = take.min(MERGE_MAX);
                    descs[ndesc] = Desc { src, dst, len: take as u32, pad: 0 };
                    ndesc += 1;
                    self.advance(take);
                } else {
                    self.advance(take);
                }
            }
            if ndesc == 0 {
                // A descriptor area must hold at least one run.
                return None;
            }
        }
        let end = self.pos;
        let pieces = if self.has_data() { self.pieces(start, end) } else { Vec::new() };
        Some(ChunkPlan { start, len: if self.has_data() { end - start } else { 0 }, pieces, ndesc: ndesc as u32 })
    }

    fn advance(&mut self, n: u64) {
        self.pos += n;
        self.within += n;
        let t = self.tensors[self.tensor];
        if self.within == t.page {
            self.within = 0;
            self.block += 1;
            if self.block == self.bps {
                self.block = 0;
                self.tensor += 1;
                if self.tensor == self.tensors.len() {
                    self.tensor = 0;
                    self.slot += 1;
                }
            }
        }
    }

    /// Host pieces of stream range `[start, end)`, merged where host memory
    /// is contiguous.
    fn pieces(&self, start: u64, end: u64) -> Vec<Piece> {
        let s = self.section;
        let mut out: Vec<Piece> = Vec::new();
        let mut i = start / s;
        while i * s < end {
            let a = start.max(i * s);
            let b = end.min((i + 1) * s);
            let host = self.hosts[i as usize] + (a - i * s);
            match out.last_mut() {
                Some(p) if p.host + p.len == host => p.len += b - a,
                _ => out.push(Piece { host, off: a - start, len: b - a }),
            }
            i += 1;
        }
        out
    }
}

/// Splits pieces into about `parts` groups of similar byte counts (no group
/// smaller than `min_bytes` unless it is the only one), cutting pieces where
/// needed. Used to spread a chunk's host copy over the copy threads.
pub fn split_pieces(pieces: &[Piece], parts: usize, min_bytes: u64) -> Vec<Vec<Piece>> {
    let total: u64 = pieces.iter().map(|p| p.len).sum();
    if total == 0 {
        return Vec::new();
    }
    let parts = (parts.max(1) as u64).min(total.div_ceil(min_bytes.max(1))).max(1);
    let per = total.div_ceil(parts);
    let mut out = Vec::new();
    let mut cur = Vec::new();
    let mut room = per;
    for p in pieces {
        let mut p = *p;
        while p.len > 0 {
            let take = p.len.min(room);
            cur.push(Piece { host: p.host, off: p.off, len: take });
            p.host += take;
            p.off += take;
            p.len -= take;
            room -= take;
            if room == 0 {
                out.push(std::mem::take(&mut cur));
                room = per;
            }
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensors() -> Vec<TensorLayout> {
        vec![
            TensorLayout { base_ptr: 1 << 40, num_blocks: 100, block_stride_bytes: 1000, page_bytes: 96, page_offset: 8 },
            TensorLayout { base_ptr: 2 << 40, num_blocks: 100, block_stride_bytes: 64, page_bytes: 64, page_offset: 0 },
            TensorLayout { base_ptr: 3 << 40, num_blocks: 100, block_stride_bytes: 4096, page_bytes: 40, page_offset: 4000 },
        ]
    }

    /// Byte-level reference: for each stream byte, the GPU address it maps to.
    fn reference(ts: &[TensorLayout], bps: u32, blocks: &[u32]) -> Vec<u64> {
        let mut out = Vec::new();
        for slot in 0..blocks.len() / bps as usize {
            for t in ts {
                for b in 0..bps as usize {
                    let blk = blocks[slot * bps as usize + b] as u64;
                    for x in 0..t.page_bytes {
                        out.push(t.base_ptr + blk * t.block_stride_bytes + t.page_offset + x);
                    }
                }
            }
        }
        out
    }

    fn expand(kind: PlanKind, plans: &[(ChunkPlan, Vec<Desc>)], g: Option<GatherGeom>, section: u64) -> Vec<u64> {
        // Map stream byte -> gpu address through the descriptors.
        let mut total = 0;
        let mut pairs = Vec::new();
        for (c, d) in plans {
            for x in d {
                for k in 0..x.len as u64 {
                    let (rel, gpu) = if kind == PlanKind::Store { (x.dst + k, x.src + k) } else { (x.src + k, x.dst + k) };
                    let stream = match kind {
                        PlanKind::Scatter => {
                            // Invert the gather layout.
                            let g = g.unwrap();
                            let shard = rel / g.shard_bytes();
                            let within = rel % g.shard_bytes();
                            let j = shard_range(g.total, g.ranks, shard as u32).start as u64 + within / section;
                            j * section + within % section
                        }
                        _ => c.start + rel,
                    };
                    pairs.push((stream, gpu));
                    total += 1;
                }
            }
        }
        pairs.sort();
        assert_eq!(pairs.len(), total);
        for (i, p) in pairs.iter().enumerate() {
            assert_eq!(p.0, i as u64, "stream bytes covered exactly once");
        }
        pairs.into_iter().map(|p| p.1).collect()
    }

    fn run(kind: PlanKind, bps: u32, nslots: u32, chunk: u64, cap: usize, gather: Option<GatherGeom>) -> Vec<(ChunkPlan, Vec<Desc>)> {
        let ts = tensors();
        let blocks: Vec<u32> = (0..nslots * bps).map(|i| (i * 37 + 11) % 100).collect();
        let section: u64 = bps as u64 * ts.iter().map(|t| t.page_bytes).sum::<u64>();
        let hosts: Vec<u64> = if kind == PlanKind::Scatter { Vec::new() } else { (0..nslots as u64).map(|i| (5 << 30) + if i % 3 == 2 { i * 10_000 } else { i * section }).collect() };
        let mut p = Planner::new(kind, &ts, bps, hosts, blocks, gather);
        assert_eq!(p.total_bytes(), nslots as u64 * section);
        let mut plans = Vec::new();
        let mut d = vec![Desc::default(); cap];
        while let Some(c) = p.next_chunk(chunk, &mut d) {
            plans.push((c.clone(), d[..c.ndesc as usize].to_vec()));
        }
        assert!(p.done());
        plans
    }

    #[test]
    fn load_and_store_descriptors_cover_the_frozen_layout() {
        let ts = tensors();
        for kind in [PlanKind::Load, PlanKind::Store] {
            for (bps, nslots, chunk, cap) in [(1, 1, 1 << 20, 64), (2, 7, 300, 64), (3, 5, 1000, 3), (4, 9, 97, 1000), (1, 30, 4096, 2)] {
                let plans = run(kind, bps, nslots, chunk, cap, None);
                let section = bps as u64 * 200;
                for (c, d) in &plans {
                    assert!(c.len <= chunk && c.len > 0);
                    assert!(d.len() <= cap);
                    // Host pieces tile the chunk's data.
                    let mut off = 0;
                    for p in &c.pieces {
                        assert_eq!(p.off, off);
                        let slot = (c.start + p.off) / section;
                        let within = (c.start + p.off) % section;
                        let host = (5 << 30) + if slot % 3 == 2 { slot * 10_000 } else { slot * section };
                        assert_eq!(p.host, host + within);
                        off += p.len;
                    }
                    assert_eq!(off, c.len);
                }
                let blocks: Vec<u32> = (0..nslots * bps).map(|i| (i * 37 + 11) % 100).collect();
                assert_eq!(expand(kind, &plans, None, section), reference(&ts, bps, &blocks), "{kind:?} {bps} {nslots} {chunk} {cap}");
            }
        }
    }

    #[test]
    fn scatter_reads_the_gathered_layout() {
        let ts = tensors();
        for (total, ranks) in [(10u32, 4u32), (3, 4), (8, 2), (1, 1), (13, 3)] {
            let bps = 2;
            let section = bps as u64 * 200;
            let g = GatherGeom { total, ranks, section };
            let plans = run(PlanKind::Scatter, bps, total, 0, 5, Some(g));
            for (c, d) in &plans {
                assert_eq!(c.len, 0);
                assert!(c.pieces.is_empty());
                assert!(d.len() <= 5);
                for x in d {
                    assert!(x.src + x.len as u64 <= g.bytes());
                }
            }
            let blocks: Vec<u32> = (0..total * bps).map(|i| (i * 37 + 11) % 100).collect();
            assert_eq!(expand(PlanKind::Scatter, &plans, Some(g), section), reference(&ts, bps, &blocks));
        }
    }

    #[test]
    fn stage_chunks_are_plain_ranges() {
        let plans = run(PlanKind::Stage, 2, 9, 1000, 4, None);
        let mut next = 0;
        for (c, d) in &plans {
            assert!(d.is_empty());
            assert_eq!(c.ndesc, 0);
            assert_eq!(c.start, next);
            assert!(c.len <= 1000);
            next += c.len;
        }
        assert_eq!(next, 9 * 400);
    }

    #[test]
    fn adjacent_runs_merge() {
        // Contiguous blocks with stride == page merge into one run per tensor.
        let ts = vec![TensorLayout { base_ptr: 1 << 30, num_blocks: 64, block_stride_bytes: 512, page_bytes: 512, page_offset: 0 }];
        let mut p = Planner::new(PlanKind::Load, &ts, 4, vec![0, 2048], (0..8).collect(), None);
        let mut d = vec![Desc::default(); 16];
        let c = p.next_chunk(1 << 20, &mut d).unwrap();
        assert_eq!(c.ndesc, 1);
        assert_eq!(d[0], Desc { src: 0, dst: 1 << 30, len: 4096, pad: 0 });
        assert_eq!(c.pieces, vec![Piece { host: 0, off: 0, len: 4096 }]);
    }

    #[test]
    fn gather_geometry_matches_shard_ranges() {
        for total in 0..30 {
            for ranks in 1..6 {
                let g = GatherGeom { total, ranks, section: 10 };
                for r in 0..ranks {
                    let s = shard_range(total, ranks, r);
                    for (k, j) in s.clone().enumerate() {
                        assert_eq!(g.rank_of(j), r);
                        assert_eq!(g.slot_offset(j), r as u64 * g.shard_bytes() + k as u64 * 10);
                    }
                }
                assert_eq!(g.bytes(), ranks as u64 * padded_shard_slots(total, ranks) as u64 * 10);
            }
        }
    }

    #[test]
    fn pieces_split_evenly() {
        let pieces = vec![Piece { host: 0, off: 0, len: 1000 }, Piece { host: 5000, off: 1000, len: 24 }];
        let parts = split_pieces(&pieces, 4, 1);
        assert_eq!(parts.len(), 4);
        let mut off = 0;
        for part in &parts {
            assert!(part.iter().map(|p| p.len).sum::<u64>() <= 256);
            for p in part {
                assert_eq!(p.off, off);
                off += p.len;
            }
        }
        assert_eq!(off, 1024);
        assert_eq!(split_pieces(&pieces, 4, 600).len(), 2);
        assert_eq!(split_pieces(&pieces, 4, 1 << 20).len(), 1);
        assert!(split_pieces(&[], 4, 1).is_empty());
    }
}
