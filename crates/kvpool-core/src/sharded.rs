//! The production [`BlockIndex`]: a node's placement state split into
//! [`SHARDS`] shards by [`BlockKey::shard`], each behind its own lock.
//!
//! # Shards
//!
//! A shard owns the entries of its keys, the child lists of its keys (a
//! block's children usually live in other shards), the list of its held keys
//! (so a directory snapshot is one copy), its flip buffer and sequence, its
//! soft pins, and its eviction and write-back candidate sets. Leases and
//! reservations live in per-session stripes; slots come from the lock-light
//! allocators of [`crate::alloc`].
//!
//! # Locks
//!
//! - A call holds at most one shard lock at a time; multi-key calls group
//!   keys by shard and visit shards in ascending order. Time spent waiting
//!   for a shard lock is added to `lock_wait_ns`.
//! - Mailbox locks and allocator partition locks are leaf locks, taken (if
//!   at all) inside a shard lock and never around anything else.
//! - Session stripe locks are never held together with a shard lock.
//! - The `admit` closure of [`BlockIndex::take_writebacks`] and the flip
//!   notifier run with no lock held.
//!
//! # Parents and children
//!
//! A block is a *leaf* when none of its children is *live* (filling, or
//! holding a copy). The parent shard keeps each parent's child list and live
//! count. A change of a child is posted to the parent shard's mailbox while
//! the child's shard is still locked, so the changes of one child arrive in
//! the order they happened; every lock of a shard applies its mailbox first,
//! and a call drains the mailboxes it posted to before returning. Counting
//! filling children (not only held ones) keeps a parent from being evicted
//! while its child is being written, which would leave the child orphaned.
//!
//! # Eviction
//!
//! Per shard, class and tier, two ordered sets (probation, protected) hold
//! exactly the copies that may be evicted now: ready, unpinned, not
//! soft-pinned, not being filled, and either not the last copy or the copy
//! of a leaf. Order is the recency tick, so the oldest candidate is the first
//! element. A per-shard atomic hint carries each set pair's oldest tick
//! (probation before protected), so allocation finds the globally oldest
//! candidate without locking every shard. Soft pins leave the sets while
//! they last; an expired soft pin is reaped by `tick` or by the next
//! eviction that needs it.
//!
//! The protected segment is bounded by `protected_fraction` of a class's host
//! slots, counted over the whole class; when a promotion exceeds the bound,
//! the oldest protected candidate of the promoting shard is demoted.
//!
//! # Leases
//!
//! A lease pins its keys; each entry also lists the leases pinning it, which
//! is how a finished fill finds its waiters. Every entry has a host
//! incarnation number that changes whenever its host copy is invalidated
//! (failed fill, damage, dropped copy); a lease records the incarnation of
//! every key it pinned, and its usable prefix ends at the first key whose
//! incarnation changed. Cutting leases therefore never needs to find them,
//! and a lease cut once stays cut. Pinned entries are never replaced (a dead
//! entry stays until its last pin is gone), so incarnations are stable for
//! the lifetime of a pin.
//!
//! # Fills, revived entries and quarantine
//!
//! `Entry::fill` holds the token of the fill in progress: a reservation's
//! token (also its commit ticket number) or a daemon token (promotions and
//! remote pulls, [`DAEMON_BIT`] set); every fill gets its own. A filling
//! entry stays while its fill is outstanding even when it is doomed, so the
//! filler's slot is never freed behind its back. Reviving a dead entry moves
//! whatever an earlier life still has outstanding to `Extra::stale`: a fill's
//! slot (still owned by its filler), or the pin of a promotion or write-back
//! (their slots are deferred). Completions identify their operation by the
//! slot they were handed and settle a stale operation without touching the
//! entry's current life; an entry is not removed while it has one.
//!
//! The slots of a reservation abandoned without a commit (TTL expiry,
//! session close) are quarantined: kept allocated until
//! `IndexConfig::quarantine_ms` has passed, then freed by `tick`. A
//! quarantined slot that is also deferred (pinned by a reader) enters the
//! quarantine when the last pin goes.
//!
//! # Retired slots and offline devices
//!
//! A retired fill's host slot is detached from its entry without being
//! released, so the allocator never hands it out again; only a per-class
//! counter remembers it. Taking a device offline marks it in the allocator
//! (no new disk slots) and drops its copies shard by shard, dooming blocks
//! that lose their last copy and then their subtrees, like `drop_copy`.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::ops::Bound;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use parking_lot::{Mutex, MutexGuard, RwLock};

use crate::alloc::PoolSlots;
use crate::index::*;
use crate::key::{BlockKey, SHARDS};
use crate::types::{ClassId, LeaseId, ReservationId, SessionId};

const NSHARDS: usize = SHARDS as usize;
const STRIPES: usize = 16;
/// `Entry::fill` of an entry nobody is filling.
const NO_FILL: u64 = 0;
/// Set in the tokens of daemon-owned fills (promotions, remote pulls).
const DAEMON_BIT: u64 = 1 << 63;
/// `Stale::Writeback::slot` of a write-back whose disk copy was dropped
/// before its entry was revived.
const UNKNOWN_SLOT: u32 = u32::MAX;

fn is_daemon(token: u64) -> bool {
    token & DAEMON_BIT != 0
}
/// Hint bit set when a shard's oldest candidate is protected.
const PROTECTED_HINT: u64 = 1 << 63;
const EMPTY: u64 = u64::MAX;

/// Block keys are already uniform hashes; one multiply spreads both halves
/// over the bits hashbrown uses (top bits for tags, low bits for buckets).
#[derive(Default, Clone, Copy)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = mix(self.0 ^ b as u64);
        }
    }

    fn write_u64(&mut self, v: u64) {
        self.0 = mix(self.0 ^ v);
    }

    fn write_u128(&mut self, v: u128) {
        self.0 = mix(self.0 ^ v as u64 ^ ((v >> 64) as u64).rotate_left(31));
    }
}

fn mix(x: u64) -> u64 {
    let y = x.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    y ^ (y >> 32)
}

type KeyMap<V> = HashMap<BlockKey, V, BuildHasherDefault<KeyHasher>>;

#[derive(Clone, Copy, Debug)]
struct HostCopy {
    slot: u32,
    generation: u32,
    ready: bool,
}

#[derive(Clone, Copy, Debug)]
struct DiskCopy {
    slot: u32,
    generation: u32,
    dev: u8,
    /// Position of `dev` among the class's devices.
    dev_idx: u8,
    ready: bool,
    /// Written by this process or verified since; recovered copies are
    /// checked once on promotion.
    trusted: bool,
}

/// A slot of a dropped copy, kept allocated while readers may still copy it.
#[derive(Clone, Copy, Debug)]
struct Deferred {
    class: u16,
    disk: Option<u8>,
    slot: u32,
    /// Non-zero: the slot is quarantined until then once it is released.
    until: NowMs,
}

/// An operation an earlier life of an entry started and has not finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stale {
    /// A fill's host slot, owned by its filler until it reports back.
    Fill { token: u64, class: u16, slot: u32, generation: u32 },
    /// A promotion's pin; its slots are deferred.
    Promotion { slot: u32, generation: u32 },
    /// A write-back's pin; its slots are deferred. `slot` is `UNKNOWN_SLOT`
    /// when the disk copy was dropped before the entry was revived.
    Writeback { dev: u8, slot: u32, generation: u32 },
}

/// Rarely present parts of an entry, boxed to keep entries small.
#[derive(Debug, Default)]
struct Extra {
    /// One item per lease pin.
    pinners: Vec<(SessionId, LeaseId)>,
    deferred: Vec<Deferred>,
    stale: Vec<Stale>,
}

#[derive(Debug)]
struct Entry {
    parent: BlockKey,
    /// Recency; larger is newer.
    tick: u64,
    /// Soft pin deadline, 0 for none.
    soft_until: NowMs,
    /// Token of the host fill in progress, `NO_FILL` for none (see the
    /// module documentation on fills).
    fill: u64,
    host: Option<HostCopy>,
    disk: Option<DiskCopy>,
    extra: Option<Box<Extra>>,
    /// Lease pins plus the daemon's own pins (promotion, write-back, and
    /// stale ones of earlier lives).
    pins: u32,
    hits: u32,
    depth: u32,
    /// Position in the shard's held list while held.
    held_pos: u32,
    /// Host incarnation; see the module documentation on leases.
    host_inc: u32,
    /// Index of the slot class.
    class: u16,
    doomed: bool,
    protected: bool,
    /// A promotion of this block is in flight and holds a pin.
    promoting: bool,
    /// A write-back of this block is in flight and holds a pin.
    writing: bool,
}

impl Entry {
    fn new(parent: BlockKey, class: u16, tick: u64, fill: u64) -> Self {
        Entry {
            parent,
            tick,
            soft_until: 0,
            fill,
            host: None,
            disk: None,
            extra: None,
            pins: 0,
            hits: 0,
            depth: 1,
            held_pos: 0,
            host_inc: 0,
            class,
            doomed: false,
            protected: false,
            promoting: false,
            writing: false,
        }
    }

    fn host_ready(&self) -> bool {
        self.host.is_some_and(|h| h.ready)
    }

    fn disk_ready(&self) -> bool {
        self.disk.is_some_and(|d| d.ready)
    }

    fn held(&self) -> bool {
        !self.doomed && (self.host_ready() || self.disk_ready())
    }

    /// Filling or holding a copy. A dead entry (doomed, or without copies and
    /// kept only for its pins) is not live and may be reused.
    fn live(&self) -> bool {
        !self.doomed && (self.host.is_some() || self.disk.is_some() || self.fill != NO_FILL)
    }

    fn extra(&mut self) -> &mut Extra {
        self.extra.get_or_insert_with(Default::default)
    }

    fn tidy(&mut self) {
        if self.extra.as_ref().is_some_and(|x| x.pinners.is_empty() && x.deferred.is_empty() && x.stale.is_empty()) {
            self.extra = None;
        }
    }

    fn has_stale(&self) -> bool {
        self.extra.as_ref().is_some_and(|x| !x.stale.is_empty())
    }

    /// Removes and returns the first stale operation `pick` selects.
    fn take_stale(&mut self, pick: impl Fn(&Stale) -> bool) -> Option<Stale> {
        let x = self.extra.as_mut()?;
        let i = x.stale.iter().position(pick)?;
        let op = x.stale.swap_remove(i);
        self.tidy();
        Some(op)
    }

    fn pinners(&self) -> &[(SessionId, LeaseId)] {
        self.extra.as_ref().map_or(&[], |x| &x.pinners)
    }

    fn defer(&mut self, disk: Option<u8>, slot: u32) {
        self.defer_until(disk, slot, 0);
    }

    fn defer_until(&mut self, disk: Option<u8>, slot: u32, until: NowMs) {
        let class = self.class;
        self.extra().deferred.push(Deferred { class, disk, slot, until });
    }

    /// Counts a read; returns true when it promoted the block to protected.
    fn hit(&mut self) -> bool {
        self.hits = self.hits.saturating_add(1);
        let promote = self.hits >= 2 && !self.protected;
        self.protected |= promote;
        promote
    }
}

fn waiters(e: &Entry) -> Vec<(SessionId, LeaseId)> {
    let mut w = e.pinners().to_vec();
    w.sort_unstable();
    w.dedup();
    w
}

#[derive(Debug)]
enum KidList {
    One(BlockKey),
    Many(Vec<BlockKey>),
}

/// Children of one parent key, stored in the parent's shard whether or not
/// the parent itself has an entry.
#[derive(Debug)]
struct Kids {
    live: u32,
    list: KidList,
}

impl Kids {
    fn push(&mut self, k: BlockKey) {
        match &mut self.list {
            KidList::One(a) => {
                let a = *a;
                self.list = KidList::Many(vec![a, k]);
            }
            KidList::Many(v) => v.push(k),
        }
    }

    /// Removes one occurrence of `k`; true when the list is now empty.
    fn remove(&mut self, k: BlockKey) -> bool {
        match &mut self.list {
            KidList::One(a) => {
                debug_assert_eq!(*a, k);
                *a == k
            }
            KidList::Many(v) => {
                if let Some(i) = v.iter().position(|x| *x == k) {
                    v.swap_remove(i);
                }
                v.is_empty()
            }
        }
    }

    fn keys(&self) -> Vec<BlockKey> {
        match &self.list {
            KidList::One(a) => vec![*a],
            KidList::Many(v) => v.clone(),
        }
    }
}

/// A change of a child, applied in its parent's shard.
#[derive(Clone, Copy, Debug)]
enum KidOp {
    Link { parent: BlockKey, child: BlockKey, live: bool },
    Unlink { parent: BlockKey, child: BlockKey, live: bool },
    Live { parent: BlockKey, live: bool },
}

impl KidOp {
    fn parent(&self) -> BlockKey {
        match *self {
            KidOp::Link { parent, .. } | KidOp::Unlink { parent, .. } | KidOp::Live { parent, .. } => parent,
        }
    }
}

/// Everything about an entry that shard-level structures index. Changes are
/// applied by comparing an entry's facets before and after a mutation, which
/// keeps every derived structure consistent with the entries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Facets {
    exists: bool,
    parent: BlockKey,
    class: u16,
    tick: u64,
    held: bool,
    held_pos: u32,
    live: bool,
    /// Eviction candidate segment of the host copy: 0 none, 1 probation,
    /// 2 protected. Likewise for the disk copy, on device `disk_dev`.
    host_seg: u8,
    disk_seg: u8,
    disk_dev: u8,
    wb: bool,
    filling: bool,
    pinned: bool,
    protected: bool,
}

#[derive(Debug, Default)]
struct ClassLru {
    host: [BTreeSet<(u64, BlockKey)>; 2],
    disk: Vec<[BTreeSet<(u64, BlockKey)>; 2]>,
    filling: u32,
    pinned: u32,
    protected: u32,
}

impl ClassLru {
    fn counter(&mut self, i: usize) -> &mut u32 {
        match i {
            0 => &mut self.filling,
            1 => &mut self.pinned,
            _ => &mut self.protected,
        }
    }
}

struct ShardState {
    entries: KeyMap<Entry>,
    kids: KeyMap<Kids>,
    held: Vec<BlockKey>,
    lru: Vec<ClassLru>,
    /// Write-back candidates, by recency.
    wb: BTreeSet<(u64, BlockKey)>,
    /// Soft pins by deadline.
    soft: BTreeSet<(NowMs, BlockKey)>,
    flips: VecDeque<Flip>,
    seq: u64,
    overflowed: bool,
}

struct Shard {
    state: Mutex<ShardState>,
    mail: Mutex<Vec<KidOp>>,
    has_mail: AtomicBool,
    /// Oldest eviction candidate per class and tier (see `hint_index`).
    hints: Box<[AtomicU64]>,
    /// Earliest soft pin deadline.
    soft_due: AtomicU64,
    /// Length of the held list, to size snapshot buffers before locking.
    held_count: AtomicUsize,
}

struct ClassMeta {
    /// First hint index of the class: host, then one per device.
    hint: usize,
    has_disks: bool,
    protected: AtomicU32,
    protected_budget: u32,
    /// Evictions: host copies, host last copies, disk copies, disk last copies.
    evicted: [AtomicU64; 4],
    retired: AtomicU32,
    quarantined: AtomicU32,
}

/// A host slot in quarantine until `until`.
#[derive(Clone, Copy, Debug)]
struct Quarantined {
    until: NowMs,
    class: u16,
    slot: u32,
}

#[derive(Debug)]
struct Lease {
    keys: Vec<BlockKey>,
    /// Host incarnation of each key when it was pinned.
    incs: Vec<u32>,
    /// Usable prefix as last observed; only ever shrinks.
    valid: usize,
    expires_at: NowMs,
}

#[derive(Debug)]
struct Resv {
    token: u64,
    keys: Vec<BlockKey>,
    expires_at: NowMs,
}

#[derive(Debug, Default)]
struct Sess {
    leases: HashMap<LeaseId, Lease>,
    res: HashMap<ReservationId, Resv>,
}

impl Sess {
    fn is_empty(&self) -> bool {
        self.leases.is_empty() && self.res.is_empty()
    }
}

/// Side effects of one call that are carried out after its locks are gone.
#[derive(Default)]
struct Ctx {
    /// Shards with new flips, for the notifier.
    dirty: u64,
    /// Shards whose mailbox received changes.
    mailed: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tier {
    Host,
    Disk(u8),
}

#[derive(Clone, Copy, Debug)]
enum Placed {
    Slot(SlotRef),
    Present,
    Full,
}

/// Sharded production index. See the module documentation.
pub struct ShardedIndex {
    cfg: IndexConfig,
    slots: PoolSlots,
    classes: Vec<ClassMeta>,
    shards: Box<[Shard]>,
    sessions: Box<[Mutex<HashMap<SessionId, Sess>>]>,
    clock: AtomicU64,
    next_token: AtomicU64,
    notify: RwLock<Option<FlipNotifier>>,
    lock_wait_ns: AtomicU64,
    evicted_last: AtomicU64,
    evicted_host: AtomicU64,
    reclaimed: AtomicU64,
    /// Soft pins reaped by evictions since the last `tick` report.
    soft_reaped: AtomicU64,
    leases: AtomicU64,
    reservations: AtomicU64,
    /// Last write-back candidate offered; the next call continues after it.
    wb_cursor: Mutex<(u64, BlockKey)>,
    /// Quarantined host slots (a leaf lock).
    quarantine: Mutex<Vec<Quarantined>>,
}

fn by_shard(n: usize, key: impl Fn(usize) -> BlockKey) -> Vec<(u16, u32)> {
    let mut v: Vec<(u16, u32)> = (0..n).map(|i| (key(i).shard(), i as u32)).collect();
    v.sort_unstable();
    v
}

fn bits(mut m: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        (m != 0).then(|| {
            let s = m.trailing_zeros() as usize;
            m &= m - 1;
            s
        })
    })
}

impl ShardedIndex {
    /// Builds an index; panics on an invalid configuration (see
    /// [`ShardedIndex::try_new`]).
    pub fn new(cfg: IndexConfig) -> Self {
        Self::try_new(cfg).expect("valid index configuration")
    }

    pub fn try_new(cfg: IndexConfig) -> Result<Self, IndexError> {
        let (hi, lo) = (cfg.high_watermark, cfg.low_watermark);
        if !(0.0..=1.0).contains(&hi) || !(0.0..=1.0).contains(&lo) || lo > hi {
            return Err(IndexError::Invalid(format!("watermarks must satisfy 0 <= low ({lo}) <= high ({hi}) <= 1")));
        }
        if !(0.0..=1.0).contains(&cfg.protected_fraction) {
            return Err(IndexError::Invalid(format!("protected_fraction {} outside [0, 1]", cfg.protected_fraction)));
        }
        let slots = PoolSlots::new(&cfg)?;
        if slots.classes.iter().any(|c| c.disks.len() > u8::MAX as usize) || slots.classes.len() > u16::MAX as usize {
            return Err(IndexError::Invalid("too many classes or devices".into()));
        }
        let mut hint = 0;
        let classes: Vec<ClassMeta> = slots
            .classes
            .iter()
            .map(|c| {
                let m = ClassMeta {
                    hint,
                    has_disks: !c.disks.is_empty(),
                    protected: AtomicU32::new(0),
                    protected_budget: if cfg.protected_fraction >= 1.0 {
                        u32::MAX
                    } else {
                        (cfg.protected_fraction as f64 * c.host.capacity() as f64).floor() as u32
                    },
                    evicted: Default::default(),
                    retired: AtomicU32::new(0),
                    quarantined: AtomicU32::new(0),
                };
                hint += 1 + c.disks.len();
                m
            })
            .collect();
        let shards = (0..NSHARDS)
            .map(|_| Shard {
                state: Mutex::new(ShardState {
                    entries: KeyMap::default(),
                    kids: KeyMap::default(),
                    held: Vec::new(),
                    lru: slots
                        .classes
                        .iter()
                        .map(|c| ClassLru { disk: (0..c.disks.len()).map(|_| Default::default()).collect(), ..Default::default() })
                        .collect(),
                    wb: BTreeSet::new(),
                    soft: BTreeSet::new(),
                    flips: VecDeque::new(),
                    seq: 0,
                    overflowed: false,
                }),
                mail: Mutex::new(Vec::new()),
                has_mail: AtomicBool::new(false),
                hints: (0..hint).map(|_| AtomicU64::new(EMPTY)).collect(),
                soft_due: AtomicU64::new(EMPTY),
                held_count: AtomicUsize::new(0),
            })
            .collect();
        Ok(ShardedIndex {
            cfg,
            slots,
            classes,
            shards,
            sessions: (0..STRIPES).map(|_| Mutex::new(HashMap::new())).collect(),
            clock: AtomicU64::new(1),
            next_token: AtomicU64::new(NO_FILL + 1),
            notify: RwLock::new(None),
            lock_wait_ns: AtomicU64::new(0),
            evicted_last: AtomicU64::new(0),
            evicted_host: AtomicU64::new(0),
            reclaimed: AtomicU64::new(0),
            soft_reaped: AtomicU64::new(0),
            leases: AtomicU64::new(0),
            reservations: AtomicU64::new(0),
            wb_cursor: Mutex::new((0, BlockKey::NONE)),
            quarantine: Mutex::new(Vec::new()),
        })
    }

    // ---- locking -------------------------------------------------------

    fn lock(&self, s: usize) -> MutexGuard<'_, ShardState> {
        let sh = &self.shards[s];
        let mut st = match sh.state.try_lock() {
            Some(g) => g,
            None => {
                let t = Instant::now();
                let g = sh.state.lock();
                self.lock_wait_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                g
            }
        };
        if sh.has_mail.load(Ordering::Acquire) {
            self.drain(&mut st, s);
        }
        st
    }

    fn drain(&self, st: &mut ShardState, s: usize) {
        let ops = {
            let mut m = self.shards[s].mail.lock();
            self.shards[s].has_mail.store(false, Ordering::Relaxed);
            std::mem::take(&mut *m)
        };
        let mut ctx = Ctx::default();
        for op in ops {
            self.apply_kid(st, s, op, &mut ctx);
        }
        debug_assert!(ctx.dirty == 0 && ctx.mailed == 0, "child bookkeeping has no further effects");
    }

    /// Delivers the mail a call posted and runs the notifier.
    fn finish(&self, ctx: Ctx) {
        for t in bits(ctx.mailed) {
            drop(self.lock(t));
        }
        if ctx.dirty != 0 {
            if let Some(n) = self.notify.read().as_ref() {
                for s in bits(ctx.dirty) {
                    n(s as u16);
                }
            }
        }
    }

    fn stripe(&self, holder: SessionId) -> MutexGuard<'_, HashMap<SessionId, Sess>> {
        self.sessions[mix(holder.0) as usize % STRIPES].lock()
    }

    /// Visits the indices of `order` shard by shard.
    fn visit(&self, order: &[(u16, u32)], ctx: &mut Ctx, mut f: impl FnMut(&mut ShardState, usize, usize, &mut Ctx)) {
        for run in order.chunk_by(|a, b| a.0 == b.0) {
            let s = run[0].0 as usize;
            let mut st = self.lock(s);
            for &(_, i) in run {
                f(&mut st, s, i as usize, ctx);
            }
        }
    }

    // ---- derived state -------------------------------------------------

    fn facets_of(&self, st: &ShardState, key: BlockKey) -> Facets {
        let Some(e) = st.entries.get(&key) else { return Facets::default() };
        let leaf = st.kids.get(&key).is_none_or(|k| k.live == 0);
        let (host_ready, disk_ready) = (e.host_ready(), e.disk_ready());
        // An entry an earlier life's writer still owns a slot of stays until
        // that writer reports, so it is not evicted meanwhile.
        let free = e.pins == 0 && !e.doomed && e.soft_until == 0 && !e.has_stale();
        let seg = 1 + e.protected as u8;
        Facets {
            exists: true,
            parent: e.parent,
            class: e.class,
            tick: e.tick,
            held: e.held(),
            held_pos: e.held_pos,
            live: e.live(),
            host_seg: if free && host_ready && e.fill == NO_FILL && (disk_ready || leaf) { seg } else { 0 },
            disk_seg: if free && disk_ready && (host_ready || leaf) { seg } else { 0 },
            disk_dev: e.disk.map_or(0, |d| d.dev_idx),
            wb: self.classes[e.class as usize].has_disks && host_ready && e.disk.is_none() && e.fill == NO_FILL && !e.doomed && !e.writing,
            filling: e.host.is_some_and(|h| !h.ready),
            pinned: e.host.is_some() && e.pins > 0,
            protected: e.protected && host_ready && !e.doomed,
        }
    }

    /// Brings every shard structure in line with `key`'s entry, which had
    /// `before` facets before the caller changed it (or created or removed it).
    fn sync(&self, st: &mut ShardState, s: usize, key: BlockKey, before: Facets, ctx: &mut Ctx) {
        let after = self.facets_of(st, key);
        if before == after {
            return;
        }
        if before.held != after.held {
            if after.held {
                st.held.push(key);
                let pos = (st.held.len() - 1) as u32;
                st.entries.get_mut(&key).expect("held entry").held_pos = pos;
            } else {
                let pos = before.held_pos as usize;
                debug_assert_eq!(st.held[pos], key);
                st.held.swap_remove(pos);
                if let Some(&moved) = st.held.get(pos) {
                    st.entries.get_mut(&moved).expect("held entry").held_pos = pos as u32;
                }
            }
            self.shards[s].held_count.store(st.held.len(), Ordering::Relaxed);
            let parent = if after.exists { after.parent } else { before.parent };
            self.push_flip(st, Flip { key, parent, present: after.held, seq: 0 });
            ctx.dirty |= 1 << s;
        }
        if (before.host_seg, before.tick, before.class) != (after.host_seg, after.tick, after.class) {
            if before.host_seg > 0 {
                st.lru[before.class as usize].host[before.host_seg as usize - 1].remove(&(before.tick, key));
                self.refresh_hint(st, s, before.class, Tier::Host);
            }
            if after.host_seg > 0 {
                st.lru[after.class as usize].host[after.host_seg as usize - 1].insert((after.tick, key));
                self.refresh_hint(st, s, after.class, Tier::Host);
            }
        }
        if (before.disk_seg, before.disk_dev, before.tick, before.class) != (after.disk_seg, after.disk_dev, after.tick, after.class) {
            if before.disk_seg > 0 {
                st.lru[before.class as usize].disk[before.disk_dev as usize][before.disk_seg as usize - 1].remove(&(before.tick, key));
                self.refresh_hint(st, s, before.class, Tier::Disk(before.disk_dev));
            }
            if after.disk_seg > 0 {
                st.lru[after.class as usize].disk[after.disk_dev as usize][after.disk_seg as usize - 1].insert((after.tick, key));
                self.refresh_hint(st, s, after.class, Tier::Disk(after.disk_dev));
            }
        }
        if (before.wb, before.tick) != (after.wb, after.tick) {
            if before.wb {
                st.wb.remove(&(before.tick, key));
            }
            if after.wb {
                st.wb.insert((after.tick, key));
            }
        }
        let counted = |f: &Facets| [f.filling, f.pinned, f.protected];
        let (b, a) = (counted(&before), counted(&after));
        if b != a || before.class != after.class {
            for (i, (&was, &is)) in b.iter().zip(&a).enumerate() {
                if was {
                    *st.lru[before.class as usize].counter(i) -= 1;
                    if i == 2 {
                        self.classes[before.class as usize].protected.fetch_sub(1, Ordering::Relaxed);
                    }
                }
                if is {
                    *st.lru[after.class as usize].counter(i) += 1;
                    if i == 2 {
                        self.classes[after.class as usize].protected.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
        // Last, so a parent in this shard sees this entry's final state.
        if before.exists && after.exists && before.parent == after.parent {
            if before.live != after.live {
                self.post(st, s, KidOp::Live { parent: after.parent, live: after.live }, ctx);
            }
        } else {
            if before.exists {
                self.post(st, s, KidOp::Unlink { parent: before.parent, child: key, live: before.live }, ctx);
            }
            if after.exists {
                self.post(st, s, KidOp::Link { parent: after.parent, child: key, live: after.live }, ctx);
            }
        }
    }

    fn hint_index(&self, class: u16, tier: Tier) -> usize {
        self.classes[class as usize].hint + match tier {
            Tier::Host => 0,
            Tier::Disk(d) => 1 + d as usize,
        }
    }

    fn refresh_hint(&self, st: &ShardState, s: usize, class: u16, tier: Tier) {
        let l = &st.lru[class as usize];
        let sets = match tier {
            Tier::Host => &l.host,
            Tier::Disk(d) => &l.disk[d as usize],
        };
        let v = match (sets[0].first(), sets[1].first()) {
            (Some(&(t, _)), _) => t.min(PROTECTED_HINT - 2),
            (None, Some(&(t, _))) => PROTECTED_HINT | t.min(PROTECTED_HINT - 2),
            (None, None) => EMPTY,
        };
        self.shards[s].hints[self.hint_index(class, tier)].store(v, Ordering::Relaxed);
    }

    fn push_flip(&self, st: &mut ShardState, mut f: Flip) {
        st.seq += 1;
        f.seq = st.seq;
        if st.flips.len() >= self.cfg.flip_backlog.max(1) {
            st.flips.pop_front();
            st.overflowed = true;
        }
        st.flips.push_back(f);
    }

    /// Sends a child change to its parent's shard (applied at once when the
    /// parent shard is the one already locked).
    fn post(&self, st: &mut ShardState, s: usize, op: KidOp, ctx: &mut Ctx) {
        let parent = op.parent();
        if parent == BlockKey::NONE {
            return;
        }
        let t = parent.shard() as usize;
        if t == s {
            self.apply_kid(st, s, op, ctx);
        } else {
            let sh = &self.shards[t];
            let mut m = sh.mail.lock();
            m.push(op);
            sh.has_mail.store(true, Ordering::Release);
            drop(m);
            ctx.mailed |= 1 << t;
        }
    }

    fn apply_kid(&self, st: &mut ShardState, s: usize, op: KidOp, ctx: &mut Ctx) {
        let parent = op.parent();
        let before = self.facets_of(st, parent);
        let was = st.kids.get(&parent).map_or(0, |k| k.live);
        match op {
            KidOp::Link { child, live, .. } => match st.kids.get_mut(&parent) {
                Some(k) => {
                    k.push(child);
                    k.live += live as u32;
                }
                None => {
                    st.kids.insert(parent, Kids { live: live as u32, list: KidList::One(child) });
                }
            },
            KidOp::Unlink { child, live, .. } => {
                let Some(k) = st.kids.get_mut(&parent) else {
                    debug_assert!(false, "unlink of an unknown child");
                    return;
                };
                debug_assert!(k.live >= live as u32);
                k.live = k.live.saturating_sub(live as u32);
                if k.remove(child) {
                    debug_assert_eq!(k.live, 0);
                    st.kids.remove(&parent);
                }
            }
            KidOp::Live { live, .. } => {
                let Some(k) = st.kids.get_mut(&parent) else {
                    debug_assert!(false, "live change of an unknown child");
                    return;
                };
                if live {
                    k.live += 1;
                } else {
                    debug_assert!(k.live > 0);
                    k.live = k.live.saturating_sub(1);
                }
            }
        }
        let now = st.kids.get(&parent).map_or(0, |k| k.live);
        if (was == 0) != (now == 0) && before.exists {
            self.sync(st, s, parent, before, ctx);
        }
    }

    /// Applies `f` to `key`'s entry and resynchronizes; `None` if absent.
    fn modify<R>(&self, st: &mut ShardState, s: usize, key: BlockKey, ctx: &mut Ctx, f: impl FnOnce(&mut Entry) -> R) -> Option<R> {
        let before = self.facets_of(st, key);
        let r = f(st.entries.get_mut(&key)?);
        self.sync(st, s, key, before, ctx);
        Some(r)
    }

    fn insert_entry(&self, st: &mut ShardState, s: usize, key: BlockKey, e: Entry, ctx: &mut Ctx) {
        debug_assert!(!st.entries.contains_key(&key));
        st.entries.insert(key, e);
        self.sync(st, s, key, Facets::default(), ctx);
    }

    fn remove_entry(&self, st: &mut ShardState, s: usize, key: BlockKey, ctx: &mut Ctx) {
        let before = self.facets_of(st, key);
        let Some(e) = st.entries.remove(&key) else { return };
        debug_assert_eq!(e.pins, 0);
        debug_assert!(e.fill == NO_FILL && !e.has_stale(), "entries are removed only when no writer owns their slots");
        if e.soft_until != 0 {
            st.soft.remove(&(e.soft_until, key));
        }
        if let Some(h) = e.host {
            self.free(Deferred { class: e.class, disk: None, slot: h.slot, until: 0 });
        }
        if let Some(d) = e.disk {
            self.free(Deferred { class: e.class, disk: Some(d.dev_idx), slot: d.slot, until: 0 });
        }
        for d in e.extra.map(|x| x.deferred).unwrap_or_default() {
            self.free(d);
        }
        self.sync(st, s, key, before, ctx);
    }

    /// Removes a dead entry without pins whose slots no writer owns, or frees
    /// an unpinned entry's deferred slots.
    fn maybe_remove(&self, st: &mut ShardState, s: usize, key: BlockKey, ctx: &mut Ctx) {
        let Some(e) = st.entries.get_mut(&key) else { return };
        if e.pins > 0 {
            return;
        }
        let owned = e.fill != NO_FILL || e.has_stale();
        if !owned && (e.doomed || (e.host.is_none() && e.disk.is_none())) {
            self.remove_entry(st, s, key, ctx);
        } else if let Some(x) = e.extra.as_mut() {
            let deferred = std::mem::take(&mut x.deferred);
            e.tidy();
            for d in deferred {
                self.free(d);
            }
        }
    }

    fn free(&self, d: Deferred) {
        let c = &self.slots.classes[d.class as usize];
        match d.disk {
            None if d.until != 0 => {
                self.classes[d.class as usize].quarantined.fetch_add(1, Ordering::Relaxed);
                self.quarantine.lock().push(Quarantined { until: d.until, class: d.class, slot: d.slot });
            }
            None => c.host.release(d.slot),
            Some(i) => c.disks[i as usize].slots.release(d.slot),
        }
    }

    /// When the slots of a reservation abandoned at `now` leave quarantine.
    fn quarantine_until(&self, now: NowMs) -> NowMs {
        match self.cfg.quarantine_ms {
            0 => 0,
            q => now.saturating_add(q as u64).max(1),
        }
    }

    /// Frees quarantined slots whose quarantine ended by `now`.
    fn release_quarantine(&self, now: NowMs) {
        let due: Vec<Quarantined> = {
            let mut q = self.quarantine.lock();
            if q.iter().all(|x| x.until > now) {
                return;
            }
            let (due, keep): (Vec<_>, Vec<_>) = q.drain(..).partition(|x| x.until <= now);
            *q = keep;
            due
        };
        for x in due {
            self.classes[x.class as usize].quarantined.fetch_sub(1, Ordering::Relaxed);
            self.slots.classes[x.class as usize].host.release(x.slot);
        }
    }

    fn daemon_token(&self) -> u64 {
        self.next_token.fetch_add(1, Ordering::Relaxed) | DAEMON_BIT
    }

    fn unpin(&self, st: &mut ShardState, s: usize, key: BlockKey, lease: Option<(SessionId, LeaseId)>, ctx: &mut Ctx) {
        let done = self.modify(st, s, key, ctx, |e| {
            debug_assert!(e.pins > 0);
            e.pins = e.pins.saturating_sub(1);
            if let Some(id) = lease {
                if let Some(x) = e.extra.as_mut() {
                    if let Some(i) = x.pinners.iter().position(|p| *p == id) {
                        x.pinners.swap_remove(i);
                    }
                }
                e.tidy();
            }
        });
        debug_assert!(done.is_some(), "pinned entries stay until unpinned");
        self.maybe_remove(st, s, key, ctx);
    }

    fn host_ref(&self, class: u16, h: HostCopy) -> SlotRef {
        SlotRef { class: self.slots.classes[class as usize].id, slot: h.slot, generation: h.generation }
    }

    fn disk_ref(&self, class: u16, d: DiskCopy) -> SlotRef {
        SlotRef { class: self.slots.classes[class as usize].id, slot: d.slot, generation: d.generation }
    }

    fn class_index(&self, id: ClassId) -> Option<u16> {
        self.slots.class(id).map(|(i, _)| i as u16)
    }

    fn ttl(&self, ttl_ms: u32) -> Result<u64, IndexError> {
        if ttl_ms == 0 {
            return Err(IndexError::Invalid("ttl must be positive".into()));
        }
        Ok(ttl_ms.min(self.cfg.max_ttl_ms) as u64)
    }

    // ---- fills ---------------------------------------------------------

    /// Ends the fill `token` owns: the host copy is freed (or deferred while
    /// pinned), quarantined until `until` when non-zero, and leases that
    /// pinned it are cut. A stale fill of `token` only gives its slot back.
    fn abandon_fill(&self, st: &mut ShardState, s: usize, key: BlockKey, token: u64, until: NowMs, ctx: &mut Ctx) {
        let Some(e) = st.entries.get(&key) else { return };
        if e.fill != token {
            let before = self.facets_of(st, key);
            let taken = st.entries.get_mut(&key).and_then(|e| e.take_stale(|x| matches!(*x, Stale::Fill { token: t, .. } if t == token)));
            if let Some(Stale::Fill { class, slot, .. }) = taken {
                self.sync(st, s, key, before, ctx);
                self.free(Deferred { class, disk: None, slot, until });
                self.maybe_remove(st, s, key, ctx);
            }
            return;
        }
        let freed = self.modify(st, s, key, ctx, |e| {
            e.fill = NO_FILL;
            e.host_inc = e.host_inc.wrapping_add(1);
            let h = e.host.take()?;
            if e.pins == 0 {
                Some(Deferred { class: e.class, disk: None, slot: h.slot, until })
            } else {
                e.defer_until(None, h.slot, until);
                None
            }
        });
        if let Some(d) = freed.flatten() {
            self.free(d);
        }
        self.maybe_remove(st, s, key, ctx);
    }

    fn publish_fill(&self, st: &mut ShardState, s: usize, key: BlockKey, token: u64, ctx: &mut Ctx) -> FillOutcome {
        let Some(e) = st.entries.get(&key) else { return FillOutcome::default() };
        if e.fill != token || e.doomed {
            // The filler is done with the slot either way.
            self.abandon_fill(st, s, key, token, 0, ctx);
            return FillOutcome::default();
        }
        let waiters = waiters(e);
        let has_host = e.host.is_some();
        self.modify(st, s, key, ctx, |e| {
            e.fill = NO_FILL;
            if let Some(h) = e.host.as_mut() {
                h.ready = true;
            }
        });
        if !has_host {
            self.maybe_remove(st, s, key, ctx);
        }
        FillOutcome { published: has_host, waiters }
    }

    fn abandon_keys(&self, keys: &[(BlockKey, u64)], until: NowMs, ctx: &mut Ctx) {
        let order = by_shard(keys.len(), |i| keys[i].0);
        self.visit(&order, ctx, |st, s, i, ctx| self.abandon_fill(st, s, keys[i].0, keys[i].1, until, ctx));
    }

    fn unpin_keys(&self, keys: &[(BlockKey, (SessionId, LeaseId))], ctx: &mut Ctx) {
        let order = by_shard(keys.len(), |i| keys[i].0);
        self.visit(&order, ctx, |st, s, i, ctx| self.unpin(st, s, keys[i].0, Some(keys[i].1), ctx));
    }

    /// Reuses a dead entry for a new fill.
    #[allow(clippy::too_many_arguments)]
    fn revive(&self, st: &mut ShardState, s: usize, key: BlockKey, parent: BlockKey, class: u16, tick: u64, token: u64, ctx: &mut Ctx) {
        let soft = st.entries[&key].soft_until;
        if soft != 0 {
            st.soft.remove(&(soft, key));
        }
        self.modify(st, s, key, ctx, |e| {
            let old = std::mem::replace(&mut e.fill, token);
            let class0 = e.class;
            if let Some(h) = e.host.take() {
                if old != NO_FILL && !e.promoting {
                    // The earlier filler still owns its slot.
                    e.extra().stale.push(Stale::Fill { token: old, class: class0, slot: h.slot, generation: h.generation });
                } else {
                    e.defer(None, h.slot);
                }
                if e.promoting {
                    e.extra().stale.push(Stale::Promotion { slot: h.slot, generation: h.generation });
                }
            }
            debug_assert!(!e.promoting || e.has_stale(), "a promotion keeps its host slot");
            if e.writing {
                let (dev, slot, generation) = e.disk.filter(|d| !d.ready).map_or((0, UNKNOWN_SLOT, 0), |d| (d.dev, d.slot, d.generation));
                e.extra().stale.push(Stale::Writeback { dev, slot, generation });
            }
            if let Some(d) = e.disk.take() {
                e.defer(Some(d.dev_idx), d.slot);
            }
            e.promoting = false;
            e.writing = false;
            e.parent = parent;
            e.class = class;
            e.tick = tick;
            e.soft_until = 0;
            e.hits = 0;
            e.depth = 1;
            e.doomed = false;
            e.protected = false;
            e.host_inc = e.host_inc.wrapping_add(1);
        });
        self.maybe_remove(st, s, key, ctx);
    }

    /// `retire_fill` of a promotion: like a failed one, except that its host
    /// slot is retired.
    fn retire_promotion(&self, mut st: MutexGuard<'_, ShardState>, s: usize, key: BlockKey, slot: SlotRef, mut ctx: Ctx) -> FillOutcome {
        let host = (slot.slot, slot.generation);
        let cls = self.class_index(slot.class);
        let stale = st
            .entries
            .get_mut(&key)
            .and_then(|e| e.take_stale(|x| matches!(*x, Stale::Promotion { slot, generation } if (slot, generation) == host)))
            .is_some();
        let mut kids = None;
        let out = if stale {
            // Its host slot waits among the deferred ones.
            let e = st.entries.get_mut(&key).expect("entry with a stale promotion");
            if let Some(x) = e.extra.as_mut() {
                if let Some(i) = x.deferred.iter().position(|d| d.disk.is_none() && Some(d.class) == cls && d.slot == slot.slot) {
                    x.deferred.swap_remove(i);
                    self.classes[cls.expect("class of a handed-out slot") as usize].retired.fetch_add(1, Ordering::Relaxed);
                }
            }
            e.tidy();
            self.unpin(&mut st, s, key, None, &mut ctx);
            FillOutcome::default()
        } else if st.entries.get(&key).is_some_and(|e| e.promoting && e.host.is_some_and(|h| (h.slot, h.generation) == host)) {
            let waiters = waiters(&st.entries[&key]);
            let class = self.modify(&mut st, s, key, &mut ctx, |e| {
                e.fill = NO_FILL;
                e.promoting = false;
                e.host_inc = e.host_inc.wrapping_add(1);
                // The slot leaves the entry without being released.
                e.host = None;
                if let Some(d) = e.disk.take() {
                    e.defer(Some(d.dev_idx), d.slot);
                }
                e.class
            });
            if let Some(c) = class {
                self.classes[c as usize].retired.fetch_add(1, Ordering::Relaxed);
            }
            kids = self.doom_local(&mut st, s, key, &mut ctx);
            self.unpin(&mut st, s, key, None, &mut ctx);
            FillOutcome { published: false, waiters }
        } else {
            FillOutcome::default()
        };
        drop(st);
        if let Some(k) = kids {
            self.doom_subtrees(k, &mut ctx);
        }
        self.finish(ctx);
        out
    }

    /// The remote fill of `key` into `slot` if it is the key's current
    /// fill: its recorded parent and token.
    fn current_fill(&self, st: &ShardState, key: BlockKey, slot: SlotRef) -> Option<(BlockKey, u64)> {
        let e = st.entries.get(&key)?;
        let ours = is_daemon(e.fill)
            && !e.promoting
            && self.slots.classes[e.class as usize].id == slot.class
            && e.host.is_some_and(|h| !h.ready && h.slot == slot.slot && h.generation == slot.generation);
        ours.then_some((e.parent, e.fill))
    }

    /// Settles a stale remote fill of `key` into `slot`: the slot is freed,
    /// or retired. False when there is none.
    fn end_stale_fill(&self, st: &mut ShardState, s: usize, key: BlockKey, slot: SlotRef, retire: bool, ctx: &mut Ctx) -> bool {
        let Some(cls) = self.class_index(slot.class) else { return false };
        let before = self.facets_of(st, key);
        let Some(e) = st.entries.get_mut(&key) else { return false };
        let pick = |x: &Stale| matches!(*x, Stale::Fill { token, class, slot: sl, generation } if is_daemon(token) && class == cls && sl == slot.slot && generation == slot.generation);
        if e.take_stale(pick).is_none() {
            return false;
        }
        self.sync(st, s, key, before, ctx);
        if retire {
            self.classes[cls as usize].retired.fetch_add(1, Ordering::Relaxed);
        } else {
            self.free(Deferred { class: cls, disk: None, slot: slot.slot, until: 0 });
        }
        self.maybe_remove(st, s, key, ctx);
        true
    }

    fn depth_of(&self, key: BlockKey) -> u32 {
        if key == BlockKey::NONE {
            return 0;
        }
        self.lock(key.shard() as usize).entries.get(&key).map_or(0, |e| e.depth)
    }

    /// Creates host fills owned by `token` for blocks nobody holds or fills:
    /// entries first (so concurrent writers see the blocks as present), then
    /// slots (evicting outside any shard lock), then the slots are attached.
    fn insert_fills(&self, class: u16, blocks: &[(BlockKey, BlockKey)], numa: Option<u16>, token: u64, now: NowMs, ctx: &mut Ctx) -> Vec<Placed> {
        let n = blocks.len();
        if n == 0 {
            return Vec::new();
        }
        // A chain gets ticks tail-oldest, so it is evicted from its end.
        let base = self.clock.fetch_add(n as u64, Ordering::Relaxed);
        let tick = |i: usize| base + (n - 1 - i) as u64;
        let mut first: KeyMap<u32> = KeyMap::default();
        for (i, b) in blocks.iter().enumerate() {
            first.entry(b.0).or_insert(i as u32);
        }
        let mut ext: Vec<BlockKey> = blocks.iter().map(|b| b.1).filter(|p| *p != BlockKey::NONE && !first.contains_key(p)).collect();
        ext.sort_unstable();
        ext.dedup();
        let mut ext_depth: KeyMap<u32> = KeyMap::default();
        let order = by_shard(ext.len(), |i| ext[i]);
        self.visit(&order, ctx, |st, _, i, _| {
            ext_depth.insert(ext[i], st.entries.get(&ext[i]).map_or(0, |e| e.depth));
        });

        let mut placed = vec![Placed::Present; n];
        let mut inserted = vec![false; n];
        let mut depth = vec![0u32; n];
        let order = by_shard(n, |i| blocks[i].0);
        self.visit(&order, ctx, |st, s, i, ctx| {
            let (key, parent) = blocks[i];
            if first[&key] != i as u32 {
                return;
            }
            match st.entries.get(&key).map(|e| (e.live(), e.depth)) {
                Some((true, d)) => depth[i] = d,
                Some((false, _)) => {
                    self.revive(st, s, key, parent, class, tick(i), token, ctx);
                    inserted[i] = true;
                }
                None => {
                    self.insert_entry(st, s, key, Entry::new(parent, class, tick(i), token), ctx);
                    inserted[i] = true;
                }
            }
        });
        for i in 0..n {
            if inserted[i] {
                let p = blocks[i].1;
                let pd = if p == BlockKey::NONE {
                    0
                } else if let Some(&j) = first.get(&p) {
                    depth[j as usize]
                } else {
                    ext_depth.get(&p).copied().unwrap_or(0)
                };
                depth[i] = pd + 1;
            }
        }

        let mut slots: Vec<Option<SlotRef>> = vec![None; n];
        for i in (0..n).filter(|&i| inserted[i]) {
            match self.alloc_host(class, numa, now, ctx) {
                Some(r) => slots[i] = Some(r),
                None => break,
            }
        }

        let mine: Vec<usize> = (0..n).filter(|&i| inserted[i]).collect();
        let order = by_shard(mine.len(), |j| blocks[mine[j]].0);
        self.visit(&order, ctx, |st, s, j, ctx| {
            let i = mine[j];
            let key = blocks[i].0;
            let ours = st.entries.get(&key).is_some_and(|e| e.fill == token && e.host.is_none());
            placed[i] = match (ours, slots[i]) {
                (true, Some(r)) => {
                    let d = depth[i];
                    self.modify(st, s, key, ctx, |e| {
                        e.host = Some(HostCopy { slot: r.slot, generation: r.generation, ready: false });
                        e.depth = d;
                    });
                    Placed::Slot(r)
                }
                (true, None) => {
                    self.modify(st, s, key, ctx, |e| e.fill = NO_FILL);
                    self.maybe_remove(st, s, key, ctx);
                    Placed::Full
                }
                (false, slot) => {
                    if let Some(r) = slot {
                        self.free(Deferred { class, disk: None, slot: r.slot, until: 0 });
                    }
                    Placed::Full
                }
            };
        });
        placed
    }

    // ---- eviction and allocation ---------------------------------------

    fn alloc_host(&self, class: u16, numa: Option<u16>, now: NowMs, ctx: &mut Ctx) -> Option<SlotRef> {
        let c = &self.slots.classes[class as usize];
        loop {
            if let Some((slot, generation)) = c.host.alloc(numa) {
                return Some(SlotRef { class: c.id, slot, generation });
            }
            if !self.evict(class, Tier::Host, now, ctx) {
                return None;
            }
        }
    }

    fn alloc_disk(&self, class: u16, now: NowMs, ctx: &mut Ctx) -> Option<(u8, SlotRef)> {
        let c = &self.slots.classes[class as usize];
        for d in c.disk_order() {
            loop {
                if let Some((slot, generation)) = c.disks[d].slots.alloc(None) {
                    return Some((d as u8, SlotRef { class: c.id, slot, generation }));
                }
                if !self.evict(class, Tier::Disk(d as u8), now, ctx) {
                    break;
                }
            }
        }
        None
    }

    /// Evicts the oldest candidate copy of `class` on `tier` across all
    /// shards; false when nothing is evictable.
    fn evict(&self, class: u16, tier: Tier, now: NowMs, ctx: &mut Ctx) -> bool {
        let reaped = self.reap_due_soft_pins(now, ctx);
        self.soft_reaped.fetch_add(reaped as u64, Ordering::Relaxed);
        for s in 0..NSHARDS {
            if self.shards[s].has_mail.load(Ordering::Acquire) {
                drop(self.lock(s));
            }
        }
        let h = self.hint_index(class, tier);
        let mut tried = 0u64;
        loop {
            let mut best = (EMPTY, NSHARDS);
            for s in 0..NSHARDS {
                if tried >> s & 1 == 0 {
                    let v = self.shards[s].hints[h].load(Ordering::Relaxed);
                    if v < best.0 {
                        best = (v, s);
                    }
                }
            }
            let (v, s) = best;
            if v == EMPTY {
                return false;
            }
            let mut st = self.lock(s);
            let l = &st.lru[class as usize];
            let sets = match tier {
                Tier::Host => &l.host,
                Tier::Disk(d) => &l.disk[d as usize],
            };
            match sets[0].first().or_else(|| sets[1].first()).map(|&(_, k)| k) {
                Some(key) => {
                    self.evict_key(&mut st, s, key, tier, ctx);
                    return true;
                }
                None => {
                    self.refresh_hint(&st, s, class, tier);
                    tried |= 1 << s;
                }
            }
        }
    }

    fn evict_key(&self, st: &mut ShardState, s: usize, key: BlockKey, tier: Tier, ctx: &mut Ctx) {
        let e = &st.entries[&key];
        let last = match tier {
            Tier::Host => !e.disk_ready(),
            Tier::Disk(_) => !e.host_ready(),
        };
        let counter = 2 * matches!(tier, Tier::Disk(_)) as usize + last as usize;
        self.classes[e.class as usize].evicted[counter].fetch_add(1, Ordering::Relaxed);
        if last {
            self.evicted_last.fetch_add(1, Ordering::Relaxed);
            self.remove_entry(st, s, key, ctx);
            return;
        }
        let freed = self.modify(st, s, key, ctx, |e| match tier {
            Tier::Host => e.host.take().map(|h| Deferred { class: e.class, disk: None, slot: h.slot, until: 0 }),
            Tier::Disk(_) => e.disk.take().map(|d| Deferred { class: e.class, disk: Some(d.dev_idx), slot: d.slot, until: 0 }),
        });
        if let Some(d) = freed.flatten() {
            self.free(d);
        }
        if tier == Tier::Host {
            self.evicted_host.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn reap_soft(&self, st: &mut ShardState, s: usize, now: NowMs, ctx: &mut Ctx) -> u32 {
        let mut n = 0;
        while let Some(&(t, key)) = st.soft.first() {
            if t > now {
                break;
            }
            st.soft.pop_first();
            if st.entries.get(&key).is_some_and(|e| e.soft_until == t) {
                self.modify(st, s, key, ctx, |e| e.soft_until = 0);
                n += 1;
            }
        }
        self.shards[s].soft_due.store(st.soft.first().map_or(EMPTY, |x| x.0), Ordering::Relaxed);
        n
    }

    fn reap_due_soft_pins(&self, now: NowMs, ctx: &mut Ctx) -> u32 {
        let mut n = 0;
        for s in 0..NSHARDS {
            if self.shards[s].soft_due.load(Ordering::Relaxed) <= now {
                let mut st = self.lock(s);
                n += self.reap_soft(&mut st, s, now, ctx);
            }
        }
        n
    }

    fn enforce_protected(&self, st: &mut ShardState, s: usize, class: u16, ctx: &mut Ctx) {
        let meta = &self.classes[class as usize];
        while meta.protected.load(Ordering::Relaxed) > meta.protected_budget {
            let Some(&(_, k)) = st.lru[class as usize].host[1].first() else { break };
            self.modify(st, s, k, ctx, |e| e.protected = false);
        }
    }

    // ---- doom ----------------------------------------------------------

    /// Makes `key` invisible and reclaims it once unpinned; returns its
    /// children, or `None` if it was already doomed or absent.
    fn doom_local(&self, st: &mut ShardState, s: usize, key: BlockKey, ctx: &mut Ctx) -> Option<Vec<BlockKey>> {
        if st.entries.get(&key)?.doomed {
            return None;
        }
        self.modify(st, s, key, ctx, |e| {
            e.doomed = true;
            e.host_inc = e.host_inc.wrapping_add(1);
        });
        let kids = st.kids.get(&key).map(Kids::keys).unwrap_or_default();
        self.maybe_remove(st, s, key, ctx);
        Some(kids)
    }

    /// Dooms the subtrees rooted at `frontier`; returns the entries doomed.
    fn doom_subtrees(&self, mut frontier: Vec<BlockKey>, ctx: &mut Ctx) -> usize {
        let mut n = 0;
        while !frontier.is_empty() {
            let order = by_shard(frontier.len(), |i| frontier[i]);
            let mut next = Vec::new();
            self.visit(&order, ctx, |st, s, i, ctx| {
                if let Some(k) = self.doom_local(st, s, frontier[i], ctx) {
                    n += 1;
                    next.extend(k);
                }
            });
            frontier = next;
        }
        self.reclaimed.fetch_add(n as u64, Ordering::Relaxed);
        n
    }

    /// Replaces `keys` with shard `s`'s held keys under its lock and returns
    /// the shard sequence they correspond to.
    fn copy_held(&self, s: usize, keys: &mut Vec<BlockKey>) -> u64 {
        let st = self.lock(s);
        keys.clear();
        keys.extend_from_slice(&st.held);
        st.seq
    }

    // ---- write-back scan -----------------------------------------------

    /// Up to `per_shard` candidates of every shard in `(lower, upper]`,
    /// merged in recency order and cut where the merge stops being exact.
    /// The flag tells whether the range is exhausted.
    #[allow(clippy::type_complexity)]
    fn wb_round(&self, lower: Option<(u64, BlockKey)>, upper: Option<(u64, BlockKey)>, per_shard: usize) -> (Vec<((u64, BlockKey), WritebackCandidate)>, bool) {
        let lo = lower.map_or(Bound::Unbounded, Bound::Excluded);
        let hi = upper.map_or(Bound::Unbounded, Bound::Included);
        let mut all = Vec::new();
        let mut safe: Option<(u64, BlockKey)> = None;
        for s in 0..NSHARDS {
            let st = self.lock(s);
            let mut taken = 0;
            let mut last = None;
            let offerable = |k: &BlockKey| self.slots.classes[st.entries[k].class as usize].has_online_disk();
            for &(t, k) in st.wb.range((lo, hi)).filter(|(_, k)| offerable(k)).take(per_shard) {
                let e = &st.entries[&k];
                let c = &self.slots.classes[e.class as usize];
                all.push(((t, k), WritebackCandidate { key: k, parent: e.parent, class: c.id, hits: e.hits, depth: e.depth, host_usage: c.host.usage() }));
                taken += 1;
                last = Some((t, k));
            }
            if taken == per_shard {
                let last = last.expect("taken > 0");
                safe = Some(safe.map_or(last, |x| x.min(last)));
            }
        }
        all.sort_unstable_by_key(|x| x.0);
        if let Some(b) = safe {
            all.retain(|x| x.0 <= b);
        }
        (all, safe.is_none())
    }
}

impl BlockIndex for ShardedIndex {
    fn scan(&self, keys: &[BlockKey]) -> Vec<Presence> {
        let mut ctx = Ctx::default();
        let mut res = vec![None; keys.len()];
        let order = by_shard(keys.len(), |i| keys[i]);
        self.visit(&order, &mut ctx, |st, _, i, _| {
            res[i] = st.entries.get(&keys[i]).filter(|e| !e.doomed).and_then(|e| match (e.host, e.disk) {
                (Some(h), _) if h.ready => Some(Presence::HostReady(self.host_ref(e.class, h))),
                (Some(_), _) => Some(Presence::HostFilling),
                (None, Some(d)) if d.ready => Some(Presence::Disk { dev: d.dev }),
                // A fill whose slot is being allocated (another caller's
                // `begin_fills` between its passes over the shards): the
                // key is taken, so it is filling, not absent.
                (None, _) if e.fill != NO_FILL => Some(Presence::HostFilling),
                _ => None,
            });
        });
        self.finish(ctx);
        res.into_iter().map_while(|p| p).collect()
    }

    fn held_prefix(&self, keys: &[BlockKey]) -> usize {
        let mut ctx = Ctx::default();
        let mut held = vec![false; keys.len()];
        let order = by_shard(keys.len(), |i| keys[i]);
        self.visit(&order, &mut ctx, |st, _, i, _| held[i] = st.entries.get(&keys[i]).is_some_and(Entry::held));
        self.finish(ctx);
        held.iter().take_while(|h| **h).count()
    }

    fn begin_promotions(&self, keys: &[BlockKey], numa: Option<u16>, max: usize, now: NowMs) -> Vec<Promotion> {
        #[derive(Clone, Copy)]
        enum Kind {
            Absent,
            Skip,
            Disk(u16),
        }
        if max == 0 || keys.is_empty() {
            return Vec::new();
        }
        let mut ctx = Ctx::default();
        let mut kind = vec![Kind::Absent; keys.len()];
        let order = by_shard(keys.len(), |i| keys[i]);
        self.visit(&order, &mut ctx, |st, _, i, _| {
            kind[i] = match st.entries.get(&keys[i]).filter(|e| !e.doomed) {
                Some(e) if e.host.is_some() => Kind::Skip,
                Some(e) if e.disk_ready() && e.fill == NO_FILL => Kind::Disk(e.class),
                _ => Kind::Absent,
            };
        });
        let mut picked: Vec<(usize, u16)> = Vec::new();
        for (i, k) in kind.iter().enumerate() {
            match *k {
                Kind::Absent => break,
                Kind::Skip => continue,
                Kind::Disk(c) => {
                    if picked.len() >= max {
                        break;
                    }
                    picked.push((i, c));
                }
            }
        }
        let mut slots = Vec::with_capacity(picked.len());
        for &(_, c) in &picked {
            match self.alloc_host(c, numa, now, &mut ctx) {
                Some(r) => slots.push(r),
                None => break,
            }
        }
        picked.truncate(slots.len());
        let mut out = vec![None; picked.len()];
        let order = by_shard(picked.len(), |j| keys[picked[j].0]);
        self.visit(&order, &mut ctx, |st, s, j, ctx| {
            let (i, c) = picked[j];
            let key = keys[i];
            let host = slots[j];
            let ok = st.entries.get(&key).is_some_and(|e| !e.doomed && e.host.is_none() && e.disk_ready() && e.fill == NO_FILL && e.class == c);
            if !ok {
                self.free(Deferred { class: c, disk: None, slot: host.slot, until: 0 });
                return;
            }
            let token = self.daemon_token();
            out[j] = self.modify(st, s, key, ctx, |e| {
                e.host = Some(HostCopy { slot: host.slot, generation: host.generation, ready: false });
                e.fill = token;
                e.pins += 1;
                e.promoting = true;
                let d = e.disk.expect("disk copy");
                Promotion { key, dev: d.dev, disk: self.disk_ref(e.class, d), host, verify: !d.trusted }
            });
        });
        self.finish(ctx);
        out.into_iter().flatten().collect()
    }

    fn finish_promotion(&self, p: &Promotion, ok: bool, now: NowMs) -> FillOutcome {
        let _ = now;
        let key = p.key;
        let host = (p.host.slot, p.host.generation);
        let s = key.shard() as usize;
        let mut ctx = Ctx::default();
        let mut st = self.lock(s);
        let stale = st
            .entries
            .get_mut(&key)
            .and_then(|e| e.take_stale(|x| matches!(*x, Stale::Promotion { slot, generation } if (slot, generation) == host)))
            .is_some();
        if stale {
            self.unpin(&mut st, s, key, None, &mut ctx);
            drop(st);
            self.finish(ctx);
            return FillOutcome::default();
        }
        let current = st.entries.get(&key).filter(|e| e.promoting && e.host.is_some_and(|h| (h.slot, h.generation) == host)).map(|e| e.fill);
        let Some(token) = current else {
            drop(st);
            self.finish(ctx);
            return FillOutcome::default();
        };
        let (out, kids) = if ok {
            self.modify(&mut st, s, key, &mut ctx, |e| {
                e.promoting = false;
                if let Some(d) = e.disk.as_mut() {
                    d.trusted = true;
                }
            });
            let out = self.publish_fill(&mut st, s, key, token, &mut ctx);
            self.unpin(&mut st, s, key, None, &mut ctx);
            (out, None)
        } else {
            let waiters = waiters(&st.entries[&key]);
            self.abandon_fill(&mut st, s, key, token, 0, &mut ctx);
            self.modify(&mut st, s, key, &mut ctx, |e| {
                e.promoting = false;
                if let Some(d) = e.disk.take() {
                    e.defer(Some(d.dev_idx), d.slot);
                }
            });
            let kids = self.doom_local(&mut st, s, key, &mut ctx);
            self.unpin(&mut st, s, key, None, &mut ctx);
            (FillOutcome { published: false, waiters }, kids)
        };
        drop(st);
        if let Some(k) = kids {
            self.doom_subtrees(k, &mut ctx);
        }
        self.finish(ctx);
        out
    }

    fn begin_fills(&self, class: ClassId, blocks: &[(BlockKey, BlockKey)], numa: Option<u16>, now: NowMs) -> Result<Vec<Option<SlotRef>>, IndexError> {
        let c = self.class_index(class).ok_or(IndexError::UnknownClass(class))?;
        let mut ctx = Ctx::default();
        let placed = self.insert_fills(c, blocks, numa, self.daemon_token(), now, &mut ctx);
        self.finish(ctx);
        Ok(placed.into_iter().map(|p| if let Placed::Slot(r) = p { Some(r) } else { None }).collect())
    }

    fn finish_fill(&self, key: BlockKey, slot: SlotRef, parent: BlockKey, ok: bool, now: NowMs) -> FillOutcome {
        let _ = now;
        let s = key.shard() as usize;
        let mut ctx = Ctx::default();
        let mut depth = None;
        let out = loop {
            let mut st = self.lock(s);
            if self.end_stale_fill(&mut st, s, key, slot, false, &mut ctx) {
                break FillOutcome::default();
            }
            let Some((old, token)) = self.current_fill(&st, key, slot) else { break FillOutcome::default() };
            if !ok {
                let waiters = waiters(&st.entries[&key]);
                self.abandon_fill(&mut st, s, key, token, 0, &mut ctx);
                break FillOutcome { published: false, waiters };
            }
            if old != parent {
                let Some(d) = depth else {
                    // The parent's depth is read without this shard locked,
                    // then the fill is looked up again.
                    drop(st);
                    depth = Some(self.depth_of(parent) + 1);
                    continue;
                };
                self.modify(&mut st, s, key, &mut ctx, |e| {
                    e.parent = parent;
                    e.depth = d;
                });
            }
            break self.publish_fill(&mut st, s, key, token, &mut ctx);
        };
        self.finish(ctx);
        out
    }

    fn retire_fill(&self, key: BlockKey, slot: SlotRef, now: NowMs) -> FillOutcome {
        let _ = now;
        let s = key.shard() as usize;
        let mut ctx = Ctx::default();
        let mut st = self.lock(s);
        let out = if self.end_stale_fill(&mut st, s, key, slot, true, &mut ctx) {
            FillOutcome::default()
        } else if self.current_fill(&st, key, slot).is_some() {
            let waiters = waiters(&st.entries[&key]);
            let class = self.modify(&mut st, s, key, &mut ctx, |e| {
                e.fill = NO_FILL;
                e.host_inc = e.host_inc.wrapping_add(1);
                // The slot leaves the entry without being released.
                e.host = None;
                e.class
            });
            if let Some(c) = class {
                self.classes[c as usize].retired.fetch_add(1, Ordering::Relaxed);
            }
            self.maybe_remove(&mut st, s, key, &mut ctx);
            FillOutcome { published: false, waiters }
        } else {
            return self.retire_promotion(st, s, key, slot, ctx);
        };
        drop(st);
        self.finish(ctx);
        out
    }

    fn acquire(&self, holder: SessionId, lease: LeaseId, keys: &[BlockKey], ttl_ms: u32, now: NowMs) -> Result<LeaseGrant, IndexError> {
        #[derive(Clone, Copy)]
        enum Got {
            No,
            Ready(SlotRef),
            Filling,
        }
        let ttl = self.ttl(ttl_ms)?;
        if self.stripe(holder).get(&holder).is_some_and(|x| x.leases.contains_key(&lease)) {
            return Err(IndexError::Duplicate);
        }
        let id = (holder, lease);
        let n = keys.len();
        let mut got = vec![(Got::No, 0u32); n];
        // Class of each key whose hit entered the protected segment.
        let mut promoted: Vec<Option<u16>> = vec![None; n];
        let mut ctx = Ctx::default();
        let order = by_shard(n, |i| keys[i]);
        self.visit(&order, &mut ctx, |st, s, i, ctx| {
            let key = keys[i];
            let Some(e) = st.entries.get(&key) else { return };
            if e.doomed || e.host.is_none() {
                return;
            }
            let (g, p) = self
                .modify(st, s, key, ctx, |e| {
                    e.pins += 1;
                    e.extra().pinners.push(id);
                    let p = e.hit().then_some(e.class);
                    let h = e.host.expect("host copy");
                    let g = if h.ready { Got::Ready(self.host_ref(e.class, h)) } else { Got::Filling };
                    ((g, e.host_inc), p)
                })
                .expect("entry");
            got[i] = g;
            promoted[i] = p;
        });
        let prefix = got.iter().position(|g| matches!(g.0, Got::No)).unwrap_or(n);
        // The protected segment is bounded only for hits that count, so the
        // hits beyond the prefix (undone below) never demote anything.
        let enforce: Vec<(u16, u16)> = {
            let mut v: Vec<(u16, u16)> = (0..prefix).filter_map(|i| promoted[i].map(|c| (keys[i].shard(), c))).collect();
            v.sort_unstable();
            v.dedup();
            v
        };
        // Keys pinned beyond a gap are not part of the lease.
        let beyond: Vec<usize> = (prefix..n).filter(|&i| !matches!(got[i].0, Got::No)).collect();
        let order = by_shard(beyond.len(), |j| keys[beyond[j]]);
        self.visit(&order, &mut ctx, |st, s, j, ctx| {
            let key = keys[beyond[j]];
            self.modify(st, s, key, ctx, |e| {
                e.hits = e.hits.saturating_sub(1);
                if e.hits < 2 {
                    e.protected = false;
                }
            });
            self.unpin(st, s, key, Some(id), ctx);
        });
        for &(s, class) in &enforce {
            let s = s as usize;
            let mut st = self.lock(s);
            self.enforce_protected(&mut st, s, class, &mut ctx);
        }
        let expires_at = now + ttl;
        if prefix == 0 {
            self.finish(ctx);
            return Ok(LeaseGrant { ready: Vec::new(), pending: 0, expires_at });
        }
        let record = Lease { keys: keys[..prefix].to_vec(), incs: got[..prefix].iter().map(|g| g.1).collect(), valid: prefix, expires_at };
        let duplicate = {
            let mut g = self.stripe(holder);
            let sess = g.entry(holder).or_default();
            match sess.leases.entry(lease) {
                std::collections::hash_map::Entry::Vacant(v) => {
                    v.insert(record);
                    false
                }
                std::collections::hash_map::Entry::Occupied(_) => true,
            }
        };
        if duplicate {
            let pins: Vec<_> = keys[..prefix].iter().map(|&k| (k, id)).collect();
            self.unpin_keys(&pins, &mut ctx);
            self.finish(ctx);
            return Err(IndexError::Duplicate);
        }
        self.leases.fetch_add(1, Ordering::Relaxed);
        self.finish(ctx);
        let ready: Vec<SlotRef> = got[..prefix].iter().map_while(|g| if let Got::Ready(r) = g.0 { Some(r) } else { None }).collect();
        Ok(LeaseGrant { pending: (prefix - ready.len()) as u32, ready, expires_at })
    }

    fn lease(&self, holder: SessionId, lease: LeaseId, now: NowMs) -> Result<LeaseGrant, IndexError> {
        #[derive(Clone, Copy)]
        enum Got {
            Cut,
            Ready(SlotRef),
            Filling,
        }
        let (keys, incs, expires_at) = {
            let g = self.stripe(holder);
            let l = g.get(&holder).and_then(|x| x.leases.get(&lease)).ok_or(IndexError::Gone)?;
            if l.expires_at <= now {
                return Err(IndexError::Expired);
            }
            (l.keys[..l.valid].to_vec(), l.incs[..l.valid].to_vec(), l.expires_at)
        };
        let mut got = vec![Got::Cut; keys.len()];
        let mut ctx = Ctx::default();
        let order = by_shard(keys.len(), |i| keys[i]);
        self.visit(&order, &mut ctx, |st, _, i, _| {
            got[i] = match st.entries.get(&keys[i]) {
                Some(e) if !e.doomed && e.host_inc == incs[i] => match e.host {
                    Some(h) if h.ready => Got::Ready(self.host_ref(e.class, h)),
                    Some(_) => Got::Filling,
                    None => Got::Cut,
                },
                _ => Got::Cut,
            };
        });
        self.finish(ctx);
        let valid = got.iter().position(|g| matches!(g, Got::Cut)).unwrap_or(keys.len());
        if valid < keys.len() {
            if let Some(l) = self.stripe(holder).get_mut(&holder).and_then(|x| x.leases.get_mut(&lease)) {
                l.valid = l.valid.min(valid);
            }
        }
        let ready: Vec<SlotRef> = got[..valid].iter().map_while(|g| if let Got::Ready(r) = g { Some(*r) } else { None }).collect();
        Ok(LeaseGrant { pending: (valid - ready.len()) as u32, ready, expires_at })
    }

    fn extend_lease(&self, holder: SessionId, lease: LeaseId, ttl_ms: u32, now: NowMs) -> Result<NowMs, IndexError> {
        let ttl = self.ttl(ttl_ms)?;
        let mut g = self.stripe(holder);
        let l = g.get_mut(&holder).and_then(|x| x.leases.get_mut(&lease)).ok_or(IndexError::Gone)?;
        if l.expires_at <= now {
            return Err(IndexError::Expired);
        }
        l.expires_at = now + ttl;
        Ok(l.expires_at)
    }

    fn release(&self, holder: SessionId, lease: LeaseId, from: u32, now: NowMs) -> Result<(), IndexError> {
        let id = (holder, lease);
        let (dropped, expired, ended) = {
            let mut g = self.stripe(holder);
            let sess = g.get_mut(&holder).ok_or(IndexError::Gone)?;
            let l = sess.leases.get_mut(&lease).ok_or(IndexError::Gone)?;
            let expired = l.expires_at <= now;
            let out = if from == 0 {
                let l = sess.leases.remove(&lease).expect("lease");
                (l.keys, expired, true)
            } else {
                let at = (from as usize).min(l.keys.len());
                l.valid = l.valid.min(at);
                l.incs.truncate(at);
                (l.keys.split_off(at), expired, false)
            };
            if sess.is_empty() {
                g.remove(&holder);
            }
            out
        };
        if ended {
            self.leases.fetch_sub(1, Ordering::Relaxed);
        }
        let mut ctx = Ctx::default();
        let pins: Vec<_> = dropped.into_iter().map(|k| (k, id)).collect();
        self.unpin_keys(&pins, &mut ctx);
        self.finish(ctx);
        if expired {
            Err(IndexError::Expired)
        } else {
            Ok(())
        }
    }

    fn reserve(
        &self,
        holder: SessionId,
        reservation: ReservationId,
        class: ClassId,
        blocks: &[(BlockKey, BlockKey)],
        numa: Option<u16>,
        ttl_ms: u32,
        now: NowMs,
    ) -> Result<Vec<ReserveSlot>, IndexError> {
        let ttl = self.ttl(ttl_ms)?;
        let c = self.class_index(class).ok_or(IndexError::UnknownClass(class))?;
        let token = self.next_token.fetch_add(1, Ordering::Relaxed);
        {
            // Registered before any entry exists, so closing the session or
            // expiry can always find what this reservation creates.
            let mut g = self.stripe(holder);
            let sess = g.entry(holder).or_default();
            if sess.res.contains_key(&reservation) {
                return Err(IndexError::Duplicate);
            }
            sess.res.insert(reservation, Resv { token, keys: Vec::new(), expires_at: now + ttl });
        }
        self.reservations.fetch_add(1, Ordering::Relaxed);
        let mut ctx = Ctx::default();
        let placed = self.insert_fills(c, blocks, numa, token, now, &mut ctx);
        let keys: Vec<BlockKey> = placed.iter().zip(blocks).filter(|(p, _)| matches!(p, Placed::Slot(_))).map(|(_, b)| b.0).collect();
        let orphaned = {
            let mut g = self.stripe(holder);
            match g.get_mut(&holder).and_then(|x| x.res.get_mut(&reservation)) {
                Some(r) if r.token == token => {
                    r.keys = keys;
                    None
                }
                _ => Some(keys),
            }
        };
        if let Some(keys) = orphaned {
            // Never handed to the writer: freed at once.
            let owned: Vec<_> = keys.into_iter().map(|k| (k, token)).collect();
            self.abandon_keys(&owned, 0, &mut ctx);
        }
        self.finish(ctx);
        Ok(placed
            .into_iter()
            .map(|p| match p {
                Placed::Slot(r) => ReserveSlot::Reserved(r),
                Placed::Present => ReserveSlot::Present,
                Placed::Full => ReserveSlot::Full,
            })
            .collect())
    }

    fn take_reservation(&self, holder: SessionId, reservation: ReservationId, now: NowMs) -> Result<CommitTicket, IndexError> {
        let r = {
            let mut g = self.stripe(holder);
            let sess = g.get_mut(&holder).ok_or(IndexError::Gone)?;
            let r = sess.res.remove(&reservation).ok_or(IndexError::Gone)?;
            if sess.is_empty() {
                g.remove(&holder);
            }
            r
        };
        self.reservations.fetch_sub(1, Ordering::Relaxed);
        let mut ctx = Ctx::default();
        // The writer is committing, so it is done with the slots: whatever is
        // not published is freed at once.
        if r.expires_at <= now {
            let owned: Vec<_> = r.keys.iter().map(|&k| (k, r.token)).collect();
            self.abandon_keys(&owned, 0, &mut ctx);
            self.finish(ctx);
            return Err(IndexError::Expired);
        }
        let mut items = vec![None; r.keys.len()];
        let order = by_shard(r.keys.len(), |i| r.keys[i]);
        self.visit(&order, &mut ctx, |st, s, i, ctx| {
            let key = r.keys[i];
            if st.entries.get(&key).is_some_and(|e| e.fill != r.token) {
                // A key that has been filled again since: its old slot is
                // settled here and is not part of the ticket.
                self.abandon_fill(st, s, key, r.token, 0, ctx);
                return;
            }
            items[i] = st.entries.get(&key).filter(|e| e.fill == r.token).and_then(|e| e.host.map(|h| CommitItem { key, parent: e.parent, slot: self.host_ref(e.class, h) }));
        });
        self.finish(ctx);
        Ok(CommitTicket { ticket: r.token, items: items.into_iter().flatten().collect() })
    }

    fn publish(&self, ticket: CommitTicket, ok: &[bool], now: NowMs) -> PublishOutcome {
        let _ = now;
        let items = &ticket.items;
        let mut done = vec![false; items.len()];
        let mut all_waiters = Vec::new();
        let mut ctx = Ctx::default();
        let order = by_shard(items.len(), |i| items[i].key);
        self.visit(&order, &mut ctx, |st, s, i, ctx| {
            let key = items[i].key;
            if let Some(e) = st.entries.get(&key).filter(|e| e.fill == ticket.ticket) {
                all_waiters.extend_from_slice(e.pinners());
            }
            if ok.get(i).copied().unwrap_or(false) {
                done[i] = self.publish_fill(st, s, key, ticket.ticket, ctx).published;
            } else {
                self.abandon_fill(st, s, key, ticket.ticket, 0, ctx);
            }
        });
        self.finish(ctx);
        all_waiters.sort_unstable();
        all_waiters.dedup();
        PublishOutcome { published: items.iter().zip(done).filter(|(_, d)| *d).map(|(it, _)| it.key).collect(), waiters: all_waiters }
    }

    fn abort_reservation(&self, holder: SessionId, reservation: ReservationId) -> Result<(), IndexError> {
        let r = {
            let mut g = self.stripe(holder);
            let sess = g.get_mut(&holder).ok_or(IndexError::Gone)?;
            let r = sess.res.remove(&reservation).ok_or(IndexError::Gone)?;
            if sess.is_empty() {
                g.remove(&holder);
            }
            r
        };
        self.reservations.fetch_sub(1, Ordering::Relaxed);
        let mut ctx = Ctx::default();
        let owned: Vec<_> = r.keys.iter().map(|&k| (k, r.token)).collect();
        self.abandon_keys(&owned, 0, &mut ctx);
        self.finish(ctx);
        Ok(())
    }

    fn touch(&self, keys: &[BlockKey], now: NowMs) {
        let _ = now;
        let n = keys.len();
        if n == 0 {
            return;
        }
        let base = self.clock.fetch_add(n as u64, Ordering::Relaxed);
        let mut ctx = Ctx::default();
        let order = by_shard(n, |i| keys[i]);
        self.visit(&order, &mut ctx, |st, s, i, ctx| {
            let tick = base + (n - 1 - i) as u64;
            let Some(class) = st.entries.get(&keys[i]).map(|e| e.class) else { return };
            let promoted = self
                .modify(st, s, keys[i], ctx, |e| {
                    e.tick = tick;
                    e.held() && e.hit()
                })
                .unwrap_or(false);
            if promoted {
                self.enforce_protected(st, s, class, ctx);
            }
        });
        self.finish(ctx);
    }

    fn pin_prefix(&self, keys: &[BlockKey], ttl_ms: u32, now: NowMs) -> usize {
        let Ok(ttl) = self.ttl(ttl_ms) else { return 0 };
        let until = now + ttl;
        let mut n = 0;
        let mut ctx = Ctx::default();
        let order = by_shard(keys.len(), |i| keys[i]);
        self.visit(&order, &mut ctx, |st, s, i, ctx| {
            let key = keys[i];
            let Some(old) = st.entries.get(&key).filter(|e| e.held()).map(|e| e.soft_until) else { return };
            n += 1;
            if until > old {
                if old != 0 {
                    st.soft.remove(&(old, key));
                }
                st.soft.insert((until, key));
                self.modify(st, s, key, ctx, |e| e.soft_until = until);
                let due = &self.shards[s].soft_due;
                due.store(due.load(Ordering::Relaxed).min(until), Ordering::Relaxed);
            }
        });
        self.finish(ctx);
        n
    }

    fn take_writebacks(&self, max: usize, admit: &mut dyn FnMut(&WritebackCandidate) -> bool, now: NowMs) -> Vec<WriteBack> {
        if max == 0 || !self.slots.classes.iter().any(|c| c.has_online_disk()) {
            return Vec::new();
        }
        // Candidates are offered in recency order starting after the last one
        // offered by the previous call and wrapping around, so rejected old
        // blocks do not hide newer ones from the admission policy.
        let start = *self.wb_cursor.lock();
        let budget = max.saturating_mul(16).max(1024);
        let per_shard = max.clamp(16, 256);
        let (mut lower, mut upper) = (Some(start), None);
        let mut cursor = start;
        let mut wrapped = false;
        let mut offered = 0usize;
        let mut admitted: Vec<WritebackCandidate> = Vec::new();
        'scan: loop {
            let (batch, exhausted) = self.wb_round(lower, upper, per_shard);
            for (pos, c) in batch {
                offered += 1;
                cursor = pos;
                if admit(&c) {
                    admitted.push(c);
                    if admitted.len() >= max {
                        break 'scan;
                    }
                }
                if offered >= budget {
                    break 'scan;
                }
            }
            if exhausted {
                if wrapped {
                    break;
                }
                wrapped = true;
                lower = None;
                upper = Some(start);
            } else {
                lower = Some(cursor);
            }
        }
        *self.wb_cursor.lock() = cursor;

        let mut ctx = Ctx::default();
        let mut out = Vec::new();
        for c in admitted {
            let Some(cls) = self.class_index(c.class) else { continue };
            let Some((d, disk)) = self.alloc_disk(cls, now, &mut ctx) else { break };
            let s = c.key.shard() as usize;
            let mut st = self.lock(s);
            // Checked under the shard lock: a device taken offline after the
            // allocation has swept, or will sweep, this shard.
            let online = self.slots.classes[cls as usize].disks[d as usize].is_online();
            let ok = online && st.entries.get(&c.key).is_some_and(|e| e.host_ready() && e.disk.is_none() && e.fill == NO_FILL && !e.doomed && !e.writing && e.class == cls);
            if !ok {
                drop(st);
                self.free(Deferred { class: cls, disk: Some(d), slot: disk.slot, until: 0 });
                continue;
            }
            let dev = self.slots.classes[cls as usize].disks[d as usize].dev;
            let wb = self.modify(&mut st, s, c.key, &mut ctx, |e| {
                e.disk = Some(DiskCopy { slot: disk.slot, generation: disk.generation, dev, dev_idx: d, ready: false, trusted: true });
                e.pins += 1;
                e.writing = true;
                WriteBack { key: c.key, parent: e.parent, host: self.host_ref(e.class, e.host.expect("host copy")), dev, disk }
            });
            out.extend(wb);
        }
        self.finish(ctx);
        out
    }

    fn finish_writeback(&self, wb: &WriteBack, ok: bool, now: NowMs) {
        let _ = now;
        let key = wb.key;
        let s = key.shard() as usize;
        let mut ctx = Ctx::default();
        let mut st = self.lock(s);
        let mine = |d: &DiskCopy| d.dev == wb.dev && d.slot == wb.disk.slot && d.generation == wb.disk.generation;
        let exact = |x: &Stale| matches!(*x, Stale::Writeback { dev, slot, generation } if (dev, slot, generation) == (wb.dev, wb.disk.slot, wb.disk.generation));
        let unknown = |x: &Stale| matches!(*x, Stale::Writeback { slot: UNKNOWN_SLOT, .. });
        enum Found {
            Stale,
            Current,
            None,
        }
        let found = match st.entries.get_mut(&key) {
            None => Found::None,
            Some(e) => {
                if e.take_stale(exact).is_some() {
                    Found::Stale
                } else if e.writing && e.disk.is_none_or(|d| mine(&d)) {
                    // While a write-back runs, the entry's disk copy is its
                    // own or was dropped.
                    Found::Current
                } else if e.take_stale(unknown).is_some() {
                    Found::Stale
                } else {
                    Found::None
                }
            }
        };
        match found {
            Found::Stale => self.unpin(&mut st, s, key, None, &mut ctx),
            Found::Current => {
                self.modify(&mut st, s, key, &mut ctx, |e| {
                    e.writing = false;
                    // The disk copy may have been dropped as damaged meanwhile.
                    if let Some(d) = e.disk.filter(|d| !d.ready && mine(d)) {
                        if ok {
                            e.disk = Some(DiskCopy { ready: true, ..d });
                        } else {
                            e.disk = None;
                            e.defer(Some(d.dev_idx), d.slot);
                        }
                    }
                });
                self.unpin(&mut st, s, key, None, &mut ctx);
            }
            Found::None => {}
        }
        drop(st);
        self.finish(ctx);
    }

    fn drop_copy(&self, key: BlockKey, tier: CopyTier, now: NowMs) -> usize {
        let _ = now;
        let s = key.shard() as usize;
        let mut ctx = Ctx::default();
        let mut st = self.lock(s);
        let other = st.entries.get(&key).filter(|e| !e.doomed).map(|e| match tier {
            CopyTier::Host => e.disk_ready(),
            CopyTier::Disk => e.host_ready(),
        });
        let Some(other) = other else {
            drop(st);
            self.finish(ctx);
            return 0;
        };
        let n = if other {
            self.modify(&mut st, s, key, &mut ctx, |e| match tier {
                // A copy being filled belongs to its filler, which reports
                // its failure itself.
                CopyTier::Host => {
                    if let Some(h) = e.host.filter(|h| h.ready) {
                        e.host = None;
                        e.host_inc = e.host_inc.wrapping_add(1);
                        e.defer(None, h.slot);
                    }
                }
                CopyTier::Disk => {
                    if let Some(d) = e.disk.take() {
                        e.defer(Some(d.dev_idx), d.slot);
                    }
                }
            });
            self.maybe_remove(&mut st, s, key, &mut ctx);
            drop(st);
            0
        } else {
            let kids = self.doom_local(&mut st, s, key, &mut ctx).unwrap_or_default();
            drop(st);
            1 + self.doom_subtrees(kids, &mut ctx)
        };
        self.finish(ctx);
        n
    }

    fn set_device_online(&self, class: ClassId, dev: u8, online: bool, now: NowMs) -> Result<usize, IndexError> {
        let _ = now;
        let c = self.class_index(class).ok_or(IndexError::UnknownClass(class))?;
        let cs = &self.slots.classes[c as usize];
        let d = cs.disk_index(dev).ok_or_else(|| IndexError::Invalid(format!("no device {dev}")))?;
        let was = cs.disks[d].online.swap(online, Ordering::AcqRel);
        if online || !was {
            return Ok(0);
        }
        // No slot of the device is allocated from here on, so the sweep sees
        // every copy it can hold.
        let devix = d as u8;
        let mut ctx = Ctx::default();
        let mut frontier = Vec::new();
        let mut doomed = 0;
        for s in 0..NSHARDS {
            let mut st = self.lock(s);
            let on_dev: Vec<BlockKey> =
                st.entries.iter().filter(|(_, e)| e.class == c && !e.doomed && e.disk.is_some_and(|x| x.dev_idx == devix)).map(|(k, _)| *k).collect();
            for key in on_dev {
                if st.entries[&key].host_ready() {
                    self.modify(&mut st, s, key, &mut ctx, |e| {
                        if let Some(x) = e.disk.take() {
                            e.defer(Some(x.dev_idx), x.slot);
                        }
                    });
                    self.maybe_remove(&mut st, s, key, &mut ctx);
                } else if let Some(kids) = self.doom_local(&mut st, s, key, &mut ctx) {
                    doomed += 1;
                    frontier.extend(kids);
                }
            }
        }
        let n = doomed + self.doom_subtrees(frontier, &mut ctx);
        self.finish(ctx);
        Ok(n)
    }

    fn recover(&self, class: ClassId, dev: u8, blocks: Vec<RecoveredBlock>, generations: Vec<u32>) -> Result<(), IndexError> {
        let c = self.class_index(class).ok_or(IndexError::UnknownClass(class))?;
        let cs = &self.slots.classes[c as usize];
        let d = cs.disk_index(dev).ok_or_else(|| IndexError::Invalid(format!("no device {dev}")))?;
        let cap = cs.disks[d].slots.capacity();
        if generations.len() != cap as usize {
            return Err(IndexError::Invalid("generation count differs from the slot count".into()));
        }
        if let Some(b) = blocks.iter().find(|b| b.slot >= cap) {
            return Err(IndexError::Invalid(format!("slot {} out of range", b.slot)));
        }
        // One block per key and per slot; keys already indexed (found on an
        // earlier device) keep their first copy.
        let mut seen: KeyMap<()> = KeyMap::default();
        let mut slot_taken = vec![false; cap as usize];
        let mut cand: Vec<RecoveredBlock> = Vec::with_capacity(blocks.len());
        for b in blocks {
            if !slot_taken[b.slot as usize] && seen.insert(b.key, ()).is_none() {
                slot_taken[b.slot as usize] = true;
                cand.push(b);
            }
        }
        let mut ctx = Ctx::default();
        let mut exists = vec![false; cand.len()];
        let order = by_shard(cand.len(), |i| cand[i].key);
        self.visit(&order, &mut ctx, |st, _, i, _| exists[i] = st.entries.contains_key(&cand[i].key));
        let kept: Vec<RecoveredBlock> = cand.into_iter().zip(exists).filter(|(_, e)| !e).map(|(b, _)| b).collect();
        let mut in_use = vec![false; cap as usize];
        for b in &kept {
            in_use[b.slot as usize] = true;
        }
        cs.disks[d].slots.restore(&generations, &in_use)?;

        let depth = recovered_depths(&kept);
        let base = self.clock.fetch_add(kept.len() as u64, Ordering::Relaxed);
        let devix = d as u8;
        let order = by_shard(kept.len(), |i| kept[i].key);
        self.visit(&order, &mut ctx, |st, s, i, ctx| {
            let b = kept[i];
            if st.entries.contains_key(&b.key) {
                self.free(Deferred { class: c, disk: Some(devix), slot: b.slot, until: 0 });
                return;
            }
            let mut e = Entry::new(b.parent, c, base + i as u64, NO_FILL);
            e.depth = depth[i];
            e.disk = Some(DiskCopy { slot: b.slot, generation: b.generation, dev, dev_idx: devix, ready: true, trusted: false });
            self.insert_entry(st, s, b.key, e, ctx);
        });
        self.finish(ctx);
        Ok(())
    }

    fn close_session(&self, holder: SessionId, now: NowMs) {
        let Some(sess) = self.stripe(holder).remove(&holder) else { return };
        self.leases.fetch_sub(sess.leases.len() as u64, Ordering::Relaxed);
        self.reservations.fetch_sub(sess.res.len() as u64, Ordering::Relaxed);
        let pins: Vec<_> = sess.leases.into_iter().flat_map(|(id, l)| l.keys.into_iter().map(move |k| (k, (holder, id)))).collect();
        let owned: Vec<_> = sess.res.into_values().flat_map(|r| r.keys.into_iter().map(move |k| (k, r.token))).collect();
        let mut ctx = Ctx::default();
        self.unpin_keys(&pins, &mut ctx);
        self.abandon_keys(&owned, self.quarantine_until(now), &mut ctx);
        self.finish(ctx);
    }

    fn tick(&self, now: NowMs) -> TickReport {
        let mut r = TickReport::default();
        let mut pins = Vec::new();
        let mut owned = Vec::new();
        for stripe in self.sessions.iter() {
            let mut g = stripe.lock();
            for (&sid, sess) in g.iter_mut() {
                let expired: Vec<LeaseId> = sess.leases.iter().filter(|(_, l)| l.expires_at <= now).map(|(id, _)| *id).collect();
                for id in expired {
                    let l = sess.leases.remove(&id).expect("lease");
                    pins.extend(l.keys.into_iter().map(|k| (k, (sid, id))));
                    r.expired_leases.push((sid, id));
                }
                let expired: Vec<ReservationId> = sess.res.iter().filter(|(_, x)| x.expires_at <= now).map(|(id, _)| *id).collect();
                for id in expired {
                    let x = sess.res.remove(&id).expect("reservation");
                    owned.extend(x.keys.into_iter().map(|k| (k, x.token)));
                    r.expired_reservations.push((sid, id));
                }
            }
            g.retain(|_, s| !s.is_empty());
        }
        self.leases.fetch_sub(r.expired_leases.len() as u64, Ordering::Relaxed);
        self.reservations.fetch_sub(r.expired_reservations.len() as u64, Ordering::Relaxed);
        r.expired_leases.sort_unstable();
        r.expired_reservations.sort_unstable();
        let mut ctx = Ctx::default();
        self.unpin_keys(&pins, &mut ctx);
        self.abandon_keys(&owned, self.quarantine_until(now), &mut ctx);
        self.release_quarantine(now);
        let reaped = self.reap_due_soft_pins(now, &mut ctx);

        let (hi, lo) = (self.cfg.high_watermark as f64, self.cfg.low_watermark as f64);
        for (ci, c) in self.slots.classes.iter().enumerate() {
            let ci = ci as u16;
            let cap = c.host.capacity() as f64;
            if c.host.used() as f64 > hi * cap {
                while c.host.used() as f64 > lo * cap && self.evict(ci, Tier::Host, now, &mut ctx) {
                    r.evicted_host += 1;
                }
            }
            for (d, disk) in c.disks.iter().enumerate() {
                let cap = disk.slots.capacity() as f64;
                if disk.slots.used() as f64 > hi * cap {
                    while disk.slots.used() as f64 > lo * cap && self.evict(ci, Tier::Disk(d as u8), now, &mut ctx) {
                        r.evicted_disk += 1;
                    }
                }
            }
        }
        r.expired_soft_pins = reaped + self.soft_reaped.swap(0, Ordering::Relaxed) as u32;
        self.finish(ctx);
        r
    }

    fn take_flips(&self, shard: u16, max: usize, out: &mut Vec<Flip>) -> FlipBatch {
        let s = shard as usize % NSHARDS;
        let mut st = self.lock(s);
        let n = max.min(st.flips.len());
        out.extend(st.flips.drain(..n));
        let seq = if n > 0 {
            out.last().expect("flips taken").seq
        } else {
            st.flips.front().map_or(st.seq, |f| f.seq - 1)
        };
        FlipBatch { seq, overflowed: std::mem::take(&mut st.overflowed) }
    }

    fn shard_snapshot(&self, shard: u16) -> ShardSnapshot {
        let s = shard as usize % NSHARDS;
        // The buffer is allocated and its pages touched before locking, so
        // the lock covers a plain memory copy.
        let n = self.shards[s].held_count.load(Ordering::Relaxed);
        let mut keys = vec![BlockKey::NONE; n + n / 16 + 64];
        let seq = self.copy_held(s, &mut keys);
        ShardSnapshot { shard, seq, keys }
    }

    fn set_flip_notifier(&self, notify: FlipNotifier) {
        *self.notify.write() = Some(notify);
    }

    fn stats(&self) -> IndexStats {
        let mut per = vec![(0u32, 0u32, 0u32); self.slots.classes.len()];
        let (mut blocks, mut held, mut soft, mut wb) = (0u64, 0u64, 0u64, 0u64);
        for s in 0..NSHARDS {
            let st = self.lock(s);
            blocks += st.entries.len() as u64;
            held += st.held.len() as u64;
            soft += st.soft.len() as u64;
            wb += st.wb.len() as u64;
            for (p, l) in per.iter_mut().zip(&st.lru) {
                p.0 += l.filling;
                p.1 += l.pinned;
                p.2 += l.protected;
            }
        }
        let mut classes: Vec<ClassStats> = self
            .slots
            .classes
            .iter()
            .zip(&self.classes)
            .zip(per)
            .map(|((c, m), (filling, pinned, protected))| {
                let ev = |i: usize| m.evicted[i].load(Ordering::Relaxed);
                ClassStats {
                    class: c.id,
                    host_capacity: c.host.capacity(),
                    host_used: c.host.used(),
                    host_numa: c.host.partition_usage(),
                    host_filling: filling,
                    host_pinned: pinned,
                    host_protected: protected,
                    disk_capacity: c.disks.iter().map(|d| d.slots.capacity()).sum(),
                    disk_used: c.disks.iter().map(|d| d.slots.used()).sum(),
                    disks: c.disks.iter().map(|d| DiskUsage { dev: d.dev, capacity: d.slots.capacity(), used: d.slots.used(), online: d.is_online() }).collect(),
                    retired_slots: m.retired.load(Ordering::Relaxed),
                    quarantined_slots: m.quarantined.load(Ordering::Relaxed),
                    evicted_host: Evictions { copies: ev(0), last_copies: ev(1) },
                    evicted_disk: Evictions { copies: ev(2), last_copies: ev(3) },
                }
            })
            .collect();
        classes.sort_by_key(|c| c.class);
        IndexStats {
            blocks,
            held,
            classes,
            leases: self.leases.load(Ordering::Relaxed),
            reservations: self.reservations.load(Ordering::Relaxed),
            soft_pins: soft,
            writeback_backlog: wb,
            lock_wait_ns: self.lock_wait_ns.load(Ordering::Relaxed),
            evicted_last_copies: self.evicted_last.load(Ordering::Relaxed),
            evicted_host_copies: self.evicted_host.load(Ordering::Relaxed),
            subtree_reclaimed: self.reclaimed.load(Ordering::Relaxed),
        }
    }
}

/// Chain depth of every recovered block within the recovered set.
fn recovered_depths(blocks: &[RecoveredBlock]) -> Vec<u32> {
    const VISITING: u32 = u32::MAX;
    let pos: KeyMap<usize> = blocks.iter().enumerate().map(|(i, b)| (b.key, i)).collect();
    let mut depth = vec![0u32; blocks.len()];
    let mut stack = Vec::new();
    for i in 0..blocks.len() {
        let mut j = i;
        let base = loop {
            match depth[j] {
                0 => {}
                VISITING => break 0,
                d => break d,
            }
            depth[j] = VISITING;
            stack.push(j);
            match pos.get(&blocks[j].parent) {
                Some(&p) => j = p,
                None => break 0,
            }
        };
        let mut d = base;
        while let Some(k) = stack.pop() {
            d += 1;
            depth[k] = d;
        }
    }
    depth
}

#[cfg(test)]
mod tests;
