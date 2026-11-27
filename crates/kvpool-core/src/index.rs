//! The node's block index: placement bookkeeping for every block a daemon
//! holds, as a trait so the daemon (C1, C2) can be written against it before
//! the sharded implementation (package A) exists.
//!
//! # Model
//!
//! An entry per key records: its parent key, its class, an optional host copy
//! and an optional disk copy (each `Filling` or `Ready`, at a slot with a
//! generation), read pins, a soft pin deadline, hit count and recency. A key
//! is *held* by the node while it has at least one `Ready` copy; directory
//! flips are emitted exactly when that changes (never for fills in progress,
//! never for adding or dropping a second copy).
//!
//! Holders are sessions (`SessionId`); `SessionId::DAEMON` owns fills the
//! daemon starts itself (disk promotions, remote pulls). Leases and
//! reservations are keyed by `(holder, id)` with client-chosen ids.
//!
//! # Concurrency
//!
//! Every method takes `&self`; implementations are `Send + Sync` and lock
//! internally. Multi-key methods group keys by [`BlockKey::shard`] and lock
//! shards one at a time in ascending shard order, never holding a shard lock
//! across calls or while calling back into the caller (the `admit` closure of
//! [`BlockIndex::take_writebacks`] runs with no lock held, or with only the
//! candidate's shard locked — implementations document which). A multi-key
//! result is therefore not one atomic snapshot: each key's answer is exact at
//! the moment its shard was visited, and prefix answers stop at the first key
//! that does not qualify. What a successful call pins stays valid until the
//! caller releases it, regardless of concurrent calls.
//!
//! Slots returned to a caller are exclusively its own (reservations, fills)
//! or protected from reuse (lease pins) until the matching release, publish
//! or finish call. Time is passed in as monotonic milliseconds (`now`) so
//! TTL behaviour is deterministic under test.
//!
//! # Eviction
//!
//! Allocation evicts on demand inside the call that needs a slot; `tick`
//! additionally evicts down to the low watermark once usage crosses the high
//! watermark. Only unpinned, not soft-pinned copies are evicted. Dropping a
//! copy that is not the block's last one is always allowed (no flip); a last
//! copy is evicted only from a *leaf* (a held block with no held child), in
//! segmented-LRU order (probation before protected; a block enters protected
//! on its second hit). When a block is forcibly removed (`drop_copy` of a
//! damaged copy), its whole held subtree becomes unreachable and is reclaimed
//! with it, so chains never have holes.
//!
//! # Slots owned by writers
//!
//! A slot handed to a writer (a reservation, a remote fill, the host slot of
//! a promotion, the disk slot of a write-back) stays allocated until that
//! writer reports back, whatever happens to the block meanwhile: a block
//! doomed while it is being filled stays (invisible) until its filler
//! finishes, and a dead entry revived by a new fill keeps the old filler's
//! slot aside for it. Every completion names the slot it was handed
//! ([`SlotRef`]: slot and generation), so a late completion of an earlier
//! fill, promotion or write-back of the same key only ends that operation and
//! never publishes, frees or retires the current one.
//!
//! # Lost slots and devices
//!
//! A remote fill whose destination may still be written by the transport
//! (an RDMA request whose release failed) is ended with
//! [`BlockIndex::retire_fill`]: readers see a failed fill, and the slot is
//! retired, never handed out again. A reservation abandoned without a commit
//! (its TTL expired, or its session closed) may still be written by a worker
//! the daemon cannot see (a GPU copy in flight), so its slots are
//! *quarantined*: kept allocated for [`IndexConfig::quarantine_ms`] and only
//! then freed (by `tick`). A disk device taken out of service with
//! [`BlockIndex::set_device_online`] receives no new copies and its copies
//! are treated as damaged.

use serde::{Deserialize, Serialize};

use crate::key::BlockKey;
use crate::types::{ClassId, LeaseId, ReservationId, SessionId};

/// Monotonic milliseconds supplied by the caller.
pub type NowMs = u64;

/// Callback told which shard has new flips.
pub type FlipNotifier = Box<dyn Fn(u16) + Send + Sync>;

/// A slot of one class with the generation it had when handed out. The
/// generation changes every time the slot is reallocated, so a stale
/// reference can be detected after the fact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SlotRef {
    pub class: ClassId,
    pub slot: u32,
    pub generation: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IndexConfig {
    pub classes: Vec<ClassConfig>,
    /// Background eviction starts when a class's host (or a device's) usage
    /// exceeds this fraction and stops at `low_watermark`.
    pub high_watermark: f32,
    pub low_watermark: f32,
    /// Largest share of a class's host slots the protected LRU segment may
    /// occupy; beyond it the oldest protected blocks are demoted.
    pub protected_fraction: f32,
    /// Upper bound applied to every lease, reservation and soft pin TTL.
    pub max_ttl_ms: u32,
    /// Flips buffered per shard before the shard reports overflow.
    pub flip_backlog: usize,
    /// How long the slots of a reservation abandoned without a commit stay
    /// allocated before they are freed; longer than any worker store may
    /// take.
    #[serde(default = "default_quarantine_ms")]
    pub quarantine_ms: u32,
}

fn default_quarantine_ms() -> u32 {
    30_000
}

impl Default for IndexConfig {
    fn default() -> Self {
        IndexConfig {
            classes: Vec::new(),
            high_watermark: 0.90,
            low_watermark: 0.85,
            protected_fraction: 0.8,
            max_ttl_ms: 600_000,
            flip_backlog: 1 << 16,
            quarantine_ms: default_quarantine_ms(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClassConfig {
    pub id: ClassId,
    pub slot_bytes: u64,
    pub data_bytes: u64,
    /// Host slot ranges per NUMA node, covering `0..total` without overlap.
    pub host: Vec<HostPartition>,
    /// Slot files of this class, one per device.
    pub disks: Vec<DiskConfig>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostPartition {
    pub numa: u16,
    pub first_slot: u32,
    pub nslots: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiskConfig {
    pub dev: u8,
    pub nslots: u32,
    /// Relative read bandwidth; new disk copies are spread in this ratio.
    pub weight: u32,
}

/// Where the leading keys of a query stand on this node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Presence {
    /// Readable in the host pool now.
    HostReady(SlotRef),
    /// A host copy is being filled (promotion, remote pull or a writer's
    /// reservation) and will be readable when the fill publishes.
    HostFilling,
    /// Only on disk (ready); a promotion would bring it to the host pool.
    Disk { dev: u8 },
}

/// A disk-to-host copy the caller must perform, then report with
/// [`BlockIndex::finish_promotion`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Promotion {
    pub key: BlockKey,
    pub dev: u8,
    pub disk: SlotRef,
    pub host: SlotRef,
    /// The disk copy has not been verified since recovery; check its data CRC.
    pub verify: bool,
}

/// Outcome of a finished fill.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FillOutcome {
    /// The block became (or stayed) held by this node.
    pub published: bool,
    /// Leases that pinned the block while it was filling. On success they
    /// may have a longer ready prefix; on failure their prefix was cut at
    /// this block.
    pub waiters: Vec<(SessionId, LeaseId)>,
}

/// Outcome of [`BlockIndex::publish`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PublishOutcome {
    /// Keys that became held, in ticket order.
    pub published: Vec<BlockKey>,
    /// Leases that pinned any of the ticket's blocks while they were being
    /// written, sorted and without duplicates. Their ready prefix may have
    /// grown (published blocks) or been cut (blocks that were freed).
    pub waiters: Vec<(SessionId, LeaseId)>,
}

/// State of a lease. `ready` are the leading keys readable now, in key order;
/// `pending` counts the pinned keys after them (filling, or ready behind a
/// filling one). Keys after `ready + pending` are not pinned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeaseGrant {
    pub ready: Vec<SlotRef>,
    pub pending: u32,
    pub expires_at: NowMs,
}

impl LeaseGrant {
    pub fn pinned(&self) -> u32 {
        self.ready.len() as u32 + self.pending
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReserveSlot {
    /// A host slot exclusively the caller's to fill.
    Reserved(SlotRef),
    /// Already held or being filled by someone; nothing to store.
    Present,
    /// No slot could be allocated (everything evictable is pinned).
    Full,
}

/// Ownership of reserved slots handed from a session to a commit in
/// progress, so the commit can checksum and header the slots outside any
/// index lock while the session closes. Must be passed to
/// [`BlockIndex::publish`] exactly once.
#[derive(Debug, PartialEq, Eq)]
#[must_use = "a commit ticket owns slots until it is published"]
pub struct CommitTicket {
    pub ticket: u64,
    pub items: Vec<CommitItem>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommitItem {
    pub key: BlockKey,
    pub parent: BlockKey,
    pub slot: SlotRef,
}

/// A host-ready block without a disk copy, offered for write-back.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WritebackCandidate {
    pub key: BlockKey,
    pub parent: BlockKey,
    pub class: ClassId,
    /// Reads so far (acquires, peer reads and touches).
    pub hits: u32,
    /// Length of the chain ending at this block as known on this node.
    pub depth: u32,
    /// Host usage of the block's class in [0, 1].
    pub host_usage: f32,
}

/// A host-to-disk copy the caller must perform, then report with
/// [`BlockIndex::finish_writeback`]. The host copy is pinned meanwhile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WriteBack {
    pub key: BlockKey,
    pub parent: BlockKey,
    pub host: SlotRef,
    pub dev: u8,
    pub disk: SlotRef,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyTier {
    Host,
    Disk,
}

/// A block found by a slot-file scan at startup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecoveredBlock {
    pub slot: u32,
    pub generation: u32,
    pub key: BlockKey,
    pub parent: BlockKey,
}

/// A change of whether this node holds `key`. `seq` is the shard's sequence
/// number after this flip; it increases by exactly one per flip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Flip {
    pub key: BlockKey,
    pub parent: BlockKey,
    pub present: bool,
    pub seq: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlipBatch {
    /// Sequence up to which the consumer has now seen every flip: the
    /// sequence of the last flip returned; when none were returned, the
    /// sequence just before the oldest flip still buffered, or the current
    /// sequence when nothing is buffered.
    pub seq: u64,
    /// Flips were dropped because the backlog overflowed since the last
    /// call; consumers must resynchronize the shard from a snapshot.
    pub overflowed: bool,
}

/// Every held key of one shard at sequence `seq`: the snapshot contains the
/// effect of every flip with sequence `<= seq` and of none after it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardSnapshot {
    pub shard: u16,
    pub seq: u64,
    pub keys: Vec<BlockKey>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TickReport {
    pub expired_leases: Vec<(SessionId, LeaseId)>,
    pub expired_reservations: Vec<(SessionId, ReservationId)>,
    pub expired_soft_pins: u32,
    pub evicted_host: u32,
    pub evicted_disk: u32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct IndexStats {
    /// Entries, held or filling.
    pub blocks: u64,
    pub held: u64,
    pub classes: Vec<ClassStats>,
    pub leases: u64,
    pub reservations: u64,
    pub soft_pins: u64,
    /// Host-ready blocks without a disk copy.
    pub writeback_backlog: u64,
    /// Total time callers waited for shard locks, in nanoseconds.
    pub lock_wait_ns: u64,
    /// Cumulative evictions of last copies and of host copies.
    pub evicted_last_copies: u64,
    pub evicted_host_copies: u64,
    pub subtree_reclaimed: u64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClassStats {
    pub class: ClassId,
    pub host_capacity: u32,
    /// Host slots allocated, retired ones included.
    pub host_used: u32,
    /// `(numa, used, capacity)`.
    pub host_numa: Vec<(u16, u32, u32)>,
    pub host_filling: u32,
    pub host_pinned: u32,
    pub host_protected: u32,
    /// Totals over every device of the class.
    pub disk_capacity: u32,
    pub disk_used: u32,
    /// Per device, in configuration order.
    pub disks: Vec<DiskUsage>,
    /// Host slots permanently out of service ([`BlockIndex::retire_fill`]).
    pub retired_slots: u32,
    /// Host slots of abandoned reservations waiting out the quarantine
    /// (counted in `host_used`).
    pub quarantined_slots: u32,
    /// Copies evicted from each tier (on demand and by `tick`).
    pub evicted_host: Evictions,
    pub evicted_disk: Evictions,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DiskUsage {
    pub dev: u8,
    pub capacity: u32,
    pub used: u32,
    pub online: bool,
}

/// Evictions of one tier of one class.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Evictions {
    /// Copies dropped while the block kept another copy.
    pub copies: u64,
    /// Last copies (the block stopped being held).
    pub last_copies: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum IndexError {
    /// No such lease or reservation (never existed, released, or reaped).
    #[error("gone")]
    Gone,
    /// The lease or reservation existed but its TTL passed.
    #[error("expired")]
    Expired,
    #[error("id already in use")]
    Duplicate,
    #[error("unknown slot class {0}")]
    UnknownClass(ClassId),
    #[error("invalid argument: {0}")]
    Invalid(String),
}

/// See the module documentation for the model and concurrency rules.
pub trait BlockIndex: Send + Sync {
    // ---- lookups -------------------------------------------------------

    /// Presence of the leading keys, stopping before the first key the node
    /// neither holds nor is filling. Pure read: no pins, no recency change.
    fn scan(&self, keys: &[BlockKey]) -> Vec<Presence>;

    /// Number of leading keys held (a ready copy anywhere on this node).
    fn held_prefix(&self, keys: &[BlockKey]) -> usize;

    // ---- disk promotions -----------------------------------------------

    /// Starts promotions for leading disk-only keys of `keys` (keys that are
    /// host-ready or filling are skipped, the first absent key ends the
    /// scan), at most `max`, allocating host slots on `numa` first. Each
    /// promotion is a `DAEMON` fill; leases may pin it while it runs.
    fn begin_promotions(&self, keys: &[BlockKey], numa: Option<u16>, max: usize, now: NowMs) -> Vec<Promotion>;

    /// Completes a promotion `begin_promotions` returned. A failed read
    /// means the disk copy is unusable: both copies are dropped (and the
    /// block's subtree reclaimed). A promotion overtaken by a new life of its
    /// key (the block was doomed and stored again) only releases its pin.
    fn finish_promotion(&self, promotion: &Promotion, ok: bool, now: NowMs) -> FillOutcome;

    // ---- remote fills --------------------------------------------------

    /// Allocates `DAEMON`-owned host slots for blocks this node neither holds
    /// nor is filling (`(key, parent)` pairs, typically a chain run), for a
    /// pull from a peer. Present blocks and blocks without space get `None`.
    fn begin_fills(&self, class: ClassId, blocks: &[(BlockKey, BlockKey)], numa: Option<u16>, now: NowMs) -> Result<Vec<Option<SlotRef>>, IndexError>;

    /// Completes the remote fill of `key` into `slot` (as returned by
    /// `begin_fills`). `parent` is the canonical parent read from the
    /// verified slot header (a pull may start mid-chain). A fill that is not
    /// the key's current one (it was doomed and the key filled again) is
    /// never published; its slot is freed.
    fn finish_fill(&self, key: BlockKey, slot: SlotRef, parent: BlockKey, ok: bool, now: NowMs) -> FillOutcome;

    /// Ends a daemon fill whose host slot may still be written behind the
    /// index's back: a remote fill whose RDMA release failed, or a promotion
    /// whose disk ring failed with the read outstanding. Readers see a failed
    /// fill: the block is not published and the returned waiters' leases are
    /// cut at it (a promotion also loses its disk copy, as when it fails).
    /// The slot is retired instead of freed: it stays allocated (and counted
    /// in `host_used`) for the rest of the process and is never handed out
    /// again. Only the fill of `key` into `slot` (as `begin_fills` or
    /// `begin_promotions` handed it out) is retired; anything else is left
    /// alone (empty outcome).
    fn retire_fill(&self, key: BlockKey, slot: SlotRef, now: NowMs) -> FillOutcome;

    // ---- read leases ---------------------------------------------------

    /// Pins the leading keys that are host-ready or filling (never starts a
    /// fill) under lease `(holder, lease)` for `ttl_ms`. Counts a hit for each
    /// pinned key. A key that is held only on disk ends the pinned prefix.
    fn acquire(&self, holder: SessionId, lease: LeaseId, keys: &[BlockKey], ttl_ms: u32, now: NowMs) -> Result<LeaseGrant, IndexError>;

    /// Current state of a lease.
    fn lease(&self, holder: SessionId, lease: LeaseId, now: NowMs) -> Result<LeaseGrant, IndexError>;

    /// Moves a lease's deadline to `now + ttl_ms`; returns the new deadline.
    fn extend_lease(&self, holder: SessionId, lease: LeaseId, ttl_ms: u32, now: NowMs) -> Result<NowMs, IndexError>;

    /// Unpins the lease's keys from position `from` on; `from == 0` ends the
    /// lease. Releasing an expired-but-unreaped lease reports `Expired` (the
    /// pins are dropped anyway), so a reader can tell its data may be torn.
    fn release(&self, holder: SessionId, lease: LeaseId, from: u32, now: NowMs) -> Result<(), IndexError>;

    // ---- write reservations --------------------------------------------

    /// Reserves host slots of `class` for `(key, parent)` blocks on `numa`
    /// first. Reserved slots are invisible to readers until published.
    #[allow(clippy::too_many_arguments)]
    fn reserve(
        &self,
        holder: SessionId,
        reservation: ReservationId,
        class: ClassId,
        blocks: &[(BlockKey, BlockKey)],
        numa: Option<u16>,
        ttl_ms: u32,
        now: NowMs,
    ) -> Result<Vec<ReserveSlot>, IndexError>;

    /// Transfers a reservation's slots to a commit ticket; afterwards the
    /// reservation is gone and closing the session no longer frees them.
    fn take_reservation(&self, holder: SessionId, reservation: ReservationId, now: NowMs) -> Result<CommitTicket, IndexError>;

    /// Publishes the ticket's blocks where `ok[i]` is true and frees the
    /// others. Returns the keys that became held and the leases that were
    /// waiting on any of the ticket's blocks.
    fn publish(&self, ticket: CommitTicket, ok: &[bool], now: NowMs) -> PublishOutcome;

    /// Frees every slot of a reservation (the writer reports it is done with
    /// them: a commit without `ok`).
    fn abort_reservation(&self, holder: SessionId, reservation: ReservationId) -> Result<(), IndexError>;

    // ---- recency and soft pins -----------------------------------------

    /// Marks keys as just used, tail first (so a chain is evicted from its
    /// end), and counts a hit for each held key.
    fn touch(&self, keys: &[BlockKey], now: NowMs);

    /// Exempts held keys from eviction until `now + ttl_ms` (a later call
    /// extends, never shortens). Returns how many keys were pinned.
    fn pin_prefix(&self, keys: &[BlockKey], ttl_ms: u32, now: NowMs) -> usize;

    // ---- write-back ----------------------------------------------------

    /// Offers write-back candidates oldest first and allocates disk slots for
    /// those `admit` accepts, up to `max`. Rejected candidates stay eligible
    /// and are offered again by later calls.
    fn take_writebacks(&self, max: usize, admit: &mut dyn FnMut(&WritebackCandidate) -> bool, now: NowMs) -> Vec<WriteBack>;

    /// Completes a write-back `take_writebacks` returned; on failure the
    /// disk slot is freed and the block stays a candidate. A block is not
    /// offered again while its write-back runs. A write-back overtaken by a
    /// new life of its key only releases its pin and slots.
    fn finish_writeback(&self, writeback: &WriteBack, ok: bool, now: NowMs);

    // ---- damage, recovery, sessions, maintenance -----------------------

    /// Removes one copy known to be damaged. If it was the last copy, the
    /// block and its held subtree are reclaimed (pinned descendants become
    /// invisible at once and are freed on unpin). Returns blocks removed.
    fn drop_copy(&self, key: BlockKey, tier: CopyTier, now: NowMs) -> usize;

    /// Takes device `dev` of `class` out of service or puts it back. While
    /// offline the device gets no disk slot allocations (new copies go to the
    /// class's other devices, and a class without an online device offers no
    /// write-back candidates), and its copies count as unreadable: each is
    /// dropped like a damaged copy ([`BlockIndex::drop_copy`]), so a block
    /// whose last copy it held is reclaimed with its held subtree and `scan`
    /// never reports the device. Promotions and write-backs in flight on it
    /// may still be finished; they fail or have no effect. Putting a device
    /// back online makes its (now free) slots allocatable again. Returns the
    /// blocks removed.
    fn set_device_online(&self, class: ClassId, dev: u8, online: bool, now: NowMs) -> Result<usize, IndexError>;

    /// Registers blocks found on device `dev` of `class` at startup, before
    /// serving; `generations` is the generation of every slot of the file.
    fn recover(&self, class: ClassId, dev: u8, blocks: Vec<RecoveredBlock>, generations: Vec<u32>) -> Result<(), IndexError>;

    /// Drops every pin, lease and reservation of `holder`; the slots of its
    /// reservations are quarantined.
    fn close_session(&self, holder: SessionId, now: NowMs);

    /// Reaps expired leases, reservations (quarantining their slots) and
    /// soft pins, frees quarantined slots whose quarantine is over, and
    /// evicts down to the low watermark where usage exceeds the high
    /// watermark.
    fn tick(&self, now: NowMs) -> TickReport;

    // ---- directory -----------------------------------------------------

    /// Moves up to `max` buffered flips of `shard` into `out`, oldest first.
    /// The returned sequence never claims a flip that is still buffered (see
    /// [`FlipBatch::seq`]); `max == 0` only reads it.
    fn take_flips(&self, shard: u16, max: usize, out: &mut Vec<Flip>) -> FlipBatch;

    /// Copies a shard's held keys under its lock (only for the copy).
    fn shard_snapshot(&self, shard: u16) -> ShardSnapshot;

    /// Called (from inside index calls, with no lock held) after flips were
    /// buffered for a shard; must not call back into the index.
    fn set_flip_notifier(&self, notify: FlipNotifier);

    fn stats(&self) -> IndexStats;
}
