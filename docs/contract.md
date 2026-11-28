# Interface contract

This document and the source files below together form kvpool's interface
contract. **Where the signatures and doc comments in the source differ from
this document's restatement, the source wins.** For the design behind the
contract, see [design.md](design.md).

| Surface | Authoritative location |
|---|---|
| Wire protocol (frames, messages, error codes) | `crates/kvpool-proto/src/*.rs` (with round-trip tests) |
| Schema, key rule, shared types, pool geometry | `crates/kvpool-core/src/{schema,key,types,pool}.rs` |
| Index contract | `crates/kvpool-core/src/index.rs` (trait), `conformance.rs` (behavioural tests), `reference.rs` (single-lock reference implementation) |
| SDK Rust API | `crates/kvpool-sdk/src/{session,router,pool,keys}.rs` |
| C ABI | `include/kvpool.h`, `crates/kvpool-sdk/src/capi.rs` |
| Python API | `python/kvpool/_native.pyi`, `python/kvpool/*.py` |
| Transfer engine | `crates/kvpool-cuda/src/lib.rs` |
| Daemon local/network plane boundary | `crates/kvpool-node/src/iface.rs`, `crates/kvpool-node/src/net/mod.rs::{start, start_plane, NetPlane::metrics}` |

**Versions.** The workspace and the Python packages share one release version.
The protocol is major version `PROTO_MAJOR = 2`, minor version
`PROTO_MINOR = 1` (2.2.0 added `lookup`; peers of minor version 0 interoperate,
and a router of minor version 0 answers `lookup` with `bad_request`).

## 1. Workspace layout

```text
Cargo.toml                    workspace
crates/
  kvpool-proto/               wire protocol
  kvpool-core/                schema, keys, types, pool geometry, BlockIndex contract and sharded index, slot header, allocator
  kvpool-node/                daemon: iface.rs (plane boundary), local plane, network plane
  kvpool-router/              router
  kvpool-sdk/                 CacheSession, RouterClient, C ABI
  kvpool-cuda/                TransferEngine
  kvpool-py/                  PyO3 module kvpool._native
python/                       pure-Python layer of kvpool, .pyi, pyproject (maturin)
adapters/kvpool-vllm/         vLLM adapter
adapters/kvpool-dynamo/       Dynamo frontend adapter
include/kvpool.h              C ABI declarations
tests/e2e/                    end-to-end tests with a mock engine
scripts/check-deps.sh         checks that the core depends on no backend
```

## 2. Common conventions

### 2.1 Key rule (`kvpool_core::key`, the only implementation)

```text
ns    = xxh3_64 ( fingerprint_le64 ‖ tenant_salt [‖ "\0lora:" ‖ adapter_id] ‖ "\0kvgroup:" ‖ decimal(group_id) )
key_i = max(1, xxh3_128 ( ns_le64 ‖ key_{i-1}_le128 ‖ tokens_i as u32_le each [‖ extra_i_le128] ))
key_{-1} = 0 (BlockKey::NONE, "no parent block")
```

- **`adapter_id`** is an opaque byte string. A LoRA adapter is conventionally
  `name ‖ "\0" ‖ path`. `adapter_id = Some(b"")` differs from `None`, because
  an adapter with an empty name is still an adapter.
- **`extra_i`** is an optional 16-byte content hash for a block, for example
  the multimodal content the block covers. It is given as a sparse list
  indexed by **absolute block number** (`BlockExtra { block, hash }`, strictly
  increasing in `block`).
  - Several pieces of content are merged into one with `combine_extra(parts)`:
    each part is prefixed with its u64 length, and the result is hashed with
    xxh3_128.
  - Because every block's token bytes have a fixed size, appending 16 bytes
    cannot collide with a block that has no extra.
- **Encoding on the wire.**
  - A key is a 16-byte little-endian msgpack bin.
  - A `KeyList` is one bin of concatenated 16-byte keys.
  - `BlockExtra.hash` is also a 16-byte bin, since msgpack has no 128-bit
    integer.
- **Sharding.** `BlockKey::shard() = (key >> 122) % 64`. `SHARDS = 64` is
  fixed by the protocol, because directory frames carry shard numbers.
  `BlockKey::short()` is the low 64 bits; it is used only in structures where
  a collision can affect nothing but pricing.

### 2.2 Schema (`kvpool_core::schema`)

- **Types.**
  - `Schema { name, fingerprint, block_tokens, min_useful_hit_tokens, groups }`.
  - `GroupSpec { id, kind: Full|Sliding{window_tokens}|State, bytes_per_block,
    replication: Replicated{ranks}|PerRank{ranks}, cacheable, block_tokens:
    Option }`.
- **`bytes_per_block`** is **all the data bytes of one slot**. A PerRank group
  consists of `ranks` equal sections in rank order, and rank `r` reads and
  writes only section `r` (`Replication::section`).
- **`GroupSpec.block_tokens`** overrides the schema default, since an
  engine's groups may use different block sizes.
- **`route_group()`** is the first group with `cacheable && kind == Full`.
  The router matches prefixes only in that group.
- **`min_useful_blocks(g)`** is `ceil(min_useful_hit_tokens /
  block_tokens(g))`. The SDK uses it to skip or truncate queries (§5.1).
- **Compatibility.** `check_compatible` requires the fingerprint,
  `block_tokens`, `min_useful_hit_tokens` and every group to be identical;
  only names may differ. The error names the first difference. The daemon
  uses this check at `hello` and rejects mismatches with `SchemaMismatch`.

### 2.3 Identifiers and time

| Type | Chosen by | Scope | Notes |
|---|---|---|---|
| `SessionId(u64)` | daemon | daemon process | 0 = `DAEMON` (fills the daemon starts itself) |
| `LeaseId(u64)` | **client** | session | Chosen by the client, so a request abandoned after a timeout can still be released and no pin leaks |
| `ReservationId(u64)` | **client** | session | Same |
| `PoolEpoch(u64)` | daemon | one daemon lifetime | Changes on restart; every slot number implicitly carries an epoch |
| `ClassId(u16)` | daemon configuration | daemon | A slot class is one slot size, with its own budget and LRU |
| `ReplicaName` | deployment | cluster | `1..=64` bytes of `[A-Za-z0-9._:/-]`, for example `n0/r1`; stable across restarts |
| `ReplicaGeneration(u64)` | daemon | replica name | Incremented on every (re-)registration |

- **Time.**
  - Internally, the index uses monotonic milliseconds `NowMs` passed in by
    the caller.
  - On the wire, TTLs and delays are always `*_ms: u32`, and the timestamps
    `at_ms` / `since_ms` are Unix milliseconds.
- **`busy_us`** in cumulative counters is the wall-clock time during which at
  least one transfer was in flight, so `bytes / busy_us` is the effective
  bandwidth (used for online calibration).

### 2.4 Error codes (`kvpool_proto::error`)

| `WireError` | Value | Meaning and caller action |
|---|---|---|
| `Busy{retry_after_ms}` | 1 | A resource is temporarily taken. Nothing was pinned or allocated; retry the same operation after `retry_after_ms`. The SDK backs off that group and counts it. **Fill admission of a session `query(prefetch)` (the promotion in-flight budget, the remote fill budget) is not answered with this error**; it is reported in `PrefixState.busy_retry_ms` instead (§4.4). This error is for cases where a whole request is rejected, such as router or tool requests |
| `Overloaded{retry_after_ms}` | 2 | The server as a whole is overloaded (queue full); treat as a miss and slow down |
| `Gone` | 3 | The lease, reservation, block or replica does not exist (or was reclaimed) |
| `Expired` | 4 | The lease or reservation exists but its TTL has passed; data read under it must be discarded |
| `EpochChanged{current}` | 5 | The request's epoch differs from the daemon's; remap the pool and drop every old slot |
| `SchemaMismatch{reason}` | 6 | The schemas differ; do not retry |
| `VersionMismatch{expected,got}` | 7 | The protocol major version differs; the server replies and closes the connection |
| `BadRequest{message}` | 8 | Invalid request (unknown group, duplicate id, operation not allowed for the role, ...) |
| `Unsupported{what}` | 9 | Known but not supported by this server (for example, RDMA not enabled) |
| `Internal{message}` | 10 | Internal error |

- **SDK-local codes** never go on the wire: `Timeout = 100`, `Detached = 101`,
  `Closed = 102`.
- **C ABI codes** add `SKIPPED = 103`, `INVALID_ARGUMENT = 104`,
  `BUFFER_TOO_SMALL = 105`, `CUDA_ERROR = 106` and `STAGING_EXHAUSTED = 107`.
- **No magic slot values.** Slot states are expressed by `ready` / `pending`
  counts and `Option<u32>`.
- The mapping from `IndexError` to `WireError` is
  `impl From<IndexError> for WireError`.

### 2.5 Slots and pool geometry

- **Slot layout.** The data starts at offset 0. The `HEADER_BYTES` (512)
  slot header sits at the end of the slot. The writer (the transfer engine)
  writes the data area `[0, data_bytes)`; the daemon writes the header,
  including its crc32c, on commit.
- **Segments.** A slot class consists of several memfd segments, at least one
  per NUMA node. The segments cover `0..nslots` in `first_slot` order. In the
  `hello` reply, `PoolInfo.classes[].segments[].fd_index` refers to the
  `SCM_RIGHTS` descriptors sent with the frame.
- **Client mapping.** After mapping, a client holds
  `HostPoolView { epoch, classes: [MappedClass { segments: [MappedSegment {
  base_ptr, len, ... }] }], owner }`.
  - Pointers are integers.
  - `owner` keeps the mapping alive: as long as any clone of a view is alive,
    nothing is unmapped, so in-flight transfers of an old epoch never touch
    unmapped memory.
- **Group → class**: `SlotClass.groups`. One class can serve several groups
  whose slot sizes are equal.

### 2.6 Threads and ownership

- **Handles.** All public handles (`CacheSession`, `RouterClient`,
  `TransferEngine`, `BlockIndex` implementations, `PoolHandle`) are
  `Send + Sync`. Their methods take `&self` and lock internally.
- **No calls under a lock.** No component calls into another component while
  holding a lock: index callbacks, iface calls and SDK callbacks all run
  unlocked.
- **Pins.** A pin is removed only by its holder's release, by TTL expiry or by
  the session closing. *Truncating* a lease (failed fill, damaged block) only
  shortens the usable prefix and **does not remove the pin**, because a reader
  may still be copying that slot.
- **Slots handed to a writer are ended only by that writer.** This covers
  reservations, remote fills, the host slots of promotions and the disk slots
  of write-backs. None of them returns to the allocator before the writer
  reports (commit/publish, `finish_*`, `retire_fill`), even if the block was
  reclaimed in the meantime (its parent's last copy was lost, a device went
  offline, a promotion failed) or the same key was filled again.
- **Quarantine.** Some reservation slots were handed to an external writer (a
  worker's GPU D2H) but abandoned without a commit, because the TTL expired
  (`tick`) or the owning session closed.
  - **Delay**: these slots are not reclaimed at once. They are quarantined
    for `IndexConfig.quarantine_ms` (daemon `--quarantine-ms`, default 30 s,
    which must exceed the engine's longest reasonable store latency), then
    `tick` reclaims them.
  - **Accounting**: quarantined slots count in `host_used` and in
    `ClassStats.quarantined_slots` (`kvpool_daemon_quarantined_slots`).
  - **No quarantine** for slots the writer ended itself: `commit`, including
    `ok = false`, `failed`, and a commit arriving after expiry. The same goes
    for fills whose completion the daemon can confirm (promotions, RDMA pulls
    finished or retired by the puller). These are freed as soon as they end.
  - **Retirement** instead of quarantine for daemon slots that may still be
    written (after a failed RDMA release, or a disk ring corrupted with I/O in
    flight); see `retire_fill` in §3.1.

### 2.7 Bounded kernel work

A pool holds hundreds of GiB. Kernel work over memory of that size can hold a
process's mmap lock for seconds to minutes. While a writer waits for the lock,
every later reader waits behind it, including other processes reading
`/proc/<pid>/cmdline` or `/proc/<pid>/environ` (container runtimes,
monitoring agents, `ps`). When that lasts long enough, node health checks time
out and the node is evicted. These rules keep every such operation bounded and
independent of the pool size.

- **`LOCKED_SPAN`.** `kvpool_core::pool::LOCKED_SPAN` is 64 MiB.
  `locked_spans(len, align)` cuts `[0, len)` into ordered spans of at most
  `max(LOCKED_SPAN, align)` bytes. Offsets are multiples of `align`, so a
  1 GiB huge page is one span.
- **Population.** Every `madvise(MADV_POPULATE_WRITE)` call, and every
  fallback touch loop, covers at most one span. This holds for the daemon's
  prefault and for SDK attach. The span is small enough that the threads
  populating in parallel still leave room for writers.
- **Unmapping.** Pool mappings are removed span by span. This covers daemon
  segments at exit or on rollback, SDK attach rollback, and old epochs.
- **io_uring fixed buffers.** Each registered iovec covers a whole number of
  slots and at most `LOCKED_SPAN` bytes. If that cannot be met, or the kernel
  refuses, disk I/O uses ordinary buffers.
- **RDMA registration** uses one MR per host segment. `ibv_reg_mr` pins in
  small internal chunks, so a single call does not hold the mmap lock for the
  whole segment. Deregistration is explicit, per segment, and parallel across
  rails (§7).
- **CUDA host registration** is reserved for the transfer engine's own pinned
  staging (`kvpool_transfer_registered_host_bytes`). The pool is never
  registered with CUDA, by any process.
- **No `MAP_POPULATE` over the pool**, in any process.

## 3. kvpool-core

### 3.1 `BlockIndex`

The model, concurrency and eviction rules are documented in the `index.rs`
module docs. In short:

- **Entries.** An entry has a parent, a class, a host copy and a disk copy
  (each `Filling | Ready`, with a slot and a generation), pins, a soft-pin
  deadline, a hit count, recency and subtree links.
  - A block is **held** when at least one copy is `Ready`.
  - A directory *flip* is produced only when the held state changes. Filling,
    and adding or removing a second copy, produce no flip.
- **Concurrency.**
  - Multi-key methods group keys by shard and lock shards one at a time in
    ascending order. No lock is held across calls.
  - The answer for each key is exact at the moment its shard is visited.
  - Prefix-style answers stop at the first key that does not qualify.
  - A pin returned by a successful call stays valid until it is released.
- **Eviction.**
  - **When**: on demand during allocation, and in `tick` once usage passes
    the high watermark (0.90), down to the low watermark (0.85).
  - **What**: only copies that are neither pinned nor soft-pinned.
  - **Which order**: a copy that is not the block's last copy can be dropped
    at any time, with no flip. A last copy is evicted only from a **leaf** (a
    block with no held children), in SLRU order: probation before protected,
    promotion on the second hit.
  - **Subtrees**: when `drop_copy` drops a last copy, the whole held subtree
    becomes invisible and is reclaimed. Pinned descendants are freed when
    their pins are released.

Methods (see the source for signatures):

| Group | Methods | Key semantics |
|---|---|---|
| Query | `scan` | `HostReady(slot)` / `HostFilling` / `Disk{dev}` for the leading keys, stopping at the first absent key; read-only. A key that another caller's `begin_fills` / `reserve` has claimed but not yet given a slot is also reported as `HostFilling` (it is taken, not absent) |
| | `held_prefix` | Number of leading held keys |
| Promotion | `begin_promotions` / `finish_promotion(&Promotion, ok)` | Allocates host slots (preferring `numa`) for up to `max` leading disk-only keys. Failure drops both copies and reclaims the subtree |
| Remote fill | `begin_fills` / `finish_fill(key, slot, parent, ok)` / `retire_fill(key, slot)` | Fill slots owned by `DAEMON`, one independent token per fill. Completion calls name the fill by the `SlotRef` (slot + generation) handed out by `begin_fills` / `begin_promotions`. `finish_fill` carries the canonical parent from the slot header. `retire_fill` is for "the transfer may still be writing this slot" (failed RDMA release, a promotion on a disk ring corrupted with reads in flight). To readers it is a failed fill: nothing is published, waiters are returned and their leases truncated there, and a promotion also drops the disk copy. The slot is **retired**, however: it stays allocated, is never reused, and counts in `ClassStats.retired_slots` |
| Lease | `acquire` / `lease` / `extend_lease` / `release` | Pins the leading host-ready or filling keys and **starts no fills**. A disk-only key ends the prefix. An empty grant creates no lease. `release(from)`. Releasing an expired lease that was not yet reclaimed returns `Expired` |
| Reservation | `reserve` / `take_reservation` / `publish` / `abort_reservation` | Slots being written are invisible to readers. Reservations dropped by TTL expiry (`tick`) or session close (`close_session(holder, now)`) are quarantined (§2.6); `abort_reservation` (commit `ok = false`) and failed items of `publish` are freed at once. `take_reservation` hands ownership to a `CommitTicket` that survives the session closing. The local plane writes the header and computes the CRC outside the lock, then calls `publish(ticket, ok)`; a ticket must be published exactly once. `publish` returns `PublishOutcome {published, waiters}`: the keys that became held, and the leases (sorted, deduplicated) that pin any block of the ticket during the write. The local plane pushes `lease_update` to them |
| Recency | `touch` / `pin_prefix` | `touch` refreshes the tail first and counts hits. A soft pin only extends and is never permanent |
| Write-back | `take_writebacks(max, admit)` / `finish_writeback(&WriteBack, ok)` | Offers candidates oldest first (with hits, depth, host usage); `admit` decides (the selective write-back policy). Rejected candidates are offered again later. Blocks with a write-back in progress are not offered |
| Maintenance | `drop_copy` / `set_device_online` / `recover` / `close_session(holder, now)` / `tick` | Reclaim damaged copies (`drop_copy(Host)` does not touch a host copy that is being filled; it belongs to the filler); take devices on- and offline (below); recover at startup; release everything of a closed session (quarantining its reservation slots); TTL reclamation, reclamation of slots whose quarantine has ended, and watermark eviction |
| Directory | `take_flips` / `shard_snapshot` / `set_flip_notifier` | Each shard's seq increases by 1 per flip. A snapshot is exact at its seq (it includes every flip `<= seq`). Buffer overflow is reported as `overflowed`, and the consumer must resync from a snapshot and drop old flips with `seq <=` the snapshot's seq. The returned `FlipBatch.seq` never covers flips still in the buffer: it is the last flip's seq when flips were taken, and otherwise the seq just before the first buffered flip (the current seq when the buffer is empty), so `max = 0` reads exactly that safe position. The notifier is called without locks and must not call back into the index |
| Statistics | `stats` | Includes shard lock wait `lock_wait_ns`, eviction counts and usage per NUMA node. `ClassStats` also has per-device usage `disks: [DiskUsage {dev, capacity, used, online}]`, `retired_slots` and `quarantined_slots` (both counted in `host_used`), and evictions per tier, `evicted_host` / `evicted_disk: Evictions {copies, last_copies}` |

`set_device_online(class, dev, online, now) -> Result<usize>`:

- **Offline.** An offline device gets no new disk slots. New copies go to the
  class's other online devices by weight, and a class with no online device
  offers no write-back candidates.
- **Its copies** are treated as unreadable, as if dropped by
  `drop_copy(Disk)`:
  - blocks that still have a host copy stay, and become write-back
    candidates again;
  - blocks whose last copy was there are reclaimed together with their held
    subtree, which produces flips;
  - `scan` never returns `Disk{dev}` for that device again.
- **In-flight work.** Promotions and write-backs in flight can still finish;
  they fail or have no effect.
- **Back online**, the device's slots (all free by then) take part in
  allocation again.
- **Return value**: the number of blocks removed.
- **Caller.** The local plane calls this once per class when a device goes
  offline after an I/O error (and after a failed startup scan).

`FillOutcome.waiters` (from `finish_promotion` / `finish_fill` /
`retire_fill`) and `PublishOutcome.waiters` (from `publish`) are the leases
that pin the block. The local plane pushes `lease_update` to them.

**Dead entries.** A *dead* entry has been reclaimed or failed its fill, and is
kept only because of a reader's pin or a writer still in flight.

- **Reuse.** When the same key is `reserve`d or `begin_fills`-ed again, the
  entry is **reused**. The old pins and the slots awaiting release are kept,
  the old leases stay truncated, and an old reader's release frees only the
  old slot.
- **Reclaimed while filling.** A block reclaimed while it is being filled is
  invisible, but it is kept until the filler reports. If the filler publishes,
  the publication is void and the slot is freed; if the reservation is
  abandoned, the slot is quarantined.
- **Stale operations.** When an entry is reused, operations still in flight
  from its previous lifetime become **stale**.
  - A fill's slot still belongs to its filler, and promotions and
    write-backs keep their pins (their slots are freed later).
  - Their completion calls (identified by `SlotRef` / `Promotion` /
    `WriteBack`) end only themselves. They do not publish, do not make the
    new lifetime's disk copy ready, and do not reclaim the new lifetime or
    its subtree. They release their own pin and slot (`retire_fill` retires
    the slot instead).
- **Write-back of a dropped copy.** If a disk copy that is not yet ready is
  dropped while its write-back is in progress (`drop_copy(Disk)`, device
  offline), `finish_writeback` still releases the write-back's pin and slot.

The conformance suite covers all of this for both implementations.

### 3.2 Reference implementation and conformance tests

- **Reference implementation.**
  `kvpool_core::reference::ReferenceIndex` takes a single lock and scans
  linearly. It is **for tests only** (feature `reference`, or this crate's own
  tests). The daemon runs `ShardedIndex` (`node::default_index`), and
  `kvpool-node` enables `reference` only in its dev-dependencies.
- **Conformance suite.**
  `kvpool_core::conformance::run_all(&|cfg| Box::new(Impl::new(cfg)))` is the
  executable behavioural contract, and every index implementation must pass
  it. Implementations may add stricter tests (proptest invariants,
  concurrency stress), but they must not weaken existing assertions.
- **Not constrained.** The reference implementation does not enforce
  `protected_fraction`, and the eviction order among equally old candidates is
  not specified.

## 4. Wire protocol (`kvpool-proto`)

### 4.1 Frames and multiplexing

`[u32 len][u32 flags][u64 req_id][msgpack body]`, little-endian. `len` counts
only the body and is at most 64 MiB.

| Flag | Value | Meaning |
|---|---|---|
| `REPLY` | 1 | Answers the request with the same `req_id` |
| `MORE` | 2 | More frames follow for this `req_id` (subscription streams, held routes) |
| `EVENT` | 4 | Server-initiated event; `req_id` must be 0 and `REPLY` must not be set |
| `FDS` | 8 | `SCM_RIGHTS` descriptors attached to the first byte (Unix sockets only) |

- **Requests** have `flags = 0` (or `FDS`). The client chooses `req_id`,
  unique among its outstanding requests on the connection.
- **Multiplexing.** Replies may come out of order, and a connection may have
  several requests in flight, up to `Limits.max_inflight`; beyond that the
  server answers `overloaded`.
- **Protocol errors.** Unknown flag bits, oversized frames and truncated
  frames are protocol errors (`FrameError`), and the connection should be
  closed.
- **Bodies** are msgpack maps with named fields. Requests are tagged by `op`,
  replies and stream frames by `kind`, and session events by `event` inside
  `kind = "event"`.
- **Helpers.** `encode_frame` / `write_frame` / `read_frame` (blocking);
  `FrameDecoder` (non-blocking, incremental); `send_frame_with_fds` /
  `recv_frame_with_fds` (descriptors are `OwnedFd`, closed on error paths
  too).

### 4.2 Endpoints and messages

| Endpoint | Request enum | Reply enum |
|---|---|---|
| Daemon Unix session socket, daemon TCP peer port | `DaemonRequest` | `DaemonResponse` |
| Router frontend port (Unix or TCP) | `FrontRequest` | `FrontResponse` |

Between router and daemon, the router connects to the daemon's TCP peer port
with `role = router`. On that one connection it `subscribe`s (directory and
telemetry) and sends `gather`.

### 4.3 hello

- **First frame.** The first frame on every connection must be
  `hello { proto_major, proto_minor, role, client_name, numa, schema,
  want_pool_fds, populate, node }`. Any other request before it gets
  `bad_request`.
- **Server checks.**
  - If `proto_major != 2`, the server replies `version_mismatch` and closes.
  - Scheduler and worker sessions must carry a schema; if `check_schema`
    fails, the server replies `schema_mismatch` and closes.
- **Reply**: `HelloReply { server: daemon|router, server_name, node, session,
  pool: Option<PoolInfo>, limits, active }`.
  - For a worker with `want_pool_fds`, the memfd of every segment is attached
    to the reply frame (`FDS`).
  - With `populate`, the daemon populates the whole pool before replying,
    following §2.7. If that fails, the reply is `internal` with the cause
    (segment, NUMA node, offset, length, errno), and no session or descriptors
    are created. The SDK returns the error from `connect`; while reconnecting,
    it logs the error and keeps backing off.
- **Role permissions** (`DaemonRequest::allowed_for`):

  | Request | Allowed roles |
  | --- | --- |
  | `batch` | scheduler, worker |
  | `net_hello`, `peer_*` | peer |
  | `subscribe`, `resync` | router, peer, tool |
  | `gather` | router |
  | `hello`, `ping`, `stats` | all |

  A request outside the role's permissions gets `bad_request`.

### 4.4 batch (session operations)

`batch { epoch: Option, ops: [Op] }` → `batch { results: [OpResult] }`, one
result per op. The daemon executes the ops in order, and each op is
independent of the others. If `epoch` is set and does not match, every op
gets `epoch_changed`.

| Op | Arguments | Result | Semantics |
|---|---|---|---|
| `query` | group, keys, prefetch=true, notify | `prefix {ready, pending, eta_ms, tiers, busy_retry_ms}` | `ready` is the number of leading host-ready blocks. With `prefetch`, the daemon then counts as `pending`, in order: blocks being filled, admitted disk promotions and admitted remote pulls. **Only admitted fills count as pending**, and counting stops where admission fails. The remote fill budget admits runs partially: only the leading part the budget covers is admitted, the rest is not pending, and a run longer than the budget is pulled in pieces by later queries. Blocks that another session or a gather started filling first (so this query's `begin_fills` came up empty) are re-scanned, counted as pending and registered for notification too. **When a fill is rejected because a budget is full** (the promotion in-flight budget or the remote fill budget, but not the cold-block policy or queue overload), `busy_retry_ms > 0` (`serde(default)` 0) and `ready` / `pending` keep their meaning: the following blocks may be admitted after that time. The SDK counts this in `kvpool_sdk_busy_total{op="query"}` and, during that time, cuts the group's prefetch queries before the rejected key (a query starting at that key is answered `Busy` locally); the engine can wait or recompute the rest (§5.1). With `notify != 0`, `query_ready{notify}` is pushed once pending blocks resolve. Pins nothing |
| `acquire` | group, lease, keys, ttl_ms, notify | `lease {lease, epoch, ready, pending, slots, expires_in_ms}` | See `acquire` in §3.1; starts no fills. With `notify`, `lease_update` is pushed when pending blocks become ready or the lease is truncated (the daemon may coalesce, but pushes at least once after the last pending block resolves). A lease with `notify` that expires (whether or not it still has pending blocks) gets `lease_lost{expired}` |
| `lease_state` | lease | `lease` | Current state |
| `extend` | lease, ttl_ms | `ok` | Sets the deadline to now + ttl |
| `release` | lease, from | `ok` | Releases keys from `from` on; 0 ends the lease. `from = 0` is idempotent: it answers `ok` even if the lease expired (`lease_lost{expired}` already sent) or does not exist. `from > 0` on a lease that does not exist answers `gone` |
| `reserve` | group, reservation, keys, parents (parallel to keys), ttl_ms | `reserved {reservation, epoch, slots: [Option<u32>], present, full}` | `None` means the block exists or is being written (`present`), or there is no space (`full`) |
| `commit` | reservation, ok, failed | `committed {published}` | With `ok`, publishes everything except the indices in `failed`; `ok = false` discards everything. The daemon writes the header (crc32c), then publishes. A commit means the writer is done with these slots, so unpublished slots are freed at once. Slots of a reservation that is never committed (TTL expiry, session close) are quarantined (§2.6) |
| `touch` | group, keys | `ok` | Refreshes recency after use, for example a GPU hit |
| `pin_prefix` | group, keys, ttl_ms | `pinned {count}` | Soft pin |
| `register_replica` | spec | `registered {generation}` | At most one replica per session. Re-registering the same name replaces it in place (generation + 1), and the old session's registration becomes invalid (its later reports get `gone`) |
| `report_load` | report | `ok` | The daemon fills in `at_ms`; `report.replica` must be the replica registered by this session |
| `gpu_events` | events | `ok` | Changes of this session's replica's GPU prefix cache, forwarded in order. Events are `stored` / `removed` / `cleared` / `snapshot`; `snapshot{group, keys}` is the group's complete resident set and replaces the receiver's view. Adapters send one snapshot per cacheable group after registering and on every `gpu_resync_requested` event |
| `ping` | — | `pong` | |

Session events (`EVENT` frames, `DaemonResponse::Event`):

- `lease_update(LeaseView)`;
- `lease_lost{lease, error}`;
- `query_ready{notify, prefix}`;
- `reservation_lost{reservation, error}`;
- `gpu_resync_requested`, which the SDK maps to
  `Wakeup::GpuResyncRequested`.

### 4.5 peer (RDMA reads between daemons)

1. **Handshake.** `hello(role = peer, node)` → `net_hello {node, rails}` →
   `net_hello {node, epoch, rails: [{device, metadata}], classes: [PeerClass
   {class, slot_bytes, data_bytes, nslots, segments: [{numa, first_slot,
   nslots, addr, len}]}]}`.
2. **Acquire.** `peer_acquire {lease, keys, ttl_ms}` → `peer_grant {lease,
   epoch, slots: [PeerSlot {class, slot, generation}], ttl_ms, promoting,
   retry_after_ms}`.
   - **Source side.** The source pins the leading host-ready keys with a
     TTL, holding them for the peer session, and counts `granted_bytes`.
   - **Disk-only blocks at the source are promoted first, then pulled.**
     - The source promotes, as `DAEMON`, the leading disk-only keys right
       after the granted prefix (`begin_promotions` through the local plane's
       `LocalPool::promote_for_peer`, under the same admission and budget as
       session queries).
     - `promoting` reports how many leading keys after the granted prefix are
       being filled and not pinned: promotions started now, or fills already
       in progress. `retry_after_ms` is the expected time until they are
       ready (0 when `promoting = 0`).
     - `promoting = 0` when the next key does not exist or its promotion is
       not admitted.
   - **Puller side.** A pull job proceeds in rounds. Each round acquires the
     keys not yet granted, reads them and releases them. While
     `promoting > 0`, the next round starts after `retry_after_ms`.
     - Rounds stop when everything is granted, when the source no longer
       reports promoting, or when the fill deadline passes
       (`--fill-deadline-ms`, default 2000, counted from the start of the
       job).
     - Keys never granted end as block-level failures (`finish_fill(false)`,
       counted as `scope=run`), with **no back-off for the peer**.
3. **RDMA reads.**
   - **Stripes.** The puller splits a round's blocks into **contiguous
     ranges**, one per rail. A failed rail truncates only its range and what
     follows, so no interleaved holes appear in the prefix.
   - **Deadlines.** A rail request's deadline is (the rail's queued bytes +
     this request's bytes) / the rail's measured bandwidth × 4 + 10 ms, at
     least 50 ms and at most half the lease (3/4 for re-read rounds). If there
     has been no successful read from that peer on that rail yet (the
     transport may still be connecting), only the lease bound applies. A
     stuck rail is thus declared failed in time, and other rails re-read its
     blocks.
   - **Validation.** Every block's slot header (key) and full-data crc32c are
     checked. As soon as a rail's request completes, its blocks are validated
     in parallel on worker threads, still within the lease; a failed check is
     a block-level failure.
   - **Unknown DMA state (poisoned rail).** A rail is *poisoned* when the
     DMA state of one of its requests is unknown:
     - releasing the request fails;
     - posting fails after any part of it may have been issued (the UCX
       backend issues the parts one by one);
     - or it completes abnormally without proof that the transfer finished.

     The request's destination slots are retired with `retire_fill`, and
     waiters are told about the truncation at once. The rail stops taking
     requests for good, and keeps the request, its agent and the pool
     mapping until the process exits. The other rails carry on. A request
     that fails before anything is posted is an ordinary failure.
4. **Release.** `peer_release {lease, read_bytes}` → `peer_released {intact}`.
   `intact = false` means the lease had expired and the slots may have been
   reused, so **everything read under that lease is discarded**. `read_bytes`
   counts toward the source's `read_bytes`.

- **Death of either side.** If the source dies, its leases disappear with it,
  and the puller's transfer failures are handled per rail or peer. If the
  puller dies, the source's TTL expires and releases the pins.
- **Source shutdown.** A source that is shutting down answers new
  `peer_acquire` requests with `unsupported`. It keeps the leases it has
  already granted readable until they are released or expire, and only then
  deregisters its memory (§7). The puller bounds its reads by the smaller of
  the granted TTL and its own requested TTL.
- **Failure granularity.**
  - Block-level failures (`gone`, generation changed, CRC mismatch) affect
    only that key or run.
  - A rail-level error disables only that rail.
  - Only an unreachable peer is backed off as a whole, exponentially and with
    a cap.

### 4.6 subscribe (directory sync and telemetry)

The reply to `subscribe {subscriber, directory, telemetry, shards: Option}` is
an endless `REPLY | MORE` stream on that `req_id`.

- **Snapshot, then deltas.** For each requested shard, a `dir_snapshot
  {shard, seq, keys, last}` arrives in chunks (all with the same seq). After
  it come `dir_delta {shard, base_seq, seq, present, absent}` frames, each
  covering the flips in `(base_seq, seq]`. A key appears at most once per
  frame, in its final state.
- **Subscriber rules.**
  - If `base_seq` equals the current seq, apply the delta.
  - If `seq <=` the current seq, the frame is stale; skip it.
  - Anything else is a gap: send `resync {shard}` on the same connection.
    The reply is `ok`, and the snapshot arrives on the subscription stream.
    Other shards carry on.
  - Deltas that arrive while a snapshot is still being chunked are buffered
    and applied by the same rules when the snapshot is complete. If the
    buffer shows a gap, or overflowed and lost deltas newer than the
    snapshot, `resync` at once instead of waiting for the heartbeat to reveal
    it.
- **Backlog.** The backlog is counted **per connection**: the frames queued
  and not yet written, over all its streams and replies.
  - When it exceeds `subscriber_backlog`, the daemon stops sending deltas.
  - Once the backlog drains, it sends `dir_reset {shard, reason: backlog}`
    for every shard that missed deltas and resends their snapshots. **The
    connection stays open.**
  - When the daemon's own flip buffer overflows, the reason is `overflow`;
    after a subscriber's `resync`, it is `requested`.
- **Heartbeat.** After all initial snapshots, the daemon sends
  `snapshots_done`. `heartbeat {node, epoch, at_ms, seqs}` follows once a
  second. `seqs` holds, for each subscribed shard, the seq **already sent to
  this subscriber**, which is lower than the node's current seq while deltas
  are suspended. A subscriber whose local seq is lower has lost frames; this
  is how silent gaps are found.
- **Telemetry** (`telemetry = true`) adds:
  - `replicas {node, replicas: [ReplicaState {spec, generation, attached,
    since_ms}]}`, sent first and then on every change;
  - `replica_load(LoadReport)`;
  - `gpu_events {replica, generation, seq, events}`. In each generation,
    `seq` starts at 1 and increases by 1 per frame; a gap means lost events.
    The first frame of each generation must contain a `snapshot`. This holds
    naturally, because the SDK triggers `GpuResyncRequested` after every
    registration and the adapter answers with a snapshot.
  - `node_stats(NodeStats)` once a second, with `XferStat {bytes, ops,
    busy_us, failures}` for promote, write-back and RDMA pull,
    `rdma_granted_bytes`, `rdma_read_bytes`, and rail and device health.
- **`attached = false`** while the replica's scheduler session is
  disconnected; the router then prices it as having no pool.
- **Epochs.** An epoch change (daemon restart) shows up as a broken
  connection. After reconnecting, the snapshot is the complete state of the
  new epoch.

### 4.7 gather (router → daemon)

`gather {group, keys, parents, sources: [{node, addr, from, to}], promote,
request_id}` → `gathered {promoting, pulling, rejected}`.

A gather brings a request's blocks to the replica's node ahead of time:

- with `promote`, blocks that are only on disk are promoted;
- `keys[from..to]` are pulled from each listed source.

A gather pins nothing for anyone.

### 4.7.1 gpu_resync (router → daemon → engine)

`gpu_resync {replica}` (router role only) → `ok`, or `gone` if the replica is
not attached. The daemon pushes a `gpu_resync_requested` event to the session
that registered the replica. The adapter reports a `snapshot` for each
cacheable group with its next flush.

When the router sees a gap in `gpu_events.seq`, it:

1. marks the replica's GPU view as suspect (priced like speculative entries);
2. sends `gpu_resync`;
3. replaces the view entirely when the snapshot arrives.

### 4.8 frontend ↔ router

- **Request.** `route(RouteRequest {id, schema, tenant, adapter, input:
  keys{group, keys} | tokens{tokens}, prompt_tokens, extra_block_hashes,
  cacheable, candidates: [ReplicaName], session})`.
- **Reply.** Optionally some `held {id, until_ms}` frames (`REPLY | MORE`),
  then finally either `routed(Routed {id, replica: {name, node, generation,
  attrs}, cached: {gpu, host, disk, remote}, prompt_tokens, held_ms,
  est_ttft_ms, keys, gathering})` or `error`.
  - `cached` breaks down, per tier, the tokens the chosen replica is expected
    to reuse.
  - With token input, `keys` returns the route group's keys so the engine
    side can reuse them.
  - `cached.disk` is an estimate. The directory does not distinguish tiers,
    so the router estimates the disk-only share of the chosen node's held
    blocks from the host usage in its `node_stats` (`held − host_used`), and
    splits local pool hits into `host` and `disk` by that share (an accepted
    approximation). Remote hits always count as `remote`.
- **`cacheable = false`**: no prefix matching, no hold, no gather; the request
  is placed by load only.
- **Lifecycle.** `started {id}` and `finished {id, outcome:
  completed|failed|cancelled}` → `ok`.
  - `finished` also applies to a request that is still held: the router ends
    its route stream with a final `error{gone}`.
  - `RouterClient.finished` for a route still waiting for an answer
    (including a held one) goes to the endpoint the route was sent to. The
    waiting `route` call then fails with `Gone` and does not use the
    fallback.
- **Hold refresh.** During a hold, the router may send several `held` frames,
  each refreshing `until_ms`. On every frame, the client extends its deadline
  to `until_ms + timeout`.
- **Lookup.** `lookup(LookupRequest {schema, tenant, adapter, input:
  keys{group, keys} | tokens{tokens}, prompt_tokens, extra_block_hashes,
  candidates})` → `lookup(LookupReply {prompt_tokens, hit_tokens,
  replicas: [ReplicaLookup]})`.
  - It reads the view as a `route` of the same input would and changes
    nothing: no booking, hold, gather, speculative GPU entry or session
    affinity, and it does not count as handling a route, so a standby that
    only answers lookups stays inactive (§4.9).
  - Each `ReplicaLookup {name, attached, hit_tokens, gpu_tokens,
    queued_tokens, inflight, waiting, prefilling, decoding,
    decoding_kv_tokens, kv_usage}` covers one candidate (all replicas of the
    schema on connected nodes when `candidates` is empty).
  - `hit_tokens` is the replica's reusable prefix in the scan `route` uses
    (GPU view, then pools: its node's, pullable from others, or being
    published), capped at `prompt_tokens - 1` and 0 below the schema's
    `min_useful_hit_tokens`. It says what could be reused, not whether a
    route would choose to. `gpu_tokens` is the GPU-resident part.
  - `queued_tokens` is the work ahead of a new request (the router's queue
    estimate divided by the replica's calibrated prefill time per token, so
    in zero-context tokens); `inflight` counts the router's unfinished
    placements there; the rest come from its latest fresh load report (0
    without one).
  - The top-level `hit_tokens` is the largest of the attached replicas.
  - Errors: `schema_mismatch` for an unknown schema, `bad_request` for keys
    of another group.
- **`stats`** → `StatsReply {counters, info}`; the keys are the metric names
  of [metrics.md](metrics.md).

### 4.9 Router high availability

- **Soft state.** All router state can be rebuilt from the subscription
  streams and the replicas' reports, so nothing is persisted. Two router
  processes (on different nodes) both subscribe to every daemon.
- **Active router.** `RouterClient` sends requests only to its current
  endpoint (the first one by default), so normally only one router receives
  traffic. **The router that receives routes is active**: only a router that
  handled a route in the last 5 seconds sends gathers, and `HelloReply.active`
  reports this. The standby subscribes but sends no gathers. During a switch
  or flapping, both routers may send gathers; this is harmless because a
  gather is an idempotent prefetch.
- **Out of scope.** High availability of the frontend and of the engine's
  service discovery and messaging is not covered.
- **Gather addresses.** `sources[].addr` in a gather is the daemon's peer
  address as given in the router's `--daemons`. When the router and the peers
  reach a daemon by different addresses, write `ADDR=PEER_ADDR` with the
  spelling the peers use, so that it matches every daemon's `--peers`.
  Daemons track peer health and connections by address string.

## 5. kvpool-sdk

### 5.1 `CacheSession`

The `session.rs` module docs describe the call model, failure model, epochs
and threads. In short:

- **Synchronous calls with a deadline**: `query`, `acquire`, `reserve` and
  `Batch::send`.
  - **Deadline**: the call's own (default 5 ms) plus
    `SessionConfig.deadline_per_key` (default 5 µs) times the number of keys
    in the round trip (the synchronous ops' keys plus those of the deferred
    ops sent with them). The extension is capped at `max(call deadline,
    SessionConfig.max_deadline)` (default 50 ms). The daemon's time to process
    a batch grows with its key count, and a long prefix should not time out
    under a load where a short prefix would not.
  - **Timeout**: the call returns a miss with `CallStatus::Timeout`, and the
    session stays connected. Whether to ask again in the next step is the
    engine's decision (the vLLM adapter answers `RETRY`).
  - **Piggybacking**: each round trip also carries every queued deferred op.
  - **Configuration**: C `kvpool_session_config_t.deadline_per_key_ns` /
    `max_deadline_us` (0 for the defaults); Python
    `CacheSession.connect(..., deadline_per_key_us=5.0, max_deadline_ms=50.0)`.
- **Deferred ops**: `release`, `commit`, `touch`, `pin_prefix`, `extend` and
  `report`.
  - They are sent with the next synchronous call or by `flush()`, which does
    not wait for the daemon. An engine that calls `flush()` once at the end
    of each step therefore makes at most one round trip per step.
  - **Large batches.** A batch larger than the frame limit (64 MiB) is split,
    in order, into several batch frames. The daemon executes one connection's
    batches in order, so op order is preserved, and the synchronous call's
    ops go in the last frame.
  - **Oversized ops.** A single op larger than the frame limit cannot be
    sent; it is logged as a warning and counted in
    `kvpool_sdk_deferred_errors_total{op}`.
- **Grants after a timeout.** Because the SDK chooses ids, a grant that
  arrives late is released automatically (lease) or dropped (reservation).
- **Busy.**
  - **`Busy` errors.** The SDK backs off the group locally for
    `retry_after_ms`. Meanwhile calls return `Busy` misses at once, and are
    counted.
  - **Fill-budget rejections of a query** come in `Prefix.busy_retry_ms`,
    with the status still `Ok`. The SDK remembers the rejected key
    (`keys[ready + pending]`). For `busy_retry_ms`, the group's prefetch
    queries are cut before that key (`kvpool_sdk_query_cuts_total`), and a
    cut answer also carries the remaining `busy_retry_ms`.
  - **Not affected**: queries without prefetch, and `acquire`.
  - **API**: C `kvpool_prefix_t.busy_retry_ms`; Python
    `Prefix.busy_retry_ms`.
- **`min_useful_hit_tokens`.**
  - A query whose key count × block_tokens is below the minimum is not sent
    (`Skipped`).
  - A hit (ready + pending) below `min_useful_blocks` is reported as absent,
    and any pin already granted is released at once.
- **`wakeup_fd`** is an eventfd. It is readable while there are untaken
  `Wakeup`s (`LeaseUpdated`, `LeaseLost`, `QueryReady`, `ReservationLost`,
  `StateChanged`, `GpuResyncRequested`); `drain_wakeups()` takes them all.
  - **Coalescing.** Untaken wakeups of the same kind are merged: one
    `LeaseUpdated` per lease, one `QueryReady` per notify, one
    `StateChanged`, one `GpuResyncRequested`. `LeaseLost` and
    `ReservationLost` appear at most once per id and are never dropped.
  - **Cap.** The queue holds at most `SessionConfig.max_wakeups` (default
    4096). Beyond that, new `LeaseUpdated` and `QueryReady` wakeups are
    dropped and replaced by one `StateChanged`, which tells the engine to
    recheck its leases with `lease_state`. Drops are counted in
    `kvpool_sdk_wakeups_dropped_total`.
- **Reconnection.**
  - **Back-off**: after a disconnect, the SDK reconnects in the background
    with exponential back-off (at most 1 s). Meanwhile every call returns a
    `Detached` miss and nothing raises.
  - **Re-registration**: after reconnecting, the SDK resends `hello` and
    `register_replica` automatically, and triggers `GpuResyncRequested` after
    every (re-)registration.
  - **Transient failures** of registration (timeout, `Busy`, `Overloaded`,
    `Internal`, disconnect) count as a failed connection, and the SDK keeps
    reconnecting with back-off until registration succeeds.
  - **Rejected specs**: the SDK gives up only when the spec is rejected
    (`BadRequest`, `SchemaMismatch`, `VersionMismatch`, `Unsupported`). On the
    first `connect` this is returned as an error; on a reconnection it is
    logged as an error and the session continues without a registration.
- **Disconnect means release.** The daemon releases all of a session's pins
  and reservations when its connection closes. So as soon as the SDK detects
  a disconnect, it marks every lease and reservation **lost** at once (`Gone`;
  `LeaseLost` / `ReservationLost` plus `StateChanged`), without waiting to
  compare epochs after reconnecting. Queued deferred ops are dropped.
- **Epochs.** When reconnection yields a new epoch, the SDK triggers
  `StateChanged`; old leases and reservations were already lost with `Gone`
  at the disconnect. A worker session's `pool()` returns a new `PoolHandle`,
  and the transfer engine must `remap` before it can use the new epoch's
  slots. Both scheduler and worker `hello` replies carry `pool`, which is how
  the SDK learns the epoch.
- **One session for everything.** Replica registration, load reports, GPU
  events and cache operations use the same session; there are no separate
  replica or load connections.
- **Lease state.** `Lease.state` (Python) / `lease_state(id)` returns the
  latest state kept locally by the session (updated from replies and events),
  with no RPC.
  - The snapshot shares the session's slot array (`LeaseSnapshot.slots:
    Arc<[u32]>`), so taking it copies no slots.
  - In Python, `LeaseState.slots` copies the whole list, while
    `LeaseState.slots_range(start, end)` takes only a range (truncated at
    `ready`).
  - Engines should not call `.slots` once per block: for a 4096-block lease
    that is O(n²).
- **Pool mapping.**
  - **First connection.** By default, the worker session's first connection
    attempt (the one `connect` waits for) populates the pool's page tables
    (`SessionConfig.map_populate`; C `no_map_populate`; Python
    `map_populate=True`), so first transfers take no per-page faults.
    - Each segment is mapped without `MAP_POPULATE`.
    - Up to 8 threads each take a whole segment at a time and call
      `madvise(MADV_POPULATE_READ)` on it, one `locked_spans` span at a time.
      This builds read-only page tables, the same as `MAP_POPULATE` on a
      shared mapping. The transfer engine's background write prefaulting
      later makes them writable (§6).
    - Where the kernel lacks `MADV_POPULATE_READ` (`EINVAL`), each page of the
      span is read once with an atomic load instead.
    - On any other error, the attach fails, and only the mappings this attach
      created are removed, in `locked_spans`.
    - The time is reported as `kvpool_sdk_pool_populate_seconds`.
  - **Cost.** Populating takes time proportional to the pool size, and
    `connect` extends its wait after `hello` accordingly (at roughly
    1 GiB/s).
  - **Reconnections** (a daemon restart while the engine is serving) never
    populate. A new epoch is usable as soon as the `hello` reply arrives, and
    its page tables are built by the transfer engine's background write
    prefaulting after `remap` (§6).
  - **Unmapping old epochs.** Once the last holder releases an old epoch's
    mapping, a background thread `munmap`s it in `locked_spans`. This is
    never done synchronously in the `remap` caller or a copy thread.
  - All of the above follow §2.7.

### 5.2 `RouterClient` and `Fallback`

- **Endpoints.** Endpoint strings are `/path` or `label:/path` (Unix) and
  `host:port` (TCP), listed in primary/standby order.
- **Failover.** After `failover_after` (default 2) consecutive timeouts, the
  client moves to the next endpoint. It probes the earlier endpoints every
  `probe_interval` (1 s) and switches back as soon as one is available.
- **Connecting.** Connection setup and `hello` run on a separate thread,
  outside the connection lock, with at most one connection attempt per
  endpoint at a time. Each call waits at most its own deadline (a timeout
  means `Fallback(Timeout)`) and is never held up by someone else's
  connection attempt.
- **Fallback.** `route` fails only when the router is unreachable and the
  request has no candidates (`NoCandidates`). Otherwise `Fallback` chooses
  among the `candidates`, and `RouteDecision.source` says
  `Router{endpoint}` or `Fallback(reason)`.
- **Keying.** Schemas listed in `RouterConfig.schemas` are keyed locally by
  the client, so a frontend computes keys only once. Token input for an
  unknown schema goes to the router unchanged, extra block hashes included,
  for the router to key.
- **Built-in fallbacks.**
  - `LeastInflight` picks the candidate with the fewest requests this client
    routed that have not finished, with ties broken by candidate order.
  - `Random` picks at random.
  - In Python, any object implementing the `kvpool.Fallback` protocol can be
    injected. It is called from SDK threads, so it must be thread-safe.
- **Blocking.** Calls block. The Python binding releases the GIL; from
  asyncio, use `kvpool.aio.route`.

- **Lookup.** `RouterClient::lookup(LookupRequest)` sends `lookup` (token
  input of a configured schema keyed locally, as for `route`) to the current
  endpoint, with the same failover, probing and `timeout`. Nothing falls
  back: it fails with `Timeout` when no router answers in time, `Wire(e)`
  when the router refuses (including `bad_request` from a router of protocol
  minor 0), and `Config` without endpoints. Python: `RouterClient.lookup(schema,
  *, tokens | token_bytes | keys+group, ...)` returns a dict;
  `kvpool.aio.lookup` runs it on the default executor.

### 5.3 Keys, C ABI, Python

- **Keys.** `kvpool_sdk::keys` re-exports core's key functions and provides
  `request_keys(schema, group, tenant, adapter, tokens, extras)`.
- **C ABI.** `include/kvpool.h` is exported by `kvpool-sdk` (cdylib /
  staticlib). Its conventions (status codes, thread safety, caller-allocated
  buffers with `BUFFER_TOO_SMALL`, msgpack for complex records) are described
  at the top of the header.
  - The `parents` of `kvpool_reserve` run parallel to the keys and must not
    be NULL.
  - `kvpool_engine_config_t` has `device` (-1 takes the layout's device;
    otherwise it must match) and `cpus` / `n_cpus` (CPU affinity of the copy
    threads).
  - `kvpool_router_config_t` has `probe_interval_ms`.
  - The wakeup kinds include `KVPOOL_WAKEUP_GPU_RESYNC_REQUESTED = 5`.
  - `kvpool_engine_*` is exported when the `cuda` feature is enabled.
- **Python.**
  - The package is `kvpool._native` (PyO3, `crates/kvpool-py`, library name
    `_native`) plus a pure-Python layer (`collective.CollectiveHook`,
    `load_sharded`, `fallback.Fallback`, `aio`).
  - The `.pyi` holds the authoritative signatures and passes `mypy
    --strict`.
  - Keys are passed as `bytes` (16 bytes per key, concatenated).
  - The start argument of `release` is named `start` in Python, because
    `from` is a keyword.
  - `LoadReport(..., h2d_jobs, d2h_jobs, h2d_failures, d2h_failures)` carries
    the transfer counters, which adapters fill in from
    `TransferEngine.stats()`: h2d covers load and stage, d2h covers store.
  - `Reservation` exposes `present` and `full`, in Python and C.
- **Logging.** `kvpool.init_logging(logger="kvpool", level=None)` forwards the
  Rust `tracing` events of the SDK and the transfer engine to Python `logging`
  through a background thread.
  - **Logger names** are `<logger>.<crate without the kvpool_ prefix>.<module>`,
    for example `kvpool.sdk.session`.
  - **`level`** is a tracing EnvFilter directive or a Python level name,
    defaulting to `KVPOOL_LOG` and then `info`.
  - **Calls.** Importing `kvpool` calls it once with the defaults, and calling
    it again changes the prefix and level.
  - **Non-blocking.** Threads that emit events never wait for the GIL. When
    the queue is full, records are dropped and the drop count is reported in
    the next record.

## 6. kvpool-cuda

See the `lib.rs` module docs. In short:

- **Layout.** `KvLayout { device, groups: [GroupLayout { group_id,
  blocks_per_slot, replication, tensors: [TensorLayout { base_ptr,
  num_blocks, block_stride_bytes, page_bytes, page_offset }] }] }`. The bytes
  of GPU block `b` in tensor `t` are `[base_ptr + b·block_stride_bytes +
  page_offset, +page_bytes)`.
- **Slot data layout (fixed).**
  - A section is tensor-major: for each tensor of the group (in `tensors`
    order), for each of the slot's `blocks_per_slot` GPU blocks (in order),
    `page_bytes` bytes.
  - In a Replicated group, a slot is one section, so `section_bytes ==
    data_bytes`.
  - In a PerRank group, a slot is `ranks` sections in rank order, so
    `section_bytes × ranks == data_bytes`.
  - `LoadRequest.gpu_blocks` has `blocks_per_slot` entries per slot, in slot
    order.
- **Requests.** `load(LoadRequest {group, epoch, slots, gpu_blocks,
  after_stream, priority})` and `store(StoreRequest {...})` return a `JobId`
  at once. `poll()` takes finished results without blocking, and
  `wait(jobs, timeout)` blocks.
  - **Exactly once.** Every job is reported exactly once. The C functions
    `kvpool_engine_poll` / `kvpool_engine_wait` may be called concurrently
    and still report each result exactly once. `wait` returns fewer results
    than requested only because of a timeout, an unknown job, or a job
    already reported by another call.
  - **`after_stream`.** The engine writes or reads the GPU blocks only after
    the work submitted to that stream so far has finished.
    - Rust `Option<u64>`: `None` means no dependency, and `Some(0)` is the
      legacy default stream. The engine's streams are non-blocking, so stream
      0 is handled like any other: record an event, then wait.
    - C uses `KVPOOL_NO_STREAM` (`UINT64_MAX`) for no dependency, and Python
      uses `None`.
  - **Priority.** `Priority::Expedited` jobs are not queued behind normal
    jobs.
- **TP-sharded loads** (Replicated groups):
  1. Rank `r` calls `stage` with the slots of `shard_range(n, ranks, r)`. This
     returns `Staged {id, job, gather_ptr, gather_bytes, shard_offset,
     shard_bytes, shard_slots}`: an engine-owned device gather area of
     `ranks × shard_slots × section_bytes`, with this rank's shard at
     `shard_offset` and short shards zero-padded.
  2. Once `job` completes, the adapter all-gathers in place over NVLink.
  3. Then it calls `scatter(ScatterRequest {gathered_ptr, gathered_bytes,
     total_slots, gpu_blocks, after_stream, release, priority})` with the
     `gpu_blocks` of all `n` slots.

  Notes:

  - **Buffers.** The gathered buffer can be any device buffer with the same
    layout.
  - **Priority.** `StageRequest` and `ScatterRequest` both carry `priority`.
    A sharded load that the current step waits for uses `Expedited` for both
    halves: in C, the `int expedited` argument of `kvpool_engine_stage` /
    `scatter`; in Python, `stage/scatter(..., expedited=False)`, and
    `load_sharded(..., expedited=True)` defaults to Expedited.
  - **Without collectives**, each rank simply `load`s every slot.
  - **Sharded stores** need no collective: rank `r` `store`s only the slots
    of its `shard_range`.
  - **Shard ranges.** `shard_range` gives contiguous shards, the first
    `n % ranks` of them one slot longer; `padded_shard_slots = ceil(n /
    ranks)`.
- **Gather area size.** The gather area comes from device staging
  (`gpu_staging_bytes`, default 256 MiB; about 3/4 of it is usable as a gather
  area). Beyond that, `stage` returns `InvalidArgument`. The adapter must
  either split very long prefixes into stage / scatter segments that fit, or
  raise `gpu_staging_bytes` to match the model's maximum context.
- **Python.** `Staged` implements `__cuda_array_interface__`, so an adapter
  can call `torch.as_tensor(staged, device="cuda")` and then
  `all_gather_into_tensor`. The core does not depend on torch.
- **Epochs.**
  - Requests must carry the epoch their slots belong to.
  - After `remap(new_view)`, in-flight jobs of the old epoch end with
    `EpochChanged` (their data is void), and new requests for the old epoch
    are rejected.
  - After `remap` returns, requests for the new epoch are always accepted,
    and so are concurrent requests that have already seen the new view.
  - Pinned staging is unaffected.
- **Broken state.**
  - **Trigger**: a CUDA error after staging-related work was queued puts the
    engine into the broken state.
  - **Effect**: every job fails with that error, later submissions and
    `remap` return it, and staging is never handed to new work (DMA may still
    be using it).
  - **Recovery**: the engine must be rebuilt.
- **Errors**: `InvalidArgument`, `EpochChanged{engine, request}`,
  `StagingExhausted` (temporary; retry after `poll`), `Cuda{code, message}`,
  `Unsupported`, `ShutDown`.
- **Statistics.** `EngineStats` includes:
  - failure counts by kind (`load` / `store` / `stage` / `scatter`) × reason
    (`epoch` / `cuda` / `invalid` / `shutdown`). Rejected submissions count
    too; `failed_jobs` counts only finished failed jobs;
  - job latency histograms per kind;
  - per-job effective bandwidth histograms per direction, measured from the
    job's first device operation to completion;
  - `staging_exhausted`.

  `EngineStats::metrics()` exports these under the names of
  [metrics.md](metrics.md); Python's `TransferEngine.stats()` returns the
  same.
- **Background write prefaulting.** `EngineConfig.prefault_write` (default on)
  and `prefault_bytes_per_sec` (default 4 GiB/s, 1/16 of that while jobs are
  in flight) drive a nice-19 thread.
  - **How**: the thread walks the segments in 1 MiB pieces, preferring
    `MADV_POPULATE_WRITE` and otherwise doing one atomic no-op write per page
    (`lock or byte [p], 0`). Page contents never change.
  - **Remap**: it restarts on the new view after `remap`.
  - **Configuration**: C `kvpool_engine_config_t.prefault` (0 on, 1 off) /
    `prefault_bytes_per_sec`; Python `TransferEngine(...,
    prefault_write=True, prefault_mib_per_s=4096)`.
- **Host registration.** The engine registers only the pinned staging it
  allocates itself, never the pool or any caller memory (§2.7). Its
  registered bytes include copy descriptors and alignment padding. They are
  reported as `EngineStats.registered_host_bytes` /
  `kvpool_transfer_registered_host_bytes`, and checked against the staging
  allocation at construction. `ZeroCopy::Auto` behaves like `Off`;
  `ZeroCopy::Force` returns `Unsupported`.
- **Threads.** Methods take `&self` and handles are `Send + Sync`.
  Submission never blocks. Copy threads are pinned to cores of the local
  NUMA node, and the engine uses its own CUDA streams.
- **Builds without a GPU.** `cargo check --workspace` must pass on a machine
  without a GPU (with `nvcc` installed), and tests that need a GPU are
  `#[ignore]`.

## 7. kvpool-node: local and network planes

Module ownership (`src/lib.rs`):

| Part | Modules |
|---|---|
| Plane boundary | `iface.rs`; `NetConfig` and the signature of `start()` in `net/mod.rs` |
| Local plane | `config`, `node`, `server`, `session`, `hostpool`, `disk`, `writeback`, `promote`, `telemetry`, `metrics`, `slot`, `main.rs`, `lib.rs` |
| Network plane | `net/` (implementation of `mod`, `nixl`, `rails`, `pull`, `peer`), `dir`, `publish` |

### Internal interfaces (`iface.rs`)

**`LocalPool`** is implemented by the local plane and used by the network
plane. It provides:

- the node name, epoch and schema, `index()`, group → class, and class
  geometry;
- every host segment, for RDMA registration;
- `slot_ptr`;
- `verify_slot`: header + crc32c, returning the canonical parent;
- `admit_fill`: the remote fill budget, admitting partially. It returns a
  `FillPermit` covering the leading `min(n, remaining budget)` blocks, or
  `None` when the budget is 0;
- `fills_done`: the network plane calls it after `finish_fill`, so that the
  local plane pushes lease and query events;
- `promote_for_peer(keys) -> PeerPromotion {filling, eta_ms}`: when a peer's
  read lease ends before `keys`, promotes their leading disk-only keys. Peer
  keys carry no group, so admission uses the host usage of the fullest class;
- `telemetry()` and `now_ms()`.

**`TelemetrySource`** is implemented by the local plane:

- `replicas()`;
- `watch() -> TelemetryWatch`, the receiving end of the telemetry frames,
  which dereferences to a channel. A watch that falls behind drops its oldest
  frames and receives `replicas` again. The source holds only a weak
  reference to the watch's `alive` handle, so a dropped watch is reclaimed at
  the next broadcast or watch instead of when its queue fills;
- `node_stats()`, the local part.

**`RemotePlane`** is implemented by the network plane and used by the local
plane:

- `locate`: directory lookup of the leading remote run;
- `start_pull`: admission + `begin_fills` + queueing, returning
  `PullStarted {started, eta_ms, busy_retry_ms}` at once. When the budget
  covers only the leading part, only that part is pulled, and `busy_retry_ms`
  reports when the rest may be admitted. A budget of 0 answers `busy`;
- `handle_peer`;
- `subscribe` / `resync` / `unsubscribe`, publishing subscriptions;
- `close_session`, `net_stats` and `shutdown`.

**`StreamSink`** is provided by the local plane's server. It is bound to a
connection and a `req_id`; `send` never blocks, and `backlog()` lets the
publisher judge the backlog.

### Startup and metrics

- **Startup.** The local plane's `Node` builds the index (`ShardedIndex`),
  the host pool and the disks, then calls
  `net::start_plane(Arc<dyn LocalPool>, NetConfig) -> Arc<NetPlane>` and uses
  the result as `Arc<dyn RemotePlane>`. `net::start` is the same plane exposed
  only through the interface.
- **Network plane metrics.** `RemotePlane` has no metrics interface. The
  network plane's metrics, labelled by peer and rail, come from
  `NetPlane::metrics()` as registry names with labels (for example
  `kvpool_daemon_rail_up{index="0",rail="mlx5_0"}`). The local plane merges
  them into `/metrics` and the stats reply. In `node::OpenOptions`, the
  `remote` factory returns `Remote {plane, metrics}`; the fake planes used in
  tests provide no metrics.

### Rails

- **Startup failures.** If a rail's device cannot be opened, or its metadata
  or registration fails at startup, that rail is marked down
  (`kvpool_daemon_rail_up{index,rail}` is 0, with a warning in the log), and
  the daemon starts with the other rails. Startup fails only if every rail
  fails.
- **Backends.** The backend is chosen by name (`NetConfig.rails`):
  - `loopback*` is the in-process backend, for tests only;
  - everything else is a NIXL/UCX device and needs the `nixl` feature;
  - `ucx` lets UCX choose the transport, which on hosts without RDMA NICs
    means TCP or shared memory (this is what the cross-process tests use);
  - device names such as `mlx5_N` pin the rail to one NIC.

### Device failures and shutdown

- **Device failures.**
  - **I/O errors.** A disk I/O error takes the device offline (`disk`), and
    the local plane immediately calls
    `BlockIndex::set_device_online(class, dev, false)` for every class.
    Write-back no longer goes to that device, so no retry or back-off is
    needed.
  - **Ring errors.** An error of io_uring itself (`submit_and_wait` failing
    with I/O in flight) also takes only that device offline
    (`IoError::Stuck`), without terminating the process. Host slots of
    promotions in that batch are retired with `retire_fill` (the kernel may
    still write them), write-backs end as failures, and the read buffers of
    the startup scan are leaked.
- **Host pool prefaulting** is triggered by `--prefault-host` or by a worker
  `hello` with `populate`.
  - Segments are populated in parallel, each thread bound to the CPUs of its
    segment's NUMA node.
  - Each segment is populated span by span (§2.7) with
    `madvise(MADV_POPULATE_WRITE)`, which allocates pages without changing
    their contents.
  - Where the kernel returns `EINVAL`, each page gets one atomic
    compare-exchange of a byte with itself. Either way, concurrent worker
    writes into the pool during service are never lost.
  - Any other error fails startup, or the worker's `hello` (§4.3), with
    context.
- **Startup admission** (`admission.rs`) runs before the first segment is
  created. See [kvpool-node.md](kvpool-node.md#startup-admission).
- **Graceful shutdown.**
  1. On SIGTERM or SIGINT, the daemon closes peer grants and local pull
     admission. A `peer_acquire` from now on is answered `unsupported`, since
     admission does not come back during this run, and the puller fails that
     run.
  2. The daemon stops listening and closes every non-peer connection. The
     sessions' pins and reservations are released with them.
  3. Peer sessions stay open until every read lease already granted is
     released with `peer_release` or expires. The wait is bounded by the
     latest grant's expiry plus 50 ms, and never more than 60 s; it is logged
     on its own. Only after that are the peer connections closed: the read
     side first, the write side once the replies are flushed.
  4. `Node::drain` starts no more write-backs and waits for in-flight
     write-backs, promotions and remote fills, for at most
     `--shutdown-timeout-ms`.
  5. `RemotePlane::shutdown` stops the rails. Each healthy rail then
     deregisters its segments one by one, rails in parallel, logging progress
     every 5 s, within `--dereg-timeout-ms` (default 600000; 0 skips the
     wait). A segment that fails to deregister is logged, and the next one
     continues. Rails that never registered are skipped. Poisoned rails are
     skipped as well, because their DMA state is unknown, and keep their
     memory until the process exits.
  6. If the deadline passes while a rail worker is still inside a synchronous
     NIXL call, `main` flushes stdout and stderr and exits with `_exit(0)`.
     This keeps C/C++ global destructors from running alongside that call,
     and the kernel releases what is left. Otherwise the process exits
     normally.

  A second signal exits immediately.
- **Sampled traces.** `--trace-sample` (default 0.01) controls the
  `kvpool::trace` records of pulls (network plane) and promotions (local
  plane). The message of each record is a JSON object.

### Request dispatch and flows

**Request dispatch** (local plane server):

| Request | Handled by |
| --- | --- |
| `batch` / `stats` / `ping` | Local plane |
| `net_hello` / `peer_*` | `RemotePlane::handle_peer` |
| `subscribe` / `resync` | `RemotePlane` |
| `gather` | The local plane promotes; the pull part goes through `start_pull` |
| Connection close | `BlockIndex::close_session` and `RemotePlane::close_session` |

**Order of `query(prefetch)`** in the local plane:

1. `scan` for the local prefix.
2. `begin_promotions` for the disk-only part, under admission control.
3. `RemotePlane::locate` plus `start_pull` for the part after the local
   prefix.
4. Sum up `ready` / `pending` / `tiers` / `eta`.

**Pull flow** in the network plane:

1. `admit_fill`, then `index.begin_fills`.
2. Each round: `peer_acquire` → RDMA → `peer_release` → `verify_slot`. While
   the source reports `promoting`, another round for the remaining keys
   starts after `retry_after_ms`, until the fill deadline.
3. `index.finish_fill(ok)`, or `index.retire_fill` for slots whose release
   failed.
4. `LocalPool::fills_done`.

**Source side of `peer_acquire`**:

1. `index.acquire`.
2. Release the tail that is not host-ready.
3. `LocalPool::promote_for_peer` for the remaining keys.

All data and slot header CRCs use only
`kvpool_core::header::{checksum, checksum_append}` (crc32c).

**Lock rules.** Neither side holds its own locks during iface calls. The index
notifier only wakes the network plane's publisher thread, which then calls
`take_flips`.

## 8. kvpool-router

- **Replica identity** is `ReplicaName` plus generation.
  - **Re-registration** under the same name replaces the replica in place
    and clears the old generation's GPU view, load and bookings. Holder sets
    are dynamic bitsets, with no limit of 64.
  - **Generations** are compared only within one node. When a name is
    registered on several nodes (a migration), the best registration wins:
    attached beats detached. Within the same state, the later `since_ms` wins
    (if both are attached, the newest registration is the live process, and
    the old node simply has not noticed the session break yet). Remaining
    ties are broken deterministically by node name and NodeId.
  - **Takeover.** When the current node removes the replica or goes away, a
    registration on another node takes over.
- **Timers.** A timer min-heap manages hold deadlines and expiry, and a
  per-key wait table wakes holds, so each event costs O(log n).
- **GPU view.**
  - The view comes from `gpu_events`.
  - A replica without events falls back to speculative mode: entries are
    added at the first token, with a TTL.
  - On a gap in the event sequence, the router keeps applying later events,
    marks the view as suspect, sends `gpu_resync` (§4.7.1), and replaces the
    view entirely when the `snapshot` arrives.
- **Speculative entries.** At the first token and at `finished{completed}`,
  the router records the request's route-group keys in the chosen replica's
  GPU view.
  - **Replicas that report events** get a short TTL: `spec_confirm_s` (3 s)
    after the first token, and the visibility window `gpu_visibility_s`
    (default 2 s, `--gpu-visibility-ms`) after completion. This covers the
    gap before their `stored` event arrives.
  - **Replicas that never reported events** keep entries in an LRU bounded by
    `spec_ttl_s` and capacity.
  - **Updates.** `stored` confirms an entry (it no longer expires);
    `removed` / `cleared` delete entries; `snapshot` replaces only confirmed
    entries and keeps speculative ones until their TTL.
  - **Not recorded**: requests that end `finished{failed|cancelled}` or end
    while held.
- **Late load reports.** A load report can arrive after `started` /
  `finished`. Entries of requests that have already started, or finished
  within the last 30 s, no longer count toward the replica's queued prefill.
  Otherwise a session's next turn would be queued behind its own previous
  turn and move to another replica.
- **Scoring.** All candidates are scored by estimated TTFT and the minimum
  wins.
  - **Calibration.** Bandwidths and prefill rates are calibrated online by
    EWMA, from `node_stats` (`bytes / busy_us` of promote and RDMA pull) and
    from `replica_load` (`transfer` counters, `step_prefill_tokens /
    step_ms`).
  - **Priors** come from the configuration; the host → GPU prior
    `--h2d-ms-per-ktok` defaults to 0.06, about 31 GB/s per GPU.
  - **Remote disk-only blocks** are priced as pullable. Each source's share
    also pays the promotion time of its expected disk-only part at that
    source's promotion bandwidth (calibrated from `node_stats.promote`):
    `t_src = bytes·disk_fraction(src)/disk_bw(src) + bytes/tx_headroom(src)`.
- **Stats keys** carry labels in alphabetical order (as in the daemon),
  regardless of the order in the code.
- **Input** can be keys or tokens. The reply breaks down `cached` per tier,
  and `cacheable=false` requests take no part in holds or prefix matching.
- **High availability**: see §4.9. The simulator scenarios cover 1000
  restarts, multimodal requests and 1000 requests in flight.

## 9. Design notes

The reasoning behind choices that the sections above state without
explanation:

1. **Clients choose lease and reservation ids.** A request abandoned after a
   timeout can still be released precisely, and a batch can pipeline several
   operations on ids it has not received yet.
2. **`acquire` and `query` have separate jobs.**
   - Only `query(prefetch)` starts fills; `acquire` only pins.
   - Truncating a lease shortens the usable prefix but keeps the pin, because
     a reader may still be copying.
3. **`Schema.route_group()` and per-group `block_tokens`.** An engine's
   groups may use different block sizes, and the router needs to know
   exactly which group to match prefixes in.
4. **`BlockExtra` uses absolute block numbers** in a sparse list, so a key
   chain can be extended without renumbering.
5. **The daemon writes the slot header on commit.**
   - The transfer engine writes only the data area.
   - `CommitTicket` lets the CRC be computed outside the index lock, and is
     unaffected by the session closing.
6. **Peer reads are checked with `peer_release.intact`.** Besides the slot
   header check, whether the lease expired tells whether a slot may have been
   reused.
7. **TP sharding.**
   - `stage` returns an engine-owned device gather area that contains this
     rank's shard, and exposes it through `__cuda_array_interface__` so the
     adapter can all-gather in place.
   - `scatter` accepts any buffer with the same layout.
   - Shards are always contiguous.
8. **Complex records in the C ABI are msgpack** (LoadReport, ReplicaSpec,
   GpuEvent), with the field names of the wire protocol, so there is no second
   set of C structs to maintain.
9. **The router's active state is "handled a route in the last 5 seconds".**
   There is no leader election. Gathers are idempotent, so having both
   routers send them is harmless.
10. **Stats replies are maps from name to value.** The names are the metrics
    registry, so tools work with them directly, and new counters need no
    protocol change.
11. **Session events are tagged `event`.** This avoids clashing with the outer
    `kind` tag of nested tagged enums.
12. **The GPU view can be recovered exactly.** `GpuEvent::Snapshot` plus a
    `gpu_resync` request mean a gap in the event stream does not have to age
    out through TTLs.
13. **`publish` returns waiters.** `acquire` can pin blocks that are being
    written, so when the commit completes, the local plane needs those leases
    to push `lease_update`, just as with `FillOutcome.waiters`.
14. **Retired slots instead of fills that never finish.** A fill whose DMA
    state is unknown is reported to readers as failed. Its slot is withheld
    from the allocator forever, instead of leaving waiters stuck until the
    TTL.
15. **An offline device drops its copies instead of hiding them.** Hiding them
    would leave holes in the directory and in chains. A device failure never
    heals by itself inside the daemon; bringing a device online is for
    operations and tests.
16. **Disk-only blocks at a remote source are promoted there, then pulled.**
    The alternative was to make them unreachable. A rejected or failed
    promotion ends only those blocks, as block-level failures, without
    backing off the peer. The router prices them as "pullable plus promotion
    time at the source".
17. **`release(from = 0)` is idempotent.** Clients use it to end abandoned
    leases, late grants and leases already lost; expiry itself has already
    been reported by `lease_lost{expired}`.
18. **Remote fill budgets admit runs partially.** A run larger than the
    budget is pulled in pieces by later queries or gathers, instead of being
    admitted all at once or not at all.
19. **Query fill rejections are reported in `busy_retry_ms`, not as `Busy`.**
    `ready` / `pending` stay meaningful, so the engine can use what is
    available and decide whether to wait for or recompute the rest.
20. **The GPU visibility window.** After a request completes, its prompt
    counts as GPU-resident on the chosen replica for a short time. This
    bridges the delay before the replica's real `stored` events arrive, so a
    conversation's next turn still finds the replica that holds its history.
21. **Multimodal extras are computed in the core**
    (`kvpool_core::key::{multimodal_block_extras, multimodal_extra,
    MultimodalItem}`, re-exported by the SDK and Python). Every adapter thus
    uses one implementation:
    - only full blocks get extras;
    - the overlapping items are sorted stably by start;
    - each item contributes `[mm_hash, offset within the block as i64 LE]`;
    - `combine_extra` merges them;
    - an empty hash is an error.

    "An item without a hash makes the prompt unkeyable" remains adapter
    semantics.
22. **Deadlines grow with key count.** See §5.1. With a fixed 5 ms deadline,
    lookups of very long prefixes time out noticeably often even under normal
    load.
23. **Engines treat lookup timeouts as "ask again", not as misses.** The vLLM
    adapter answers `RETRY` for the first key of the group, so vLLM defers the
    request by one step. It counts a miss only after `kvpool_lookup_retries`
    consecutive timeouts.
24. **Workers wait briefly for a new epoch.** After a daemon restart, the
    scheduler may reconnect before the worker and reserve in the new epoch. A
    worker that gets a store (or an unsharded load) for an epoch it has not
    mapped yet, while its own session is reconnecting, waits up to
    `kvpool_epoch_wait_ms` to map it. Sharded loads need all ranks to agree,
    so they do not wait; they fail and are recomputed.
25. **Token input as bytes.** `Schema.keys`, `chain_keys` and
    `KeyChain.extend` also accept tokens as little-endian 32-bit ids in
    `bytes` (`.pyi` type `Tokens = Sequence[int] | bytes`). Engines with an
    int32 token buffer can pass it without building a Python list, which is
    an order of magnitude faster for very long prompts.
26. **Bounded kernel work** (§2.7). The span is 64 MiB rather than larger,
    because spans are populated in parallel. Several threads holding the
    mmap lock for reading at once keep a writer waiting for as long as their
    holds overlap, and every later reader then queues behind that writer.
    Measured on a 64 GiB resident pool with 16 threads: 1 GiB spans stalled
    `/proc/<pid>/cmdline` readers for 2.2 s, 64 MiB spans for 0.15 s, and
    the attach itself also got faster.
27. **A source drains granted reads before deregistering.** Closing a TCP
    connection does not cancel RDMA reads that are already in flight.
    Deregistering under them would make those reads fail at the puller and
    could take a healthy rail down. A source therefore refuses new grants
    and waits for the outstanding ones to be released or expire.
28. **Unknown DMA state poisons the rail rather than failing the request.** A
    slot whose DMA may still be in flight must never be handed out again,
    because a late write would corrupt data that has already passed its CRC
    check.
