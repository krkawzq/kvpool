# kvpool-node: the node KV pool daemon

Run one `kvpool-node` per node. Every replica on the node shares the host pool
and disk tier it manages. The index, keys and slot header live in
`crates/kvpool-core`. `crates/kvpool-node` holds the daemon in two parts:

- the **local plane**: `node`, `server`, `session`, `hostpool`, `disk`,
  `writeback`, `promote`, `telemetry`, `metrics`;
- the **network plane**: `net/`, `dir`, `publish`.

The authoritative semantics are in [contract.md](contract.md) §3, §4 and §7.
The metrics are in [metrics.md](metrics.md).

## Schema and slot classes

- The daemon accepts only the Schema JSON given by `--schema`
  (`kvpool_core::Schema`), with the fields `name`, `fingerprint`,
  `block_tokens`, `min_useful_hit_tokens` and `groups`.
- Each `cacheable` group's `bytes_per_block` defines a slot class. A slot is
  the block data followed by a 512 B slot header at the end, rounded up to a
  multiple of 4 KiB. Groups with the same block size share a class. Each class
  has its own budget and LRU.
- At session `hello`, `check_compatible` compares the client's schema with the
  daemon's. The fingerprint, `block_tokens`, `min_useful_hit_tokens` and every
  group must match exactly; only the names may differ. Otherwise the session
  is rejected with `SchemaMismatch`.
- Example: a full-attention group of 116,928 B per block, replicated across 4
  TP ranks, uses a 118,784 B slot.

### Key rule

`kvpool_core::key` is the only implementation of the key rule:

```text
ns    = xxh3_64(fp ‖ tenant_salt [‖ "\0lora:" ‖ adapter_id] ‖ "\0kvgroup:" ‖ group)
key_i = max(1, xxh3_128(ns ‖ key_{i-1} ‖ tokens_i [‖ extra_i]))
```

- A parent key of 0 means "no parent block".
- `extra_i` is an optional per-block content hash, used for multimodal input.
- The directory and the router use only the low 64 bits, and only in
  structures where a collision can affect nothing but pricing. All data is
  validated against the full key stored in the slot header.

## Host pool

- **NUMA partitions.** Each class is partitioned by NUMA node. `--numa auto`
  uses every node that has memory, with weight 1; `NODE[:WEIGHT],...` sets the
  nodes and weights explicitly.
- **Segments.** Each partition consists of several memfd segments.
  - Before it is mapped, each segment is bound to its NUMA node:
    `--numa-policy bind` (the default) uses `MPOL_BIND`, and `preferred` uses
    `MPOL_PREFERRED`, which falls back to other nodes when the node is full.
    `--no-mbind` sets no policy.
  - Each segment's size is sealed. The pool is split into many segments
  so that allocation can run in parallel: the kernel serializes page-fault
  insertion within a single shmem file.
- **NUMA-aware allocation.** A session declares its NUMA node at `hello`.
  `reserve` and fills prefer the requester's node; reads may cross nodes.
- **Huge pages.** `--hugetlb off|auto|2m|1g` (default `auto`). With `auto`,
  the daemon uses `MFD_HUGETLB` when enough free huge pages exist and 4 KiB
  pages otherwise. The transfer engine reaches its target bandwidth with
  4 KiB pages too, so huge pages are optional.
- **Prefaulting.** With `--prefault-host`, the daemon populates the whole pool
  at startup; otherwise it does so at the first worker `hello` that asks for
  `populate`.
  - Segments are populated in parallel. Each segment is populated in 64 MiB
    spans with `madvise(MADV_POPULATE_WRITE)`, which allocates pages without
    changing their contents.
  - On kernels without it, each page gets one atomic compare-exchange of a
    byte with itself.
  - Either way, concurrent worker writes are never lost, and no call holds
    the mmap lock for more than one span ([contract](contract.md) §2.7).
  - A failure stops startup, or is returned to the worker in the `hello`
    reply.
  - The time taken is reported as `kvpool_daemon_host_populate_seconds`.
- **Mapping.** A worker session (`want_pool_fds`) receives the memfd of every
  segment over `SCM_RIGHTS` in the `hello` reply and maps them as described by
  `PoolInfo.classes[].segments[]`. The daemon is the only allocator.

## Startup admission

Before it creates the first segment, the daemon checks that the pool fits
(`--admission enforce|warn|off`, default `enforce`).

- **What it needs.** The pool's mapped bytes, plus an estimate of the pin
  overhead outside the cgroup (`--pin-overhead-permille`, default 4, per rail
  other than `loopback*`), plus `--host-reserve-gib` (default 32) for the host
  and the other processes in the pod.
- **What it checks.**
  - **The memory cgroup.** The cgroup is found through `/proc/self/mountinfo`
    and `/proc/self/cgroup` (cgroup v1 or v2). The available amount is the
    smallest `limit − usage` up its visible hierarchy. The pool and the
    reserve must fit; the pin overhead is not charged to the cgroup.
  - **Host memory, per NUMA node.** Read from
    `/sys/devices/system/node/node*/meminfo` as `MemFree + Active(file) +
    Inactive(file)`, because `/proc/meminfo` may be rewritten by lxcfs inside
    containers. With `bind`, every partition, plus its share of the overhead
    and reserve, must fit its node. With `preferred` or `--no-mbind`, the
    totals must fit.
  - **Huge pages.** A hugetlb pool is checked against free huge pages instead,
    and not against ordinary memory. Its pin overhead and the reserve still
    are. The pool also counts against the cgroup when cgroup v2 charges
    hugetlb to memory (`memory_hugetlb_accounting`).
- **Outcome.**
  - With `enforce`, a shortfall stops the daemon before anything is mapped,
    and the message lists every requirement, every available amount and the
    difference. `warn` logs the same message and continues.
  - Inputs that cannot be read skip their check with a warning.
- **Metrics.** `kvpool_daemon_admission_headroom_bytes{scope}` reports each
  margin. `kvpool_daemon_numa_free_bytes{numa}` follows each node's free
  memory while the daemon runs.

## Index, allocation and eviction

- **Shards.** The index has 64 shards (`BlockKey::shard() = (key >> 122) %
  64`), each with its own lock. A multi-key operation locks shards one at a
  time in ascending order and never holds a lock across calls; there is no
  node-wide lock. Time spent waiting for shard locks is counted in
  `kvpool_daemon_shard_lock_wait_seconds_total`.
- **Entries.** Each entry records its parent, class, host and disk copies
  (each `Filling` or `Ready`, with a slot and a generation), pins, soft pin,
  hit count and subtree links. A block is **held** when at least one copy is
  `Ready`. Directory events are emitted only when the held state flips.
- **Eviction.** The allocator evicts on demand. `tick` also evicts down to
  `--low-watermark` (0.85) once usage passes `--high-watermark` (0.90). A copy
  that is not the block's last copy can be dropped at any time. A last copy is
  evicted only from a leaf (a block with no held children), in SLRU order:
  probation before protected, promotion to protected on the second hit, and
  protected capped at `--protected-fraction` (0.8). A damaged or reclaimed block
  is reclaimed together with its held subtree, so no chain is left with a hole.
- **Writer-owned slots.** A slot handed to a writer is ended only by that
  writer. Reservations, remote fills, promotions and write-backs do not return
  their slots to the allocator before the writer reports.
  - **Quarantine.** A reservation abandoned without a commit (its TTL expired
    or its session closed) is quarantined for `--quarantine-ms` (default 30 s)
    before reuse. This value must exceed the engine's longest store latency.
  - **Retirement.** A slot that may still be written, after a failed RDMA
    release or a stuck disk ring, is *retired* and never allocated again
    (`kvpool_daemon_retired_slots`).
- **Soft pins.** `pin_prefix(keys, ttl)` only ever extends a pin and expires
  on its own. There are no permanent pins.

## Disk tier

- **Slot files.** `--disk DIR:GIB[:WEIGHT]` can be repeated, one per device.
  Each directory holds, per class, a preallocated slot file `slots-c<k>.bin`
  and a descriptor `slots-c<k>.meta` (format, schema fingerprint, geometry).
- **Warm restart.** At startup, the daemon recovers the index by scanning the
  slot headers of every file whose descriptor matches. A file whose
  fingerprint or geometry differs, or that has no descriptor, is rebuilt. The
  data CRC of a recovered block is checked on its first promotion
  (`--no-verify-crc` checks only the header).
- **Selective write-back.** A host-ready block without a disk copy is written
  to disk only if one of these holds:
  - it has been hit at least `--writeback-min-hits` (1) times;
  - its chain is at least `--writeback-min-chain-blocks` (8) blocks deep;
  - the class's host usage is above `--writeback-pressure-watermark` (0.75),
    in which case everything is written back.

  The batch size is `--writeback-batch` and the number of batches in flight is
  `--writeback-inflight`.
- **Promotion (disk → host) with admission.** While host usage is below
  `--promote-free-watermark` (0.80), every promotion is admitted. Above it, a
  block must have been requested at least `--promote-min-frequency` (2) times
  recently, as counted by a decaying count-min sketch. The first rejected
  block cuts the run there. At most `--promote-inflight` blocks are promoted
  at a time.
- **I/O.** O_DIRECT with io_uring: `--io-rings` rings per device and
  `--io-queue-depth` requests in flight per ring. Reads have priority; after
  `--io-read-burst` consecutive reads, one write goes through. When the host
  pool is at most `--fixed-buffer-max-gib` (64), it is registered as io_uring
  fixed buffers (`--no-fixed-buffers` disables this). Each buffer holds a whole
  number of slots and at most 64 MiB. If that is not possible, or the kernel
  refuses, ordinary buffers are used, with a warning.
- **Device failure.** On a device's first I/O error (or a failed startup scan,
  or an error of the ring itself), the device is taken offline. Its copies are
  treated as lost, write-back goes to the remaining devices, and the process
  keeps running.

## Sessions (Unix socket `--socket`)

Frames are `[u32 len][u32 flags][u64 req_id][msgpack body]`. Requests can be
multiplexed and replies may arrive out of order. The first frame must be a
`hello`; on a major version mismatch the daemon replies `version_mismatch` and
closes the connection. Scheduler and worker sessions send their cache
operations inside a `batch`. Each op is independent; when the batch carries an
epoch that does not match, every op fails with `epoch_changed`.

| Op | Semantics |
| --- | --- |
| `query` | Returns `prefix{ready, pending, eta_ms, tiers, busy_retry_ms}`, where `ready` is the number of leading host-ready blocks. With `prefetch`, the daemon then starts disk promotions and remote pulls for the following blocks; only fills that were admitted count as `pending`. When the fill budget is exhausted the reply carries `busy_retry_ms`. Pins nothing |
| `acquire` | Pins the leading host-ready or filling blocks and returns `lease{ready, pending, slots, expires_in_ms}`. Starts no fills. A lease persists across steps and has a TTL |
| `lease_state` / `extend` / `release` | Read a lease's state, extend its TTL, or release it from a position (`release(0)` is idempotent) |
| `reserve` / `commit` | Reserve slots for new blocks (`None` means the block exists already or there is no space). After writing the data area, the writer commits; the daemon writes the slot header (crc32c) and publishes the block |
| `touch` / `pin_prefix` | Refresh recency after a GPU hit; set a soft pin |
| `register_replica` / `report_load` / `gpu_events` | Register a replica under a stable name (re-registering the same name replaces it in place with generation + 1), report per-step load, report GPU prefix cache events (including `snapshot`) |

Session events (`EVENT` frames): `lease_update`, `lease_lost`, `query_ready`,
`reservation_lost`, `gpu_resync_requested`. When a connection closes, every
pin and reservation of its session is released, and the reservation slots go
into quarantine.

## Cross-node transfer (TCP `--peer-listen`)

### Access control

- The peer port accepts connections only from loopback and from addresses in
  `--peers` and `--trusted-hosts`; `--allow-any-host` lifts the restriction.
- Roles limit what a connection may send: `net_hello` and `peer_*` are for
  peers only; `subscribe` and `resync` for routers, peers and tools; `gather`
  for routers only.

### Rails

- `--rails` sets up one rail per UCX device. An `mlx5_N` name pins the rail
  to one NIC; `ucx` lets UCX pick the transport; `loopback*` is for tests
  only. Rails need the `nixl` feature.
- **Registration.** At startup every rail registers the whole pool, with one
  MR per segment, and the rails register in parallel. A rail that cannot be
  opened or registered is marked down, and any segments it had already
  registered are deregistered. The daemon starts with the remaining rails and
  exits only if every rail fails.
- **Shutdown.** Rails deregister explicitly at shutdown (see
  [Observability and operation](#observability-and-operation)).
- **Metrics.** Per-rail registered bytes and registration / deregistration
  times are exported as `kvpool_daemon_rail_*`.

### Pulls

1. `peer_acquire`: the source pins the granted blocks with a TTL of
   `--read-lease-ttl-ms`. If the blocks right after the granted prefix exist
   only on the source's disk, the source promotes them first and reports
   `promoting` and `retry_after_ms`.
2. RDMA READ: the blocks are split into contiguous ranges, one per rail.
3. Validation: as each rail completes, worker threads check the slot header
   and data crc32c of its blocks in parallel.
4. `peer_release{read_bytes}`: a reply of `intact = false` means the lease
   expired, and everything read under it is discarded.

While the source reports `promoting`, the puller keeps going in rounds for up
to `--fill-deadline-ms` (2000). The remote fill budget
(`--fill-inflight-blocks`) admits runs partially, block by block.

### Failure granularity

- **Block errors** (gone, generation changed, CRC mismatch) affect only that
  key or run.
- **Rail errors** or timeouts disable that rail for that peer, with back-off;
  the other rails re-read its blocks. A rail whose DMA state becomes
  unknown is *poisoned*: its release fails, a post fails after part of the
  request may already be in flight, or a completion is abnormal. A poisoned
  rail is disabled permanently, its destination slots are retired, and it
  keeps its memory until the process exits.
- **Peer errors**: only an unreachable peer is backed off as a whole,
  exponentially (`--peer-backoff-min-ms` / `--peer-backoff-max-ms`).

A rail request's deadline is the rail's queued bytes divided by its measured
bandwidth, times 4, plus 10 ms. It is at least 50 ms and at most half the
lease.

### Directory sync

- Each daemon subscribes to every peer. It first receives a snapshot streamed
  shard by shard, then deltas tagged with `(shard, seq)`.
- A gap in one shard triggers a `resync` of that shard only.
- When a subscriber's backlog exceeds `--subscriber-backlog`, the publisher
  stops sending deltas. Once the backlog drains, it sends `dir_reset` for the
  affected shards and resends their snapshots; the connection stays open.
- A heartbeat carrying each shard's seq goes out every second.

### Telemetry and gathers

- **Telemetry** (`subscribe{telemetry: true}`, used by the router):
  - `replicas`, including whether each replica is attached;
  - `replica_load`;
  - `gpu_events`, numbered from 1 within each generation, with a snapshot in
    the first frame;
  - `node_stats` every second: bytes, ops, busy time and failures of promote,
    write-back and RDMA pull; `rdma_granted_bytes` and `rdma_read_bytes`
    separately; rail and device health.
- **Gathers** (`gather{group, keys, parents, sources, promote}`): once the
  router has chosen a replica, it asks that node to promote and pull the
  request's blocks right away. A gather pins nothing for anyone, and the
  replica's later `query` is idempotent with it.

## Observability and operation

- **Metrics.** Prometheus `/metrics` on `--metrics-listen` (for example
  `0.0.0.0:9701`). The `stats` RPC returns the same counters, with labels in
  alphabetical order and without `node`. The names are listed in
  [metrics.md](metrics.md).
- **Logs.** `KVPOOL_LOG` is a tracing EnvFilter (default `info`).
- **Traces.** Sampled JSON records of pulls and promotions go to target
  `kvpool::trace`, at the rate set by `--trace-sample` (default 0.01; 0
  disables them). They are emitted regardless of the `KVPOOL_LOG` level.
- **Shutdown.**
  1. On SIGTERM or SIGINT, the daemon stops granting peer reads: new
     `peer_acquire` requests get `unsupported`. It also stops admitting new
     pulls, and closes every non-peer connection.
  2. It keeps peer connections open until the reads it has already granted
     are released or their leases expire. This takes at most the read lease
     TTL, plus a little margin.
  3. It waits for in-flight write-backs, promotions and pulls, for at most
     `--shutdown-timeout-ms`.
  4. It stops the rails. Each healthy rail deregisters its segments one by
     one, with the rails working in parallel and logging progress, for at
     most `--dereg-timeout-ms` (default 600000). This releases the pins in a
     controlled phase, instead of leaving minutes of unpinning to the
     process exit path.
  5. If the deadline passes while a deregistration call is still running,
     the daemon exits with `_exit(0)`, and the kernel releases the rest.

  A second signal exits immediately. The host pool's contents are lost when
  the process exits; the disk tier is kept.
- **No CUDA.** The daemon never creates a CUDA context. It does its own RDMA
  registration, independent of the workers' CUDA registration.
