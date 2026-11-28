# Design

This document explains what kvpool is for, the principles it follows, and why
its main parts look the way they do. [contract.md](contract.md) and the source
are authoritative for exact signatures and semantics.

## 1. Goals and principles

### 1.1 Goals

1. **Reuse every computed prefix in the cluster.** Long-context and agentic
   workloads keep sending prompts that share long prefixes with earlier
   requests. A prefix whose KV cache exists anywhere (on a replica's GPU, in
   a node's host memory, on a node's disk) should be loaded rather than
   recomputed, as long as loading is faster.
2. **Make loading fast enough to matter.** Reuse only pays off if moving KV
   blocks is much faster than prefill. This means:
   - host → GPU copies run near PCIe bandwidth;
   - cross-node reads use RDMA;
   - the engine's scheduler is never blocked by per-block RPCs.
3. **Place requests where they will start fastest.** The router estimates
   time to first token for every candidate replica, using the cluster-wide
   view of where each prefix is cached, the replicas' load, and calibrated
   bandwidths.
4. **Stay independent of any inference backend.** The daemon, router, SDK and
   transfer engine know nothing about a particular engine or serving
   framework. Engines integrate through thin adapters, and adding one never
   requires changes to the core.
5. **Keep generality free.** The generic interfaces are batched, zero-copy
   and pipelined. They add no data copies and no per-block RPCs compared
   with an engine-specific implementation.

### 1.2 Principles

- **One protocol version per deployment.** The handshake requires equal
  protocol major versions and rejects anything else. Every component of a
  deployment is upgraded together, so there is no cross-version
  compatibility code.
- **Dependencies point one way.** Adapters depend on the core; the core never
  imports a backend package. A dependency check enforces this (import-linter
  for Python, a manifest and source check for Rust).
- **Fail closed.**
  - Data is validated three ways: generation, slot header and CRC.
  - The directory suggests candidates; it never promises that a block is
    readable.
- **Isolate failures at the smallest unit.** A bad block affects only that
  block, a failed rail disables only that rail, and a failed device takes
  only that device offline, never the whole node.
- **Bound kernel work.** No single call that holds a process's mmap lock
  (populate, unmap, pin) covers more than a small, fixed span. The pool is
  never registered with CUDA, and RDMA registrations are released explicitly
  at shutdown. Work over hundreds of GiB must never stall the process, nor
  the container runtime and health agents that read its `/proc` entries.
- **Calibrate instead of configuring.** The bandwidths and rates in the cost
  model are measured online. Configured values are only priors used at
  startup.

### 1.3 Non-goals

- Overlapping layer-by-layer loading with compute.
- Proactively replicating hot prefixes across nodes.
- KV compression and non-prefix reuse.
- Pooling sliding-window tails, which saves little recomputation per hit.

## 2. Design pressures

These are the problems a straightforward pool runs into, and what kvpool does
about each:

| Problem | Response |
| --- | --- |
| Copying KV one block and one layer at a time from pageable memory gives a few GB/s, far below PCIe | A transfer engine with a pinned staging pipeline and gather/scatter kernels moves large chunks (§4.2) |
| Every TP rank reading the same replicated block multiplies host reads and PCIe traffic | TP-sharded loads: each rank loads 1/R of the blocks and the TP group all-gathers over NVLink (§4.2) |
| Synchronous lookups on the scheduler thread, retried every step for queued requests, stall the engine | Batched sessions with deadlines, leases kept across steps, and an eventfd for readiness (§6.2) |
| A node-wide lock around the index and directory snapshots stalls everything under load | A 64-shard index and directory snapshots streamed shard by shard (§4.4, §5.2) |
| A single bad block or rail makes a whole peer unusable | Failure accounting per block, run, rail and peer (§4.6) |
| Replica identities that change on every restart leak router state | Stable replica names chosen by the deployment, plus generations (§5.1) |
| A router that only guesses the GPU cache contents, or considers only the longest-prefix replicas, misplaces requests and creates hot spots | Real GPU cache events from the engine, and TTFT scoring of every candidate (§5.3) |
| A disk tier that is only written, never read, and wiped on restart wastes the device | Selective write-back, admission-controlled promotion, warm restart (§4.3) |
| A host pool that ignores NUMA makes replicas read and write across sockets | A NUMA-partitioned host pool with local allocation (§4.1) |
| Populating, unmapping or pinning a whole pool in one call holds the mmap lock for seconds to minutes. Container runtimes and health agents reading `/proc` stall, and the node is declared unhealthy | Bounded spans for every such call, parallel where that helps, CUDA registration limited to staging, and explicit parallel RDMA deregistration ([contract](contract.md) §2.7) |
| A pool sized close to the pod's limit leaves too little host memory for pin metadata, which is not charged to the cgroup | Startup admission against the memory cgroup and per-NUMA host memory ([kvpool-node.md](kvpool-node.md#startup-admission)) |
| Hashing the same prompt several times (frontend, engine, accounting) wastes CPU and invites drift | Keys are computed once by the SDK, and the router returns them with the decision (§5.3) |

## 3. Architecture

### 3.1 Components and dependencies

```text
                     ┌──────────── adapters (backend-specific, thin) ──────────┐
                     │ kvpool-vllm    kvpool-dynamo    (others: e.g. SGLang)   │
                     └───────┬───────────────┬─────────────────────────────────┘
                             │ use only the public APIs below
   ┌─────────────────────────┴───────────────┴───────────────────────────┐
   │ kvpool (Python package, PyO3)  /  libkvpool (C ABI, kvpool.h)        │
   │   ├─ kvpool-sdk     CacheSession / RouterClient / keys / reconnect   │
   │   └─ kvpool-cuda    TransferEngine (GPU ↔ host data path)            │
   ├──────────────────────────────────────────────────────────────────────┤
   │ kvpool-proto   wire protocol types (single definition)               │
   │ kvpool-core    Schema / keys, sharded index, allocation, eviction,   │
   │                slot format                                           │
   ├──────────────────────────────────────────────────────────────────────┤
   │ kvpool-node (daemon)              kvpool-router (placement service)  │
   └──────────────────────────────────────────────────────────────────────┘
```

| Crate or package | Responsibility |
|---|---|
| `kvpool-core` | Schema, key rule, sharded index, allocator, eviction policy, slot header |
| `kvpool-proto` | Every wire protocol type, the frame format, error codes |
| `kvpool-node` | Host pool, disk tier, peer transfers, directory, telemetry |
| `kvpool-router` | Placement, gather planning, holds |
| `kvpool-sdk` | Sessions (batched, with deadlines, reconnecting), router client, key computation |
| `kvpool-cuda` | GPU ↔ host transfer engine: pinned staging, gather/scatter kernels, TP sharding |
| `kvpool` (Python) | PyO3 bindings of the two above, plus small pure-Python helpers |
| `adapters/kvpool-vllm` | Implements vLLM's `OffloadingSpec` / `Manager` / `Worker`; mapping only, no pool logic |
| `adapters/kvpool-dynamo` | Frontend placement plugin; fills the replica attributes the frontend needs |

### 3.2 Backend-independent concepts

**Schema (pool description).** An adapter builds the schema from the model
and engine configuration. The daemon, router and SDK understand only schemas.

```text
Schema {
  name: "my-model-tp4"               // for humans
  fingerprint: u64                    // model, quantization, KV layout; different values never share
  block_tokens: 64
  min_useful_hit_tokens: 192          // shorter hits are not worth querying (e.g. the engine's recompute window + 1 block)
  groups: [ Group {
      id, kind: Full | Sliding{window} | State,
      bytes_per_block,
      replication: Replicated{ranks} | PerRank{ranks},
      cacheable: true } ]
}
```

- **Key rule.** Keys are chained XXH3-128 hashes: `key_i = xxh3_128(ns,
  key_{i-1}, tokens_i, extra_i)`.
  - The namespace is `ns = H(fingerprint, group_id, tenant_salt,
    adapter_id)`; [contract.md](contract.md) §2.1 gives the exact byte order.
  - `extra_i` is an optional per-block hash, such as the hash of the
    multimodal content a block covers. It lets multimodal prompts be cached
    without false prefix matches on placeholder tokens.
  - Only the SDK computes keys natively, so the rule has exactly one
    implementation.
- **Tiers.** `Gpu(replica)`, `Host(node)`, `Disk(node, dev)` and
  `Remote(node)`. The engine owns the GPU tier; kvpool only receives its
  events, for routing.
- **Replica.**

  ```text
  Replica { name: "n0/r1" (chosen by the deployment, stable across restarts), node,
            schema_fp, gpu_capacity_blocks, attrs: map<string,string> }
  ```

  `attrs` is opaque backend information, such as a serving framework's
  instance id or DP rank. The core only stores it and returns it unchanged.
- **Lease.** A read pin on a run of blocks. It is bound to a session and has a
  TTL, and it is released automatically when the session disconnects or the
  TTL expires.
- **Reservation.** Slots for blocks being written. They become readable only
  after `commit`.

### 3.3 Proving backend independence

Two artifacts show that the core does not depend on any backend:

1. The end-to-end tests use a mock engine adapter that runs the whole chain
   (lookup → load → store → route) on CPU buffers, while imports of any
   inference backend are blocked.
2. A written mapping of SGLang's HiCache L3 storage interface
   (`exists / get / set / batch_*`) onto the public API
   ([integrations/sglang.md](integrations/sglang.md)), with a mock
   implementation checked by the end-to-end tests. It confirms that a
   further engine needs no core change.

## 4. Data plane

### 4.1 Host pool

- **NUMA partitions.** Each NUMA node gets its own set of memfd segments,
  `mbind`-ed to that node.
  - The allocator prefers the requester's NUMA node; a session declares its
    node at `hello`.
  - Reads may cross NUMA nodes.
- **Multiple slot classes.** One daemon can serve several schemas or groups
  with different slot sizes. Each class has its own budget and LRU.
- **Huge pages are optional.**
  - With hugetlbfs available, `MFD_HUGETLB` can be used.
  - The default is 4 KiB pages, and the transfer engine must reach its target
    bandwidth with them too.
- **RDMA registration** is done by the daemon, which never creates a CUDA
  context.

### 4.2 GPU transfer engine (`kvpool-cuda`)

Each GPU process has one `TransferEngine`, which takes the place of the
engine's own offloading copy path. It does not register the whole pool with
CUDA, only a fixed-size pinned staging area.

**Loading (host → GPU) is a three-stage pipeline:**

```text
  host slots (pageable, NUMA-local)
     │ ① CPU copy threads (pinned to local cores, a few per GPU, non-temporal stores)
     ▼
  pinned staging ring (registered once at startup)
     │ ② large cudaMemcpyAsync H2D
     ▼
  GPU staging
     │ ③ scatter kernel: places each block's pages into the per-layer paged KV, following the KvLayout
     ▼
  GPU KV cache
```

- **Pipelining.** Chunks of a few MiB flow through the pipeline, with stages
  ①②③ overlapping. Work runs on the engine's own CUDA streams and is
  synchronized with the compute stream through events (`after_stream`).
- **TP-sharded loads** (replicated layout).
  - Each of the R ranks of a TP group *stages* only 1/R of the blocks.
  - The adapter all-gathers them in place on the compute stream (for
    example over NVLink), then the engine *scatters* the full set.
  - Host reads and per-GPU PCIe traffic both drop to 1/R.
  - Without a collective, each rank loads everything, which is correct but
    slower.
- **Write-back (GPU → host).** A gather kernel packs each block's pages into
  contiguous data, D2H copies it into pinned staging, and CPU threads copy it
  into the slots.
  - With the replicated layout, the blocks are sharded across the R ranks,
    which write back in parallel instead of leaving it all to rank 0.
  - Everything runs on the engine's threads and streams, never on the model
    thread.
- **`KvLayout`, a backend-independent layout description.** The adapter fills
  it in from the engine's KV tensors:

  ```text
  KvLayout { device, groups: [ { group_id, blocks_per_slot, replication, tensors: [
      { base_ptr, num_blocks, block_stride_bytes, page_bytes, page_offset } ...] } ] }
  ```

  The engine only tells kvpool where GPU block `b` lives in each tensor and
  how many bytes it takes. kvpool knows nothing about what the tensors mean.
- **Optional zero-copy path.** When the pool is mapped in a way the GPU can
  read directly, stage ① can be skipped and kernels read host addresses
  directly. This is only an optimization (`zero_copy = auto | off | force`).
- **Background write prefaulting.** A low-priority thread makes the pool's
  page tables writable ahead of time, without changing page contents. The
  first stores into a fresh mapping (including after a daemon restart) then
  take no per-page write faults.

### 4.3 Disk tier

- **Kept across restarts.** At startup, the daemon recovers the index from
  slot headers when the schema fingerprint and geometry recorded in a slot
  file's descriptor match. Files that do not match are rebuilt.
- **Selective write-back.** A block is written to disk only if one of these
  holds:
  - it has been hit at least once;
  - its chain is at least `writeback_min_chain_blocks` long (long session
    prefixes);
  - host usage is above `writeback_pressure_watermark`, in which case
    everything is written back, so that eviction does not lose data.
- **Promotion with admission control.** A disk hit is promoted to host. A
  frequency sketch plus the host watermark decide admission, so cold blocks
  cannot push out hot ones.
- **I/O.** O_DIRECT with io_uring: several rings per device, fixed buffers,
  reads first, and writes never starved. A device that fails goes offline on
  its own, and the process keeps running.
- **CRC.** crc32c everywhere (hardware-accelerated).

### 4.4 Index, allocation and eviction (`kvpool-core`)

- **Shards.** Keys are hashed into 64 shards, each with its own lock, map and
  LRU. A cross-shard operation, such as a batched query of a chain, groups its
  keys by shard and locks shards one at a time. There is no node-wide lock.
- **Chain-aware, leaf-first eviction.**
  - Each entry counts its children, and only blocks without held children
    (leaves) are evicted.
  - When a parent is reclaimed by force (for example, it is damaged), its
    whole subtree is marked unreachable and reclaimed with it, so no chain
    has holes.
  - Host and disk share these rules; a device only decides where a copy is
    placed, not the eviction order.
- **Segmented LRU.** There are two segments, probation and protected, and a
  block moves to protected on its second hit. Batched eviction starts at the
  high watermark and stops at the low watermark.
- **Soft pins.** `pin_prefix(keys, ttl)` lets a deployment keep hot prefixes,
  such as a system prompt, resident. A soft pin expires on its own; there are
  no permanent pins.
- **State machine.** Entries are `Filling` or `Ready`, with generations.
  Leases have TTLs, so a dead holder cannot leak pins.
- **Writer-owned slots.** A slot handed to a writer returns to the allocator
  only when the writer reports.
  - Reservations abandoned without a commit are quarantined for a while,
    since a GPU D2H may still be writing them.
  - Slots whose DMA state is unknown are retired permanently.

### 4.5 Directory events

- An event is emitted only when a node's held state for a key flips (it gains
  its first ready copy or loses its last one).
- Events carry a monotonic sequence number per shard, which is what gap
  detection (§5.2) relies on.

### 4.6 Cross-node transfer and failure isolation

- **Preregistration.** Each rail's NIXL descriptors are registered at
  startup, and transfer handles are pooled and reused.
- **Source-side read leases** have a TTL.
  - If the puller dies, the source releases the pins when the TTL expires.
  - After reading, the puller checks the lease and the generations again, and
    discards the data if anything changed.
- **Disk-only blocks at the source** are promoted there first, then pulled.
- **Failure granularity.**
  - Block-level errors (gone, generation changed, CRC mismatch) affect only
    that key or run.
  - Rail-level errors disable only that rail; the other rails keep striping.
  - Only an unreachable peer is backed off as a whole, exponentially and with
    a cap.
- **Accounting.** Granted bytes and actually read bytes are counted
  separately, because only the latter reflect real traffic.

## 5. Control plane

### 5.1 Replica identity and registration

- **Stable names.** The deployment assigns replica names, for example
  `n{node}/r{slot}`, and they survive restarts. Re-registering a name
  replaces the replica in place (generation + 1) and clears the old
  generation's GPU view, load and bookings.
- **No fixed limit.** Holder sets for nodes and replicas are dynamic bitsets,
  with small sets stored inline, so there is no fixed limit on replicas.
- **Backend ids in `attrs`.** Backend instance ids go into `attrs`, which the
  router returns with every decision; the frontend adapter uses them to find
  the actual endpoint.

### 5.2 Directory sync protocol

- On subscription, snapshots are streamed shard by shard. Each shard's lock is
  held only while that shard is copied, so no full snapshot is ever built
  under a global lock.
- Deltas carry `(shard, seq)`. A subscriber that sees a gap in one shard
  resyncs only that shard, and the connection stays open.
- A subscriber that falls too far behind gets per-shard resets instead of
  being disconnected.
- Heartbeats and node statistics are sent once a second.

### 5.3 Router

- **Event-driven.** A timer min-heap manages hold deadlines and booking
  expiry, and a per-key wait table wakes holds. Each event costs O(log n).
- **A real GPU view.**
  - The adapter turns the engine's GPU block events (stored / removed /
    cleared) into kvpool keys and reports them in the session's batches.
    They reach the router through the daemon's subscription stream.
  - Gaps are repaired with snapshots.
  - Replicas whose engine provides no events fall back to a speculative view
    with TTLs.
- **Scoring.** Every candidate replica gets an estimated TTFT, and the
  minimum wins:

  ```text
  TTFT(r) = queue_wait(r)
          + max(publish_wait, transfer(r))           // per tier: host→GPU, disk→host, remote→host
          + prefill(uncached_tokens, context_len)    // includes the quadratic attention term
          + decode_interference(r)
  ```

  - Bandwidths per tier and prefill rates are estimated online (EWMA) from
    what the daemons and engines report, starting from configured priors.
  - When a remote prefix is only slightly longer than the local one, and
    fetching would save less than `recompute_threshold`, the difference is
    recomputed locally.
- **Holds.** A request whose prefix another request is still computing waits
  for it to be published, with a deadline derived from the scores. Requests
  marked `cacheable = false` take no part in holds or prefix matching.
- **High availability.**
  - All router state can be rebuilt from the subscription streams and replica
    reports, so nothing is persisted.
  - A primary and a standby run on different nodes. `RouterClient` takes
    several endpoints and fails over on timeouts. Only the router that is
    receiving routes sends gathers.
  - High availability of the frontend and of the serving framework's own
    discovery and messaging is out of kvpool's scope, but kvpool itself is no
    longer a single point of failure.
- **Input.** A route request can carry keys (computed by the SDK on the
  frontend) or tokens (for the router to key). The reply breaks down the
  cached tokens per tier, `cached{gpu, host, disk, remote}`. Accounting
  should use the tokens the engine actually reused.

## 6. SDK and adapter interfaces

### 6.1 Wire protocol

- **Frames.** `[u32 len][u32 flags][u64 req_id][msgpack body]`, with
  multiplexing, pipelining and out-of-order replies. Key lists travel as
  contiguous byte strings.
- **Handshake.** `hello { proto_major: 2, schema, role, numa, client_name }`.
  The major version must match exactly, and a schema mismatch is rejected
  with an explicit reason.
- **Batching.** `batch { ops: [...] }` merges the queries, acquires,
  releases, reserves, commits, touches and reports of one scheduling step
  into a single round trip.
- **Errors.** Explicit codes such as `Busy{retry_after_ms}`, `Gone`,
  `Expired`, `EpochChanged`, `SchemaMismatch` and `Overloaded`; there are no
  magic slot values.

### 6.2 `CacheSession` (scheduler side)

```python
sess = kvpool.CacheSession.connect(socket, schema, role="scheduler",
                                   default_deadline_ms=5, numa=0, replica=spec)
q = sess.query(group, keys)                        # Prefix(ready, pending, eta_ms, tiers, busy_retry_ms)
lease = sess.acquire(group, keys, ttl_ms=30_000)   # kept across steps; state via sess.lease_state(lease)
res = sess.reserve(group, keys, parents)           # Reservation(slots, present, full)
sess.commit(res, ok=True); sess.release(lease); sess.touch(group, keys)
sess.report(load=LoadReport(...), gpu_events=[...])
sess.flush()                                       # one batch at the end of each scheduling step
sess.wakeup_fd                                     # readable when pending blocks resolve, leases change, ...
```

- **Synchronous with a deadline.** `query`, `acquire` and `reserve` wait for
  their answer, but only up to a deadline: 5 ms by default, plus a small
  allowance per key, capped. A timeout returns a miss for that call only,
  and the session stays connected. The engine decides whether to ask again
  next step.
- **Pending blocks are pushed.** The engine does not need to poll. Pending
  blocks are announced through `wakeup_fd`, and a lease is kept across steps
  instead of being re-acquired every step.
- **`Busy`** carries `retry_after_ms`. The SDK backs off locally and counts
  it.
- **Short hits are skipped.** When the schema declares
  `min_useful_hit_tokens`, the SDK skips queries that are too short to be
  useful.

### 6.3 `TransferEngine` (worker side)

```python
eng = kvpool.TransferEngine(sess.pool(), layout, rank=r, ranks=R,
                            staging_mib=128, copy_threads=3)
job = eng.load(group, epoch, slots, gpu_blocks, after_stream=compute_stream)   # asynchronous
job = eng.store(group, epoch, gpu_blocks, slots, after_stream=compute_stream)  # asynchronous
staged = eng.stage(group, epoch, my_shard_slots, total_slots)   # TP-sharded load, part 1
# ... all-gather `staged` across the TP group (it implements __cuda_array_interface__) ...
eng.scatter(...)                                                # part 2
done = eng.poll()                                               # [JobResult(job, ok, bytes, ...)]
eng.wait(jobs)
```

`kvpool.load_sharded` combines stage, all-gather (through a `CollectiveHook`
the adapter provides) and scatter.

### 6.4 Session lifecycle and reconnection

- **Reconnection.** After a disconnect, the SDK reconnects in the background
  with exponential back-off, capped at 1 second. While disconnected, every
  call returns a miss instead of raising, and the session is never marked
  permanently failed.
- **Epochs.** A daemon restart produces a new pool epoch:
  - the `TransferEngine` remaps the new memfd segments (pinned staging is
    unaffected and needs no re-registration);
  - every lease and reservation of the old epoch becomes invalid, and
    in-flight transfers count as failed, so slot numbers of the new pool are
    never used with the old mapping.
- **One session.** Replica registration, load reports and GPU events share
  the cache session. While it is disconnected, the router sees the replica as
  detached and prices it as having no pool.

### 6.5 `RouterClient` (frontend side)

```python
rc = kvpool.RouterClient(["n0:/tmp/kvpool-router.sock", "n1:7710"], timeout_ms=50,
                         schemas=[schema], fallback=kvpool.LeastInflight())
d = rc.route(kvpool.RouteRequest(id, schema.name, tokens=ids, tenant=salt,
                                 extra_block_hashes=mm, candidates=[...]))
# d.replica, d.attrs, d.cached, d.held_ms, d.source
rc.started(id); rc.finished(id, "completed")
```

The fallback is pluggable. The SDK ships `LeastInflight` and `Random`, and an
adapter can inject its own.

### 6.6 What adapters do and don't do

| Adapter | Does | Does not |
|---|---|---|
| `kvpool-vllm` | Generates the Schema and KvLayout from vLLM's KV configuration; maps the `OffloadingManager` hooks onto batched `CacheSession` operations and `OffloadingWorker` onto `TransferEngine`; provides the TP group's collective; turns BlockPool KV events into GPU events; keeps usage accounting consistent | Compute the key rule, manage slots, back off or reconnect |
| `kvpool-dynamo` | Frontend placement plugin: calls `RouterClient` and maps `attrs` to instances; defines the `attrs` a worker publishes when it registers | Implement routing policy or keep a cache view |

The vLLM adapter needs a few extension points in the engine: an offloading
spec that can supply its own worker, access to the TP group on the worker
side, BlockPool KV events on the scheduler side, batched prefix-scan hooks,
and consistent usage accounting. The full list is in
[integrations/vllm.md](integrations/vllm.md).

## 7. Observability

- **Metrics.** The daemon and router serve Prometheus `/metrics` on their
  own ports. SDK and transfer engine metrics are exposed through `stats()`
  calls, and adapters merge them into the engine's metrics.
- **Core metrics.**
  - **Daemon**: usage per tier, eviction rate, write-back admission rate,
    promotion counts and latency, RDMA granted / read bytes and latency
    histograms, shard lock waits, lease counts and expiries.
  - **SDK**: per-RPC latency histograms, busy and timeout counts, session
    state (connected / detached / epoch), H2D and D2H bandwidth histograms,
    staging usage.
  - **Router**: route latency, cached tokens per tier, holds and expiries,
    calibrated bandwidths and rates, and the error between estimated and
    actual TTFT per replica.
- **Sampled traces.** Each sampled request records the placement decision,
  the tokens per tier, the bytes and time of its transfers, and the actual
  TTFT; the default rate is 1%. Routine events update metrics instead of
  writing log lines.

The registry of names is [metrics.md](metrics.md).

## 8. Verification

- **Unit and property tests** (Rust proptest):
  - index invariants: no orphans, no holes, no leaked pins, monotonic
    generations;
  - sharded concurrency under stress;
  - the key rule agrees across languages.
- **Conformance suite.** Every index implementation must pass the executable
  behavioural contract in `kvpool_core::conformance`.
- **Router simulation** (`kvpool-router-sim`) covers:
  - repeated replica restarts;
  - multimodal requests;
  - scale (64 nodes, 256 replicas, 1000 requests in flight, with a route p99
    budget of 1 ms);
  - GPU-view gaps, expiry, failover;
  - a synthetic agentic workload that compares placement policies.
- **Fault injection**: daemon restarts, peer disconnects, a single rail
  failing, disk I/O errors, lease expiry, router failover.
- **GPU benchmarks** (`kvpool-bench`): H2D and D2H bandwidth (across block
  counts, 4 KiB pages, across NUMA nodes), TP-sharded loads, interference
  with compute steps.
- **End-to-end tests with a mock engine** show that the core does not depend
  on any backend (§3.3).

### Performance targets

| Area | Target |
|---|---|
| Host → GPU | Effective bandwidth close to the PCIe link, with 4 KiB pages |
| Write-back | No measurable slowdown of decode steps; spread over TP ranks |
| Scheduler calls | At most one round trip per step; no stalls beyond the deadline |
| Directory | Snapshot lock time per shard under 1 ms with 10 million blocks |
| Router | Route p99 under 1 ms with 256 replicas and 1000 requests in flight; survives 1000 replica restarts |
| Recovery | Workers reattach on their own after a daemon restart, without restarting the engine; the disk tier restarts warm |
| Lock holds | No call holds a process's mmap lock for more than one 64 MiB span; `/proc/<pid>/cmdline` readers stall well under 0.3 s during populate, attach and shutdown |
| Decoupling | The core imports no backend package (checked); mock-engine end-to-end tests pass |
