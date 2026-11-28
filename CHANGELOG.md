# Changelog

## 2.2.0

Routers answer `lookup`: how long a prefix of a prompt each replica can
reuse and how busy it is, without placing anything. A service in front of
several deployments (whose pools do not share blocks) uses it to choose a
deployment; inside the chosen one, `route` places as before. Protocol minor
version 1; 2.1.0 components interoperate, and a 2.1.0 router answers
`lookup` with `bad_request`.

- **Router** (contract §4.8): `FrontRequest::Lookup` → `FrontResponse::Lookup`
  with per-replica `hit_tokens`, `gpu_tokens`, `queued_tokens`, `inflight`
  and the latest load report. It uses the scan `route` uses, books and holds
  nothing, sends no gather and leaves a standby inactive. Metrics
  `kvpool_router_lookups_total`, `kvpool_router_lookup_seconds`.
- **SDK** (§5.2): `RouterClient::lookup`, with the route's endpoint
  failover and timeout and no fallback; metrics `kvpool_sdk_lookups_total`,
  `kvpool_sdk_lookup_seconds`. Python `RouterClient.lookup` (token ids, u32
  little-endian `token_bytes` or keys) and `kvpool.aio.lookup`.
- **kvpool-dynamo**: `Placer.lookup(tokens, instances=..., tenant=...)`,
  metric `kvpool_dynamo_lookups_total`; `testing.FakeRouter` answers lookups
  (`answer_lookup`, `looked_up`).

## 2.1.0

All kernel work on the pool is now bounded, RDMA registrations are released
explicitly at shutdown, and the daemon checks memory before it maps the pool.
The wire protocol is still 2.0, so 2.1.0 components interoperate with 2.0.0
ones.

### Bounded kernel work ([contract](docs/contract.md) §2.7)

- New `kvpool_core::pool::{LOCKED_SPAN, locked_spans}` (64 MiB spans; a
  larger huge page counts as one span). Every populate, unmap and io_uring
  fixed-buffer registration of pool memory goes through it, so no call holds
  a process's mmap lock for more than one span.
- **Daemon prefault** uses `madvise(MADV_POPULATE_WRITE)` span by span, in
  parallel over segments. Kernels without it fall back to an atomic
  compare-exchange per page. It is faster than the previous per-page touch.
- **Worker attach** (SDK) maps segments without `MAP_POPULATE` and populates
  them with `MADV_POPULATE_READ`, span by span, with up to 8 threads that
  each take a whole segment. On a 64 GiB cold pool, attach goes from about
  26 s to under 10 s, and `/proc` reader stalls drop from about 1.8 s to
  well under 0.5 s.
- **Unmapping** of daemon segments, failed attaches and old SDK epochs is
  done span by span.
- **io_uring fixed buffers** are registered as slot-aligned iovecs of at most
  64 MiB, with a fallback to ordinary I/O.
- **The transfer engine** registers only its own pinned staging with CUDA,
  and reports it as `kvpool_transfer_registered_host_bytes`.

### Shutdown

- **Peer reads.** The daemon stops granting peer reads (`unsupported`) and
  lets the reads it has already granted finish or expire before it
  deregisters anything.
- **Explicit deregistration.** Rails deregister their segments explicitly,
  in parallel, with progress logs, bounded by the new `--dereg-timeout-ms`
  (default 600000). If the deadline passes during a NIXL call, the daemon
  exits with `_exit(0)` instead of running global destructors alongside it.
- **Startup rollback.** A rail or puller that fails halfway through startup
  shuts down its workers and deregisters what it had registered.

### Safety

- **Poisoned rails.** A rail whose DMA state is unknown is poisoned and keeps
  its memory until exit, and its destination slots are retired. This covers
  a failed release, a post that fails after part of the request may already
  be in flight, and an abnormal completion. Previously, a partial post
  failure could hand out slots that a late write would still overwrite.
- **Populate errors.** A worker `hello` that asks for `populate` now gets an
  `internal` error when population fails, instead of a reply that later
  leads to SIGBUS.
- **Mapping ownership.** Host pool mapping uses `MAP_FIXED_NOREPLACE`, and
  rollbacks only unmap ranges the daemon still owns.

### Startup admission

- New `--admission enforce|warn|off` (default `enforce`),
  `--host-reserve-gib` (32) and `--pin-overhead-permille` (4).
  - The daemon checks the pool and reserve against the memory cgroup, found
    through `mountinfo` for cgroup v1 and v2.
  - It checks the pool, the estimated pin overhead and the reserve against
    host memory per NUMA node, read from sysfs.
  - Huge page pools are checked against free huge pages instead of ordinary
    memory. See [kvpool-node.md](docs/kvpool-node.md#startup-admission).
- New `--numa-policy bind|preferred` (default `bind`, as before).

### Metrics

New series:

| Component | Series |
| --- | --- |
| Daemon | `kvpool_daemon_host_populate_seconds`, `kvpool_daemon_numa_free_bytes{numa}`, `kvpool_daemon_admission_headroom_bytes{scope}`, `kvpool_daemon_rail_registered_bytes{index,rail}`, `kvpool_daemon_rail_registration_seconds{index,rail}`, `kvpool_daemon_rail_deregistration_seconds{index,rail}` |
| SDK | `kvpool_sdk_pool_populate_seconds` |
| Transfer engine | `kvpool_transfer_registered_host_bytes` |

### Measured (4×H200 pod, Linux 5.15, 4 KiB pages)

| | 2.0.0 | 2.1.0 |
| --- | ---: | ---: |
| Daemon prefault, 128 GiB | 6.94 s | 6.44 s |
| `/proc` stall during daemon prefault | < 1 ms | < 1 ms |
| Worker attach, 64 GiB cold pool | ~26 s | ~8–10 s |
| Worker attach, 128 GiB resident pool | 3.5 s | 4.9 s |
| `/proc` stall during attach (resident) | ~90 ms | ~60 ms |
| SIGTERM to exit, 128 GiB, 2 TCP rails | 10.6 s | 14.0 s |

### Known issues

- **Resident-pool attach is slower than 2.0.0.** On a pool the daemon has
  already prefaulted, attach is about 40% slower. 2.0.0 ran one
  `MAP_POPULATE` per segment, which held the mmap lock for the whole segment;
  2.1.0 splits the work into bounded spans. The difference is a one-time
  cost at worker startup.
- **Shutdown is slower than 2.0.0.** With rails, shutdown takes about 30%
  longer, even when deregistration itself finishes in milliseconds. The
  extra time is spent after the daemon logs `stopped`, and its cause is not
  yet identified.
- **Small D2H batches.** Bandwidth for very small batches (16 slots, TP=1)
  varies between runs by about 2×, in 2.0.0 as well as in 2.1.0.

### Upgrade notes

- **Admission may refuse to start.** With the default `--admission enforce`,
  a daemon whose pool, plus reserve and pin overhead, does not fit the pod or
  a NUMA node now refuses to start. Read the logged numbers, then size the
  pool down or pass `--admission warn`.
- **Shutdown takes longer.** It now includes the peer-read drain (up to the
  read lease TTL) and explicit deregistration. Give process supervisors a
  stop timeout of at least `--shutdown-timeout-ms + --dereg-timeout-ms`
  before they send SIGKILL; a SIGKILL leaves the unpinning to the kernel's
  exit path.
- **Rust embedders.** `HostConfig`, `NodeConfig` and `Args` gained fields, so
  code that builds them with struct literals must add those fields.

## 2.0.0

First release of the v2 architecture: per-node pool daemon, TTFT-based
router, SDK with C ABI and Python package, CUDA transfer engine, and adapters
for vLLM and the Dynamo frontend.
