# Architecture

## Principles

- **Never recompute a cached prefix.** A block held anywhere in the cluster (on
  a replica's GPU, or in any node's host pool or disk tier) is loaded instead of
  recomputed. If another request is still computing the same prefix, the new
  request waits for that prefix to be published (a router *hold*) and then uses
  it.
- **Place by estimated TTFT.** For every candidate replica, the router
  estimates queueing delay, transfer time per tier, prefill of the uncached
  part and decode interference, and picks the smallest total. Bandwidths and
  rates are calibrated online; configured values are only priors.
- **The core never depends on a backend.** The daemon, router, SDK and
  transfer engine do not import any inference backend, and
  `scripts/check-deps.sh` enforces this. Supporting a new engine means writing
  a new adapter.
- **Fail closed.** Block data is validated three ways: by generation, by slot
  header and by crc32c. The directory only suggests where a block may be; it
  does not promise the block is readable. Failures are isolated at the
  smallest unit: a bad block affects only that block, a failed rail disables
  only that rail, and a failed device takes only that device offline.
- **One protocol version per deployment.** The handshake requires equal
  protocol major versions (`PROTO_MAJOR = 2`). All daemons, routers, workers and
  frontends of a deployment are upgraded together.

## Components and dependencies

```text
   adapters (backend-specific)   kvpool-vllm (vLLM OffloadingSpec)   kvpool-dynamo (frontend placement plugin)
                                        │ use only the public API below
   kvpool (Python package, PyO3 module kvpool._native) / libkvpool (C ABI, include/kvpool.h)
     ├─ kvpool-sdk    CacheSession, RouterClient, key computation, reconnection, log bridge
     └─ kvpool-cuda   TransferEngine (GPU ↔ host data path)
   kvpool-proto       wire protocol types (the single definition shared by daemon, router and SDK)
   kvpool-core        Schema, key rule, sharded index, allocation and eviction, slot header
   kvpool-node (daemon)                kvpool-router (placement service)
```

| Crate / package | Responsibility |
| --- | --- |
| `kvpool-core` | Schema and key rule (the only implementation); 64-shard index with chain-aware, leaf-first eviction, SLRU, soft pins, lease TTLs and quarantine; multiple slot classes; slot header (crc32c) |
| `kvpool-proto` | Frame format `[u32 len][u32 flags][u64 req_id][msgpack]`; all messages and error codes |
| `kvpool-node` | Host pool (NUMA-partitioned memfd), disk tier, session service, selective write-back and admission-controlled promotion, cross-node RDMA (NIXL), directory publishing, telemetry, `/metrics` |
| `kvpool-router` | Placement, holds, gather planning, GPU view, online calibration, primary/standby; `kvpool-router-sim` replays scenarios offline |
| `kvpool-sdk` | `CacheSession` (batched calls, deadlines, busy back-off, wakeup fd, automatic reconnection, epochs); `RouterClient` (multiple endpoints, pluggable fallback); C ABI |
| `kvpool-cuda` | `TransferEngine`: pinned staging pipeline, gather/scatter kernels, TP-sharded stage/scatter, background write prefaulting; `kvpool-bench` |
| `kvpool-py` / `python/kvpool` | PyO3 bindings plus a pure-Python layer (`CollectiveHook`, `load_sharded`, `Fallback`, `aio`); `_native.pyi` holds the authoritative signatures |
| `adapters/kvpool-vllm` | Maps vLLM's `OffloadingSpec` / `Manager` / `Worker` onto kvpool; see [integrations/vllm.md](integrations/vllm.md) |
| `adapters/kvpool-dynamo` | Placement plugin for a Dynamo frontend; see [integrations/dynamo.md](integrations/dynamo.md) |
| `tests/e2e` | Full-stack tests with a mock engine: multiple daemons, router failover, fault injection, metrics registry check, SGLang mapping consistency |

Adapters depend on the core package at exactly the release version. The core
never imports an adapter.

## Processes and data flow

A typical deployment:

```text
 client ──▶ frontend (CPU only)
              renders and tokenizes the prompt
              kvpool_dynamo.Placer ──route(keys, candidate replica names)──▶ kvpool-router (+ optional standby)
                     ◀── replica{name, attrs}, cached{gpu, host, disk, remote} ──┘
              │ engine runtime (service discovery + request plane)      │ subscribes to directory, replicas,
              ▼                                                         │ load, GPU events, node stats
 engine replicas (one or more per node, each with a stable name)        │ issues gathers (promote + pull)
   adapter: one scheduler CacheSession,                                 ▼
   one worker session + TransferEngine per TP rank ◀─ memfd ─  kvpool-node (one per node)
                                                               host pool + disk slots + directory replica
                                                               ◀── RDMA READ (NIXL, one rail per NIC) ──▶ other nodes
```

- **Scheduler side.** The scheduler makes at most one round trip per step.
  `query` and `acquire` are synchronous with a deadline. `release`, `commit`,
  `touch` and reports are deferred and merged into a single `batch` by
  `flush()` at the end of the step. Replica registration, load reports, GPU
  events and cache operations all share this one session.
- **Worker side.** Block data does not go through the daemon. The transfer
  engine reads and writes the host pool directly through its mapping. The
  daemon only allocates slots, publishes blocks (it writes the slot header on
  commit), evicts, and handles the disk tier and other nodes.
- **Daemon restarts.** A restarted daemon has a new pool epoch. The SDK
  reconnects in the background, workers `remap` the new pool, and the old
  epoch's leases and reservations become invalid. While the scheduler session
  is disconnected, the replica is *detached*, and the router prices it as if
  it had no pool.

## Where engine-specific work lives

The core assumes nothing about the engine. An adapter has to:

- build a `Schema` from the engine's KV cache configuration and check it
  against the deployment's schema file;
- describe the engine's KV tensors as a `KvLayout` for the transfer engine;
- map the engine's lookup / load / store hooks onto `CacheSession` batches and
  `TransferEngine` jobs;
- optionally, supply a `CollectiveHook` for TP-sharded loads, and report the
  engine's GPU prefix cache events so the router has an exact GPU view.

A frontend integration has to compute or forward the request's cache identity
(tenant, adapter, multimodal extras), call the router, and map the chosen
replica name back to an engine instance through the replica's `attrs`.
