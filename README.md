<div align="center">

# kvpool

**A cluster-wide KV cache pool and cache-aware router for LLM inference**

[![Version](https://img.shields.io/badge/version-2.1.0-blue)](Cargo.toml)
[![Protocol](https://img.shields.io/badge/wire%20protocol-v2-blueviolet)](docs/contract.md)
[![Rust](https://img.shields.io/badge/rust-1.85%2B-orange?logo=rust)](https://www.rust-lang.org/)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](python/pyproject.toml)
[![CUDA](https://img.shields.io/badge/CUDA-transfer%20engine-76B900?logo=nvidia&logoColor=white)](crates/kvpool-cuda)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](Cargo.toml)

[Overview](#overview) •
[Features](#features) •
[Architecture](#architecture) •
[Quick start](#quick-start) •
[Integrations](#integrations) •
[Documentation](#documentation)

</div>

---

## Overview

Long-context and agentic workloads send prompts that share long prefixes with
earlier requests. kvpool makes every KV block computed anywhere in the cluster
reusable, and sends each request to the replica that can start it fastest.

- **`kvpool-node`** runs on every node. It keeps KV blocks in a shared host
  memory pool and on local disks, serves them to every engine replica on the
  node, and lets other nodes read them over RDMA.
- **`kvpool-router`** places each request on the replica with the lowest
  estimated time to first token (TTFT). To do so it keeps a live view of where
  each prefix is cached: on replica GPUs, in host pools, or on disk. It can
  run with a standby.
- **The SDK** connects engines and frontends to both. It is available as a
  Rust crate, a C ABI, and the Python package `kvpool`, and includes a CUDA
  **transfer engine**.

The core does not depend on any inference backend. Adapters for vLLM and the
Dynamo frontend ship in [`adapters/`](adapters), and other engines can be
supported with a new adapter, without changes to the core.

## Features

|  |  |
| --- | --- |
| 🧠 **Prefixes are never recomputed** | Blocks on any GPU, host pool or disk in the cluster are loaded instead of recomputed. If another request is still computing the same prefix, the router holds the new request until that prefix is published. |
| 🎯 **TTFT-based placement** | Every candidate is scored on queueing, transfer time per tier, prefill of the uncached part, and decode interference. Bandwidths and rates are calibrated online. |
| ⚡ **Zero-copy data path** | Workers map the daemon's host pool directly. The transfer engine uses pinned staging, gather/scatter kernels, and TP-sharded loads with an all-gather on the compute stream. |
| 🗄️ **Tiered storage** | A host pool partitioned by NUMA node (memfd), a disk tier on O_DIRECT + io_uring with warm restart, selective write-back, and promotion with admission control. |
| 🌐 **Cross-node RDMA** | Pulls over NIXL/UCX, with one rail per NIC. The directory is sharded, so a gap is resynced one shard at a time. The router issues gathers that prefetch blocks to the node it chose. |
| 🛡️ **Fail-closed** | Every block is checked by generation, slot header and crc32c. A failure affects only one block, one rail or one disk device. |
| 🪶 **Gentle on the host** | Pool population, unmapping and pinning run in bounded 64 MiB spans, so a process holding hundreds of GiB never stalls the container runtime or health checks. The daemon checks the memory cgroup and per-NUMA host memory before it maps anything, and releases its RDMA registrations explicitly and in parallel at shutdown. |
| 🔁 **Restart-safe** | A daemon restart starts a new pool epoch; the SDK reconnects and remaps without restarting the engine. The router rebuilds its state from the daemons in seconds and can fail over to a standby. |
| 🧩 **Backend-agnostic core** | Adapters depend on the core, never the reverse. [`scripts/check-deps.sh`](scripts/check-deps.sh) enforces this. |

## Architecture

```mermaid
flowchart LR
    C([Client]) --> F

    subgraph FE["Frontend"]
        F["Placement plugin<br/>(e.g. kvpool_dynamo.Placer)"]
    end

    F <-- "route(keys, candidates)<br/>→ replica, cached tiers" --> R["kvpool-router<br/>(+ standby)"]
    F --> E

    subgraph N0["Node"]
        E["Engine replica (e.g. vLLM, TP N)<br/>scheduler: CacheSession<br/>each TP rank: TransferEngine"]
        D[("kvpool-node<br/>host pool · disk tier · directory")]
        E <-- "batched session ops" --> D
        E <-. "memfd mapping<br/>GPU ↔ host copies" .-> D
    end

    R <-- "subscribe: directory, replicas,<br/>load, GPU events · gather" --> D
    D <== "RDMA READ (NIXL)" ==> P[("kvpool-node<br/>on other nodes")]
```

- **Control path.** The engine scheduler makes at most one round trip to its
  node daemon per step. `query` and `acquire` are synchronous, with a
  deadline. `release`, `commit`, `touch` and load reports are deferred and
  flushed together as one batch at the end of the step.
- **Data path.** Block data never goes through the daemon. Workers map the
  daemon's memfd segments, and the transfer engine copies directly between
  the GPU and the pool. The daemon allocates slots, publishes blocks,
  evicts, and moves blocks between host, disk and peer nodes.
- **Restarts.** When a daemon restarts, it starts a new pool epoch. Leases
  from the old epoch are reported lost, and the engine recomputes those
  blocks.

<details>
<summary><b>Repository layout</b></summary>

| Path | Contents |
| --- | --- |
| [`crates/kvpool-core`](crates/kvpool-core) | Schema and block-key rule, 64-shard block index with chain-aware SLRU eviction, slot classes, slot header |
| [`crates/kvpool-proto`](crates/kvpool-proto) | Wire protocol v2: framing, messages, error codes |
| [`crates/kvpool-node`](crates/kvpool-node) | Node daemon `kvpool-node` and `kvpool-rdma-bench` |
| [`crates/kvpool-router`](crates/kvpool-router) | Router `kvpool-router` and the offline simulator `kvpool-router-sim` |
| [`crates/kvpool-sdk`](crates/kvpool-sdk) | `CacheSession`, `RouterClient`, key computation, C ABI (`libkvpool`) |
| [`crates/kvpool-cuda`](crates/kvpool-cuda) | `TransferEngine` and `kvpool-bench` |
| [`crates/kvpool-py`](crates/kvpool-py), [`python/`](python) | Python package `kvpool` (signatures in [`_native.pyi`](python/kvpool/_native.pyi)) |
| [`include/kvpool.h`](include/kvpool.h) | C header of `libkvpool` |
| [`adapters/kvpool-vllm`](adapters/kvpool-vllm) | vLLM adapter (`KvPoolSpec`) |
| [`adapters/kvpool-dynamo`](adapters/kvpool-dynamo) | Dynamo frontend placement plugin (`Placer`) |
| [`tests/e2e`](tests/e2e) | Full-stack CPU tests: multiple daemons, router failover, mock engine, fault injection |
| [`docs/`](docs) | Guides, integrations, design and reference documentation |

</details>

## Quick start

### Requirements

- Linux with io_uring.
- Rust 1.85 or newer, Python 3.10 or newer, and [maturin](https://www.maturin.rs/).
- The CUDA toolkit (`nvcc`) to build `kvpool-cuda`. A GPU is needed only to
  run its tests and benchmarks.
- [NIXL](https://github.com/ai-dynamo/nixl) with UCX for RDMA between nodes
  (the `nixl` feature of `kvpool-node`).

> [!NOTE]
> Without the `nixl` feature, the daemon has only in-process loopback rails.
> That is enough for `cargo check` and the CPU-only tests.

> [!IMPORTANT]
> Disk slot files use `O_DIRECT`, so `TMPDIR` and the `--disk` directories
> must not be on tmpfs.

### Build

```sh
export CARGO_TARGET_DIR=/path/to/local/disk/kvpool-target
export NIXL_LIB_DIR=/path/to/nixl/lib
export NIXL_PLUGIN_DIR=$NIXL_LIB_DIR/plugins

cargo build --release -p kvpool-node --features nixl --bin kvpool-node
cargo build --release -p kvpool-router --bins             # kvpool-router, kvpool-router-sim
cargo build --release -p kvpool-cuda --bin kvpool-bench   # needs nvcc

(cd python && maturin build --release -o dist)            # kvpool wheel
uv build --wheel -o dist adapters/kvpool-vllm
uv build --wheel -o dist adapters/kvpool-dynamo
```

The C library is the `cdylib` / `staticlib` output of `kvpool-sdk`. Build it
with `--features cuda` to include the transfer engine part of the ABI
(`kvpool_engine_*`).

### Run

All components of a deployment share **one schema JSON**. It describes the
block size in tokens, the KV cache groups, a fingerprint of the model and KV
layout, and the shortest hit worth loading. A session that brings a different
schema is rejected with `SchemaMismatch`.

**1. Start a daemon on every node**

```sh
kvpool-node --socket /run/kvpool/node.sock --schema schema.json --node-name n0 \
  --host-gib 512 --numa auto --hugetlb off --prefault-host \
  --disk /mnt/nvme0/kvpool:<GiB>:1 \
  --rails mlx5_0,mlx5_1 --peer-listen 0.0.0.0:7701 --peers <peer-ip>:7701 \
  --metrics-listen 0.0.0.0:9701
```

**2. Start the router, and optionally a standby on another node**

```sh
kvpool-router --socket /tmp/kvpool-router.sock --tcp 0.0.0.0:7710 --metrics 0.0.0.0:9465 \
  --schema schema.json --daemons 127.0.0.1:7701=<this-node-ip>:7701,<peer-ip>:7701
```

**3. Point your engines and frontend at them.** See [Integrations](#integrations).

<details>
<summary><b>Common <code>kvpool-node</code> flags</b></summary>

| Flag | Default | Description |
| --- | --- | --- |
| `--host-gib` | — | Total host pool size |
| `--numa` / `--hugetlb` | `auto` / `auto` | NUMA partitioning; huge pages (`off` / `auto` / `2m` / `1g`) |
| `--prefault-host` | off | Prefault the whole pool at startup |
| `--disk DIR:GIB[:WEIGHT]` | — | One slot directory per device; repeatable; recovered on restart |
| `--high-watermark` / `--low-watermark` | 0.90 / 0.85 | Eviction watermarks |
| `--writeback-min-hits` / `--writeback-min-chain-blocks` | 1 / 8 | Selective write-back thresholds |
| `--promote-free-watermark` / `--promote-min-frequency` | 0.80 / 2 | Promotion admission |
| `--rails` / `--peers` / `--peer-listen` | — | RDMA rails (one UCX device per NIC), peer list, peer port |
| `--metrics-listen` | off | Prometheus endpoint |

The full reference is in [`docs/deployment.md`](docs/deployment.md).

</details>

<details>
<summary><b>Common <code>kvpool-router</code> flags</b></summary>

| Flag | Default | Description |
| --- | --- | --- |
| `--daemons` | required | Daemon peer ports, `ADDR` or `ADDR=PEER_ADDR` |
| `--policy` | `ttft` | `ttft`, `longest-prefix` or `load-only` |
| `--no-gather` / `--no-holds` | — | Disable gathers / holds |
| `--prefill-ms-per-ktok` / `--h2d-ms-per-ktok` | 26.8 / 0.06 | Cost priors; set them close to your model and hardware, and online calibration refines them |
| `--disk-gbps` / `--pull-gbps` / `--nic-gbps` | 6 / 36 / 200 | Bandwidth priors |
| `--max-hold-s` | 30 | Upper bound on a hold |

The full reference is in [`docs/deployment.md`](docs/deployment.md).

</details>

## Integrations

### vLLM

Install `kvpool` and `kvpool-vllm`, then select the kvpool offloading spec:

```json
{
  "kv_connector": "OffloadingConnector",
  "kv_role": "kv_both",
  "kv_load_failure_policy": "recompute",
  "kv_connector_extra_config": {
    "spec_name": "KvPoolSpec",
    "spec_module_path": "kvpool_vllm.spec",
    "kvpool_socket": "/run/kvpool/node.sock",
    "kvpool_schema_file": "schema.json",
    "kvpool_replica_name": "n0/r1",
    "kvpool_node_name": "n0",
    "blocks_per_chunk": 1,
    "canonical_layout": false
  }
}
```

At startup, the adapter checks the schema against vLLM's actual KV cache
configuration and reports every mismatch. It rejects unsupported settings
rather than silently degrading.

> [!NOTE]
> The adapter needs a few offloading extension points in vLLM: batched
> prefix-scan hooks, GPU KV cache events, and worker-side transfer and TP
> group access. See
> [`docs/integrations/vllm.md`](docs/integrations/vllm.md#engine-requirements)
> for the list.

### Dynamo frontend

```python
import kvpool
import kvpool_dynamo

placer = kvpool_dynamo.Placer(
    ["n0:/tmp/kvpool-router.sock", "n1:7710"],   # primary, standby
    schema=kvpool.Schema.from_json(schema_text),
    timeout_ms=50, failover_after=2,
    endpoint="dynamo.backend.generate", route_threads=128,
)

p = await placer.place(attempt_id, instance_ids, tokens=prompt, tenant=cache_salt)
# p.instance_id, p.dp_rank, p.cached, p.source in {"router", "fallback", "local"}
placer.started(attempt_id)                 # first token
placer.finished(attempt_id, "completed")   # or "failed" / "cancelled"
```

`place()` always returns one of the instances it was given. If no router
answers, the SDK fallback places the request (by default, on the instance
with the fewest requests in flight). See
[`docs/integrations/dynamo.md`](docs/integrations/dynamo.md).

### Other engines

To support another engine, write an adapter on top of the public API: the
Python package `kvpool` (`CacheSession`, `TransferEngine`, `RouterClient`,
`Schema`, `KeyChain`) or the C ABI in [`include/kvpool.h`](include/kvpool.h).

[`docs/integrations/sglang.md`](docs/integrations/sglang.md) is a worked
example: it maps SGLang's HiCache L3 storage interface onto kvpool, and the
end-to-end tests check that mapping.

## Testing

| Scope | Command |
| --- | --- |
| Rust | `cargo test --workspace` |
| Rust + RDMA | `cargo test -p kvpool-node --features nixl` |
| Lint | `cargo clippy --workspace --all-targets -- -D warnings` |
| GPU | `cargo test -p kvpool-cuda -- --ignored` · `cargo test -p kvpool-sdk --features cuda -- --ignored` |
| Python SDK | `pytest python/tests` · `mypy --strict` |
| Adapters | `pytest adapters/kvpool-dynamo/tests` · `pytest adapters/kvpool-vllm/tests` |
| End to end | `tests/e2e/run.sh build && tests/e2e/run.sh test` (add `-m slow` for the soak test) |
| Dependency rules | `scripts/check-deps.sh [--cargo]` |

> [!TIP]
> The Python SDK tests need `KVPOOL_FAKE_SERVER` set to the binary that
> `cargo build -p kvpool-sdk --example fake_server --features testing`
> builds. Set `KVPOOL_CUDA_TESTS=1` to also run the GPU cases.

### Benchmarks and simulation

- `kvpool-router-sim --scenario all`: offline router scenarios: restarts,
  multimodal requests, scale (64 nodes, 256 replicas), GPU-view gaps,
  expiry, failover, and an agentic workload that compares placement policies.
- `kvpool-bench memcpy|h2d|d2h|interfere|priority|cold-store`: throughput of
  the transfer engine, and how much it interferes with compute.
- `kvpool-rdma-bench serve|pull|loop`: raw RDMA read throughput of the rails.

## Observability

- **Metrics.** Prometheus endpoints on `kvpool-node --metrics-listen` and
  `kvpool-router --metrics`. SDK, transfer engine and adapter metrics are
  available through `stats()`. Every name is listed in
  [`docs/metrics.md`](docs/metrics.md), and tests check the list against what
  the components export.
- **Logs.** `tracing`, filtered by `KVPOOL_LOG` (default `info`). In Python,
  native log events go to `logging` (`kvpool.init_logging`).
- **Traces.** Sampled JSON traces of pulls, promotions and routing decisions,
  under the target `kvpool::trace` (`--trace-sample`, default `0.01`).

## Documentation

| | |
| --- | --- |
| **Guides** | [Architecture](docs/architecture.md) · [Node daemon](docs/kvpool-node.md) · [Router](docs/router.md) · [Building, testing and running](docs/deployment.md) |
| **Integrations** | [vLLM](docs/integrations/vllm.md) · [Dynamo frontend](docs/integrations/dynamo.md) · [SGLang HiCache mapping](docs/integrations/sglang.md) |
| **Reference** | [Design](docs/design.md) · [Interface contract](docs/contract.md) · [Metrics registry](docs/metrics.md) |

## Versioning

Release notes are in [CHANGELOG.md](CHANGELOG.md).

- All crates, Python packages and the C header share one version, and the
  adapters require exactly that version of `kvpool`.
- The handshake requires equal protocol major versions (`PROTO_MAJOR = 2`).
  Upgrade every daemon, router, worker and frontend of a deployment together.

## License

Licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0),
as declared in the workspace [`Cargo.toml`](Cargo.toml).
