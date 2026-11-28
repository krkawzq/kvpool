# Building, testing and running

This document covers building and testing kvpool and the command-line
reference of its binaries. How you provision machines, supervise processes or
roll out releases is up to your environment.

## Requirements

| Requirement | Needed for |
| --- | --- |
| Linux with io_uring | The daemon's disk tier |
| Rust 1.85 or newer | Every crate |
| CUDA toolkit (`nvcc`) | Building `kvpool-cuda`. A GPU is needed only to run its tests and benchmarks |
| [NIXL](https://github.com/ai-dynamo/nixl) with UCX | RDMA between nodes (feature `nixl` of `kvpool-node`) |
| Python 3.10 or newer and [maturin](https://www.maturin.rs/) | The `kvpool` wheel |
| `uv` (or any PEP 517 frontend) | The adapter wheels |

## Build

```sh
export CARGO_TARGET_DIR=/path/to/local/disk/kvpool-target
export NIXL_LIB_DIR=/path/to/nixl/lib             # directory containing libnixl_capi
export NIXL_PLUGIN_DIR=$NIXL_LIB_DIR/plugins
export TMPDIR=/path/to/local/disk/tmp             # not tmpfs: slot files use O_DIRECT

cargo build --release -p kvpool-node --features nixl --bin kvpool-node   # RDMA needs the nixl feature
cargo build --release -p kvpool-router --bins                            # kvpool-router, kvpool-router-sim
cargo build --release -p kvpool-cuda --bin kvpool-bench                  # needs nvcc
(cd python && maturin build --release -o dist)                           # kvpool wheel (PyO3 module kvpool._native)
uv build --wheel -o dist adapters/kvpool-vllm
uv build --wheel -o dist adapters/kvpool-dynamo
```

- **Without NIXL.** Without the `nixl` feature, the daemon has only the
  in-process `loopback` rails, which exist for tests. A daemon configured
  with UCX rails then refuses to start.
- **Checking.** `cargo check --workspace` needs neither NIXL nor a GPU, but
  it does need `nvcc`.
- **RDMA benchmark.** `kvpool-rdma-bench` (`-p kvpool-node --features nixl`)
  measures the raw RDMA read throughput of the rail backend, without a daemon.
  Its modes are `serve`, `pull` and `loop`.
- **C library.** `libkvpool` is the `cdylib` / `staticlib` output of
  `kvpool-sdk`, and `include/kvpool.h` is its header. Build it with
  `--features cuda` to include the transfer engine (`kvpool_engine_*`).
- **Versions.** The workspace, the Python packages and the C header carry the
  same version (currently 2.1.0), and the adapters depend on exactly that version of `kvpool`.
  `scripts/check-deps.sh [--cargo]` checks that the versions agree and that
  the core depends on no backend and no adapter.

## Test

| Scope | Command | Notes |
| --- | --- | --- |
| Rust | `cargo test --workspace`; `cargo test -p kvpool-node --features nixl`; `cargo clippy --workspace --all-targets -- -D warnings` | CPU only. The `nixl` tests include cross-process daemon tests over UCX |
| GPU | `cargo test -p kvpool-cuda -- --ignored`; `cargo test -p kvpool-sdk --features cuda -- --ignored` | Need a GPU |
| Python SDK | Install the wheel built by `maturin build`, then run `pytest python/tests` and `mypy --strict` | Set `KVPOOL_FAKE_SERVER` to the binary built by `cargo build -p kvpool-sdk --example fake_server --features testing`. `KVPOOL_CUDA_TESTS=1` also runs the GPU cases of `test_engine.py` |
| Adapters | `pytest adapters/kvpool-dynamo/tests`; `pytest adapters/kvpool-vllm/tests` | The vLLM adapter tests import vLLM from source |
| End to end | `tests/e2e/run.sh build`, then `tests/e2e/run.sh test` (excludes slow tests) or `tests/e2e/run.sh test -m slow` (soak test, `KVPOOL_E2E_SOAK_S` seconds) | Multiple daemons, router failover, mock engine, fault injection, metrics registry, SGLang mapping consistency. See [`tests/e2e/README.md`](../tests/e2e/README.md) |

## kvpool-node

```sh
NIXL_PLUGIN_DIR=$NIXL_LIB_DIR/plugins CUDA_VISIBLE_DEVICES= \
kvpool-node --socket /run/kvpool/node.sock --schema schema.json --node-name n0 \
  --host-gib 512 --numa auto --hugetlb off --prefault-host \
  --disk /mnt/nvme0/kvpool:<GiB>:1 --disk /mnt/nvme1/kvpool:<GiB>:1 \
  --rails mlx5_0,mlx5_1 --peer-listen 0.0.0.0:7701 --peers <peer-ip>:7701,... \
  --metrics-listen 0.0.0.0:9701
```

| Flag | Default | Description |
| --- | --- | --- |
| `--socket` / `--schema` / `--node-name` | — / — / short hostname | Session socket, schema JSON, and node name (must equal the replicas' node name) |
| `--host-gib` | — | Total host pool size, across all classes and NUMA partitions |
| `--numa` / `--no-mbind` / `--hugetlb` | `auto` / — / `auto` | NUMA partitioning; `--hugetlb` takes `off`, `auto`, `2m` or `1g` |
| `--numa-policy` | `bind` | Memory policy of each partition: `bind` (strict) or `preferred` (falls back to other nodes) |
| `--admission` / `--host-reserve-gib` / `--pin-overhead-permille` | `enforce` / 32 / 4 | Startup admission against the memory cgroup and per-NUMA host memory: `enforce` refuses to start on a shortfall, `warn` only logs, `off` skips the check. The reserve is left for the host and other processes; the pin overhead is per rail, in thousandths of the pool size. See [kvpool-node.md](kvpool-node.md#startup-admission) |
| `--prefault-host` | off | Prefault the whole pool at startup (otherwise at the first worker `hello` that asks for `populate`) |
| `--disk DIR:GIB[:WEIGHT]` | — | One slot directory per device; repeatable |
| `--io-rings` / `--io-queue-depth` / `--io-read-burst` | 4 / 64 / 16 | Rings per device, requests in flight per ring, read burst |
| `--no-fixed-buffers` / `--fixed-buffer-max-gib` | — / 64 | io_uring fixed buffers |
| `--no-verify-crc` | — | Check only the header of recovered blocks |
| `--writeback-min-hits` / `--writeback-min-chain-blocks` / `--writeback-pressure-watermark` | 1 / 8 / 0.75 | Selective write-back |
| `--writeback-batch` / `--writeback-inflight` | 256 / 4 | Write-back batches |
| `--promote-inflight` / `--promote-free-watermark` / `--promote-min-frequency` | 8192 / 0.80 / 2 | Promotion admission |
| `--fill-inflight-blocks` | 65536 | Remote fill budget, in blocks |
| `--high-watermark` / `--low-watermark` / `--protected-fraction` | 0.90 / 0.85 / 0.8 | Eviction watermarks and SLRU |
| `--max-ttl-ms` / `--flip-backlog` / `--quarantine-ms` | 600000 / 65536 / 30000 | Upper bound on lease and reservation TTLs; directory flip buffer; quarantine period |
| `--max-inflight` / `--query-notify-timeout-ms` / `--server-threads` | 256 / 10000 / 8 | Requests in flight per connection; latest `query_ready` push; threads for non-batch requests |
| `--peer-listen` / `--metrics-listen` | off / off | TCP port for peers, routers and tools; Prometheus |
| `--rails` / `--peers` / `--trusted-hosts` / `--allow-any-host` | — | Rail devices, peer list, additional trusted hosts |
| `--peer-connections` / `--rdma-queue-depth` / `--read-lease-ttl-ms` | 4 / 64 / 5000 | Control connections per peer, queue depth per rail, source-side read lease |
| `--peer-backoff-min-ms` / `--peer-backoff-max-ms` | 100 / 10000 | Peer and rail back-off |
| `--subscriber-backlog` / `--fill-deadline-ms` | 4096 / 2000 | Subscriber backlog limit; deadline for re-acquiring after remote promotion |
| `--trace-sample` / `--shutdown-timeout-ms` | 0.01 / 10000 | Trace sampling; how long shutdown waits for in-flight transfers |
| `--dereg-timeout-ms` | 600000 | How long shutdown waits for the rails to deregister the pool (0 skips the wait) |

The log level is set with `KVPOOL_LOG` (default `info`). See
[kvpool-node.md](kvpool-node.md) for what each mechanism does.

## kvpool-router

```sh
kvpool-router --socket /tmp/kvpool-router.sock --tcp 0.0.0.0:7710 --metrics 0.0.0.0:9465 \
  --schema schema.json --daemons 127.0.0.1:7701=<this-node-ip>:7701,<peer-ip>:7701,...
```

| Flag | Default | Description |
| --- | --- | --- |
| `--socket` / `--tcp` / `--metrics` | `/tmp/kvpool-router.sock` / off / off | Frontend ports (Unix, TCP) and Prometheus |
| `--daemons` | required | Daemon peer ports, as `ADDR` or `ADDR=PEER_ADDR` |
| `--schema` | required, repeatable | Schemas served |
| `--name` / `--standby` | `kvpool-router` / — | Subscriber name; standby label (whether the router sends gathers depends on traffic) |
| `--policy` | `ttft` | `ttft`, `longest-prefix` or `load-only` |
| `--no-gather` / `--no-holds` | — | Disable gathers / holds |
| `--prefill-ms-per-ktok` / `--h2d-ms-per-ktok` / `--gpu-ms-per-ktok` | 26.8 / 0.06 / 0.1 | Priors (overridden by online calibration) |
| `--disk-gbps` / `--pull-gbps` / `--nic-gbps` | 6 / 36 / 200 | Priors for disk promotion, one cross-node pull, and RDMA capacity per node |
| `--decode-s-per-mtok` / `--request-overhead-s` | 0.25 / 0.138 | Decode interference; fixed cost per queued request |
| `--recompute-threshold-ms` | 5 | Recompute locally when a remote extension saves less than this |
| `--hold-slack-s` / `--max-hold-s` / `--publish-delay-s` | 1 / 30 / 1 | How much more than recomputing a hold may cost; upper bound on a hold; delay from first token to directory visibility |
| `--gpu-visibility-ms` | 2000 | How long a finished prompt counts as GPU-resident on a replica that reports events |
| `--default-gpu-capacity-blocks` | 140625 | GPU capacity of replicas that register none |
| `--trace-sample` / `--max-inflight` | 0.01 / 4096 | Trace sampling; routes in flight per frontend connection |

See [router.md](router.md) for the scoring model behind these parameters.

## kvpool-router-sim and kvpool-bench

- `kvpool-router-sim [--scenario restarts,multimodal,scale,gpu-gap,expiry,failover,agentic|all]`
  runs the offline scenarios described in
  [router.md](router.md#offline-evaluation).
- `kvpool-bench` prints one JSON line per result. Its modes:

  | Mode | Measures |
  | --- | --- |
  | `memcpy` | CPU copy throughput |
  | `h2d` / `d2h` | Effective H2D / D2H bandwidth through `TransferEngine`. `--tp 2` runs sharded loads; `--mode v1` is a baseline that copies one block and one layer at a time from pageable memory |
  | `interfere` | How much background transfers slow down compute steps |
  | `priority` | Expedited priority |
  | `cold-store` | First store, with and without write prefaulting |
