# 构建、测试与组件参数

整套部署（release 目录、`config/deployment.json`、每节点监管、原地切换）见部署项目 `dynamo-vllm-kvpool-deepseek-v4.1-flash-h200-tp4xN/docs/`：每个节点的进程由它的 `scripts/node.py` 生成，release 由 `scripts/build.sh` 构建。这里只说明 kvpool 自身的构建、测试与二进制参数。所有构建和测试只在 pod 上执行。

## 构建

```sh
cd /mnt/shared-storage-user/dnacoding/wangzhongqi/Code/Project/kvpool
export CARGO_TARGET_DIR=/nvme/<dir>/kvpool-target        # pod 本地盘
export NIXL_LIB_DIR=<venv>/lib/python3.12/site-packages/.nixl_cu13.mesonpy.libs
export NIXL_PLUGIN_DIR=$NIXL_LIB_DIR/plugins
export TMPDIR=/nvme/<dir>/tmp       # 槽位文件用 O_DIRECT，pod 的 /tmp 是 tmpfs，不支持
cargo build --release -p kvpool-node --features nixl --bin kvpool-node   # RDMA 需要 nixl feature
cargo build --release -p kvpool-router --bins                            # kvpool-router、kvpool-router-sim
cargo build --release -p kvpool-cuda --bin kvpool-bench                  # 需要 nvcc
(cd python && maturin build --release -o <wheels>)                       # kvpool wheel（PyO3 模块 kvpool._native）
uv build --wheel -o <wheels> adapters/kvpool-vllm
uv build --wheel -o <wheels> adapters/kvpool-dynamo
```

- 未开 `nixl` feature 时只有进程内 `loopback` rail（测试用），配置了 UCX rail 的 daemon 无法启动；`cargo check --workspace` 不需要 NIXL，也不需要 GPU（需要 nvcc）。
- `kvpool-rdma-bench`（`-p kvpool-node --features nixl`）测 rail 后端的 RDMA 读吞吐，与 daemon 无关：`serve` / `pull` / `loop`。
- 版本：workspace、Python 包与 C 头文件都是 2.0.0，适配层依赖 `kvpool==2.0.0`；`scripts/check-deps.sh [--cargo]` 检查版本一致与“核心不依赖后端和适配层”。

## 测试

| 范围 | 命令 | 说明 |
| --- | --- | --- |
| Rust | `cargo test --workspace`；`cargo test -p kvpool-node --features nixl`；`cargo clippy --workspace --all-targets -- -D warnings` | CPU pod；nixl 测试含 UCX 跨进程 daemon 测试 |
| GPU | `cargo test -p kvpool-cuda -- --ignored`；`cargo test -p kvpool-sdk --features cuda -- --ignored` | GPU pod |
| Python SDK | `maturin build` 后安装 wheel，`pytest python/tests`；`mypy --strict` | 需要 `KVPOOL_FAKE_SERVER` 指向 `cargo build -p kvpool-sdk --example fake_server --features testing` 的产物；`KVPOOL_CUDA_TESTS=1` 时跑 `test_engine.py` 的 GPU 用例 |
| 适配层 | `pytest adapters/kvpool-dynamo/tests`、`pytest adapters/kvpool-vllm/tests` | vLLM 适配层需要能 import vllm-wzq 源码 |
| 端到端 | `tests/e2e/run.sh build`，`tests/e2e/run.sh test`（默认不含 slow），`tests/e2e/run.sh test -m slow`（soak，`KVPOOL_E2E_SOAK_S` 秒） | 多 daemon、router 主备、mock 引擎、故障注入、指标注册表、SGLang 映射一致性 |

## kvpool-node

```sh
NIXL_PLUGIN_DIR=$NIXL_LIB_DIR/plugins NO_COLOR=1 CUDA_VISIBLE_DEVICES= \
kvpool-node --socket <node.sock> --schema <schema.json> --node-name n0 \
  --host-gib 624 --numa auto --hugetlb off --prefault-host \
  --disk /nvme/<deployment>/kvpool:<GiB>:1 --disk /cfs/<deployment>/kvpool:<GiB>:2 \
  --rails mlx5_0,...,mlx5_7 --peer-listen 0.0.0.0:7701 --peers <其他节点IP>:7701,... \
  --metrics-listen 0.0.0.0:9701
```

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--socket` / `--schema` / `--node-name` | — / — / 短主机名 | 会话 socket、schema JSON、节点名（须与副本的 `kvpool_node_name` 一致） |
| `--host-gib` | — | host 池总大小（全部 class 与 NUMA 分区） |
| `--numa` / `--no-mbind` / `--hugetlb` | `auto` / — / `auto` | NUMA 分区；`off`/`auto`/`2m`/`1g` |
| `--prefault-host` | 关 | 启动即预触整个池（否则在第一个带 populate 的 worker hello 时） |
| `--disk DIR:GIB[:WEIGHT]` | — | 每设备一个槽位目录，可重复 |
| `--io-rings` / `--io-queue-depth` / `--io-read-burst` | 4 / 64 / 16 | 每设备 ring 数、每 ring 在途、读突发 |
| `--no-fixed-buffers` / `--fixed-buffer-max-gib` | — / 64 | io_uring fixed buffer |
| `--no-verify-crc` | — | 恢复块只校验头 |
| `--writeback-min-hits` / `--writeback-min-chain-blocks` / `--writeback-pressure-watermark` | 1 / 8 / 0.75 | 选择性写回 |
| `--writeback-batch` / `--writeback-inflight` | 256 / 4 | 写回批 |
| `--promote-inflight` / `--promote-free-watermark` / `--promote-min-frequency` | 8192 / 0.80 / 2 | 提升准入 |
| `--fill-inflight-blocks` | 65536 | 远端填充预算（块） |
| `--high-watermark` / `--low-watermark` / `--protected-fraction` | 0.90 / 0.85 / 0.8 | 驱逐水位与 SLRU |
| `--max-ttl-ms` / `--flip-backlog` / `--quarantine-ms` | 600000 / 65536 / 30000 | lease/reservation TTL 上限、翻转缓冲、隔离期 |
| `--max-inflight` / `--query-notify-timeout-ms` / `--server-threads` | 256 / 10000 / 8 | 每连接在途请求、`query_ready` 最迟推送、非 batch 线程 |
| `--peer-listen` / `--metrics-listen` | 关 / 关 | peer/router/工具 TCP 端口；Prometheus |
| `--rails` / `--peers` / `--trusted-hosts` / `--allow-any-host` | — | rail 设备、peer 列表、额外可信主机 |
| `--peer-connections` / `--rdma-queue-depth` / `--read-lease-ttl-ms` | 4 / 64 / 5000 | 每 peer 控制连接、每 rail 队列、源端读 lease |
| `--peer-backoff-min-ms` / `--peer-backoff-max-ms` | 100 / 10000 | peer 与 rail 退避 |
| `--subscriber-backlog` / `--fill-deadline-ms` | 4096 / 2000 | 订阅积压上限、远端提升后重新 acquire 的期限 |
| `--trace-sample` / `--shutdown-timeout-ms` | 0.01 / 10000 | 采样 trace、退出时等待在途传输的上限 |

日志级别 `KVPOOL_LOG`（默认 `info`）。

## kvpool-router

```sh
kvpool-router --socket /tmp/kvpool-router.sock --tcp 0.0.0.0:7710 --metrics 0.0.0.0:9465 \
  --schema <schema.json> --daemons 127.0.0.1:7701=<本节点IP>:7701,<其他节点IP>:7701,...
```

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--socket` / `--tcp` / `--metrics` | `/tmp/kvpool-router.sock` / 关 / 关 | frontend 端口（Unix、TCP）与 Prometheus |
| `--daemons` | 必填 | daemon peer 端口，`ADDR` 或 `ADDR=PEER_ADDR` |
| `--schema` | 必填，可重复 | 服务的 schema |
| `--name` / `--standby` | `kvpool-router` / — | 订阅者名；备节点标签（是否发 gather 由流量决定） |
| `--policy` | `ttft` | `ttft`、`longest-prefix`、`load-only` |
| `--no-gather` / `--no-holds` | — | 关闭 gather / hold |
| `--prefill-ms-per-ktok` / `--h2d-ms-per-ktok` / `--gpu-ms-per-ktok` | 26.8 / 0.06 / 0.1 | 先验（在线校准覆盖） |
| `--disk-gbps` / `--pull-gbps` / `--nic-gbps` | 6 / 36 / 200 | 磁盘提升、单次跨节点拉取、每节点 RDMA 容量先验 |
| `--decode-s-per-mtok` / `--request-overhead-s` | 0.25 / 0.138 | decode 干扰、每个排队请求的固定开销 |
| `--recompute-threshold-ms` | 5 | 远端扩展省下的时间低于此值时本地重算 |
| `--hold-slack-s` / `--max-hold-s` / `--publish-delay-s` | 1 / 30 / 1 | hold 代价上限、总时长上限、首 token 到目录可见的延迟 |
| `--gpu-visibility-ms` | 2000 | 请求完成后其 prompt 在上报事件的副本上按 GPU 驻留计的时长 |
| `--default-gpu-capacity-blocks` | 140625 | 注册时未给 GPU 容量的副本 |
| `--trace-sample` / `--max-inflight` | 0.01 / 4096 | 采样 trace、每 frontend 连接在途 route |

## kvpool-router-sim 与 kvpool-bench

- `kvpool-router-sim [--scenario restarts,multimodal,scale,gpu-gap,expiry,failover,agentic|all]`：见 [router.md](router.md#离线评估)。
- `kvpool-bench memcpy|h2d|d2h|interfere|priority|cold-store`：CPU 拷贝吞吐、经 `TransferEngine` 的 H2D/D2H 有效带宽（`--tp 2` 跑分片加载，`--mode v1` 为逐块逐层 pageable 拷贝的基线）、后台传输对计算步的干扰、Expedited 优先级、写预触开关下的首次 store；每个结果一行 JSON。
