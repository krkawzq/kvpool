# 组件启动参考

整套部署的步骤、资源规划与验证见部署项目 `nvidia-dynamo-deepseek-v4.1-flash-h200-16gpu-agg-tp4xN/docs/deployment.md`（每个节点的进程由它的 `scripts/node.py` 按 `config/deployment.json` 生成）。这里只列 kvpool 两个进程的参数。

## 构建（只在 pod 上）

```sh
cd /mnt/shared-storage-user/dnacoding/wangzhongqi/Code/Project/kvpool
export CARGO_TARGET_DIR=/nvme/<dir>/kvpool-target          # pod 本地盘
export NIXL_LIB_DIR=<venv>/lib/python3.12/site-packages/.nixl_cu13.mesonpy.libs
export TMPDIR=/nvme/<dir>/tmp       # 槽位文件用 O_DIRECT，pod 的 /tmp 是 tmpfs，不支持
cargo build --release --workspace && cargo test --workspace && cargo clippy --workspace --all-targets -- -D warnings
cp $CARGO_TARGET_DIR/release/{kvpool-node,kvpool-router,kvpool-router-sim,kvpool-bench} target-bin/
```

Python 测试（`python/tests`）需要 `KVPOOL_NODE` 指向编译出的 daemon、`KVPOOL_TEST_DISK_ROOT` 指向本地盘，以及能 import vLLM（含 `SchedulerLoad`，即 vllm-wzq 当前提交）与 `kvpool_native` 的环境；`kvpool_native` 取编译出的 `libkvpool_native.so`，复制为 `python/kvpool_native.abi3.so`。不需要 GPU，CPU pod 即可。

## kvpool-node

```sh
NIXL_PLUGIN_DIR=$NIXL_LIB_DIR/plugins UCX_IB_GID_INDEX=3 NO_COLOR=1 \
kvpool-node --socket /tmp/kvpool-<node>.sock --fingerprint d5f41a64 --data-bytes 116928 \
  --host-gib 960 --disk /nvme/<dir>/slots.bin:<GiB>:1 --disk /cfs/<dir>/slots.bin:<GiB>:2 \
  --rails mlx5_0,...,mlx5_7 --listen 0.0.0.0:7701 --peers <其他节点IP>:7701,...
```

| 参数 | 说明 |
| --- | --- |
| `--host-gib` | host 池大小。容器上限 1,757.8 GiB，两个 TP4 副本不可回收内存约 650 GiB，960 GiB 留约 150 GiB 余量；更大会挤掉页缓存、拖慢加载甚至 OOM |
| `--disk path:GiB:weight` | 槽位文件；写回按权重分配 |
| `--rails` / `--listen` / `--peers` | RDMA 网卡、peer 端口、对端列表（peer 端口只接受 loopback 与列表内 IP） |
| `--prefault-host` / `--rails-at-start` | 启动即分配整池 / 启动即注册 RDMA（默认都推迟） |
| `--prezero` / `--no-verify-crc` | 新槽位文件预写零 / 不校验恢复块的 CRC |
| `--rings` `--queue-depth` `--evict-batch` `--writeback-batch` | I/O 与驱逐调参 |

## kvpool-router

```sh
kvpool-router --socket /tmp/kvpool-router.sock --fingerprint d5f41a64 --block-tokens 64 --group 8 \
  --daemons 127.0.0.1:7701=<本节点IP>:7701,<其他节点IP>:7701,...
```

- `--daemons ADDR=PEER_ADDR`：本节点 daemon 只接受 loopback 与 `--peers` 内的 IP，所以 router 经 loopback 连本节点，而 gather 计划里用它的 peer 地址称呼它。
- `--pool-load-ms-per-ktok`（默认 0.9）：按 H200 部署的实测 host→GPU 成本计入加载时间；GPU 命中仍为 0.1 ms/千 token，因此排队和解码负载相近时优先利用已在 GPU 上的前缀。
- `--nic-gbps`（默认 200）、`--pull-gbps`（36）、`--decode-s-per-mtok`（0.25）、`--policy full|load-only|kv-tokens`、`--summary-secs`。
- socket 上的 `stats` 操作返回计数、在途与 hold 情况。

## kvpool-router-sim

```sh
kvpool-router-sim --trace <requests.jsonl> [--scale 3] [--nic-gbps 2] [--policy full,load-only,kv-tokens] \
  [--pool-ms-per-ktok 0.9 --policy-pool-ms-per-ktok 0.9]
```

用 router 的同一套放置代码回放 `session_replay.py` 的请求记录；`kv-tokens` 复现旧的 Dynamo 配置，可作校准（实测 0.34/0.84/1.99 s）。
