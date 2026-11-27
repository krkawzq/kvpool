# tests/e2e（全栈 CPU 端到端，B2 包 I）

每个组件都是独立进程（release 构建的 `kvpool-node --features nixl`，经 `ucx` rail 互为 peer；主备 `kvpool-router`），测试只通过 Python 包 `kvpool`（适配层实际用的接口）驱动它们，状态从各自的 Prometheus 端点读取。整个会话里 vllm/dynamo/sglang/torch 的 import 被拦截，以此证明核心与推理后端无关（design §4.3）。

## 结构

- `conftest.py`：二进制定位（缺失时用 cargo 构建）、daemon/router 进程夹具（临时目录在 `KVPOOL_E2E_SCRATCH`，失败时日志留在 `failed/<测试名>/`）、指标抓取、后端 import 拦截。
- `mock_engine.py`：mock 引擎。`MockGpuCache`（bytearray 充当 GPU KV，按层分页）、`MockTransfer`（按冻结的槽位数据布局在 GPU 块与映射的 host 池之间 memcpy，带 epoch 语义）、`MockEngine`（scheduler 会话：query/acquire/reserve/commit/touch/report/flush、`wakeup_fd` 等待、GPU 事件与 snapshot 重同步；worker 会话：池映射）、`MockFrontend`（`RouterClient`，本地算 key）。块内容是 key 的纯函数，读到的每一块都逐字节校验。
- `workload.py`：多轮长对话工作负载。
- `hicache_kvpool.py`：按 `docs/v2/sglang-mapping.md` 包装 `kvpool` 的 `HiCacheStorage` 形状的类（仅测试用）。
- 测试：`test_workload.py`（粘性、分层命中、跨节点 gather、后端无关）、`test_faults.py`（故障注入矩阵）、`test_sglang_hicache.py`（L3 映射一致性）、`test_soak.py`（并发浸泡，`slow`）。

## 运行（只在 CPU pod 上）

```sh
tests/e2e/run.sh build                 # release 二进制 + kvpool wheel + venv（$KVPOOL_E2E_SCRATCH/venv）
tests/e2e/run.sh test                  # 除 slow 外的全部
tests/e2e/run.sh test -m slow          # 浸泡，KVPOOL_E2E_SOAK_S 秒（默认 240）
KVPOOL_E2E_TRACE=1 tests/e2e/run.sh test -k gather   # daemon/router 全量 trace 写入日志
tests/e2e/run.sh clean
```

环境变量见 `env.sh`（`CARGO_TARGET_DIR`、`NIXL_LIB_DIR`、`KVPOOL_E2E_SCRATCH`、`KVPOOL_NODE_BIN`、`KVPOOL_ROUTER_BIN`）。
