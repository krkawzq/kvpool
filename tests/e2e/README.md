# tests/e2e（全栈 CPU 端到端，B2 包 I）

用纯 CPU 的 mock 引擎走完 `query → acquire → load → store → commit → route` 全链路，证明核心不依赖任何推理后端（design §4.3、§9.1）。

## 结构

- `mock_engine.py`：mock 引擎适配器。只依赖 `kvpool`（不 import vllm/dynamo/sglang/torch）；GPU KV 用 `bytearray` 模拟，`TransferEngine` 由 CPU memcpy 实现的替身代替（`MockTransfer`），按 `KvLayout` 的槽位数据布局搬运字节。
- `conftest.py`：启动 2 个 daemon、主备 2 个 router 的进程夹具（release 目录或 `CARGO_TARGET_DIR` 下的二进制），临时 socket 与端口。
- 场景（由 I 实现）：基本命中链路；跨节点 pull（UCX 走 TCP）；daemon 重启（epoch 变更、worker 自动重新接入）；peer 断连；单 rail 失效；磁盘 I/O 错误；lease 过期；router 主备切换；多模态 `extra_block_hashes` 与 `cacheable=False`；SGLang HiCache L3 接口映射的 mock 一致性。

## 运行

只在 CPU pod 上执行：`uv run --with pytest pytest tests/e2e`（先 `maturin develop` 构建 `kvpool`）。
