# kvpool-vllm（vLLM 适配层，B2 包 F）

只做映射，不含池逻辑。依赖 `kvpool==2.0.0` 与 vLLM（vllm-wzq 分支 `kvpool-v2`）。核心包 `kvpool` 不得反向 import 本包。

## 职责

| vLLM 对象 | 映射到 |
|---|---|
| `OffloadingSpec`（`KvPoolSpec`） | 由 vLLM KV 配置生成 `kvpool.Schema`（fingerprint、block_tokens、`min_useful_hit_tokens`、各 group 的 kind/bytes_per_block/replication/cacheable）与 `kvpool.KvLayout`（`CanonicalKVCaches` 的张量 → `TensorLayout`，`blocks_per_slot = 池块 token 数 / 引擎块 token 数`） |
| `OffloadingManager`（scheduler 侧） | `lookup` → `CacheSession.query`（不足 `min_useful_hit_tokens` 由 SDK 跳过）；`prepare_load` → `acquire`（lease 跨步保留，pending 通过 `wakeup_fd` 唤醒，替代 `has_pending_work` 空转）；`complete_load` → `release`；`prepare_store`/`complete_store` → `reserve`/`commit`；GPU 命中 → `touch`；`on_schedule_end` → `report(LoadReport, gpu_events)` + `flush()`（每步一次往返） |
| `OffloadingWorker`（worker 侧） | `TransferEngine.load/store/poll/wait`；`expedited` 映射到 `expedited=True`；TP 组内 Replicated group 用 `kvpool.load_sharded` + 本包提供的 `CollectiveHook`（基于 TP 组的 `all_gather_into_tensor`，通过 `Staged.__cuda_array_interface__` 包装成张量）；写回按 `shard_range` 由各 rank 分担 |
| BlockPool KV events | 维护有界的 vLLM 块哈希 → kvpool key 映射，转成 `GpuEvent.stored/removed/cleared` 随 `report` 上报 |
| usage 记账 | 统一按“实际复用 token”口径（修复 B10） |
| 副本注册 | `ReplicaSpec(name="n{node}/r{slot}", attrs={...})` 放进 `CacheSession.connect(replica=...)`，SDK 每次重连自动重新注册 |

## 不做

不计算 key 规则（调用 `Schema.keys`/`KeyChain`）、不管理槽位、不做退避与重连、不实现传输。

## vllm-wzq 需要的 hook 点（分支 `kvpool-v2`，改动收敛）

1. connector 允许外部注入 offload worker（不再用 `CPUOffloadingWorker`）；
2. worker 侧暴露 TP 组句柄；
3. scheduler 侧导出 BlockPool KV events；
4. usage 记账口径统一。

改动清单写进 vllm-wzq 分支的 `WZQ.md`。
