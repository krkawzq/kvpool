# kvpool-vllm（vLLM 适配层，B2 包 F）

只做映射，不含池逻辑。依赖 `kvpool==2.0.0` 与 vLLM（vllm-wzq 分支 `kvpool-v2`，基于 `wzq` c48c7aacaf）。核心包 `kvpool` 不得反向 import 本包。

## 配置（`kv_connector_extra_config`）

```json
{"spec_name": "KvPoolSpec", "spec_module_path": "kvpool_vllm.spec",
 "kvpool_socket": "/run/.../node.sock",
 "kvpool_schema_file": "runs/<run>/kvpool/schema.json",
 "kvpool_replica_name": "n0/r1", "kvpool_node_name": "n0",
 "kvpool_replica_attrs": {"dynamo.instance_id": "..."},
 "blocks_per_chunk": 1, "canonical_layout": false}
```

- `kvpool_schema_file` 是唯一权威 schema（daemon、router、frontend 共用）。启动时用 vLLM 的实际 KV 配置校验：每个被 offload 的组必须是 schema 中可缓存的 full 组，block_tokens、bytes_per_block、replication/ranks 一致；schema 中其余组只能是不可缓存；`min_useful_hit_tokens` 必须大于 vLLM 回退重算的尾部（滑窗）。任何不符都在启动时以 `SchemaMismatch` 报错并列出全部差异。没有 schema 文件时（测试）由配置推导，需 `kvpool_fingerprint`。
- `kvpool_replica_attrs` 原样透传到 `register_replica`（另加 `vllm.engine_id`）；DP>1 时副本名追加 `/dp{index}`。
- 其余可调项见 `kvpool_vllm/config.py::Settings`（`kvpool_deadline_ms`、`kvpool_lease_ttl_ms`、`kvpool_gpu_staging_mib`（默认 512）、`kvpool_sharded_loads/stores`、`kvpool_populate`（默认关，建议 daemon `--prefault-host`）……）。

## 映射

| vLLM | kvpool |
|---|---|
| `KvPoolSpec` | 校验/推导 `Schema`；worker 侧由 `CanonicalKVCaches` 生成 `KvLayout`（每组张量 base/num_blocks/block_stride/page_bytes，`blocks_per_slot = blocks_per_chunk`）；`shards_replicated_stores` 让每个 TP rank 都提交 store |
| `lookup` | 每个请求、每组首次 lookup 发一次 batch：`query(prefetch)` + `acquire(notify)`；lease 跨步保留（TTL，过 1/3 TTL 时 `extend`），pending 从本地 lease 状态回答 `HIT_PENDING`，不再往返（B20/B22）；miss 在 `kvpool_miss_recheck_ms` 内不重问；不足 `min_useful_hit_tokens` 由 SDK 跳过（B21） |
| `prepare_load` / `complete_load` | 交出 lease 的槽位（附 epoch），释放尾部；完成后 `release`；准备时 lease 已丢失则 `valid=False`，worker 让该 job 失败；完成时若 lease 在读取期间丢失（会话断开/Gone、TTL 过期、epoch 变化、截断到该块之前），`complete_load` 返回这些 key，vLLM 把加载判为失败并重算整个请求 |
| `prepare_store` / `complete_store` | 每组一次 `reserve`；一个 reservation 的全部 key 完成后 `commit(ok, failed)` |
| `on_gpu_prefix_hit`（vllm-wzq 新 hook） | 延迟批量 `touch`（B8） |
| `on_gpu_kv_events`（vllm-wzq 新 hook） | BlockPool 事件按 kvpool 链规则（含与 frontend 一致的多模态 extras）转成 `GpuEvent.stored/removed/cleared`；有界映射（vLLM 块哈希 → pool key）；注册后与 `gpu_resync_requested` 时发每组 `snapshot` |
| `get_backend_stats` / `on_worker_stats`（vllm-wzq 新 hook） | 各 rank `TransferEngine.stats()` 的累计 h2d/d2h 字节、busy、job、失败数经 worker 元数据带回 scheduler；LoadReport 填字节之和与最忙 rank 的 busy |
| `on_schedule_end` | 释放已调度请求未用的 lease；`LoadReport` + GPU 事件 `report`；`flush()` 一次 |
| `has_pending_work` | 仅当有待 flush 的延迟操作、待发事件或 `wakeup_fd` 可读 |
| `OffloadingWorker` | `TransferEngine.load/store/stage/scatter/poll/wait`，`after_stream` = vLLM 计算流；从 `DevicePointers` 反推 GPU 块号 |
| TP Replicated 组 | store：rank r 只写 `shard_range`；load：submit 时 stage 本 rank 分片，下一次 `get_finished`/`wait`（各 rank 相同调用点）经 gloo 一致确认后在侧流上 NCCL 原地 `all_gather_into_tensor`，再 `scatter`；任一 rank stage 失败则全体回退整段 load；超过 gather 区一半容量按段切分 |
| epoch | 每个 spec 带 epoch；worker 发现 session 的新池即 `remap`；旧 epoch 的 job 失败 |

key 规则（与 frontend `kvpool_dynamo.identity` 逐位一致）：tenant = `cache_salt`，adapter = `lora_name\0lora_path`，多模态满块 extra = `combine_extra([mm_hash, i64le(偏移), ...])`，由核心 `kvpool.multimodal_block_extras`（请求侧）与 `kvpool.multimodal_extra`（GPU 事件侧，逐块的 `(mm_hash, 偏移)`）计算。

## 不做

不计算 key 规则（调用 `Schema.keys`/`KeyChain`）、不管理槽位、不做退避与重连、不实现传输；只池化 full-attention 组（滑窗/递归组的 offload 会在启动时报错）。

## 测试

- `tests/`：CPU（fake daemon：`KVPOOL_FAKE_SERVER=.../examples/fake_server`；vLLM 用 vllm-wzq 源码）。
- `bench/tp_shard_check.py`：真实 daemon + 4 卡，校验 TP 分片 store/load 字节正确、计时，并重启 daemon 验证重连与 remap。
