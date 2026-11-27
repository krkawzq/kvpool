# kvpool-vllm（vLLM 适配层）

只做映射，不含池逻辑。依赖 `kvpool==2.0.0` 与 vLLM（vllm-wzq `wzq`，扩展点见其 `docs/wzq/kvpool-v2.md`）。核心包 `kvpool` 不得反向 import 本包。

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
- `kvpool_replica_attrs` 原样透传到 `register_replica`（另加 `vllm.engine_id`）；DP>1 时副本名追加 `/dp{index}`，attrs 里没有 `dynamo.dp_rank` 时补上 `dynamo.dp_rank = data_parallel_index` 与 `dynamo.dp_size = data_parallel_size`（与 `kvpool_dynamo.directory` 同名，一个 instance 服务本引擎的全部 DP rank；部署或 Dynamo 已给出 rank 时保留其值），否则多个 DP 副本会映射到 frontend 的同一 Target。
- 其余可调项见 `kvpool_vllm/config.py::Settings`（`kvpool_deadline_ms`（默认 5）与 `kvpool_deadline_per_key_us`（5）/`kvpool_max_deadline_ms`（50）：同步调用等待 5 ms + 每 key 5 µs，延长部分封顶 50 ms；`kvpool_lookup_retries`（3）；`kvpool_epoch_wait_ms`（5000）；`kvpool_lease_ttl_ms`、`kvpool_gpu_staging_mib`（默认 512）、`kvpool_sharded_loads/stores`、`kvpool_populate`（默认关，建议 daemon `--prefault-host`）、`kvpool_log_level`（SDK 原生日志级别）……）。
- 日志：适配层的 logger 名为 `vllm.kvpool_vllm.*`；`KvPoolSpec` 以 `kvpool.init_logging(logger="vllm.kvpool", level=kvpool_log_level)` 把 SDK 与传输引擎的 Rust 日志接到 `vllm.kvpool.sdk.*` 等 logger。都随 vLLM 的日志配置（`VLLM_LOGGING_LEVEL` 等）输出；`kvpool_log_level` 未设置时取 `KVPOOL_LOG`，否则 info。

## 部署约束

启动时（`KvPoolSpec.__init__` → `config.check_engine`）拒绝以下配置并报错，不做静默降级：

- `kv_connector_extra_config.sync_load_budget_bytes > 0`：同步 load 在发起的那一步就被使用，读取期间 lease 丢失（会话断开、TTL、epoch 变化）无法撤销，vLLM 只能抛 `RuntimeError`，整个引擎停止。kvpool 只走异步 load，必须为 0（默认）。
- HiSparse host offload（`hisparse_host_num_blocks` 非空，vLLM 侧 `OffloadingCacheConfig.hisparse`）：connector 此时 offload 的是 HiSparse indexer 组而非 schema 描述的 full-attention KV，且 scheduler 会把异步 load 推迟一步。

另外建议 `kv_load_failure_policy="recompute"`（见 vllm-wzq `docs/wzq/kvpool-v2.md`）。

## 映射

| vLLM | kvpool |
|---|---|
| `KvPoolSpec` | 校验/推导 `Schema`；worker 侧由 `CanonicalKVCaches` 生成 `KvLayout`（每组张量 base/num_blocks/block_stride/page_bytes，`blocks_per_slot = blocks_per_chunk`）；`shards_replicated_stores` 让每个 TP rank 都提交 store |
| `lookup` | 每个请求、每组首次 lookup 发一次 batch：`query(prefetch)` + `acquire(notify)`；lease 跨步保留（TTL），pending 从本地 lease 状态回答 `HIT_PENDING`，不再往返（B20/B22）；lease 状态每步只读一次，key 的块位置按请求缓存；vLLM 扫前缀时调用 `lookup_prefix`：第一个 key 走 `lookup`，其后由 vLLM 的 key 位置确认是同组连续块的整段，按 lease 的 ready/pending 一次回答并记录块位置（`get_load_sources` 同理整段回答）；batch 超时回 `RETRY`（vLLM 推迟到下一步），连续 `kvpool_lookup_retries` 次超时才判未命中；miss 在 `kvpool_miss_recheck_ms` 内不重问；不足 `min_useful_hit_tokens` 由 SDK 跳过（B21） |
| lease 续期 | 持有的 lease（ready 或 pending、排队中或正在 load）自上次发出 acquire/extend 起超过 1/3 TTL 即 `extend`：lookup 时检查，`on_schedule_end` 再扫一遍（队列被队头阻塞时后面的请求不会被 lookup）。本地截止时间从**发送**时刻算，早于 daemon 收到的时刻，因而更保守 |
| `prepare_load` / `complete_load` | 每个 lease 读一次当前状态，只取用到的槽位段（`LeaseState.slots_range`），交出槽位（附 epoch），释放尾部；完成后 `release`；准备时 lease 已丢失则 `valid=False`，worker 让该 job 失败；完成时若 lease 在读取期间丢失（会话断开/Gone、TTL 过期、epoch 变化、截断到该块之前），`complete_load` 返回这些 key，vLLM 把加载判为失败并重算整个请求 |
| `prepare_store` / `complete_store` | 每组一次 `reserve`；一个 reservation 的全部 key 完成后 `commit(ok, failed)`；一次 store 只带一个 epoch，多组 schema 下后续组的 reservation 落在另一 epoch（期间 daemon 重启）时立即 `commit(ok=False)` 交还 |
| `on_gpu_prefix_hit`（vllm-wzq 新 hook） | 延迟批量 `touch`（B8）；每个请求每组只 touch 尚未 touch 过的块（排队中的请求每步都会报告同一 GPU 命中） |
| `on_gpu_kv_events`（vllm-wzq 新 hook） | BlockPool 事件按 kvpool 链规则（含与 frontend 一致的多模态 extras）转成 `GpuEvent.stored/removed/cleared`；有界映射（vLLM 块哈希 → pool key）；注册后与 `gpu_resync_requested` 时发每组 `snapshot` |
| `get_backend_stats` / `on_worker_stats`（vllm-wzq 新 hook） | 各 rank `TransferEngine.stats()` 的累计 h2d/d2h 字节、busy、job、失败数经 worker 元数据带回 scheduler；LoadReport 填字节之和与最忙 rank 的 busy |
| `on_schedule_end` | 释放已调度请求未用的 lease；`LoadReport` + GPU 事件 `report`；`flush()` 一次 |
| `has_pending_work` | 仅当有待 flush 的延迟操作、待发事件或 `wakeup_fd` 可读 |
| `OffloadingWorker` | `TransferEngine.load/store/stage/scatter/poll/wait`，`after_stream` = vLLM 计算流的实际句柄（legacy 默认流为 0，也是一个依赖）；无依赖的调用（stage 只读主机内存）不传该参数（`None`）；从 `DevicePointers` 反推 GPU 块号 |
| TP Replicated 组 | store：rank r 只写 `shard_range`；load：submit 时 stage 本 rank 分片，下一次 `get_finished`/`wait`/expedited `submit_load`（各 rank 以相同顺序到达）经 gloo 一致确认后，在 **vLLM 计算流**上原地 all-gather（优先用 TP group 的 PyNccl，即模型自身 all-gather 所用通信器；否则 torch `device_group`），再 `scatter`；与模型 TP 集合通信串行在同一流上，各 rank 顺序一致，不会因两个通信器在并发流上交错而死锁；任一 rank stage 失败则全体回退整段 load；超过 gather 区一半容量按段切分 |
| epoch | 每个 spec 带 epoch；worker 发现 session 的新池即 `remap`；旧 epoch 的 job 失败；worker 会话尚在重连时，新 epoch 的 store（与非分片 load）等待至多 `kvpool_epoch_wait_ms` 再提交（daemon 重启后 scheduler 可能先连上） |

key 规则（与 frontend `kvpool_dynamo.identity` 逐位一致）：tenant = `cache_salt`，adapter = `lora_name\0lora_path`，多模态满块 extra = `combine_extra([mm_hash, i64le(偏移), ...])`，由核心 `kvpool.multimodal_block_extras`（请求侧）与 `kvpool.multimodal_extra`（GPU 事件侧，逐块的 `(mm_hash, 偏移)`）计算。

## 不做

不计算 key 规则（调用 `Schema.keys`/`KeyChain`）、不管理槽位、不做退避与重连、不实现传输；只池化 full-attention 组（滑窗/递归组的 offload 会在启动时报错）。

## 测试

- `tests/`：CPU（fake daemon：`KVPOOL_FAKE_SERVER=.../examples/fake_server`；vLLM 用 vllm-wzq 源码）。
- `bench/sched_overhead.py`：按 vLLM 的调用顺序（`lookup_prefix`、prepare_load、`get_load_sources`、complete_load、GPU 事件；`--per-key` 为逐块的 lookup/get_load_source）重放一个长前缀请求，打印各 hook 的 scheduler 侧耗时（fake daemon 或 `--socket` 真实 daemon）。
- `bench/tp_shard_check.py`：真实 daemon + N 卡（`--ranks`），校验 TP 分片 store/load 字节正确、计时（all-gather 与计算流上的模拟 TP 集合通信交替），并重启 daemon 验证重连与 remap。
