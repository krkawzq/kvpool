# vLLM 接入：`kvpool_vllm`

适配层在 `adapters/kvpool-vllm`（包 `kvpool_vllm`，依赖 `kvpool==2.0.0` 与 vllm-wzq `wzq`），只做映射：不计算 key 规则、不管理槽位、不做退避与重连、不实现传输。完整的 hook 映射表与部署约束见该目录的 `README.md`；vllm-wzq 侧的扩展点清单见 vllm-wzq `docs/wzq/kvpool-v2.md`。

## 选用

```json
{"kv_connector": "OffloadingConnector", "kv_role": "kv_both",
 "kv_load_failure_policy": "recompute",
 "kv_connector_extra_config": {
   "spec_name": "KvPoolSpec", "spec_module_path": "kvpool_vllm.spec",
   "kvpool_socket": "<daemon socket>", "kvpool_schema_file": "<run>/kvpool/schema.json",
   "kvpool_replica_name": "n0/r1", "kvpool_node_name": "n0",
   "kvpool_replica_attrs": {"deployment.name": "...", "dynamo.namespace": "dynamo"},
   "blocks_per_chunk": 1, "canonical_layout": false}}
```

- `kvpool_schema_file` 是唯一权威 schema（daemon、router、frontend 共用）。启动时对照 vLLM 的实际 KV 配置校验：被 offload 的组必须是 schema 中可缓存的 full 组，块大小、每块字节、复制方式一致，`min_useful_hit_tokens` 大于 vLLM 的回退重算窗口；不符即以 `SchemaMismatch` 报错并列出全部差异。没有 schema 文件时（测试）由配置推导，需要 `kvpool_fingerprint`。
- 启动时拒绝 `sync_load_budget_bytes > 0`（同步 load 期间 lease 丢失无法撤销）与 HiSparse host offload。建议 `kv_load_failure_policy = "recompute"`：池加载失败（lease 丢失、daemon 重启的 epoch 变化）时重算而不是让请求失败。
- 其余设置都是 `kvpool_<字段>`，见 `kvpool_vllm/config.py::Settings`。常用：

| 设置 | 默认 | 作用 |
| --- | ---: | --- |
| `kvpool_deadline_ms` / `kvpool_deadline_per_key_us` / `kvpool_max_deadline_ms` | 5 / 5 / 50 | 同步调用等待 5 ms + 每 key 5 µs，延长部分封顶 50 ms |
| `kvpool_lookup_retries` | 3 | lookup 超时回 `RETRY`（vLLM 推迟该请求一步），连续这么多次才判未命中 |
| `kvpool_miss_recheck_ms` | 200 | 未命中的请求在此期间不重问 |
| `kvpool_lease_ttl_ms` / `kvpool_reservation_ttl_ms` | 30000 | lease 跨步保留的 TTL（超过 1/3 TTL 自动续期） |
| `kvpool_epoch_wait_ms` | 5000 | daemon 重启后，新 epoch 的 store 等 worker 映射新池的上限 |
| `kvpool_staging_mib` / `kvpool_gpu_staging_mib` / `kvpool_copy_threads` / `kvpool_chunk_mib` | 128 / 512 / 3 / 8 | 传输引擎资源 |
| `kvpool_sharded_loads` / `kvpool_sharded_stores` | true | TP 分片加载与写回 |
| `kvpool_zero_copy` | `auto` | `auto`/`off`/`force` |
| `kvpool_populate` | false | 让 daemon 在本 worker 映射前预触整个池；部署改用 daemon `--prefault-host` |
| `kvpool_log_level` | 未设置 | SDK 原生日志级别：Python 级别名或 tracing 指令（如 `kvpool_sdk::session=debug`）；未设置时取 `KVPOOL_LOG`，再否则 `info` |

## 映射要点

| vLLM | kvpool |
| --- | --- |
| `KvPoolSpec` | 校验/推导 `Schema`；scheduler 侧一个 `CacheSession`（注册副本 `ReplicaSpec{name, node, attrs}`，attrs 另加 `vllm.engine_id`，DP>1 时名字加 `/dp<i>` 并补 `dynamo.dp_rank`/`dynamo.dp_size`）；worker 侧每个 TP rank 一个 worker 会话与 `TransferEngine`，`KvLayout` 由 vLLM 的 KV 张量生成 |
| `lookup` / `lookup_prefix` | 每个请求每组首次 lookup 发一个 batch：`query(prefetch)` + `acquire(notify)`；之后从本地 lease 状态回答 `HIT`/`HIT_PENDING`，不再往返；lease 状态每步每 lease 只读一次，key 的块位置按请求缓存；token 以 int32 字节交给 SDK 算 key |
| `prepare_load` / `complete_load` | 每个 lease 读一次状态，只取用到的槽位段（`LeaseState.slots_range`）；读取期间 lease 丢失（断开、TTL、epoch 变化、截断）时 `complete_load` 返回这些 key，vLLM 判加载失败并重算整个请求 |
| `prepare_store` / `complete_store` | 每组一次 `reserve`，全部完成后 `commit(ok, failed)` |
| `on_gpu_prefix_hit` | 延迟批量 `touch`（每个请求每组只 touch 未 touch 过的块） |
| `on_gpu_kv_events` | BlockPool 事件转成 `GpuEvent.stored/removed/cleared`（复用请求已算的 key，按块哈希末 8 字节匹配）；注册后与 `gpu_resync_requested` 时发每组 `snapshot` |
| `get_backend_stats` / `on_worker_stats` | 各 rank `TransferEngine.stats()` 的 h2d/d2h 字节、busy、job 与失败数带回 scheduler，填入 `LoadReport` 供 router 校准 |
| `on_schedule_end` | 释放未用的 lease、续期、`report(load, gpu_events)`、`flush()`：每步至多一次往返 |
| `has_pending_work` | 仅当有待 flush 的操作、待发事件或 `wakeup_fd` 可读 |
| `OffloadingWorker` | `TransferEngine.load/store/stage/scatter/poll/wait`，`after_stream` 为 vLLM 计算流句柄 |
| TP Replicated 组 | store：rank r 只写 `shard_range(n, ranks, r)`；load：各 rank stage 自己的分片，在计算流上经 TP group 的 PyNccl 原地 all-gather 后 `scatter`；任一 rank stage 失败则全体回退整段 load；超过 gather 区容量时分段 |
| epoch | worker 发现会话的新池即 `remap`；旧 epoch 的 job 失败并重算 |

vLLM 扫前缀时调用 vllm-wzq 的批量 hook `lookup_prefix` 与 `get_load_sources`（默认实现逐块调用 `lookup`/`get_load_source`）。适配层覆盖二者：第一个 key 走 `lookup`（读取或获取本步的 lease），其余 key 经 `ReqContext.get_offload_key_positions` 确认是同组连续块后，按 lease 的 ready/pending 计数整段回答并一次记录块位置；不满足时逐 key 回答。滑窗组的逆序扫描仍逐块调用 `lookup`。

## key 与记账

- key 规则与 frontend 的 `kvpool_dynamo.identity` 逐位一致：tenant = `cache_salt`（Dynamo worker 收到的形式带 `dynamo-cache-salt:` 前缀），adapter = `lora_name\0lora_path`，多模态满块 extra 由核心 `kvpool.multimodal_block_extras` / `kvpool.multimodal_extra` 计算。
- vllm-wzq 统一了 usage 的 `cached_tokens` 与计费 reused：二者都统计 GPU 命中与外部 tier（host/disk/remote）加载并实际复用的 token，扣除回退重算部分与失败/作废的加载。

## 观测

- 传输指标：vLLM 的平铺名 `vllm:kv_offload_{load,store}_{bytes,time,size}`；`transfer_time` 为 job 提交到最后一个 part 结束（分片 load 含 stage、all-gather、scatter）。带 `transfer_type` 标签的旧名只对 `CPUOffloadingSpec` 更新，KvPoolSpec 下恒为 0。SDK 与传输引擎的指标见 [v2/metrics.md](v2/metrics.md)（`kvpool_sdk_*`、`kvpool_transfer_*`）。
- 日志：适配层自身的 logger 为 `vllm.kvpool_vllm.*`。`KvPoolSpec` 构造时调用 `kvpool.init_logging(logger="vllm.kvpool", level=kvpool_log_level)`（常量 `kvpool_vllm.spec.SDK_LOGGER`），SDK 与传输引擎的 Rust `tracing` 事件因此以 `vllm.kvpool.sdk.session`、`vllm.kvpool.sdk.router` 等 logger 名出现在 vLLM 的输出中（受 `VLLM_LOGGING_LEVEL` 等控制）。

## 故障行为

- daemon 退出或重启：SDK 后台指数退避重连（上限 1 s），期间调用返回 `Detached` 未命中、不抛异常；已持有的 lease/reservation 立即标为丢失，相关加载按失败重算。重连得到新 epoch 后 worker `remap`（不 `MAP_POPULATE`，页表由传输引擎后台写预触，旧映射由后台线程分段解除），副本自动重新注册，无需重启 vLLM。
- 断开期间副本为 detached，router 按无池成本计价。

## 测试与基准

- `adapters/kvpool-vllm/tests`：CPU，用 SDK 的 fake daemon（`KVPOOL_FAKE_SERVER`）与 vllm-wzq 源码。
- `bench/sched_overhead.py`：按 vLLM 的调用顺序重放长前缀请求，打印各 hook 的 scheduler 侧耗时。`bench/tp_shard_check.py`：真实 daemon + N 卡校验 TP 分片 store/load 字节正确、计时，并验证 daemon 重启后的重连与 remap。
