# kvpool v2 指标注册表

覆盖 design §8。daemon 与 router 各自监听独立端口提供 Prometheus `/metrics`；SDK 与传输引擎的指标由 `CacheSession.stats()`、`TransferEngine.stats()`、`RouterClient` 暴露，由适配层并入引擎自身的 metrics（如 vLLM 的 Prometheus）；Dynamo frontend 插件的指标由 `kvpool_dynamo.Placer.stats()` 与 SDK router 客户端指标一起暴露。`stats` RPC（`StatsReply.counters`）使用同样的名字（不含标签时取总和，含标签时键名为 `name{label="v",...}`，标签按名字的字母序排列，不含公共标签 `node`；直方图只给 `_count` 与 `_sum`）。

约定：

- 前缀：`kvpool_daemon_`、`kvpool_router_`、`kvpool_sdk_`、`kvpool_transfer_`、`kvpool_dynamo_`（Dynamo frontend 插件，适配层 G）。
- 本表与实现的一致性由测试核对：daemon、router、SDK 会话与 router 客户端为 `tests/e2e/test_metrics_registry.py`（运行中的进程导出的每个名字都在本表；daemon 与 router 本表的每个名字都被导出，SDK 的序列在首次发生时才出现，只检查前一方向），传输引擎为 `kvpool-cuda` 的 `metrics_match_the_registry`，Dynamo 插件为 `adapters/kvpool-dynamo/tests` 的同名测试。
- 单位后缀：`_seconds`、`_bytes`、`_total`（计数器）；带宽 `_bytes_per_second`。
- 公共标签：daemon 指标都带 `node`；SDK/传输指标都带 `client`（`client_name`）与 `role`。下表只列额外标签。
- 标签基数受控：`replica` ≤ 256，`peer`、`rail`、`dev` 为配置项数量；不使用请求 id 或 key 作标签。
- 直方图桶：延迟类默认 `[50us, 100us, 250us, 500us, 1ms, 2.5ms, 5ms, 10ms, 25ms, 50ms, 100ms, 250ms, 1s, 5s]`；带宽类 `[0.5, 1, 2, 5, 10, 20, 40, 60, 80, 120] GB/s`。
- 本表为冻结的名字集合；实现包可新增指标（同前缀、同约定），新增项在其报告中列出，由集成者补入本表。
- daemon 的 C2 指标由 `NetPlane::metrics()` 以“名字{标签}”给出，C1 原样并入 `/metrics` 与 stats 回复（以 `_total` 结尾为 counter，`_seconds` 的 `_bucket/_sum/_count` 归入直方图，其余为 gauge）。

## daemon（C1 本地面 / C2 网络面）

| 名字 | 类型 | 标签 | 含义 | 归属 |
|---|---|---|---|---|
| `kvpool_daemon_info` | gauge | `version`, `epoch`, `schema` | 恒为 1 | C1 |
| `kvpool_daemon_host_slots` | gauge | `class`, `numa` | host 槽位容量 | C1 |
| `kvpool_daemon_host_used_slots` | gauge | `class`, `numa` | 已用 host 槽位 | C1 |
| `kvpool_daemon_host_filling_slots` | gauge | `class` | 填充中的 host 槽位 | C1 |
| `kvpool_daemon_host_pinned_slots` | gauge | `class` | 被 lease pin 的 host 槽位 | C1 |
| `kvpool_daemon_host_protected_slots` | gauge | `class` | SLRU protected 段 | C1 |
| `kvpool_daemon_disk_slots` | gauge | `class`, `dev` | 磁盘槽位容量 | C1 |
| `kvpool_daemon_disk_used_slots` | gauge | `class`, `dev` | 已用磁盘槽位（读 `ClassStats.disks`；离线设备为 0） | C1 |
| `kvpool_daemon_disk_device_up` | gauge | `dev` | 设备在线（0/1） | C1 |
| `kvpool_daemon_disk_io_errors_total` | counter | `dev`, `op`(`read`/`write`) | I/O 错误 | C1 |
| `kvpool_daemon_blocks_held` | gauge | | 被持有的块 | C1 |
| `kvpool_daemon_evictions_total` | counter | `class`, `tier`(`host`/`disk`), `kind`(`copy`/`last_copy`) | 驱逐的副本（`copy`：块仍有另一副本；`last_copy`：块不再被持有） | C1（读 `ClassStats.evicted_host/evicted_disk`） |
| `kvpool_daemon_subtree_reclaimed_total` | counter | | 随损坏或丢失的块一起回收的后代块 | C1（读 `IndexStats.subtree_reclaimed`） |
| `kvpool_daemon_retired_slots` | gauge | `class` | 因 RDMA release 失败退役、永不再分配的 host 槽位（`retired_slots`，计入 `host_used_slots`） | C1（读 `ClassStats.retired_slots`） |
| `kvpool_daemon_quarantined_slots` | gauge | `class` | 未提交即被放弃（reservation TTL 到期、会话关闭）而在隔离期内的 host 槽位：worker 的 D2H 可能仍在写，经 `--quarantine-ms`（默认 30 s）后才回收（`quarantined_slots`，计入 `host_used_slots`） | C1（读 `ClassStats.quarantined_slots`） |
| `kvpool_daemon_writeback_candidates_total` | counter | | 提供给准入的候选 | C1 |
| `kvpool_daemon_writeback_admitted_total` | counter | `reason`(`hit`/`chain`/`pressure`) | 写回准入（准入率 = admitted / candidates） | C1 |
| `kvpool_daemon_writeback_blocks_total` | counter | `result`(`ok`/`error`) | 写回完成 | C1 |
| `kvpool_daemon_writeback_bytes_total` | counter | | 写回字节 | C1 |
| `kvpool_daemon_writeback_backlog` | gauge | | 无磁盘副本的 host-ready 块 | C1 |
| `kvpool_daemon_promotions_total` | counter | `result`(`ok`/`error`/`rejected`) | 提升次数（rejected = 准入拒绝） | C1 |
| `kvpool_daemon_promotion_seconds` | histogram | | 单次提升延迟 | C1 |
| `kvpool_daemon_promote_bytes_total` | counter | | 提升字节 | C1 |
| `kvpool_daemon_fills_total` | counter | `origin`(`query`/`gather`), `result`(`ok`/`failed`/`rejected`) | 远端填充 | C2 |
| `kvpool_daemon_rdma_pull_bytes_total` | counter | `peer` | 本节点从 peer 读到的字节 | C2 |
| `kvpool_daemon_rdma_pull_seconds` | histogram | `peer` | 一次 pull（acquire→release）延迟 | C2 |
| `kvpool_daemon_rdma_granted_bytes_total` | counter | | 授予 peer 读取的字节（源端） | C2 |
| `kvpool_daemon_rdma_read_bytes_total` | counter | | peer 回执的实际读取字节（源端，B11） | C2 |
| `kvpool_daemon_rdma_pull_failures_total` | counter | `scope`(`key`/`run`/`rail`/`peer`) | 按粒度的失败（B2） | C2 |
| `kvpool_daemon_rail_up` | gauge | `index`, `rail` | rail 在线（0/1）；`index` 为配置中的 rail 序号（同一设备可配多条 rail）；启动时打不开或注册失败的 rail 为 0（daemon 以其余 rail 启动，全部失败才退出） | C2 |
| `kvpool_daemon_rails_up` | gauge | | 在线 rail 数（`NodeStats.rails_up`） | C1（读 `RemotePlane::net_stats`） |
| `kvpool_daemon_peer_up` | gauge | `peer` | peer 可用（0/1） | C2 |
| `kvpool_daemon_peers_up` | gauge | | 可用 peer 数 | C1（读 `RemotePlane::net_stats`） |
| `kvpool_daemon_peer_read_leases` | gauge | | 本节点作为源端授予 peer、尚未释放的读 lease | C2 |
| `kvpool_daemon_peer_backoff_seconds` | gauge | `peer` | 当前退避 | C2 |
| `kvpool_daemon_shard_lock_wait_seconds_total` | counter | | 分片锁等待总时间 | C1（读 `IndexStats.lock_wait_ns`） |
| `kvpool_daemon_dir_snapshot_lock_seconds` | histogram | | 单分片快照持锁时间 | C2 |
| `kvpool_daemon_leases` | gauge | | 存活 lease | C1 |
| `kvpool_daemon_lease_expired_total` | counter | | TTL 到期回收的 lease | C1 |
| `kvpool_daemon_query_busy_total` | counter | | 回答带 `busy_retry_ms` 的 prefetch query（填充因预算满被拒，contract §4.4） | C1 |
| `kvpool_daemon_reservations` | gauge | | 存活 reservation | C1 |
| `kvpool_daemon_reservation_expired_total` | counter | | 到期的 reservation | C1 |
| `kvpool_daemon_soft_pins` | gauge | | soft pin 的块 | C1 |
| `kvpool_daemon_sessions` | gauge | `role` | 连接数 | C1 |
| `kvpool_daemon_requests_total` | counter | `op` | 请求/批内 op 数 | C1 |
| `kvpool_daemon_op_errors_total` | counter | `op`, `code` | op 错误（`code` 为 `WireError` 名） | C1 |
| `kvpool_daemon_batch_seconds` | histogram | | 一个 batch 的服务端处理时间 | C1 |
| `kvpool_daemon_events_sent_total` | counter | `event` | 会话事件 | C1 |
| `kvpool_daemon_replicas` | gauge | `state`(`attached`/`detached`) | 注册的副本 | C1 |
| `kvpool_daemon_dir_flips_total` | counter | | 持有翻转（B15） | C2 |
| `kvpool_daemon_dir_subscribers` | gauge | | 订阅者 | C2 |
| `kvpool_daemon_dir_resets_total` | counter | `reason`(`backlog`/`requested`/`overflow`) | 分片重置（发布方） | C2 |
| `kvpool_daemon_dir_resyncs_total` | counter | `peer` | 本节点作为订阅方的分片重同步 | C2 |
| `kvpool_daemon_directory_entries` | gauge | | peer 目录条目 | C2 |
| `kvpool_daemon_peer_promoting_blocks_total` | counter | | 源端：peer 读 lease 之后正在提升/填充、报告为 `promoting` 的块（远端仅磁盘块先提升再拉取） | C2（提升由 C1 执行，计入 `kvpool_daemon_promotions_total`） |
| `kvpool_daemon_rdma_pull_reacquires_total` | counter | | 拉取方：因源端报告 `promoting` 而再次 `peer_acquire` 的轮次 | C2 |

## SDK 会话与 router 客户端（E）

| 名字 | 类型 | 标签 | 含义 |
|---|---|---|---|
| `kvpool_sdk_rpc_seconds` | histogram | `op` | 同步调用延迟（含排队的延迟 op） |
| `kvpool_sdk_round_trips_total` | counter | | 往返次数（验收：每步 ≤ 1） |
| `kvpool_sdk_timeouts_total` | counter | `op` | 截止时间到期 |
| `kvpool_sdk_busy_total` | counter | `op` | Busy（含本地退避期内的调用；`op="query"` 也计 daemon 报告的 `busy_retry_ms` 与因此不发送的 query） |
| `kvpool_sdk_query_cuts_total` | counter | | 在填充预算退避期内截断在被拒 key 之前（或因此不发送）的 prefetch query |
| `kvpool_sdk_overloaded_total` | counter | `op` | Overloaded |
| `kvpool_sdk_skipped_queries_total` | counter | | 因 `min_useful_hit_tokens` 跳过 |
| `kvpool_sdk_query_blocks_total` | counter | `result`(`ready`/`pending`/`absent`) | 查询块数 |
| `kvpool_sdk_session_state` | gauge | `state`(`connecting`/`connected`/`detached`/`closed`) | 当前状态（one-hot） |
| `kvpool_sdk_epoch` | gauge | | 当前 pool epoch |
| `kvpool_sdk_reconnects_total` | counter | | 重连次数 |
| `kvpool_sdk_deferred_ops_total` | counter | `op` | 延迟 op |
| `kvpool_sdk_leases` | gauge | | 本地存活 lease |
| `kvpool_sdk_leases_lost_total` | counter | `reason` | 非释放结束的 lease |
| `kvpool_sdk_reservations` | gauge | | 本地存活 reservation |
| `kvpool_sdk_late_grants_total` | counter | `kind`(`lease`/`reservation`) | 超时后才到达的授予（lease 自动释放，reservation 丢弃） |
| `kvpool_sdk_dropped_ops_total` | counter | | 连接断开时丢弃的排队延迟 op（含断开时已取出待发的） |
| `kvpool_sdk_wakeups_dropped_total` | counter | | 超过 `SessionConfig.max_wakeups` 而被丢弃的 `LeaseUpdated`/`QueryReady` wakeup（以一个 `StateChanged` 代替） |
| `kvpool_sdk_deferred_errors_total` | counter | `op` | 延迟 op 的错误回复，含单个 op 超过帧上限而无法发送 |
| `kvpool_sdk_route_seconds` | histogram | | `route` 延迟（不含 hold） |
| `kvpool_sdk_route_hold_seconds` | histogram | | 被 hold 的时长 |
| `kvpool_sdk_route_fallback_total` | counter | `reason`(`timeout`/`unreachable`/`rejected`/`no_router`) | 回退放置 |
| `kvpool_sdk_router_failovers_total` | counter | | 端点切换 |
| `kvpool_sdk_router_active_endpoint` | gauge | | 当前端点下标（无可用为 -1） |

## 传输引擎（B 产生，E 暴露）

| 名字 | 类型 | 标签 | 含义 |
|---|---|---|---|
| `kvpool_transfer_bytes_total` | counter | `dir`(`h2d`/`d2h`) | 传输字节 |
| `kvpool_transfer_jobs_total` | counter | `dir` | 完成的 job（load/stage 计 `h2d`，store 计 `d2h`；scatter 为设备内拷贝，见 `kvpool_transfer_job_seconds{kind}`） |
| `kvpool_transfer_busy_seconds_total` | counter | `dir` | 有 job 在途的时间（有效带宽 = bytes / busy） |
| `kvpool_transfer_bandwidth_bytes_per_second` | histogram | `dir` | 每个 job 的有效带宽 |
| `kvpool_transfer_job_seconds` | histogram | `kind`(`load`/`store`/`stage`/`scatter`) | job 延迟 |
| `kvpool_transfer_jobs_failed_total` | counter | `kind`, `reason`(`epoch`/`cuda`/`invalid`/`shutdown`) | 失败 job |
| `kvpool_transfer_staging_bytes` | gauge | | pinned staging 容量 |
| `kvpool_transfer_staging_in_use_bytes` | gauge | | pinned staging 占用 |
| `kvpool_transfer_gpu_staging_in_use_bytes` | gauge | | 设备 staging（含 gather 区）占用 |
| `kvpool_transfer_staging_exhausted_total` | counter | | `StagingExhausted` 次数 |
| `kvpool_transfer_inflight_jobs` | gauge | | 在途 job |
| `kvpool_transfer_zero_copy` | gauge | | 是否走零拷贝路径（0/1） |
| `kvpool_transfer_prefault_bytes_total` | counter | | 后台写预触已处理的池字节（累计所有视图） |
| `kvpool_transfer_prefault_view_bytes` | gauge | | 当前池视图的映射字节 |
| `kvpool_transfer_prefault_pending_bytes` | gauge | | 当前视图尚未写预触的字节（关闭或放弃时为 0） |
| `kvpool_transfer_prefault_complete` | gauge | | 当前视图写预触已完成（0/1） |
| `kvpool_transfer_prefault_method` | gauge | `method`(`off`/`pending`/`madvise`/`touch`/`failed`) | 当前写预触方式（取值为 1 的一项） |

## router（D）

| 名字 | 类型 | 标签 | 含义 |
|---|---|---|---|
| `kvpool_router_info` | gauge | `version`, `role`(`primary`/`standby`) | 恒为 1 |
| `kvpool_router_active` | gauge | | 是否 active（§contract 4.9） |
| `kvpool_router_route_seconds` | histogram | | route 处理延迟（不含 hold，验收 p99 < 1 ms） |
| `kvpool_router_routes_total` | counter | `result`(`routed`/`held`/`error`), `cacheable` | route 数 |
| `kvpool_router_prompt_tokens_total` | counter | | 路由的 prompt token |
| `kvpool_router_cached_tokens_total` | counter | `tier`(`gpu`/`host`/`disk`/`remote`) | 各层命中 token |
| `kvpool_router_inflight` | gauge | | 在途请求 |
| `kvpool_router_held` | gauge | | 被 hold 的请求 |
| `kvpool_router_hold_seconds` | histogram | | hold 时长 |
| `kvpool_router_hold_expired_total` | counter | | hold 截止到期 |
| `kvpool_router_hold_released_total` | counter | | 等待的块出现（前驱首 token 或目录发布）而释放并放置的 hold |
| `kvpool_router_hold_cancelled_total` | counter | | 对 hold 中请求的 `finished` 或连接关闭结束的 hold（route 流以 `error{gone}` 结束） |
| `kvpool_router_bookings_dropped_total` | counter | | 放置后副本的负载上报一直未出现该请求、对账时不再计入负载的预约 |
| `kvpool_router_implicit_starts_total` | counter | | 未收到 `started`、由负载上报推断已进入 decode 的请求 |
| `kvpool_router_gathers_total` | counter | `result`(`ok`/`error`) | gather 请求 |
| `kvpool_router_gather_blocks_total` | counter | `kind`(`promote`/`pull`) | gather 块数 |
| `kvpool_router_calibrated_bandwidth_bytes_per_second` | gauge | `node`, `path`(`h2d`/`disk`/`rdma`) | 校准后的带宽 |
| `kvpool_router_calibrated_prefill_tokens_per_second` | gauge | `replica` | 校准后的 prefill 速率 |
| `kvpool_router_estimated_ttft_seconds` | gauge | `replica` | 最近一次对该副本的预估 TTFT |
| `kvpool_router_ttft_error_seconds` | histogram | | 实际 TTFT − 预估 TTFT（`started` 到达时） |
| `kvpool_router_replica_state` | gauge | `replica`, `state`(`attached`/`detached`) | 副本状态（one-hot） |
| `kvpool_router_replica_generation` | gauge | `replica` | 当前代次 |
| `kvpool_router_replica_reregistrations_total` | counter | | 同名重新注册（B1） |
| `kvpool_router_gpu_view_mode` | gauge | `replica`, `mode`(`events`/`speculative`) | GPU 视图来源（one-hot） |
| `kvpool_router_gpu_event_gaps_total` | counter | `replica` | GPU 事件序号缺口 |
| `kvpool_router_gpu_view_error_tokens` | histogram | | 预估 GPU 命中 − 实际复用（由 `replica_load` 对账） |
| `kvpool_router_directory_entries` | gauge | `node` | 目录条目 |
| `kvpool_router_dir_resyncs_total` | counter | `node` | 分片重同步 |
| `kvpool_router_dir_resets_total` | counter | `node`, `reason`(`backlog`/`requested`/`overflow`) | 收到的 `dir_reset` |
| `kvpool_router_gpu_resync_requests_total` | counter | | 发出的 `gpu_resync`（GPU 事件缺口） |
| `kvpool_router_gpu_visibility_blocks_total` | counter | | `finished{completed}` 时新登记进所选副本 GPU 视图的推测条目（可见性窗口，`--gpu-visibility-ms`；已在视图中的不计） |
| `kvpool_router_daemon_connected` | gauge | `node` | daemon 订阅在线 |

## Dynamo frontend 插件（G）

`Placer.stats()` 的扁平 `series → value`（与 SDK 相同的键格式），同时含 `RouterClient` 的 `kvpool_sdk_route_*`、`kvpool_sdk_router_*`。

| 名字 | 类型 | 标签 | 含义 |
|---|---|---|---|
| `kvpool_dynamo_placements_total` | counter | `source`(`router`/`fallback`/`local`) | 放置数 |
| `kvpool_dynamo_route_misses_total` | counter | `reason`(`unknown_replica`/`unreachable_replica`) | router 选中但本 frontend 不能用 |
| `kvpool_dynamo_uncacheable_total` | counter | `reason`(`media_without_hash`/`media_without_schema`/`no_tokens`/`caller`) | 按 `cacheable=False` 发出 |
| `kvpool_dynamo_reuse_compared_total` | counter | | 有 worker 实际值可比的 router 决定数 |
| `kvpool_dynamo_cached_tokens_total` | counter | `source`(`router`/`worker`) | 上述请求的预估与实际复用 token |
| `kvpool_dynamo_cached_tokens_error_total` | counter | `direction`(`over`/`under`) | 预估多于/少于实际的 token |
| `kvpool_dynamo_inflight` | gauge | | 已放置未结束 |
| `kvpool_dynamo_directory_replicas` | gauge | | 已学到的副本数（`LearnedDirectory`） |

## 采样 trace

替代 v1 每次 pull 一条 INFO 日志的做法。tracing target `kvpool::trace`，每条记录的消息是一个 JSON 对象，默认采样率 1%（`--trace-sample`，0 关闭；daemon 的采样记录不受 `KVPOOL_LOG` 级别影响），按请求记录：

| 字段 | 来源 |
|---|---|
| `id`、`schema`、`prompt_tokens`、`cacheable` | router |
| `candidates: [{replica, est_ttft_ms, queue_ms, transfer_ms, prefill_ms}]`、`chosen`、`held_ms` | router |
| `cached: {gpu, host, disk, remote}` | router |
| `gather: {promote_blocks, pull_blocks, sources}` | router |
| `transfer: {h2d_bytes, h2d_ms, rdma_bytes, rdma_ms}` | daemon / 引擎（按 `id` 关联，各自以同一 target 输出） |
| `actual_ttft_ms` | router（`started` 时） |

daemon 的 pull 也按采样率输出 `kvpool::trace` 记录（`event: "pull"`，`node`、`peer`、`origin`、`blocks`、`ok`、`rdma_bytes`、`acquire_ms`/`rdma_ms`/`release_ms` 分段耗时），磁盘提升同样（`event: "promote"`，`node`、`dev`、`blocks`、`ok`、`ms`），其余情况只更新指标。
