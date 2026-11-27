# v2 集成待办（集成者维护）

## 契约扩展（A 合入后由集成者统一改，再分发给相关包）
- [x] BlockIndex：`publish` 返回 `PublishOutcome {published, waiters}`，C1 据此推送 `lease_update`（7c37e00 core + conformance，35abf8f C1）
- [x] BlockIndex：槽位退役。RDMA release 失败时，填充以失败结束、立即通知等待者，槽位永不回收（C2 问题 6）——`retire_fill(key, now)`，`ClassStats.retired_slots`（7c37e00；C2 隔离路径改用它：35abf8f）
- [x] BlockIndex：设备上下线 `set_device_online(dev, bool)`，下线设备不再参与磁盘分配和写回（C1 问题 2）——签名 `set_device_online(class, dev, online, now) -> Result<usize>`，副本按损坏丢弃（7c37e00；C1 设备故障路径改用它、去掉写回失败退避：35abf8f）
- [x] ClassStats：增加按设备的用量和按 tier 的驱逐计数（C1 问题 3）——`disks`、`evicted_host/evicted_disk`（7c37e00；指标 35abf8f）
- [x] CRC 统一：core `header.rs` 导出唯一的 crc32c 数据 CRC 函数，C1 的 `slot.rs` 改为调用它（C1 问题 1，A 正在改 header）（35abf8f）
- [x] ReferenceIndex 修正（reserve 覆盖被 pin 的死条目、写回中磁盘副本被丢弃时 pin 泄漏）与 `take_flips(max=0)` 安全语义，conformance 加用例（7c37e00）
- [x] metrics.md：补 `kvpool_daemon_peer_read_leases`（C2）、`kvpool_daemon_rails_up`、`kvpool_daemon_peers_up`（C1）；规定标签顺序（按字母序）（abd4574；stats 键排序 35abf8f）
- [x] contract：`subscriber_backlog` 按连接计；心跳 seq 的含义是"已发给该订阅者的 seq"；rail 后端按名字约定选择（C2 问题 2、3、5）（abd4574；proto 文档注释 35abf8f）
- [x] RemotePlane 增加指标接口，或在契约里写明以 `start_plane` 为准（C2 问题 4）；`/metrics` 增加按 peer/rail 打标签的指标出口（C1）——以 `start_plane` + `NetPlane::metrics()` 为准，写入 iface 文档与契约（35abf8f、abd4574）

## 合并动作
- [x] node：`default_index` 换成 A 的实现，去掉普通依赖上的 `reference` feature（35abf8f）
- [x] node：用 `start_plane` 接入 C2，跑通二进制端到端（35abf8f；多进程测试 `crates/kvpool-node/tests/daemons.rs`：567c34a）
- [x] 删除 `crates/kvpool-node/v1-ref/bin/kvpool-bench.rs`（B 的 h2d/d2h 已移走后）（567c34a，`v1-ref/` 随之删除）

## 遗留实现（B2/I 或补派）
- [x] daemon 处理 SIGTERM，优雅退出（35abf8f；端到端测试以 SIGTERM 停止并校验）
- [x] `--trace-sample` 采样 trace（C1、C2）（35abf8f）
- [x] 被遗弃的遥测 watcher 回收太慢（目前要 30 s）——`watch()` 返回带存活句柄的 `TelemetryWatch`，丢弃后在下一次广播/watch 时立即回收（ecb1f8b）

## B3 需要在真实硬件上验证
- [ ] mlx5 8 rail 跨节点吞吐；640 GiB 池每 rail 的注册耗时；每次 pull 的 `create_xfer_req` 开销；拔掉网卡时的 rail 隔离；release 失败路径；`UCX_IB_GID_INDEX` 设置；运行时的 `NIXL_PLUGIN_DIR`
- [ ] 1 TB 级池不注册 fixed buffer、走普通 O_DIRECT 时的磁盘吞吐

## 来自 B（kvpool-cuda，dadf322）
- [x] 契约：`StageRequest`/`ScatterRequest` 增加 priority 字段，让步内的分片加载也能走 Expedited（C `int expedited`、Python `expedited=`、`load_sharded` 默认 Expedited；实测排在 1.78 GiB 普通 load 之后时 p50 58 ms → 0.6 ms）（2a0aefb）
- [ ] F 适配：设备 gather 区受 `gpu_staging_bytes`（默认 256 MiB，gather 区可用约 192 MiB，约 100k token）限制。超长前缀的 stage/scatter 由适配层按 gather 容量分段执行，或调大 `gpu_staging_mib`；按模型最大上下文给出默认值——**归 F**（引擎在超出时返回 `InvalidArgument`，契约 §6 已写明）
- [x] E/SDK：worker 映射池时用 MAP_POPULATE（默认开，`map_populate`/`no_map_populate` 可关）；首轮 h2d 24.7 → 31.2 GB/s。5.10 内核下首次 store 仍有写缺页（9.4 vs 53 GB/s），需 `MADV_POPULATE_WRITE`（≥5.14）或 daemon `--prefault-host`（2a0aefb）
- [x] router 先验：host→GPU 的 0.9 ms/ktok 更新为 0.06 ms/ktok（31 GB/s），在线校准会覆盖它（75933b7）
- [ ] decode 干扰：持续满速传输时会变慢 3–7%。B3 要在部署负载下实测；需要的话给引擎加带宽上限或占空比旋钮——**归 B3**
- [ ] 小 store 的时延在 0.15–0.5 ms 间抖动，原因未查明（异步执行，影响较小）——**归 B3**
- [ ] TP4 分片加载未实测（只有 2 卡）——**归 B3**（4 卡 pod）

## 来自 E（kvpool-sdk/py，55a512b）
- [x] `kvpool.h` 补 `KVPOOL_WAKEUP_GPU_RESYNC_REQUESTED = 5`（2a0aefb）
- [x] `.pyi` 补 `GpuEvent.snapshot(group, keys)` 和 `RouterClient.stats()`（PyO3 已实现，补 stub 与测试）（2a0aefb）
- [x] 修正 `router.rs` 里 route 的注释：未知 schema 的 token 输入交给 router 计算（75933b7）
- [x] C 配置结构：`kvpool_engine_config_t` 加 `device`/`cpus`/`n_cpus`；`kvpool_router_config_t` 加 `probe_interval_ms`；注释写明 `reserve` 的 parents 必须非 NULL（2a0aefb）
- [x] contract：断开会话即释放全部 pin，SDK 在断开时把 lease 标为 lost(Gone)（§5.1；SDK 已如此实现，补测试）（R2 文档提交、2a0aefb）
- [x] B 的 `EngineStats` 补字段：失败的 kind/reason、job 延迟与带宽直方图、`staging_exhausted` 计数；`EngineStats::metrics()` 导出 metrics.md 全部 `kvpool_transfer_*`（2a0aefb）
- [x] metrics.md 补：`kvpool_sdk_reservations`、`kvpool_sdk_late_grants_total{kind}`、`kvpool_sdk_dropped_ops_total`、`kvpool_sdk_deferred_errors_total{op}`、`kvpool_transfer_jobs_total{dir}`（R2 文档提交）
- [x] C1：scheduler 会话的 hello 回复带 `pool`（已满足，已有测试）；`release(from=0)` 对过期/不存在的 lease 回 `ok`（ecb1f8b）
- [x] GPU pod 上跑：`cargo test -p kvpool-sdk --features cuda -- --ignored`；`KVPOOL_CUDA_TESTS=1` 跑 `python/tests/test_engine.py`（全部通过）

## 来自 D（kvpool-router，bb6a21e）
- [x] **裁定：远端只在磁盘上的块，采用"源端先提升、再拉取"**（ecb1f8b、75933b7；多进程冒烟 8450dbf）
  - `PeerGrant` 增加 `promoting: u32` 和 `retry_after_ms: u32`；源端经 `LocalPool::promote_for_peer` 对前导的仅磁盘 key 以 DAEMON 身份 `begin_promotions`
  - 拉取方在填充截止时间（`--fill-deadline-ms`，默认 2000）内按 `retry_after_ms` 重试；准入拒绝/提升失败为块级失败，不退避 peer
  - router 按"可拉取，代价加上远端提升时间（源端 promote 带宽校准）"计价
- [x] contract：`gpu_events` 每个 generation 的 seq 从 1 开始，第一帧必须带 snapshot（R2 文档提交）
- [x] contract：对仍在 hold 的请求发 `finished` 时，router 用最终的 `error{gone}` 结束该 route 流；`RouterClient` 修正为把 finished 发到该 route 的端点并让 `route` 返回 `Gone`（原先 finished 在 hold 期间不会发出），router+RouterClient 跨包测试（75933b7）
- [x] contract：`cached.disk` 由 router 按 NodeStats 估算，目录不区分 tier（75933b7 实现，R2 文档提交）
- [x] metrics.md 补：`kvpool_router_hold_released_total`、`kvpool_router_hold_cancelled_total`、`kvpool_router_gpu_resync_requests_total`、`kvpool_router_bookings_dropped_total`、`kvpool_router_implicit_starts_total`、`kvpool_router_dir_resets_total{node,reason}`（R2 文档提交）
- [x] C2 核对：heartbeat 带全部 64 个分片的 seq；NodeStats 带 epoch、XferStat、rails_up/total 和 classes（多进程冒烟断言，8450dbf）；gather 的 addr 取 router `--daemons` 的 peer 拼写，可用 `ADDR=PEER_ADDR` 与 `--peers` 对齐（契约 §4.9）；router stats 键的标签改为字母序（75933b7）
- [x] router 先验 `--h2d-ms-per-ktok` 默认值改为 0.06（75933b7）

## B2 汇总（H 5c49148/f6a2de8/89d8029，G 9f8c599 + dynamo 74721b93ab，R2 已合入 v2=ef2ad77）
- [x] 核心通用函数：多模态 extras 规则下沉到核心——`kvpool_core::key::{multimodal_block_extras, multimodal_extra, MultimodalItem}`，SDK 再导出，Python `kvpool.multimodal_block_extras/multimodal_extra`；`kvpool_dynamo.identity.block_extras` 与 `kvpool_vllm.keys/events` 改为调用，保留对拍测试（e99b07c；契约 §11.32）
- [x] metrics.md 补 `kvpool_dynamo_*` 指标与前缀表，并由 `adapters/kvpool-dynamo/tests/test_metrics.py` 双向核对（e99b07c、R3 文档提交）
- [ ] CLI 参数名统一：以 H 的 `--kvpool-router-endpoints` 为准，等 G 重新回报——**归 dynamo-wzq（G）**，本仓库不涉及
- [ ] worker 侧在 dynamo.vllm 里把 `dynamo.instance_id` 合并进 attrs，F 原样透传——**归 dynamo-wzq（G）**；e2e 已覆盖 attrs 透传（`test_a_replica_reregistered_a_hundred_times_is_routed_normally`）
- [ ] frontend → worker 下发 key：envelope 严格校验，需另约定字段（B24 的引擎侧复用，可选）——**归 dynamo-wzq / vllm-wzq**
- [x] 首次 store 写缺页：worker 引擎后台低优先级写预触（`TransferEngine` `prefault_write`，默认开；c126d95）。CPU pod（5.15）上 MAP_POPULATE 后首写已无缺页，5.10 上是否对症**归 B3**用 `kvpool-bench cold-store [--no-prefault]` 实测（看 `minflt` 与 remap 后首个 store 带宽）；daemon `--prefault-host` 仍可用
- [x] H 的偏离：适配层 wheel 装进 release 自带的 python/，不装进共享 .venv。**集成者认可**（无代码改动）
- [ ] H：v1→v2 的 legacy 路径（gdb 注入维护 hook、exec-daemon）上线前必须在隔离 pod 上演练——**归部署（H）/B3**
- [x] H 与 F/G 的约定：schema 文件是唯一权威来源（F 校验，不自行生成）；extra_config 中的 `kvpool_*` 键——已在 `adapters/kvpool-vllm/README.md` 写明，无代码待办
- [ ] 主工作区 `runtime_release` 那一行在合并时会有一处冲突——**归部署项目合并**

## 来自 F（kvpool 6ca6fcc，vllm-wzq 4cc1c34987 基于 c48c7aacaf）
- [x] **正确性**：scheduler 会话断开时 lease 已丢失的块按加载失败处理，交给 vLLM 重算（5ae0aed，已合入）
- [x] LoadReport 的 h2d/d2h 计数器：`TransferCounters` 增加 `h2d_failures/d2h_failures`，Python `LoadReport` 暴露 `h2d_jobs/d2h_jobs/h2d_failures/d2h_failures`，`kvpool_vllm` 经 connector stats 通道填入（e99b07c、23091ed）
- [x] 多模态请求的 GPU 事件上报（5ae0aed，已合入；extras 拆分改用核心 `multimodal_extra`：e99b07c）
- [x] rebase 到 v2 ef2ad77，去掉 getattr 兜底（5ae0aed）
- [ ] 部署（H 的配置）：`kv_load_failure_policy="recompute"`、`sync_load_budget_bytes=0`、daemon `prefault_host: true`、worker 的 `populate` 关闭——**归部署项目**；R3 起 worker 引擎默认后台写预触，`prefault_host` 是否仍需要由 B3 测量决定
- [ ] B3：真实模型冒烟。新基点的 csrc 有改动，需要在 4 卡 pod 上编译 vLLM 扩展——**归 B3**
- [ ] 合并：vllm-wzq 的 kvpool-v2 审查通过后快进合入 wzq——**归 vllm-wzq 集成者**

## R3（e2e 包 I 发现的核心缺陷与收尾）
1. [x] fill 预算部分接纳：`admit_fill` 接纳前导 `min(n, 剩余)` 块，长 run 分段拉完；测试 `net::tests::a_run_longer_than_the_fill_budget_is_pulled_in_parts`、`tests::a_fill_budget_cut_is_reported_busy_and_the_rest_follows`（23091ed）
2. [x] query 与并发填充竞争：落空的 `begin_fills`/`begin_promotions` 后重扫，`HostFilling` 计入 pending 并登记 `watch_query`；`tests::concurrent_queries_of_one_run_both_see_it_pending`、e2e `test_concurrent_queries_of_one_remote_run_all_see_it_pending`（40 轮、两会话同时 query）；e2e 去掉 `wait_gather` 绕行；e2e 暴露的另一处竞争：分片索引 `begin_fills` 两趟之间被占的 key 被 scan 报为不存在，现报 `HostFilling`（`sharded::tests::a_fill_lost_to_a_concurrent_caller_scans_as_filling`），`start_pull` 不再放弃断点后的填充（23091ed、ddaa030、8401bca）
3. [x] 带 notify 的 lease 过期一律推 `lease_lost{expired}`；e2e `test_an_expired_ready_lease_raises_lease_lost` 去掉 xfail（23091ed）
4. [x] Busy 裁定：`PrefixState.busy_retry_ms`，SDK 退避截断（`kvpool_sdk_query_cuts_total`），契约 §2.4/§4.4/§5.1，proto/SDK/e2e 测试（23091ed）
5. [x] router 可见性窗口 `--gpu-visibility-ms`（默认 2000）；e2e 去掉 50 ms think time，新增 `test_back_to_back_turns_stick_to_the_replica_holding_the_history`；跨节点轮次改为等目录同步（`workload.wait_directory`，条件等待而非 sleep）；router 另把早于 `started/finished` 到达的负载上报中该请求的条目去掉（`a_report_older_than_a_requests_start_or_end_does_not_queue_it_again`），否则无 think time 的下一轮被排在自己前一轮之后（189b3c6、d8114ff）
6. [x] 多模态 extras 规则下沉（见 B2 汇总，e99b07c）
7. [x] `.pyi`/PyO3：`LoadReport` 计数器、`Reservation.present/full`（`hicache_kvpool.py` 去掉多余 query）、`Prefix.busy_retry_ms`（e99b07c）
8. [x] metrics.md 补 `kvpool_dynamo_*` 与前缀表；注册表核对测试：`tests/e2e/test_metrics_registry.py`（daemon/router 双向，SDK 会话与 router 客户端单向——序列首次发生才出现）、`kvpool-cuda` `metrics_match_the_registry`、`adapters/kvpool-dynamo/tests/test_metrics.py`
9. [x] TransferEngine 后台写预触（c126d95）；GPU 实测**归 B3**（见上）
10. [x] 全量检查：版本均为 2.0.0（`check-deps.sh` 新增版本一致性检查）；`check-deps.sh` 覆盖适配层规则（核心不得引用后端与适配层，适配层不在 cargo workspace、依赖 `kvpool==2.0.0`）；v1 代码文件已无残留（`docs/{architecture,deployment,frontend,kvpool-node,router,vllm-integration}.md` 为 v1 文档，按契约 §1.1 **归 B4/L** 重写）；`cargo clippy --workspace --all-targets` 无告警

## 来自 J-rdma（真实硬件验证）
- [x] 拉取后数据 CRC 并行校验：各 rail 请求完成即在工作线程并行校验（每块完整 crc32c，fail-closed 不变）；1024×128 KiB 实测 serial 13.6 ms（9.8 GB/s）→ 并行 2.0 ms（66.8 GB/s）（`net::tests::crc_of_a_pull_serial_vs_parallel`，`--ignored --release`；23091ed）
- [x] 单条 rail 初始化/注册失败降级启动（`rail_up=0` + 告警），全部失败才退出；`net::tests::a_rail_that_does_not_come_up_is_down_and_the_others_serve`（23091ed）
- [x] 条带改为每 rail 连续区间，release 失败只截断该段及其后；`a_release_failure_retires_its_slots_and_downs_the_rail` 断言前缀（23091ed）
- [x] rail 请求超时按排队字节/实测带宽 ×4 + 10 ms（下限 50 ms，上限 lease/2；对该 peer 首次成功前只受 lease 约束，避开 UCX 建连）；`a_timed_out_rail_does_not_fail_the_pull` 断言 < 600 ms（原 1.5 s）（23091ed、13b3001）
- [x] `rail_up` 加 `index` 标签（metrics.md 已更新）；`rails_with_the_same_device_have_distinct_series`（23091ed）
- [x] SIGTERM 关闭顺序：已是先停 accept 并关闭全部连接（含 peer 会话与其读 lease）→ drain → 关 rail → 进程退出时才解除池映射，无需调整；SIGKILL 时内核先释放内存的行为不可由 daemon 改变——拉取方对“连接在但无响应”的 peer 仍靠控制连接 I/O 超时（5 s）判定，若需更快**归 B3** 评估
- [ ] 真实 RoCE 复测（8 rail 吞吐、超时参数、单 rail 拔线）——**归 B3**

## R4（审查员 K1 对 v2 2e831da 的正确性审查）
严重（K1 复现 crate 的 5 个测试原先全部失败，已移植为 conformance，参考实现与分片实现都受约束）：
1. [x] doom 子树时不再释放仍在写入的槽位：填充中的条目被回收后保留到填充方报告（reservation commit/放弃、`finish_fill`/`retire_fill`）；conformance `doomed_fills_keep_their_slots_until_the_filler_reports`（749a95b）
2. [x] 每个 daemon 填充独立令牌，完成调用按交出的 `SlotRef` 识别：`finish_fill(key, slot, parent, ok, now)`、`retire_fill(key, slot, now)`；`late_fill_completions_never_settle_a_newer_fill`（749a95b；契约 §3.1、§11.36）
3. [x] revive 时上一生命周期的在途填充/提升/写回成为陈旧操作，完成时只结束自己：`finish_promotion(&Promotion, ..)`、`finish_writeback(&WriteBack, ..)`，写回进行中不再提供候选；`write_backs_overtaken_by_a_new_life_settle_only_themselves`、`promotions_overtaken_by_a_new_life_settle_only_themselves`、`a_block_stays_while_an_earlier_filler_owns_a_slot`；proptest 增加跨操作在途的提升/写回（749a95b、8bb1d29）
4. [x] `after_stream`：Rust `Option<u64>`、C `KVPOOL_NO_STREAM`、Python `None`，0 为 legacy 流；GPU 测试 `gpu_after_legacy_stream`（2 卡 pod 通过，恢复旧语义即失败）（baf1995；契约 §6、§11.39）
5. [x] 隔离区：reservation TTL 到期与会话关闭的槽位隔离 `--quarantine-ms`（默认 30 s），`close_session(holder, now)`，`ClassStats.quarantined_slots`、`kvpool_daemon_quarantined_slots`；`abandoned_reservations_are_quarantined`（749a95b；契约 §2.6、§3.1、§4.4、§11.37）

中：
6. [x] CUDA 发射路径入队后的错误使引擎 broken，staging 不再交给新工作；`fake_queued_issue_error_breaks_the_engine`（baf1995）
7. [x] host 池 populate 用字节自比较交换（不改值的原子写），服务期间并发写不丢；`hostpool::tests::populating_while_workers_store_keeps_their_bytes`（36def36）
8. [x] SDK 重连时注册暂时失败按重连重试，只有 spec 被拒才放弃（f4a43c2；契约 §5.1）
9. [x] router 同名副本跨节点按 (node, generation)、attached 优先、新注册取代旧节点 detached 注册（1380ec0；契约 §8）
10. [x] RouterClient 锁外单飞建连，各调用按自身截止时间；PyO3 `started`/`finished` 释放 GIL（f4a43c2、baf1995；契约 §5.2）

轻：
11. [x] pull worker 不再在 `retry_after_ms` 期间 sleep：作业搁置，到期由空闲 worker 续做（36def36）
12. [x] acquire 前缀之外的命中不再触发 protected 段降级（`enforce_protected` 只对计入前缀的命中执行）（749a95b）
13. [x] `kvpool_engine_wait` 与 `poll` 并发时每个结果恰好报告一次；`wait_and_poll_report_each_result_once`（baf1995）
14. [x] remap 在持 view 锁时排队 `Msg::Remap`，看到新视图的提交不会被拒；GPU 测试 `gpu_remap_race`（只验证新行为，旧代码上窗口太窄未复现）（baf1995）
15. [x] 快照应用缓冲 delta 时出现缺口立即 resync（1380ec0；契约 §4.6）
16. [x] 延迟 op 超帧上限时按序分帧（f4a43c2；契约 §5.1）
17. [x] wakeup 合并同类、上限 `SessionConfig.max_wakeups`（4096），溢出以 `StateChanged` 兜底并计 `kvpool_sdk_wakeups_dropped_total`（f4a43c2）
18. [x] io_uring `submit_and_wait` 出错不再 `abort`：`IoError::Stuck`、设备下线，该批提升的 host 槽位经 `retire_fill` 退役（`retire_fill` 扩展到提升），启动扫描泄漏其缓冲；`tests::promotions_a_broken_ring_lost_retire_their_slots`、conformance `stuck_promotions_retire_their_host_slots`（36def36；契约 §7、§11.38）

适配层需要配合（R4 未改适配层）：
- [ ] `adapters/kvpool-vllm/tests/test_worker.py` 的引擎替身 load/store/stage/scatter 的 `after_stream: int = 0` 改为 `int | None = None`（与 `_native.pyi` 一致）——**归 F/K2 结论处理**；`worker.py` 传 `current_stream().cuda_stream` 无需改，0 现在正确依赖 legacy 流
- [ ] 可选：C ABI / PyO3 暴露 `SessionConfig.max_wakeups`（默认值已够用）

## R6（J-model 真实模型验证的发现）
1. [x] lookup / `prepare_load` O(n²)：lease 状态每步每 lease 读一次，load 只取 `slots_range`，`complete_load` 每 lease 判一次 pin；SDK `LeaseSnapshot.slots: Arc<[u32]>`、`LeaseState.slots_range`（契约 §5.1、§11.41–42）
2. [x] 5 ms 截止时间误判未命中：SDK 截止时间按 key 数放大并封顶；适配层超时回 `RETRY`、连续 `kvpool_lookup_retries` 次后才判未命中（§11.41–42）
3. [x] 可观测性：`transfer_time` 为整次传输（§11.45）；`kv_offload` 旧名指标恒 0 的原因是 vLLM 只对 `CPUOffloadingSpec` 更新带 `transfer_type` 的旧名，平铺名正常（vllm-wzq 文档）；`kvpool_vllm` 日志挂在 `vllm.` 前缀下，随 vLLM 的日志配置输出
4. [x] scheduler 侧开销：按请求缓存 key 位置、逐块路径只做字典查找；GPU 命中按段 touch；GPU 事件复用请求已算的 key、整段入表；token 以 int32 字节交给 SDK（§11.46）；`bench/sched_overhead.py`
5. [x] daemon 重启恢复：重连不 populate、旧映射后台分段解除；worker 等待新 epoch（§11.43–44）
6. [ ] SDK 的 Rust `tracing` 日志在 Python 进程中没有订阅者（未接到 Python logging）——可选
