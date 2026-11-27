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
