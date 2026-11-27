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
- [ ] 被遗弃的遥测 watcher 回收太慢（目前要 30 s）

## B3 需要在真实硬件上验证
- [ ] mlx5 8 rail 跨节点吞吐；640 GiB 池每 rail 的注册耗时；每次 pull 的 `create_xfer_req` 开销；拔掉网卡时的 rail 隔离；release 失败路径；`UCX_IB_GID_INDEX` 设置；运行时的 `NIXL_PLUGIN_DIR`
- [ ] 1 TB 级池不注册 fixed buffer、走普通 O_DIRECT 时的磁盘吞吐
