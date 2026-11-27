# kvpool-node：节点 KV 池守护进程

每个节点一个进程，节点上所有副本共享它管理的 host 池与磁盘层。源码：`crates/kvpool-core`（索引、key、槽位头）与 `crates/kvpool-node`（本地面 C1：`node`、`server`、`session`、`hostpool`、`disk`、`writeback`、`promote`、`telemetry`、`metrics`；网络面 C2：`net/`、`dir`、`publish`）。语义的权威定义见 [v2/contract.md](v2/contract.md) §3、§4、§7，指标见 [v2/metrics.md](v2/metrics.md)。

## Schema 与 slot class

- daemon 只认 `--schema` 给出的 Schema JSON（`kvpool_core::Schema`：`name`、`fingerprint`、`block_tokens`、`min_useful_hit_tokens`、`groups`）。每个 `cacheable` 组的 `bytes_per_block` 决定一个 slot class：槽位 = 数据 + 512 B 槽位头（在槽位末尾），按 4 KiB 对齐；同样大小的组共用一个 class。每个 class 有独立的预算与 LRU。
- 会话 hello 时用 `check_compatible` 比对 schema：fingerprint、block_tokens、min_useful_hit_tokens 与全部组必须完全相同（名字可不同），否则 `SchemaMismatch`。
- 本部署：组 8（`full`，116,928 B/块，`replicated` 4 rank），槽位 118,784 B。
- key 规则（`kvpool_core::key`，唯一实现）：`ns = xxh3_64(fp ‖ tenant_salt [‖ "\0lora:" ‖ adapter_id] ‖ "\0kvgroup:" ‖ group)`，`key_i = max(1, xxh3_128(ns ‖ key_{i-1} ‖ tokens_i [‖ extra_i]))`，0 表示无父块。`extra_i` 是可选的每块内容哈希（多模态）。目录与 router 只用低 64 位做定价相关的结构，数据都按槽位头的完整 key 校验。

## host 池

- 每个 class 按 NUMA 分区（`--numa auto` 为全部有内存的节点、权重 1；或 `NODE[:WEIGHT],...`），每个分区若干 memfd 段，映射前 `mbind` 到该节点（`--no-mbind` 关闭），段尺寸封印（seal）。拆成多段是为了并行分配：内核对单个 shmem 文件的缺页插入是串行的。
- 会话 hello 时声明 NUMA；`reserve` 与填充优先分配在请求方的 NUMA，读取允许跨 NUMA。
- `--hugetlb off|auto|2m|1g`（默认 `auto`：有足够空闲大页时用 `MFD_HUGETLB`，否则 4 KiB 页）。传输引擎在 4 KiB 页下也能达到目标带宽，部署使用 `off`。
- 预触：`--prefault-host` 启动即逐页预触整个池；否则在第一个带 `populate` 的 worker hello 时预触。预触对每页做一次字节与自身的原子 compare-exchange，服务期间 worker 并发写入不丢失。
- worker 会话（`want_pool_fds`）在 hello 回复里经 SCM_RIGHTS 收到全部段的 memfd，按 `PoolInfo.classes[].segments[]` 映射。daemon 是唯一的分配者。

## 索引、分配与驱逐

- 64 分片（`BlockKey::shard() = (key >> 122) % 64`），每片一把锁；多 key 操作按分片升序逐片加锁，不跨调用持锁，没有节点级全局锁。分片锁等待计入 `kvpool_daemon_shard_lock_wait_seconds_total`。
- 每个条目：parent、class、host/disk 副本（各自 `Filling|Ready`，带槽位与代次）、pin、soft pin、命中数、子树关系。**持有** = 至少一个 `Ready` 副本；目录事件只在持有状态翻转时产生。
- 驱逐：分配时按需驱逐，`tick` 在超过 `--high-watermark`（0.90）时驱逐到 `--low-watermark`（0.85）。非最后副本可随时丢弃；最后副本只从叶子（没有被持有的子块）按 SLRU 驱逐（probation 先于 protected，第二次命中晋升，protected 上限 `--protected-fraction` 0.8）。损坏或被回收的块连同持有子树一起回收，链中不留空洞。
- 写入方拥有的槽位只由写入方结束：reservation、远端填充、提升、写回在写入方报告之前不回到分配器。未 commit 就被放弃的 reservation（TTL 到期、会话关闭）进入隔离区 `--quarantine-ms`（默认 30 s，须大于引擎 store 的最长时延）后才回收；RDMA release 失败或磁盘 ring 卡死时可能仍被写的槽位**退役**，永不再分配（`kvpool_daemon_retired_slots`）。
- soft pin：`pin_prefix(keys, ttl)` 只延长不缩短，到期解除，没有永久 pin。

## 磁盘层

- `--disk DIR:GIB[:WEIGHT]`（每设备一个，可重复）：目录下每个 class 一个预分配文件 `slots-c<k>.bin` 与描述文件 `slots-c<k>.meta`（格式、schema 指纹、几何）。启动时描述一致的文件扫描槽位头恢复索引（热启动），指纹或几何不符、缺少描述的文件整体重建。恢复块的数据 CRC 在首次提升时校验（`--no-verify-crc` 只校验头）。
- 选择性写回：host-ready 且无磁盘副本的块，满足任一条件才写盘：命中至少 `--writeback-min-hits`（1）次、链深度至少 `--writeback-min-chain-blocks`（8）、class 的 host 占用超过 `--writeback-pressure-watermark`（0.75）后全量写回。批大小 `--writeback-batch`、在途批数 `--writeback-inflight`。
- 提升（磁盘→host）带准入：host 占用低于 `--promote-free-watermark`（0.80）时全部接纳，否则块须近期被请求至少 `--promote-min-frequency`（2）次（衰减的 count-min sketch）；第一个被拒的块截断这一段；在途上限 `--promote-inflight` 块。
- I/O：O_DIRECT + io_uring，每设备 `--io-rings` 个 ring、每 ring `--io-queue-depth` 在途；读优先，连续 `--io-read-burst` 个读后让一次写。host 池不超过 `--fixed-buffer-max-gib`（64）时注册为 fixed buffer（`--no-fixed-buffers` 关闭）。
- 设备第一次 I/O 出错（或启动扫描失败、ring 本身出错）即下线该设备：其上副本按丢失处理，写回改落其他设备，进程不终止。

## 会话（Unix socket `--socket`）

帧 `[u32 len][u32 flags][u64 req_id][msgpack body]`，可多路复用、回复乱序；第一帧必须是 `hello`（主版本不等回 `version_mismatch` 后关闭）。scheduler/worker 角色的会话操作都在 `batch` 里（每个 op 独立，带 epoch 时不符的 op 回 `epoch_changed`）：

| op | 语义 |
| --- | --- |
| `query` | `prefix{ready, pending, eta_ms, tiers, busy_retry_ms}`：前导 host-ready 数；`prefetch` 时之后依次发起磁盘提升与远端拉取，**只有被接纳的填充才计入 pending**；填充预算满时报告 `busy_retry_ms`。不 pin |
| `acquire` | pin 前导 host-ready 或填充中的块，返回 `lease{ready, pending, slots, expires_in_ms}`；不发起填充；lease 跨步保留，带 TTL |
| `lease_state` / `extend` / `release` | 查询、续期、从某位置释放（`release(0)` 幂等） |
| `reserve` / `commit` | 为新块预留槽位（`None` = 已存在或无空间），写入方写完数据区后 commit，daemon 写槽位头（crc32c）并发布 |
| `touch` / `pin_prefix` | GPU 命中后刷新热度；soft pin |
| `register_replica` / `report_load` / `gpu_events` | 稳定副本名注册（同名就地替换，generation+1）、每步负载、GPU 前缀缓存事件（含 `snapshot`） |

会话事件（`EVENT` 帧）：`lease_update`、`lease_lost`、`query_ready`、`reservation_lost`、`gpu_resync_requested`。连接关闭即释放该会话全部 pin 与 reservation（reservation 槽位进入隔离区）。

## 跨节点（TCP `--peer-listen`）

- 只接受 loopback、`--peers` 与 `--trusted-hosts` 中的地址（`--allow-any-host` 取消限制）。角色权限：`net_hello`/`peer_*` 仅 peer，`subscribe`/`resync` 为 router/peer/tool，`gather` 仅 router。
- RDMA：`--rails` 每个 UCX 设备一条 rail（`mlx5_N` 固定到一块网卡，`ucx` 由 UCX 自选，`loopback*` 仅测试），需 `nixl` feature。每条 rail 启动时注册整个池；打不开或注册失败的 rail 记为 down，以其余 rail 启动，全部失败才退出。
- 拉取：`peer_acquire`（源端以 TTL `--read-lease-ttl-ms` pin，紧随授予前缀的仅磁盘块由源端先提升，报告 `promoting` 与 `retry_after_ms`）→ 按 rail 均分为连续区间 RDMA READ → 各 rail 完成即在工作线程并行校验槽位头与数据 crc32c → `peer_release{read_bytes}`（`intact = false` 表示 lease 已过期，丢弃读到的一切）。源端报告 promoting 时在 `--fill-deadline-ms`（2000）内分轮继续。远端填充预算 `--fill-inflight-blocks` 按块部分接纳。
- 失败粒度：块级（gone、代次变化、CRC 不符）只影响该 key/run；rail 错误或超时只对该 peer 停用该 rail（退避），其块由其余 rail 重读；release 失败的 rail 永久停用、目的槽位退役；只有 peer 不可达才对整个 peer 指数退避（`--peer-backoff-min-ms`/`--peer-backoff-max-ms`）。rail 请求的截止时间按排队字节与实测带宽计算（×4 + 10 ms，下限 50 ms，上限 lease 的 1/2）。
- 目录同步：daemon 订阅全部 peer；按分片流式快照，再收带 `(shard, seq)` 的增量；某分片出现缺口只 `resync` 该分片；订阅方积压超过 `--subscriber-backlog` 时停发增量、回落后对受影响分片 `dir_reset` 并重发快照，不断开连接；心跳每秒一次带各分片 seq。
- 遥测（`subscribe{telemetry:true}`，router 用）：`replicas`（含 attached 状态）、`replica_load`、`gpu_events`（每 generation 序号从 1 开始，首帧含 snapshot）、`node_stats`（每秒；promote/writeback/rdma_pull 的 bytes/ops/busy_us/failures，`rdma_granted_bytes` 与 `rdma_read_bytes` 分开，rail/设备健康）。
- `gather{group, keys, parents, sources, promote}`：router 选定副本后让该节点立即提升与拉取，不为任何人 pin，与副本随后的 query 幂等。

## 观测与运行

- Prometheus：`--metrics-listen`（如 `0.0.0.0:9701`）的 `/metrics`；`stats` RPC 返回同名计数（标签按字母序，不含 `node`）。名字见 [v2/metrics.md](v2/metrics.md)。
- 日志：`KVPOOL_LOG`（tracing EnvFilter，默认 `info`）。采样 trace 以 target `kvpool::trace` 输出 JSON 记录（pull 与 promote），采样率 `--trace-sample`（默认 0.01，0 关闭），不受 `KVPOOL_LOG` 级别影响。
- 退出：SIGTERM/SIGINT → 停止 accept 并关闭全部连接 → 等待在途写回、提升与拉取（至多 `--shutdown-timeout-ms`）→ 关闭 rail；第二个信号立即退出。host 池内容随进程消失，磁盘层保留。
- daemon 不建立 CUDA 上下文；RDMA 注册由 daemon 负责，与 worker 的 CUDA 注册无关。
