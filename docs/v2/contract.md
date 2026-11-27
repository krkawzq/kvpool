# kvpool v2.0.0 接口契约（B0 冻结）

状态：已实现（kvpool 2.0.0，分支 `v2`）。B0 冻结后各批集成的修订记在 §11。依据 `design.md`。

本文件与以下源码共同构成契约，**源码中的签名与文档注释优先于本文的复述**：

| 契约面 | 权威位置 |
|---|---|
| 线协议（帧、消息、错误码） | `crates/kvpool-proto/src/*.rs`（完整实现，含 round-trip 测试） |
| Schema、key 规则、共享类型、池几何 | `crates/kvpool-core/src/{schema,key,types,pool}.rs`（完整实现） |
| 索引契约 | `crates/kvpool-core/src/index.rs`（trait）+ `conformance.rs`（行为测试）+ `reference.rs`（单锁参考实现） |
| SDK Rust API | `crates/kvpool-sdk/src/{session,router,pool,keys}.rs` |
| C ABI | `include/kvpool.h` + `crates/kvpool-sdk/src/capi.rs` |
| Python API | `python/kvpool/_native.pyi` + `python/kvpool/*.py` |
| 传输引擎 | `crates/kvpool-cuda/src/lib.rs` |
| daemon 内部 C1/C2 边界 | `crates/kvpool-node/src/iface.rs`、`crates/kvpool-node/src/net/mod.rs::{start, start_plane, NetPlane::metrics}` |

## 0. 冻结规则

- B1 各包**不得修改** `kvpool-proto`、`kvpool-core` 的公共类型与 `BlockIndex` trait、`kvpool-node/src/iface.rs`、`include/kvpool.h`、`python/kvpool/_native.pyi` 的已有签名。确需修改时回报集成者，由集成者统一改后再分发。
- 允许的扩展：在各自 crate 内新增私有模块、私有类型、实现细节；在自己 crate 的 `Cargo.toml` 中使用 workspace 已有依赖。需要**新的** workspace 依赖时，在报告中列出（名称、版本、理由），由集成者合并进根 `Cargo.toml`/`Cargo.lock`。
- 所有 `todo!("package X")` 指明归属；B1 完成后不应留下属于自己的 `todo!`。
- 版本：workspace 与 Python 包均为 `2.0.0`；协议主版本 `PROTO_MAJOR = 2`，次版本 `PROTO_MINOR = 0`。

## 1. workspace 布局与归属

```text
Cargo.toml                    workspace 2.0.0（B0/集成者）
crates/
  kvpool-proto/               线协议，完整实现（B0）
  kvpool-core/                schema、key、类型、池几何、BlockIndex 契约（B0）；索引实现、header、alloc（A）
  kvpool-node/                daemon：iface.rs（B0），本地面（C1），网络面（C2）
  kvpool-router/              router（D）
  kvpool-sdk/                 CacheSession、RouterClient、C ABI（E）
  kvpool-cuda/                TransferEngine（B）
  kvpool-py/                  PyO3 模块 kvpool._native（E）
python/                       kvpool 纯 Python 层 + .pyi + pyproject（maturin）（E）
adapters/kvpool-vllm/         vLLM 适配层骨架（F）
adapters/kvpool-dynamo/       Dynamo frontend 适配层骨架（G）
include/kvpool.h              C ABI 声明（B0；实现 E）
tests/e2e/                    mock 引擎端到端骨架（I）
scripts/check-deps.sh         核心不依赖后端的检查（B0）
```

### 1.1 v1 文件去向

v1 源码曾移到各 crate 的 `v1-ref/` 供重写参考，已全部按 v2 契约重写并删除：

| v1 文件（现位置） | 重写者 | v2 位置 |
|---|---|---|
| `kvpool-core/v1-ref/index.rs` | A | `kvpool-core/src/` 下新建分片索引（实现 `BlockIndex`） |
| `kvpool-core/src/header.rs`（保留编译） | A | 同文件；crc32fast → crc32c（B12），header 版本号升为 2 |
| `kvpool-core/src/alloc.rs`（保留编译） | A | 同文件或并入索引；支持 NUMA 分区与多 slot class |
| `kvpool-node/v1-ref/{node,server,proto,telemetry,concurrency,main}.rs` | C1 | `node.rs`、`server.rs`、`session.rs`、`telemetry.rs`、`config.rs`、`main.rs`（`proto.rs` 已由 `kvpool-proto` 取代，删除） |
| `kvpool-node/v1-ref/{hostpool,slotfile,io}.rs` | C1 | `hostpool.rs`、`disk.rs` |
| `kvpool-node/v1-ref/{net,nixl,dir}.rs` | C2 | `net/`、`dir.rs`、`publish.rs` |
| `kvpool-node/v1-ref/build.rs` | C2 | 仅在 `nixl` feature 下链接 NIXL；未开 feature 时 `cargo check` 不需要 `NIXL_LIB_DIR` |
| `kvpool-node/v1-ref/bin/kvpool-bench.rs` | B | 移到 `kvpool-cuda`（`kvpool-bench h2d/d2h`）；RDMA 吞吐部分归 C2（`kvpool-rdma-bench`）；v1 文件已删除 |
| `kvpool-router/v1-ref/*` | D | `kvpool-router/src/*`（`wire.rs`、`keys.rs` 已由 proto/core 取代，删除） |
| `python/kvpool_vllm/*`、`python/tests/*`、`kvpool-py`（kvpool_native） | — | 已删除；由 `python/kvpool` + `adapters/kvpool-vllm` 取代 |
| `docs/*.md`（v1 文档） | L | 已重写为 v2 |

## 2. 通用约定

### 2.1 key 规则（`kvpool_core::key`，唯一实现）

```text
ns    = xxh3_64 ( fingerprint_le64 ‖ tenant_salt [‖ "\0lora:" ‖ adapter_id] ‖ "\0kvgroup:" ‖ decimal(group_id) )
key_i = max(1, xxh3_128 ( ns_le64 ‖ key_{i-1}_le128 ‖ tokens_i 各 u32_le [‖ extra_i_le128] ))
key_{-1} = 0（BlockKey::NONE，表示“无父块”）
```

- `design.md` 中 `ns = H(fingerprint, group_id, tenant_salt, adapter_id)` 指逻辑输入；字节顺序固定为上式。
- **与 v1 的映射（精确）**：v1 的 `namespace(fp, salt)` = `xxh3_64(fp_le ‖ salt)`，其中 v1 的组 salt = `cache_salt [‖ "\0lora:" name "\0" path] ‖ "\0kvgroup:" group`。因此 v2 `namespace(fp, group, tenant_salt = cache_salt, adapter_id = name ‖ "\0" ‖ path)` 与 v1 逐字节相同；无 LoRA 时 `adapter_id = None`。`extra` 为空时 `key_i` 与 v1 相同。`key.rs` 测试用 v1 实测黄金值（fp `0xd5f41a64`、group 8、64 token）和独立重写的 v1 规则双重对照。
- `adapter_id = Some(b"")` 与 `None` 不同（空适配器名仍是适配器）。
- `extra_i`：每块可选的 16 字节内容哈希（如该块覆盖的多模态内容），以**绝对块序号**标注（`BlockExtra { block, hash }`，按 block 严格递增）。多项内容用 `combine_extra(parts)`（各部分带 u64 长度前缀后 xxh3_128）合成一个。因每块 token 字节数固定，追加 16 字节不会与无 extra 的块碰撞。
- 线上编码：单个 key 为 16 字节 LE 的 msgpack bin；key 列表 `KeyList` 为一个 bin（16 字节/个拼接）；`BlockExtra.hash` 同样为 16 字节 bin（msgpack 无 128 位整数）。
- 分片：`BlockKey::shard() = (key >> 122) % 64`，`SHARDS = 64` 由协议固定（目录帧携带分片号）。`BlockKey::short()` 为低 64 位，只用于误判仅影响定价的结构。

### 2.2 Schema（`kvpool_core::schema`）

- `Schema { name, fingerprint, block_tokens, min_useful_hit_tokens, groups }`；`GroupSpec { id, kind: Full|Sliding{window_tokens}|State, bytes_per_block, replication: Replicated{ranks}|PerRank{ranks}, cacheable, block_tokens: Option }`。
- `bytes_per_block` 是**一个槽位的全部数据字节**；PerRank 组由 `ranks` 个等长分段按 rank 顺序组成，rank `r` 只读写第 `r` 段（`Replication::section`）。
- `GroupSpec.block_tokens` 覆盖 schema 的默认值（vLLM 各组块大小可能不同）。
- `route_group()` = 第一个 `cacheable && kind == Full` 的组；router 只在该组上做前缀匹配。
- `min_useful_blocks(g) = ceil(min_useful_hit_tokens / block_tokens(g))`；SDK 据此跳过/截断（§5.1）。
- 兼容性：`check_compatible` 要求 fingerprint、block_tokens、min_useful_hit_tokens 与全部组完全相同（名字可不同），错误信息指出第一处差异。daemon 在 hello 时用它拒绝 `SchemaMismatch`。

### 2.3 标识与时间

| 类型 | 选择者 | 作用域 | 说明 |
|---|---|---|---|
| `SessionId(u64)` | daemon | daemon 进程 | 0 = `DAEMON`（daemon 自己发起的填充） |
| `LeaseId(u64)` | **客户端** | 会话 | 客户端选 id，超时放弃的请求仍可释放，杜绝 pin 泄漏 |
| `ReservationId(u64)` | **客户端** | 会话 | 同上 |
| `PoolEpoch(u64)` | daemon | 一次 daemon 生命周期 | 重启即变；所有槽位号都隐含 epoch |
| `ClassId(u16)` | daemon 配置 | daemon | 一个 slot class = 一种槽位大小 + 独立预算与 LRU |
| `ReplicaName` | 部署 | 集群 | `1..=64` 字节 `[A-Za-z0-9._:/-]`，如 `n0/r1`，重启不变 |
| `ReplicaGeneration(u64)` | daemon | 副本名 | 每次（重新）注册加一 |

- 索引内部时间为调用方传入的单调毫秒 `NowMs`；线上 TTL/延迟一律 `*_ms: u32`；时间戳 `at_ms`/`since_ms` 为 Unix 毫秒。
- 累计计数器的 `busy_us` = 至少有一个传输在途的墙钟时间，`bytes / busy_us` 即有效带宽（在线校准用）。

### 2.4 错误码（`kvpool_proto::error`）

| `WireError` | 数值 | 含义与调用方动作 |
|---|---|---|
| `Busy{retry_after_ms}` | 1 | 资源暂时被占；未 pin、未分配；同一操作在 `retry_after_ms` 后重试。SDK 对该 group 退避并计数。**会话 `query(prefetch)` 的填充准入（提升在途预算、远端填充预算）被拒不以此错误回答**，而是在 `PrefixState.busy_retry_ms` 中报告（§4.4）；该错误用于 router/工具请求等整段被拒的场合 |
| `Overloaded{retry_after_ms}` | 2 | 服务端整体过载（队列满）；按未命中处理并降速 |
| `Gone` | 3 | lease/reservation/块/副本不存在（或已被回收） |
| `Expired` | 4 | lease/reservation 存在但 TTL 已过；在其下读到的数据必须丢弃 |
| `EpochChanged{current}` | 5 | 请求的 epoch 与 daemon 不符；重新映射池并丢弃全部旧槽位 |
| `SchemaMismatch{reason}` | 6 | schema 不符；不重试 |
| `VersionMismatch{expected,got}` | 7 | 协议主版本不符；服务端回复后关闭连接 |
| `BadRequest{message}` | 8 | 请求非法（未知 group、重复 id、角色不允许的操作等） |
| `Unsupported{what}` | 9 | 已知但本服务端不支持（如未启用 RDMA） |
| `Internal{message}` | 10 | 内部错误 |

SDK 本地码（不上线）：`Timeout = 100`、`Detached = 101`、`Closed = 102`；C ABI 另有 `SKIPPED = 103`、`INVALID_ARGUMENT = 104`、`BUFFER_TOO_SMALL = 105`、`CUDA_ERROR = 106`、`STAGING_EXHAUSTED = 107`。不再有 -1/-2/-3 槽位魔数：槽位状态由 `ready/pending` 计数和 `Option<u32>` 表达。`IndexError → WireError` 的映射见 `impl From<IndexError> for WireError`。

### 2.5 槽位与池几何

- 槽位布局：数据从偏移 0 开始，`HEADER_BYTES`（512）字节的槽位头在槽位末尾（沿用 v1）；数据区 `[0, data_bytes)` 由写入方（传输引擎）写，头由 daemon 在 commit 时写（含 crc32c）。
- 一个 slot class 由若干 memfd 段组成（每 NUMA 至少一段），段覆盖 `0..nslots` 且按 `first_slot` 有序；hello 回复的 `PoolInfo.classes[].segments[].fd_index` 指向随帧附带的 SCM_RIGHTS 描述符。
- 客户端映射后得到 `HostPoolView { epoch, classes: [MappedClass { segments: [MappedSegment { base_ptr, len, ... }] }], owner }`；指针为整数，`owner` 保持映射存活（任一 view 克隆存活则不解除映射，保证旧 epoch 在途传输不触碰已解除映射的内存）。
- group → class：`SlotClass.groups`；同一 class 可服务多个 group（槽位大小相同时）。

### 2.6 线程与所有权总则

- 所有公共句柄（`CacheSession`、`RouterClient`、`TransferEngine`、`BlockIndex` 实现、`PoolHandle`）都是 `Send + Sync`，方法取 `&self`，内部加锁。
- 任何组件不得在持锁时调用另一组件（索引回调、iface 调用、SDK 回调）。
- pin 只能由持有者的 release、TTL 到期或会话关闭解除；lease 被“截断”（填充失败、块损坏）只缩短可用前缀，**不解除 pin**——读者可能仍在拷贝该槽位。
- **交给写入方的槽位只由写入方结束**：reservation、远端填充、提升的 host 槽、写回的磁盘槽在写入方报告（commit/publish、`finish_*`、`retire_fill`）之前不回到分配器，无论块此间是否被回收（父块最后副本丢失、设备下线、提升失败）或同一 key 被再次填充。
- **隔离区**：已交给外部写入方（worker 的 GPU D2H）却未提交就被放弃的 reservation 槽位——TTL 到期（`tick`）、持有它的会话关闭——不立即回收，而是隔离 `IndexConfig.quarantine_ms`（daemon `--quarantine-ms`，默认 30 s，须大于引擎 store 的最大合理时延）后由 `tick` 回收；隔离中的槽位计入 `host_used` 与 `ClassStats.quarantined_slots`（`kvpool_daemon_quarantined_slots`）。写入方自己结束的槽位（`commit`，含 `ok = false` 与 `failed`、过期后才到的 commit）与 daemon 能确认完成的填充（提升、RDMA pull 由 worker finish/retire）不隔离，结束即释放；可能仍被写的 daemon 槽位（RDMA release 失败、磁盘 ring 带在途 I/O 损坏）退役（§3.1 `retire_fill`）。

## 3. kvpool-core

### 3.1 `BlockIndex`（A 实现，C1/C2 使用）

模型、并发与驱逐规则见 `index.rs` 模块文档，要点：

- 条目：parent、class、host 副本、disk 副本（各自 `Filling|Ready`，带 slot 与 generation）、pins、soft pin 截止、命中数、recency、子树关系。**持有**（held）= 至少一个 `Ready` 副本；目录翻转（flip）只在持有状态变化时产生（B15），填充中与第二副本的增删都不产生。
- 并发：多 key 方法按 shard 分组、按 shard 升序逐片加锁，不跨调用持锁；每个 key 的回答在访问其分片时精确；前缀类回答在第一个不满足的 key 处停止；成功返回的 pin 在释放前保持有效。
- 驱逐：分配时按需驱逐；`tick` 在超过高水位（0.90）时驱逐到低水位（0.85）。只驱逐未 pin、未 soft pin 的副本；非最后副本可随时丢弃（无 flip）；最后副本只从**叶子**（没有被持有的子块）按 SLRU（probation 先于 protected，第二次命中晋升）驱逐（B5）。`drop_copy` 丢最后副本时整棵持有子树不可见并回收，被 pin 的后代在解除 pin 时释放。

方法一览（签名见源码）：

| 组 | 方法 | 语义要点 |
|---|---|---|
| 查询 | `scan` | 前导 key 的 `HostReady(slot)`/`HostFilling`/`Disk{dev}`，第一个不存在即停；纯读。另一调用方的 `begin_fills`/`reserve` 已占下但尚未分到槽位的 key 也报 `HostFilling`（它已被占，不是不存在） |
| | `held_prefix` | 前导被持有的 key 数 |
| 提升 | `begin_promotions` / `finish_promotion(&Promotion, ok)` | 为前导仅磁盘的 key 分配 host 槽（优先 `numa`），最多 `max` 个；失败丢弃两份副本并回收子树 |
| 远端填充 | `begin_fills` / `finish_fill(key, slot, parent, ok)` / `retire_fill(key, slot)` | `DAEMON` 拥有的填充槽（每次填充一个独立令牌）；完成调用以 `begin_fills`/`begin_promotions` 交出的 `SlotRef`（槽位 + generation）指明是哪一次填充；`finish_fill` 带槽位头里的规范 parent；`retire_fill` 用于“传输可能仍在写该槽位”（RDMA release 失败、磁盘 ring 带在途读损坏的提升）：对读者等同失败的填充（不发布、返回 waiters 且其 lease 在此截断；提升另丢弃磁盘副本），但槽位**退役**：保持已分配、永不再分配，计入 `ClassStats.retired_slots` |
| lease | `acquire` / `lease` / `extend_lease` / `release` | pin 前导 host-ready 或填充中的 key，**不发起填充**（B4）；仅磁盘的 key 截止前缀；空 grant 不建 lease；`release(from)`；过期未回收的 lease 释放时返回 `Expired` |
| reservation | `reserve` / `take_reservation` / `publish` / `abort_reservation` | 写入槽对读者不可见；TTL 到期（`tick`）与会话关闭（`close_session(holder, now)`）丢弃的 reservation 槽位进入隔离区（§2.6），`abort_reservation`（commit `ok = false`）与 `publish` 中失败的项立即释放；`take_reservation` 把所有权交给 `CommitTicket`（会话关闭也不回收），C1 在锁外写头算 CRC，再 `publish(ticket, ok)`；ticket 必须恰好 publish 一次；返回 `PublishOutcome {published, waiters}`：成为持有的 key，以及 pin 住票据中任一块（写入期间）的 lease（排序去重），C1 据此推送 `lease_update` |
| 热度 | `touch` / `pin_prefix` | touch 尾部最旧、计命中（B8）；soft pin 只延长不缩短，无永久 pin |
| 写回 | `take_writebacks(max, admit)` / `finish_writeback(&WriteBack, ok)` | 由最旧到新提供候选（含 hits、depth、host_usage），`admit` 决定（C1 的选择性写回策略，B23）；拒绝的候选以后再次提供；写回进行中的块不再提供 |
| 维护 | `drop_copy` / `set_device_online` / `recover` / `close_session(holder, now)` / `tick` | 损坏副本回收（`drop_copy(Host)` 不动正在填充的 host 副本，它归填充方）；设备上下线（见下）；启动恢复；会话关闭释放全部（reservation 槽位隔离）；TTL 回收、隔离期满的槽位回收与水位驱逐 |
| 目录 | `take_flips` / `shard_snapshot` / `set_flip_notifier` | 每分片 seq 每翻转加 1；快照在 seq 处精确（含 `<= seq` 的全部翻转）；缓冲溢出报告 `overflowed`，消费者需用快照重同步并丢弃 `seq <= 快照 seq` 的旧翻转；返回的 `FlipBatch.seq` 绝不包含仍在缓冲中的翻转：取到翻转时为最后一个的 seq，未取到时为缓冲中首个翻转之前的 seq（缓冲为空时为当前 seq），因此 `max = 0` 只读出这个安全位置；notifier 在无锁时调用，不得回调索引 |
| 统计 | `stats` | 含分片锁等待 `lock_wait_ns`、驱逐计数、每 NUMA 用量；`ClassStats` 另有按设备用量 `disks: [DiskUsage {dev, capacity, used, online}]`、`retired_slots` 与 `quarantined_slots`（都计入 `host_used`）、按 tier 的驱逐 `evicted_host`/`evicted_disk: Evictions {copies, last_copies}` |

`set_device_online(class, dev, online, now) -> Result<usize>`：离线设备不再分配磁盘槽（新副本按权重写到该 class 的其他在线设备；无在线设备的 class 不提供写回候选），其上所有副本按不可读处理——如同 `drop_copy(Disk)` 丢弃：仍有 host 副本的块保留并重新成为写回候选，以它为最后副本的块连同持有子树回收（产生翻转），`scan` 不会再返回 `Disk{dev}`。在途的提升/写回可照常 finish（失败或无效果）。重新上线后其（已全部空闲的）槽位重新参与分配。返回被移除的块数。C1 在设备 I/O 出错下线（及启动扫描失败）时对每个 class 调用一次。

`FillOutcome.waiters`（`finish_promotion`/`finish_fill`/`retire_fill`）与 `PublishOutcome.waiters`（`publish`）返回 pin 住该块的 lease，C1 据此推送 `lease_update`。

一个“死”条目（已被回收或填充失败、只因读者的 pin 或在途写入方而保留）在同一 key 再次被 `reserve`/`begin_fills` 时**复用**：保留旧 pin 与延迟释放的槽位，旧 lease 保持截断，旧读者 release 时只释放旧槽位。正在填充时被回收的块不可见，但保留到填充方报告（发布即作废并释放槽位，reservation 被放弃则隔离）。复用时上一生命周期仍在途的操作成为**陈旧操作**：填充的槽位仍归原填充方，提升/写回保留其 pin（槽位延迟释放）；它们的完成调用（以 `SlotRef`/`Promotion`/`WriteBack` 识别）只结束自己——不发布、不使新生命周期的磁盘副本就绪、不回收新生命周期或其子树——并释放自己的 pin 与槽位（`retire_fill` 则退役）。写回进行中其未就绪的磁盘副本被丢弃（`drop_copy(Disk)`、设备下线）时，`finish_writeback` 仍释放写回的 pin 与槽位。两实现都由 conformance 覆盖。

### 3.2 参考实现与一致性测试

- `kvpool_core::reference::ReferenceIndex`：单锁、线性扫描，**仅测试用**（feature `reference`，或本 crate 测试）。daemon 运行 `ShardedIndex`（`node::default_index`）；`kvpool-node` 只在 dev-dependencies 打开 `reference`（conformance 与对照测试）。
- `kvpool_core::conformance::run_all(&|cfg| Box::new(Impl::new(cfg)))`：可执行的行为契约，A 必须让分片索引通过（同一 feature）。A 可增加更严格的测试（proptest 不变量、并发压力），但不得放宽现有断言。
- 参考实现不执行 `protected_fraction`；同样旧的候选之间的驱逐顺序不作约束。

## 4. kvpool-proto

### 4.1 帧与多路复用

`[u32 len][u32 flags][u64 req_id][msgpack body]`，小端，`len` 只计 body，上限 64 MiB。

| flag | 值 | 含义 |
|---|---|---|
| `REPLY` | 1 | 回答同 `req_id` 的请求 |
| `MORE` | 2 | 该 `req_id` 还有后续帧（订阅流、hold 中的 route） |
| `EVENT` | 4 | 服务端主动事件；`req_id` 必须为 0，且不得同时带 `REPLY` |
| `FDS` | 8 | 首字节附带 SCM_RIGHTS 描述符（仅 Unix socket） |

- 请求 `flags = 0`（或 `FDS`），`req_id` 由客户端选，在本连接未完成请求中唯一。回复可乱序；一个连接可同时有多个请求在途（上限 `Limits.max_inflight`，超出回 `overloaded`）。
- 未知 flag 位、超长帧、截断帧均为协议错误（`FrameError`），连接应关闭。
- 消息体为具名字段的 msgpack map；请求以 `op` 标记，回复/流帧以 `kind` 标记，会话事件在 `kind = "event"` 内以 `event` 标记；v1 的 op（如 `lookup`）解码失败。
- 帮助函数：`encode_frame`/`write_frame`/`read_frame`（阻塞），`FrameDecoder`（非阻塞增量），`send_frame_with_fds`/`recv_frame_with_fds`（描述符为 `OwnedFd`，错误路径也会关闭）。

### 4.2 端点与消息

| 端点 | 请求枚举 | 回复枚举 |
|---|---|---|
| daemon Unix 会话 socket、daemon TCP peer 端口 | `DaemonRequest` | `DaemonResponse` |
| router frontend 端口（Unix 或 TCP） | `FrontRequest` | `FrontResponse` |

router 与 daemon 之间：router 以 `role = router` 连 daemon 的 TCP peer 端口，在同一连接上 `subscribe`（目录 + 遥测）并发送 `gather`。

### 4.3 hello

- 每个连接第一帧必须是 `hello { proto_major, proto_minor, role, client_name, numa, schema, want_pool_fds, populate, node }`；之前的其他请求回 `bad_request`。
- 服务端：`proto_major != 2` → `version_mismatch` 后关闭；scheduler/worker 必须带 schema，`check_schema` 失败 → `schema_mismatch` 后关闭。
- 回复 `HelloReply { server: daemon|router, server_name, node, session, pool: Option<PoolInfo>, limits, active }`；worker 且 `want_pool_fds` 时随回复帧附带全部段的 memfd（`FDS`）；`populate` 时 daemon 先预触全部页再回复。
- 角色权限（`DaemonRequest::allowed_for`）：`batch` → scheduler/worker；`net_hello`/`peer_*` → peer；`subscribe`/`resync` → router/peer/tool；`gather` → router；`hello`/`ping`/`stats` → 全部。越权回 `bad_request`。

### 4.4 batch（会话操作）

`batch { epoch: Option, ops: [Op] }` → `batch { results: [OpResult] }`（与 ops 一一对应）。daemon 按顺序执行，op 之间相互独立；`epoch` 已设且不符时每个 op 都回 `epoch_changed`。

| op | 参数 | 结果 | 语义 |
|---|---|---|---|
| `query` | group, keys, prefetch=true, notify | `prefix {ready, pending, eta_ms, tiers, busy_retry_ms}` | `ready` = 前导 host-ready 数；之后若 `prefetch`：填充中的块、准入成功的磁盘提升、准入成功的远端拉取依次计入 `pending`，**只有已被接纳的填充才算 pending**（B3），准入失败处停止。远端填充预算按块部分接纳：只接纳预算够的前导部分，其余不计 pending，长于预算的 run 由后续 query 分段拉完。与其他会话/gather 并发时，被对方抢先开始填充的块（本次 `begin_fills` 落空）重新 scan 后同样计入 pending 并登记通知。**填充因预算满被拒**（提升在途预算或远端填充预算不足，不含冷块策略拒绝与队列过载）时 `busy_retry_ms > 0`（`serde(default)` 0），`ready/pending` 语义不变：其后的块在这段时间后才可能被接纳；SDK 计入 `kvpool_sdk_busy_total{op="query"}`，并在这段时间内把该 group 的 prefetch query 截断在被拒的 key 之前（以该 key 开头的 query 直接本地回 `Busy`），引擎可等待或重算其余部分（§5.1）。`notify != 0` 时 pending 结束后推送 `query_ready{notify}`。不 pin |
| `acquire` | group, lease, keys, ttl_ms, notify | `lease {lease, epoch, ready, pending, slots, expires_in_ms}` | 见 §3.1 `acquire`；不发起填充（B4）；`notify` 时 pending 变 ready 或 lease 被截断推送 `lease_update`（daemon 可合并，但最后一个 pending 解决后至少推送一次）；带 `notify` 的 lease 过期时（无论是否仍有 pending）推送 `lease_lost{expired}` |
| `lease_state` | lease | `lease` | 当前状态 |
| `extend` | lease, ttl_ms | `ok` | 截止时间改为 now + ttl |
| `release` | lease, from | `ok` | 释放 `from` 之后的 key；0 结束 lease。`from = 0` 幂等：lease 已过期（`lease_lost{expired}` 已推送）或不存在时也回 `ok`；`from > 0` 截断不存在的 lease 回 `gone` |
| `reserve` | group, reservation, keys, parents（与 keys 平行）, ttl_ms | `reserved {reservation, epoch, slots: [Option<u32>], present, full}` | `None` 表示已存在/正在写（present）或无空间（full） |
| `commit` | reservation, ok, failed | `committed {published}` | `ok` 时发布除 `failed` 下标外的全部；`ok = false` 全部丢弃；daemon 写头（crc32c）后发布。commit 表示写入方已结束对这些槽位的写入，未发布的槽位立即释放；从未 commit 的 reservation（TTL 到期、会话关闭）的槽位进入隔离区（§2.6） |
| `touch` | group, keys | `ok` | GPU 命中等使用后刷新热度（B8） |
| `pin_prefix` | group, keys, ttl_ms | `pinned {count}` | soft pin |
| `register_replica` | spec | `registered {generation}` | 每会话至多一个副本；同名重新注册就地替换（generation+1），旧会话的注册失效（其后续上报回 `gone`）（B1） |
| `report_load` | report | `ok` | daemon 填 `at_ms`；`report.replica` 必须是本会话注册的副本 |
| `gpu_events` | events | `ok` | 本会话副本的 GPU 前缀缓存变化，按上报顺序转发（B18）。事件为 `stored`/`removed`/`cleared`/`snapshot`；`snapshot{group, keys}` 是该组的完整驻留集合，替换接收方视图。适配层在注册后、以及收到 `gpu_resync_requested` 事件时，为每个可缓存组发送一次 snapshot |
| `ping` | — | `pong` | |

会话事件（`EVENT` 帧，`DaemonResponse::Event`）：`lease_update(LeaseView)`、`lease_lost{lease, error}`、`query_ready{notify, prefix}`、`reservation_lost{reservation, error}`、`gpu_resync_requested`（SDK 映射为 `Wakeup::GpuResyncRequested`）。

### 4.5 peer（daemon 间 RDMA 读）

1. `hello(role = peer, node)` → `net_hello {node, rails}` → `net_hello {node, epoch, rails: [{device, metadata}], classes: [PeerClass {class, slot_bytes, data_bytes, nslots, segments: [{numa, first_slot, nslots, addr, len}]}]}`。
2. `peer_acquire {lease, keys, ttl_ms}` → `peer_grant {lease, epoch, slots: [PeerSlot {class, slot, generation}], ttl_ms, promoting, retry_after_ms}`：源端以 peer 会话为持有者 pin 前导 host-ready 的 key（带 TTL），计 `granted_bytes`。**远端仅磁盘的块由源端先提升再拉取**：授予前缀之后紧接着的前导仅磁盘 key，源端以 DAEMON 身份 `begin_promotions`（经 C1 的 `LocalPool::promote_for_peer`，受本地提升准入与预算约束，与会话 query 相同），`promoting` 报告授予前缀之后正在填充（本次发起的提升或已在进行的填充）、不被 pin 的前导 key 数，`retry_after_ms` 为预计就绪时间（`promoting = 0` 时为 0）。下一个 key 不存在、或其提升未被准入时 `promoting = 0`。
   拉取方：一次 pull job 以轮次进行；每轮 acquire 尚未授予的剩余 key、读取、release；`promoting > 0` 时在 `retry_after_ms` 后开始下一轮，直到全部授予、源端不再报告 promoting、或超过填充截止时间（`--fill-deadline-ms`，默认 2000，自 job 开始计）。始终未授予的 key 按块级失败结束（`finish_fill(false)`，计 `scope=run`），**不对 peer 退避**。
3. 拉取方把一轮的块按 rail 均分为**连续区间**（每条 rail 一段）RDMA 读，某 rail 失败只截断该段及其后，不在前缀中留下交错缺口；每条 rail 的请求截止时间按（该 rail 排队字节 + 本请求字节）/ 该 rail 实测带宽 × 4 + 10 ms 计（下限 50 ms，上限为 lease 的 1/2，重读轮 3/4；与该 peer 在该 rail 上尚无成功读取时——传输可能仍在建连——只受 lease 上限约束），卡住的 rail 及时判失败、其块由其他 rail 重读。每块都校验槽位头（key）与完整数据 crc32c：各 rail 的请求一完成，其块即在工作线程上并行校验（仍在 lease 内），校验失败按块级失败。某 rail 的 RDMA 请求 release 失败时，DMA 状态未知：该请求的目的槽位经 `retire_fill` 退役（等待者立即得到截断通知），该 rail 永久停用，其他 rail 照常。
4. `peer_release {lease, read_bytes}` → `peer_released {intact}`：`intact = false` 表示 lease 已过期，槽位可能已被复用，**丢弃该 lease 下读到的一切**；`read_bytes` 计入源端 `read_bytes`（B11）。
- 源端死亡：其 lease 随之消失，拉取方传输失败按 rail/peer 处理；拉取方死亡：源端 TTL 到期自动释放。
- 失败粒度（B2）：块级（`gone`、代次变化、CRC 不符）只影响该 key/run；rail 级错误只停用该 rail；只有 peer 不可达才对整个 peer 指数退避（有上限）。

### 4.6 订阅（目录同步与遥测）

`subscribe {subscriber, directory, telemetry, shards: Option}` 的回复是该 `req_id` 上无尽的 `REPLY | MORE` 流：

- 每个请求的分片：`dir_snapshot {shard, seq, keys, last}` 分块（同一 seq），然后 `dir_delta {shard, base_seq, seq, present, absent}`，覆盖 `(base_seq, seq]` 的翻转，同一 key 在一帧中最多出现一次（取最终状态）。
- 订阅方规则：`base_seq == 当前 seq` 则应用；`seq <= 当前 seq` 为陈旧帧，跳过；否则为缺口 → 在同一连接发 `resync {shard}`（回 `ok`，快照从订阅流到达），其他分片照常。快照分块期间到达的 delta 先缓冲，快照完成时按同一规则应用；缓冲中出现缺口（或缓冲溢出丢掉了比快照新的 delta）时立即 `resync`，不等心跳发现。
- 订阅方积压超过 `subscriber_backlog`：积压按**连接**计（该连接已排队未写出的帧数，含其上所有流与回复）。超过时 daemon 停发 delta；积压回落后对错过 delta 的每个分片发 `dir_reset {shard, reason: backlog}` 并重发快照，**不断开连接**；daemon 自身翻转缓冲溢出时 `reason: overflow`，订阅方 `resync` 时 `reason: requested`。
- 全部初始快照发完后发 `snapshots_done`；`heartbeat {node, epoch, at_ms, seqs}` 每秒一次，`seqs` 为每个订阅分片**已发给该订阅者**的 seq（落后被停发期间小于节点当前 seq），订阅方本地 seq 更小即说明丢帧，据此发现静默缺口。
- `telemetry = true` 时另有：`replicas {node, replicas: [ReplicaState {spec, generation, attached, since_ms}]}`（首发及每次变化）；`replica_load(LoadReport)`；`gpu_events {replica, generation, seq, events}`（每个 generation 的 seq 从 1 开始、每帧加 1，缺口表示丢失事件；每个 generation 的第一帧必须含 `snapshot`——SDK 在每次注册后都触发 `GpuResyncRequested`，适配层随之上报 snapshot，因此天然满足）；`node_stats(NodeStats)` 每秒一次（含 promote/writeback/rdma_pull 的 `XferStat {bytes, ops, busy_us, failures}`、`rdma_granted_bytes`、`rdma_read_bytes`、rail/设备健康）。
- `attached = false`：副本的 scheduler 会话断开期间；router 按无池成本计价（`pool_detached`，B6）。
- epoch 变化（daemon 重启）表现为连接断开；重连后的快照即新 epoch 的完整状态。

### 4.7 gather（router → daemon）

`gather {group, keys, parents, sources: [{node, addr, from, to}], promote, request_id}` → `gathered {promoting, pulling, rejected}`：为某请求预先把块带到副本所在节点；仅磁盘的块（`promote` 时）提升，`keys[from..to]` 从各源拉取；不为任何人 pin。

### 4.7.1 gpu_resync（router → daemon → 引擎）

`gpu_resync {replica}`（仅 router 角色）→ `ok`，或在该副本未 attached 时回 `gone`。daemon 向注册该副本的会话推送 `gpu_resync_requested` 事件；适配层随下一次 flush 上报每个可缓存组的 `snapshot`。router 在 `gpu_events.seq` 出现缺口时：把该副本的 GPU 视图标记为可疑（按推测条目计价），发送 `gpu_resync`，收到 snapshot 后整体替换视图。

### 4.8 frontend ↔ router

- `route(RouteRequest {id, schema, tenant, adapter, input: keys{group, keys} | tokens{tokens}, prompt_tokens, extra_block_hashes, cacheable, candidates: [ReplicaName], session})`。
- 回复：可选若干 `held {id, until_ms}`（`REPLY | MORE`），最终 `routed(Routed {id, replica: {name, node, generation, attrs}, cached: {gpu, host, disk, remote}, prompt_tokens, held_ms, est_ttft_ms, keys, gathering})` 或 `error`。
- `cached` 为所选副本将实际复用的 token 分层明细，其和即计费口径（B10）；`keys` 在 tokens 输入时返回 route group 的 key 供引擎侧复用（B24）。
- `cacheable = false`：不做前缀匹配、不 hold、不 gather，只按负载放置（B9）。
- `started {id}`、`finished {id, outcome: completed|failed|cancelled}` → `ok`；`finished` 也适用于仍在 hold 的请求：router 以最终的 `error{gone}` 结束该 route 流。`RouterClient.finished` 对仍在等待回答（含 hold）的 route 发往该 route 所在的端点，等待中的 `route` 调用以 `Gone` 失败、不走 Fallback。
- hold 期间 router 可发多个 `held` 帧（每帧刷新 `until_ms`）；客户端每收到一帧把截止时间延到 `until_ms + timeout`。
- `cached.disk` 由 router 估算：目录不区分 tier，router 按所选节点 `node_stats` 的 host 用量估算其持有块中仅在磁盘的比例（`held − host_used`），本地池命中按此比例分为 `host`/`disk`（接受近似）。远端命中始终计入 `remote`。
- `stats` → `StatsReply {counters, info}`（键名即 `metrics.md` 的指标名）。

### 4.9 router 高可用语义

- router 状态全部可由订阅流与副本上报重建，不持久化。两个 router 进程（不同节点）都订阅全部 daemon。
- `RouterClient` 只把请求发给当前端点（默认第一个），因此正常情况下只有一个 router 收到流量。**收到 route 的 router 即 active**：在最近 5 秒内处理过 route 的 router 才发 gather；`HelloReply.active` 报告该状态。备节点平时只订阅、不发 gather；切换或抖动期间两个 router 都可能发 gather，gather 是幂等预取，无害。
- frontend、etcd、NATS 的高可用不在范围内。
- gather 的 `sources[].addr` 是 router `--daemons` 中该 daemon 的 peer 地址；router 与 peer 访问 daemon 的地址不同时用 `ADDR=PEER_ADDR` 写出 peer 看到的拼写，使其与各 daemon `--peers` 一致（daemon 的 peer 健康与连接按地址字符串记）。

## 5. kvpool-sdk（E）

### 5.1 `CacheSession`

调用模型、失败模型、epoch、线程见 `session.rs` 模块文档，要点：

- **同步带截止时间**：`query`、`acquire`、`reserve`、`Batch::send`；截止时间 = 调用自己的（默认 5 ms）+ `SessionConfig.deadline_per_key`（默认 5 µs）× 本次往返的 key 数（同步 op 与捎带的延迟 op 的 key 合计），延长部分封顶在 `max(调用截止时间, SessionConfig.max_deadline)`（默认 50 ms）：daemon 处理一批的时间与 key 数成正比，长前缀不应在短前缀不会超时的负载下超时（J-model：256k 前缀 8192 key 在固定 5 ms 下约 2.5% 超时）。超时返回 `CallStatus::Timeout` 的未命中，会话不断开；是否下一步重问由引擎决定（vLLM 适配层回 `RETRY`，见 §11.42）。一次往返同时捎带所有排队的延迟操作。C：`kvpool_session_config_t.deadline_per_key_ns`/`max_deadline_us`（0 取默认）；Python：`CacheSession.connect(..., deadline_per_key_us=5.0, max_deadline_ms=50.0)`。
- **延迟操作**：`release`、`commit`、`touch`、`pin_prefix`、`extend`、`report`；在下一次同步调用或 `flush()` 时发出（`flush` 不等待 daemon）。引擎每步末 `flush()` 一次，满足“每步 ≤ 1 次往返”。一批超过帧上限（64 MiB）时按序拆成多个 batch 帧（daemon 按序执行同一连接的 batch，op 顺序不变；同步调用的 op 在最后一帧）；单个 op 本身超过帧上限无法发送，记 warn 并计入 `kvpool_sdk_deferred_errors_total{op}`。
- **超时后的授予**：id 由 SDK 选，迟到的 grant 自动释放（lease）或丢弃（reservation）。
- **Busy**：按 `retry_after_ms` 对该 group 本地退避，期间调用直接返回 `Busy` 未命中，并计入指标。query 的填充预算拒绝经 `Prefix.busy_retry_ms` 报告（状态仍为 `Ok`）：SDK 记下被拒的 key（`keys[ready + pending]`），在 `busy_retry_ms` 内该 group 的 prefetch query 截断在它之前（`kvpool_sdk_query_cuts_total`），被截断的回答也带剩余的 `busy_retry_ms`；不带 prefetch 的 query 不受影响；`acquire` 不变。C：`kvpool_prefix_t.busy_retry_ms`；Python：`Prefix.busy_retry_ms`。
- **min_useful_hit_tokens**（B21）：key 数 × block_tokens 不足时不发送（`Skipped`）；命中（ready + pending）不足 `min_useful_blocks` 时按 absent 报告并立即释放已授予的 pin。
- **wakeup_fd**：eventfd；有未取走的 `Wakeup`（`LeaseUpdated`、`LeaseLost`、`QueryReady`、`ReservationLost`、`StateChanged`、`GpuResyncRequested`）时可读，`drain_wakeups()` 清空（B20）。未取走期间同类合并：同一 lease 的 `LeaseUpdated`、同一 notify 的 `QueryReady`、`StateChanged`、`GpuResyncRequested` 各只保留一条，`LeaseLost`/`ReservationLost` 每个 id 至多一条且从不丢弃。队列上限 `SessionConfig.max_wakeups`（默认 4096）：超出时丢弃新的 `LeaseUpdated`/`QueryReady`，以一个 `StateChanged` 兜底（引擎据此按 `lease_state` 重新核对），计入 `kvpool_sdk_wakeups_dropped_total`。
- **重连**（B6）：断开后后台指数退避重连（上限 1 s），期间一切调用返回 `Detached` 未命中、不抛异常；重连后自动重发 hello 与 `register_replica`，并在每次（重新）注册后触发 `GpuResyncRequested`。注册暂时失败（超时、`Busy`、`Overloaded`、`Internal`、断开）按本次连接失败处理、继续退避重连直到注册成功；只有 spec 被拒（`BadRequest`、`SchemaMismatch`、`VersionMismatch`、`Unsupported`）才放弃注册：首次 `connect` 返回错误，重连时记 error 日志、会话不带注册继续。
- **断开即释放**：daemon 在连接关闭时释放该会话的全部 pin 与 reservation，因此 SDK 在检测到断开时**立即**把全部 lease/reservation 标为 lost（`Gone`，`LeaseLost`/`ReservationLost` + `StateChanged`），不等重连后才判断 epoch；排队的延迟 op 丢弃。
- **epoch**（B7）：重连得到新 epoch 时触发 `StateChanged`（旧 lease/reservation 已在断开时以 `Gone` 丢失）；worker 会话的 `pool()` 返回新 `PoolHandle`，传输引擎必须 `remap` 后才能使用新 epoch 的槽位。scheduler 与 worker 的 hello 回复都带 `pool`（SDK 以此取 epoch）。
- 副本注册、负载上报、GPU 事件与缓存操作走同一会话（不再有独立的 replica/load 连接）。
- `Lease.state`（Python）/`lease_state(id)` 返回会话本地维护的最新状态（由回复与事件更新），不发 RPC；快照与会话共享槽位数组（`LeaseSnapshot.slots: Arc<[u32]>`），取一次不复制槽位。Python `LeaseState.slots` 复制整个列表，`LeaseState.slots_range(start, end)` 只取一段（越过 `ready` 截断）；引擎不应逐块调用 `.slots`（4096 块的 lease 逐块取是 O(n²)）。
- **池映射**：worker 会话的首次连接尝试（`connect` 等待的那一次）默认以 `MAP_POPULATE` 映射池（`SessionConfig.map_populate`，C `no_map_populate`，Python `map_populate=True`），首次传输不再逐页缺页（实测首轮 h2d 24.7 → 31.2 GB/s）；代价是按池大小建页表（128 GiB 约 10 s），`connect` 在 hello 后按约 1 GiB/s 放宽等待。5.10 内核上 MAP_POPULATE 对共享映射只建只读页表，首次写入（store）仍逐页写缺页；需要时可让 daemon `--prefault-host`。**重连**（daemon 重启，引擎在服务中）一律不带 `MAP_POPULATE`：populate 期间进程的 mmap 锁一直被占，其他线程的 mmap/munmap 以及排在其后的缺页全部停住；新 epoch 在 hello 回复后即可用，页表由传输引擎 `remap` 后的后台写预触（§11.34）建立。旧 epoch 的映射在最后一个持有者释放后由后台线程按 1 GiB 分段 `munmap`（一次解除 128 GiB 已建页表的映射需数秒且持 mmap 锁），不在 `remap` 调用方或拷贝线程里同步解除。

### 5.2 `RouterClient` 与 `Fallback`

- 端点字符串：`/path`、`label:/path`（Unix）、`host:port`（TCP）；按序主备；连续 `failover_after`（默认 2）次超时切到下一个，每 `probe_interval`（1 s）探测前面的端点，可用即切回。建连与 hello 在连接锁外的独立线程进行，同一端点同时只有一个建连（单飞）；每个调用至多等到自己的截止时间（超时按 `Fallback(Timeout)`），不被他人的建连拖住。
- `route` 只在路由不可达且请求没有候选时失败（`NoCandidates`），否则由 `Fallback` 在 `candidates` 中选择，`RouteDecision.source` 标明 `Router{endpoint}` 或 `Fallback(reason)`。
- `RouterConfig.schemas` 中的 schema 由客户端本地算 key（frontend 只算一次）；未知 schema 的 tokens 输入原样（含 extra block hashes）交给 router 计算。
- 内置 `LeastInflight`（本客户端已路由未完成数最少，平手按候选顺序）、`Random`。Python 中任意实现 `kvpool.Fallback` 协议的对象均可注入（由 SDK 线程调用，须线程安全）。
- 阻塞调用；Python 绑定释放 GIL，asyncio 用 `kvpool.aio.route`。

### 5.3 key、C ABI、Python

- `kvpool_sdk::keys` 再导出 core 的 key 函数并提供 `request_keys(schema, group, tenant, adapter, tokens, extras)`。
- C ABI：`include/kvpool.h`，由 `kvpool-sdk`（cdylib/staticlib）导出；`kvpool_reserve` 的 `parents` 与 keys 平行且非 NULL；`kvpool_engine_config_t` 有 `device`（-1 取 layout 的设备，否则须相等）与 `cpus/n_cpus`（拷贝线程绑核）；`kvpool_router_config_t` 有 `probe_interval_ms`；唤醒种类含 `KVPOOL_WAKEUP_GPU_RESYNC_REQUESTED = 5`；`cuda` feature 打开时导出 `kvpool_engine_*`。约定见头文件开头（状态码、线程安全、调用方缓冲区与 `BUFFER_TOO_SMALL`、复杂记录用 msgpack）。key 相关函数（`kvpool_namespace`、`kvpool_chain_keys`、`kvpool_combine_extra`、`kvpool_shard_range`、`kvpool_status_str`、`kvpool_version`）已完整实现并测试。
- Python：`kvpool._native`（PyO3，`crates/kvpool-py`，lib 名 `_native`）+ 纯 Python 层（`collective.CollectiveHook`、`load_sharded`、`fallback.Fallback`、`aio`）。`.pyi` 是权威签名，已通过 `mypy --strict`。key 以 `bytes` 传递（16 字节/个拼接）；`release` 的起始参数在 Python 中名为 `start`（`from` 为关键字）。key 函数与 `KeyChain`、`shard_range` 已实现。
- 日志：SDK 与传输引擎的 Rust `tracing` 事件由 `kvpool.init_logging(logger="kvpool", level=None)` 经一个后台线程转发到 Python `logging`，logger 名为 `<logger>.<crate 去掉 kvpool_ 前缀>.<模块>`（如 `kvpool.sdk.session`）。`level` 是 tracing EnvFilter 指令或 Python 级别名，缺省取 `KVPOOL_LOG`，再缺省 `info`；导入 `kvpool` 时以默认值调用一次，再次调用更换前缀与级别；发出事件的线程不等待 GIL，队列满时丢弃并在下一条记录中报告丢弃数。vLLM 适配层以 `logger="vllm.kvpool"`、`level=kvpool_log_level` 调用。

## 6. kvpool-cuda（B）

见 `lib.rs` 模块文档，要点：

- `KvLayout { device, groups: [GroupLayout { group_id, blocks_per_slot, replication, tensors: [TensorLayout { base_ptr, num_blocks, block_stride_bytes, page_bytes, page_offset }] }] }`。GPU 块 `b` 在张量 `t` 中的字节为 `[base_ptr + b·block_stride_bytes + page_offset, +page_bytes)`。
- **槽位数据布局（冻结）**：一个分段（section）按张量优先：对组内每个张量（`tensors` 顺序），对槽位的 `blocks_per_slot` 个 GPU 块（顺序），依次 `page_bytes` 字节。Replicated 组一个槽位 = 一个分段，`section_bytes == data_bytes`；PerRank 组一个槽位 = `ranks` 个分段按 rank 顺序，`section_bytes × ranks == data_bytes`。`LoadRequest.gpu_blocks` 每个槽位 `blocks_per_slot` 项，按槽位顺序。
- 请求：`load(LoadRequest {group, epoch, slots, gpu_blocks, after_stream, priority})`、`store(StoreRequest {...})` 立即返回 `JobId`；`poll()` 非阻塞取完成结果，`wait(jobs, timeout)` 阻塞；每个 job 恰好报告一次（C 的 `kvpool_engine_poll`/`kvpool_engine_wait` 可并发调用，结果同样恰好报告一次；`wait` 返回少于所请求的只因超时、未知 job 或已被另一调用报告）。`after_stream`：引擎在该流此前提交的工作完成后才写/读 GPU 块；Rust `Option<u64>`，`None` 无依赖，`Some(0)` 是 legacy 默认流（引擎流为 non-blocking，0 与其他流一样 record event 后等待）；C 以 `KVPOOL_NO_STREAM`（`UINT64_MAX`）表示无依赖，Python 以 `None`。`Priority::Expedited` 不排在普通 job 之后。
- **TP 分片加载**（Replicated 组）：rank `r` 用 `shard_range(n, ranks, r)` 的槽位调用 `stage` → 得到 `Staged {id, job, gather_ptr, gather_bytes, shard_offset, shard_bytes, shard_slots}`（引擎拥有的设备 gather 区，`ranks × shard_slots × section_bytes`，本 rank 分片在 `shard_offset`，短分片补零）；`job` 完成后适配层在 NVLink 上原地 all_gather；再以全部 `n` 个槽位的 `gpu_blocks` 调用 `scatter(ScatterRequest {gathered_ptr, gathered_bytes, total_slots, gpu_blocks, after_stream, release, priority})`。`StageRequest` 与 `ScatterRequest` 都带 `priority`：当前步等待的分片加载两半都用 `Expedited`（C：`kvpool_engine_stage/scatter` 的 `int expedited` 参数；Python：`stage/scatter(..., expedited=False)`，`load_sharded(..., expedited=True)` 默认 Expedited）。gathered 缓冲可以是任意同布局的设备缓冲。没有集合通信时每个 rank 直接 `load` 全部槽位。分片写回无需集合通信：rank `r` 只 `store` 自己 `shard_range` 的槽位。`shard_range` 为连续分片，前 `n % ranks` 个分片多一个；`padded_shard_slots = ceil(n / ranks)`。
- gather 区来自设备 staging（`gpu_staging_bytes`，默认 256 MiB，gather 区可用约 3/4），超出时 `stage` 返回 `InvalidArgument`：超长前缀由适配层按 gather 容量分段 stage/scatter，或按模型最大上下文调大 `gpu_staging_bytes`。
- Python 侧 `Staged` 实现 `__cuda_array_interface__`（已实现），适配层可 `torch.as_tensor(staged, device="cuda")` 后 `all_gather_into_tensor`；核心不依赖 torch。
- **epoch**：请求必须带槽位所属 epoch；`remap(new_view)` 后旧 epoch 的在途 job 以 `EpochChanged` 结束（数据作废），新提交的旧 epoch 请求被拒；`remap` 返回后（以及与之并发、已看到新视图的）新 epoch 请求必被接受；pinned staging 不受影响。
- **broken**：CUDA 错误发生在 staging 相关工作入队之后时，引擎进入 broken 状态：所有 job 以该错误失败，之后的提交与 `remap` 也返回它，staging 不再交给新工作（DMA 可能仍在使用）；需要重建引擎。
- 错误：`InvalidArgument`、`EpochChanged{engine, request}`、`StagingExhausted`（暂时，poll 后重试）、`Cuda{code, message}`、`Unsupported`、`ShutDown`。
- 统计：`EngineStats` 含按 kind（`load`/`store`/`stage`/`scatter`）× reason（`epoch`/`cuda`/`invalid`/`shutdown`）的失败计数（提交即被拒绝的也计入；`failed_jobs` 只计已完成的失败 job）、按 kind 的 job 延迟直方图、按方向的每 job 有效带宽直方图（自 job 首个设备操作到完成）、`staging_exhausted`；`EngineStats::metrics()` 按 metrics.md 的名字导出（Python `TransferEngine.stats()` 即此）。
- 线程：`&self` 方法，`Send + Sync`；提交不阻塞；拷贝线程绑本 NUMA 的核；独立 CUDA stream。
- `cargo check --workspace` 必须在无 GPU 的 CPU pod 上通过（pod 有 nvcc）；需要 GPU 的测试加 `#[ignore]`。

## 7. kvpool-node：C1 / C2 边界

模块归属（`src/lib.rs`）：

| 包 | 模块 |
|---|---|
| B0（冻结） | `iface.rs`；`net/mod.rs` 中 `NetConfig` 与 `start()` 的签名 |
| C1 本地面 | `config`、`node`、`server`、`session`、`hostpool`、`disk`、`writeback`、`promote`、`telemetry`、`metrics`、`main.rs`、`lib.rs` |
| C2 网络面 | `net/{mod 的实现, nixl, rails, pull, peer}`、`dir`、`publish` |

内部接口（`iface.rs`）：

- `LocalPool`（C1 实现，C2 使用）：节点名、epoch、schema、`index()`、group → class、class 几何、全部 host 段（RDMA 注册）、`slot_ptr`、`verify_slot`（头 + crc32c，返回规范 parent）、`admit_fill`（远端填充预算，按块部分接纳：返回覆盖前导 `min(n, 剩余预算)` 块的 `FillPermit`，预算为 0 时 `None`）、`fills_done`（C2 调 `finish_fill` 后通知 C1 推送 lease/query 事件）、`promote_for_peer(keys) -> PeerPromotion {filling, eta_ms}`（peer 读 lease 结束于 `keys` 之前时提升其前导仅磁盘 key；peer 的 key 不带 group，准入按最满 class 的 host 用量）、`telemetry()`、`now_ms()`。
- `TelemetrySource`（C1 实现）：`replicas()`、`watch() -> TelemetryWatch`（遥测帧接收端，解引用为 channel；落后时丢最旧并补发 `replicas`；源端只持有 `alive` 的弱引用，丢弃 watch 后在下一次广播或 watch 时立即回收，不再等队列满）、`node_stats()`（本地部分）。
- `RemotePlane`（C2 实现，C1 使用）：`locate`（目录查询远端前导 run）、`start_pull`（准入 + `begin_fills` + 排队，立即返回 `PullStarted {started, eta_ms, busy_retry_ms}`；预算只够前导部分时只拉这部分，`busy_retry_ms` 报告其余部分的预计可接纳时间；预算为 0 时回 `busy`）、`handle_peer`、`subscribe`/`resync`/`unsubscribe`（订阅发布）、`close_session`、`net_stats`、`shutdown`。
- `StreamSink`（C1 的 server 提供）：绑定连接与 `req_id`，`send` 不阻塞，`backlog()` 供发布方判断积压。
- 启动：C1 的 `Node` 构造索引（`ShardedIndex`）、host 池、磁盘，然后 `net::start_plane(Arc<dyn LocalPool>, NetConfig) -> Arc<NetPlane>`，以 `Arc<dyn RemotePlane>` 使用；`net::start` 是同一平面只暴露接口的版本。`RemotePlane` 不含指标接口：按 peer/rail 打标签的网络面指标来自 `NetPlane::metrics()`（registry 名字带标签，如 `kvpool_daemon_rail_up{index="0",rail="mlx5_0"}`），由 C1 并入 `/metrics` 与 stats 回复（`node::OpenOptions.remote` 工厂返回 `Remote {plane, metrics}`，测试用的假平面不提供 metrics）。
- 启动时某条 rail 的设备打不开、元数据或注册失败：该 rail 记为 down（`kvpool_daemon_rail_up{index,rail}` 为 0，日志告警），daemon 以其余 rail 启动；全部 rail 失败才启动失败。
- rail 后端按名字选择（`NetConfig.rails`）：`loopback*` 为进程内后端（仅测试）；其余为 NIXL/UCX 设备，需 `nixl` feature：`ucx` 由 UCX 自选传输（无 RDMA 网卡的主机上走 TCP/共享内存，CPU pod 的跨进程测试即用它），`mlx5_N` 等设备名把该 rail 固定到一块网卡。
- 设备故障：磁盘 I/O 出错使该设备下线（`disk`），C1 随即对每个 class 调 `BlockIndex::set_device_online(class, dev, false)`；写回不再落到该设备，无需失败重试与退避。io_uring 本身出错（`submit_and_wait` 带在途 I/O 失败）同样只使该设备下线（`IoError::Stuck`），不再终止进程：该批提升的 host 槽位经 `retire_fill` 退役（内核可能仍在写），写回按失败结束，启动扫描泄漏其读缓冲。
- host 池预触（`populate`，`--prefault-host` 或 worker hello 的 `populate`）对每页做一次字节与自身的原子 compare-exchange：服务期间 worker 并发写入池时不会丢失写入。
- 优雅退出：SIGTERM/SIGINT → 停止 accept 并关闭全部连接（会话的 pin/reservation 随之释放）→ `Node::drain`（不再发起写回，等待在途写回、提升与远端填充，上限 `--shutdown-timeout-ms`）→ `RemotePlane::shutdown`（关闭 rail）。第二个信号立即退出。
- 采样 trace：`--trace-sample`（默认 0.01）控制 pull（C2）与提升（C1）的 `kvpool::trace` 记录，每条记录的消息体是一个 JSON 对象。

请求分发（C1 server）：`batch`/`stats`/`ping` → C1；`net_hello`/`peer_*` → `RemotePlane::handle_peer`；`subscribe`/`resync` → `RemotePlane`；`gather` → C1 自行提升，拉取部分调 `start_pull`。连接关闭 → `BlockIndex::close_session` + `RemotePlane::close_session`。

`query(prefetch)` 的执行顺序（C1）：`scan` 得本地前缀 → 仅磁盘部分 `begin_promotions`（准入控制）→ 本地之后的部分 `RemotePlane::locate` + `start_pull` → 汇总 `ready/pending/tiers/eta`。

C2 拉取流程：`admit_fill` → `index.begin_fills` →（每轮）`peer_acquire` → RDMA → `peer_release` → `verify_slot`，源端报告 `promoting` 时按 `retry_after_ms` 对剩余 key 再来一轮（至填充截止时间）→ `index.finish_fill(ok)`（release 失败的槽位为 `index.retire_fill`）→ `LocalPool::fills_done`。源端 `peer_acquire`：`index.acquire` → 释放非 host-ready 尾部 → `LocalPool::promote_for_peer(剩余 key)`。

全部数据 CRC 与槽位头 CRC 只用 `kvpool_core::header::{checksum, checksum_append}`（crc32c）。

锁规则：iface 调用期间双方都不持有自己的锁；索引 notifier 只做唤醒（C2 的发布线程再调 `take_flips`）。

## 8. kvpool-router（D）要点

- 副本身份 = `ReplicaName` + generation；同名重新注册就地替换并清理旧代的 GPU 视图、负载与预约（B1）；持有集合用动态 bitset（无 64 上限）。generation 只在同一节点内比较：同名副本在多个节点都有注册（迁移）时取最优者——attached 优于 detached，同状态取 `since_ms` 较新者（两个都 attached 时最新注册为在用进程，旧节点只是尚未察觉会话断开），再按节点名、NodeId 确定性打破平局；当前节点删除该副本或下线时由其他节点的注册接管。
- 定时器最小堆管理 hold 截止与过期，按 key 的等待表唤醒 hold，单事件 O(log n)（B17）。
- GPU 视图来自 `gpu_events`（B18）；副本无事件时退回推测模式（首 token 插入，带 TTL）；事件出现缺口时继续应用后续事件、把视图标记为可疑并发送 `gpu_resync`（§4.7.1），收到 `snapshot` 后整体替换。
- 推测条目：首 token 与 `finished{completed}` 时把该请求 route group 的 key 登记到所选副本的 GPU 视图。上报事件的副本用短 TTL（首 token `spec_confirm_s` 3 s；完成后可见性窗口 `gpu_visibility_s` 默认 2 s，`--gpu-visibility-ms`），覆盖其 `stored` 到达前的间隙；从未上报事件的副本按 `spec_ttl_s` 与容量做 LRU。`stored` 确认条目（不再过期），`removed`/`cleared` 删除，`snapshot` 只替换已确认条目、保留推测条目至 TTL。`finished{failed|cancelled}` 与 hold 中结束的请求不登记。
- 打分：所有候选按预估 TTFT 取最小（B19），带宽与 prefill 速率由 `node_stats`（promote/rdma_pull 的 `bytes/busy_us`）和 `replica_load`（`transfer` 计数器、`step_prefill_tokens/step_ms`）在线 EWMA 校准，先验来自配置（host→GPU 先验 `--h2d-ms-per-ktok` 默认 0.06，即单卡约 31 GB/s）。
- 远端仅磁盘块按“可拉取”计价，每个源的分担另加其预计仅磁盘部分在该源提升带宽（`node_stats.promote` 校准）下的提升时间：`t_src = bytes·disk_fraction(src)/disk_bw(src) + bytes/tx_headroom(src)`。
- stats 键的标签按名字字母序（与 daemon 相同），与代码中列出的顺序无关。
- 输入可带 key 或 token；回复分层 `cached`（B10、B24）；`cacheable=false` 不进入 hold 与前缀匹配（B9）。
- HA 见 §4.9；sim 场景覆盖重启 1000 次、多模态、1000 inflight。

## 9. B1 各包须知

| 包 | 必须遵守 |
|---|---|
| A core | 实现 `BlockIndex` 并通过 `conformance::run_all`；64 分片、分片锁等待计入 `lock_wait_ns`；快照单分片持锁 < 1 ms（1000 万块）；header 改 crc32c；不修改 `index.rs`/`key.rs`/`schema.rs`/`types.rs`/`pool.rs` 的公共签名 |
| B cuda | 遵守冻结的槽位数据布局与 TP 分片划分（`shard_range`）；只写槽位数据区，不碰槽位头；`KvLayout::validate` 实现文档所列检查；kernel 构建不得破坏 CPU pod 上的 `cargo check --workspace` |
| C1 node 本地 | 按 §4.3–4.4 的语义实现服务端（含角色权限、epoch 检查、事件推送、客户端 id 重复检测）；commit 时写头算 crc32c；`register_replica` 替换语义；`attached` 状态；只通过 `iface` 与 C2 交互；不改 `iface.rs` |
| C2 node 网络 | §4.5–4.6 的协议与失败粒度；`peer_release.intact`；`granted_bytes`/`read_bytes` 分开；目录按分片缺口重同步、积压 reset 不断连；`nixl` feature 关闭时 `cargo check` 无需 NIXL |
| D router | §4.7–4.9、§8；frontend 端口乱序回复；不依赖 daemon 私有行为 |
| E sdk/py | §5 全部语义；C ABI 与 `.pyi` 一字不改地实现；`pool()`/`PoolHandle` 的映射寿命规则；测试用假 daemon/router（可直接用 `kvpool-proto` 写） |

所有包：注释只写设计意图；测试验证当前行为；不在开发机编译；Python 用 uv。

## 10. 缺陷 → 接口落点

| # | 接口落点 |
|---|---|
| B1 | `ReplicaName` + `ReplicaGeneration`；`register_replica` 替换语义；router bitset（D） |
| B2 | §4.5 失败粒度；`RemotePlane`/C2 |
| B3 | `query` 的 pending 只计已接纳填充；`PrefixState` |
| B4 | `acquire` 不发起填充 |
| B5 | `BlockIndex` 叶子优先驱逐、子树回收（conformance：`eviction_is_leaf_first`、`damaged_blocks_take_their_subtree`） |
| B6 | SDK 统一会话重连；`ReplicaState.attached` |
| B7 | `PoolEpoch`：`Batch.epoch`、`LeaseView.epoch`、`EpochChanged`、`TransferEngine::remap` |
| B8 | `touch` op 与 SDK 延迟批量 |
| B9 | `BlockExtra`/`extra_block_hashes`；`RouteRequest.cacheable` |
| B10 | `CachedTokens`（分层，和即计费口径） |
| B11 | `peer_release.read_bytes`；`NodeStats.rdma_granted_bytes/rdma_read_bytes` |
| B12 | header crc32c（A） |
| B13 | rail 预注册（C2）；指标替代逐次日志（metrics.md） |
| B14 | `NodeStats.rails_up/devices_up`；只下线出错的 rail/设备（C1/C2） |
| B15 | flip 只在持有状态翻转（conformance：`flips_follow_holding_only`） |
| B16 | 分片索引 + `shard_snapshot` + 按分片流式快照 |
| B17 | router 定时器堆（D） |
| B18 | `GpuEvent`（含 `snapshot`）+ `gpu_events` 流 + `gpu_resync` |
| B19 | TTFT 打分（D） |
| B20 | 带截止时间的异步批量会话 + `wakeup_fd` |
| B21 | `Schema.min_useful_hit_tokens` + SDK 跳过 |
| B22 | 跨步 lease（TTL、`extend`、`lease_state`） |
| B23 | `take_writebacks(admit)` 选择性写回；`recover` 热启动 |
| B24 | `RouterConfig.schemas` 本地算 key；`Routed.keys` |
| B25 | `Hello.numa` + `HostPartition` + `reserve/begin_* (numa)` |
| B26 | `TransferEngine` 独立线程/流、TP 分片写回 |

## 11. 相对 design.md 的决定

1. **lease/reservation id 由客户端选择**（design 未规定）：使超时放弃的请求仍能精确释放，同时允许一次 batch 内流水。
2. **`acquire` 与 `query` 分工**：只有 `query(prefetch)` 发起填充；`acquire` 只 pin。lease 被截断只缩短可用前缀、不解除 pin（读者可能仍在拷贝）。
3. **`Schema.route_group()`** 与 `GroupSpec.block_tokens` 覆盖：design 的 Schema 只有全局 `block_tokens`；vLLM 各组块大小可能不同，router 需要明确在哪个组上匹配前缀。
4. **namespace 字节顺序**：采用与 v1 完全一致的拼接，`adapter_id` 为不透明字节串（v1 LoRA 等价于 `name\0path`），保证 extra 为空时 key 不变。
5. **`BlockExtra` 使用绝对块序号**的稀疏列表，续算链时无需重排。
6. **commit 由 daemon 写槽位头**（与 v1 相同）：传输引擎只写数据区；`CommitTicket` 让 CRC 计算在索引锁外进行且不受会话关闭影响。
7. **peer 读后校验经 `peer_release.intact`**：除槽位头校验外，用 lease 是否过期判断槽位是否可能被复用。
8. **TP 分片**：`stage` 返回引擎拥有的设备 gather 区（含本 rank 分片），并通过 `__cuda_array_interface__` 交给适配层原地 all_gather；`scatter` 接受任意同布局缓冲。划分固定为连续分片。
9. **C ABI 中复杂记录用 msgpack**（LoadReport、ReplicaSpec、GpuEvent），字段名与线协议一致，避免维护第二套 C 结构。
10. **router HA 的 active 判定**为“最近 5 秒处理过 route”，不引入选主协议；gather 幂等，双发无害。
11. **stats 回复为名字到数值的映射**，名字即指标注册表，便于工具与新增计数而无需改协议。
12. **SessionEvent 用 `event` 作标签**，避免与外层 `kind` 冲突（内部标签枚举嵌套）。
13. **GPU 视图可精确恢复**（集成者补充）：`GpuEvent::Snapshot` + `gpu_resync` 请求链路，事件缺口后不再只能靠 TTL 老化。

### 集成决定（B1 集成）

14. **`publish` 返回 waiters**：`BlockIndex::publish(ticket, ok, now) -> PublishOutcome {published, waiters}`。acquire 会 pin 写入中的块，提交完成时 C1 需要这些 lease 推送 `lease_update`，与 `FillOutcome.waiters` 对称。
15. **槽位退役 `retire_fill(key, now) -> FillOutcome`**：只作用于进行中的远端填充；对读者等同失败，槽位不回到分配器，按 class 计入 `retired_slots`（也计入 `host_used`，水位因此把它算作占用）。替代“填充永不 finish、等待者挂到 TTL”。
16. **设备上下线 `set_device_online(class, dev, online, now) -> Result<usize>`**：离线即不分配、不提供写回候选（class 无在线设备时）、副本按损坏丢弃（最后副本连子树回收，产生翻转），而不是“隐藏”副本——隐藏会留下目录与链中的洞。设备故障在 daemon 内不会自行恢复，上线只用于运维与测试。
17. **统计**：`ClassStats` 增加 `disks`（按设备用量与在线状态）、`retired_slots`、`evicted_host`/`evicted_disk`（`copies` / `last_copies`）。指标 `kvpool_daemon_evictions_total` 因此带 `class`、`tier`(`host`/`disk`)、`kind`(`copy`/`last_copy`)；子树回收改为单独的 `kvpool_daemon_subtree_reclaimed_total`。
18. **CRC 统一**：daemon 不再自带 crc32c 实现，全部使用 `kvpool_core::header::checksum`。
19. **参考实现修正**：`ReferenceIndex` 复用被 pin 的死条目（不再覆盖导致 pin 下溢与槽位泄漏），写回期间磁盘副本被丢弃时 `finish_writeback` 仍释放 pin；`take_flips` 的 seq 采用分片实现的安全定义（§3.1）。conformance 新增 `publish_reports_waiters`、`retired_slots_are_never_reused`、`offline_devices_hold_and_receive_nothing`、`dead_entries_are_reused_with_their_pins`、`a_dropped_disk_copy_ends_its_write_back`、`flip_sequence_never_claims_buffered_flips`，两实现都须通过。
20. **网络面事实**：`subscriber_backlog` 按连接计；心跳 `seqs` 为已发给该订阅者的 seq；rail 后端按名字约定；网络面指标经 `start_plane` + `NetPlane::metrics()`（不进 `RemotePlane`）。`NetConfig` 增加 `trace_sample`。
21. **stats 键的标签按字母序**（`name{a="..",b=".."}`），与注册顺序无关；Prometheus 文本中公共标签 `node` 在前。router 同样如此（`kvpool_router_routes_total{cacheable="true",result="routed"}`）。

### 集成决定（R2）

22. **远端仅磁盘块：源端先提升再拉取**。`PeerGrant` 增加 `promoting`、`retry_after_ms`（`serde(default)`）；源端经 `LocalPool::promote_for_peer` 以 DAEMON 身份提升授予前缀之后的前导仅磁盘 key（与本地 query 同一准入与预算）；拉取方在填充截止时间（`NetConfig.fill_deadline_ms` / `--fill-deadline-ms`，默认 2000 ms）内按 `retry_after_ms` 重新 acquire 剩余 key。准入拒绝或提升失败只使这些块以块级失败结束，不对 peer 退避。router 按“可拉取 + 源端提升时间”计价。替代“拉取方只能拿 host-ready 前缀、远端磁盘块一律不可达”。新增指标 `kvpool_daemon_peer_promoting_blocks_total`（源端）、`kvpool_daemon_rdma_pull_reacquires_total`（拉取方）。
23. **`release(from = 0)` 幂等**：过期或不存在的 lease 回 `ok`（客户端用它结束放弃的 lease、迟到的 grant 与已丢失的 lease）；过期本身已由 `lease_lost{expired}` 通知。
24. **遥测 watch 带存活句柄**：`TelemetrySource::watch()` 返回 `TelemetryWatch {rx, alive}`，被丢弃的 watch 立即回收（原先要等队列满 30 s）。
25. **finished 对 hold 中请求**：router 以 `error{gone}` 结束 route 流；`RouterClient` 把 finished 发到该 route 的端点，`route` 返回 `Gone`、不回退放置。
26. **`cached.disk` 由 router 按 `NodeStats` 估算**，目录不区分 tier（接受近似）。

### 集成决定（R3）

27. **远端填充预算按块部分接纳**：`LocalPool::admit_fill(n)` 返回覆盖前导 `min(n, 剩余预算)` 块的 permit（预算为 0 时 `None`），`start_pull` 只拉这部分，其余计 `rejected`；长于预算的 run 由后续 query/gather 分段拉完。`PullStarted.busy_retry_ms` 报告预算截断。替代“整段获得或整段拒绝”。
28. **query 与并发填充**：`Node::query` 在 `begin_fills`/`begin_promotions` 因对方已开始填充而落空时，对剩余 key 重新 scan，把 `HostFilling` 计入 pending 并登记 `query_ready` 通知（至多 8 次重扫）。为此分片索引的 `scan` 把已被另一调用方占下、尚在分配槽位的 key 报为 `HostFilling`；`start_pull` 也拉取断点之后自己占到的块（不再放弃它们——放弃会让另一个 query 已计为 pending 的填充失败），`started` 仍只计前导部分。
29. **带 notify 的 lease 过期一律推送 `lease_lost{expired}`**，不再只限仍有 pending 的 lease。
30. **Busy 语义**：会话 batch 中 `query(prefetch)` 的填充准入因预算满被拒时不回 `WireError::Busy`，而在 `PrefixState.busy_retry_ms`（`serde(default)`）中报告，`ready/pending` 语义不变；SDK 记下被拒 key，在 `busy_retry_ms` 内把该 group 的 prefetch query 截断在它之前（`kvpool_sdk_query_cuts_total`），引擎可等待或重算。`acquire` 不变。C：`kvpool_prefix_t.busy_retry_ms`；Python：`Prefix.busy_retry_ms`。
31. **router GPU 可见性窗口**：`finished{completed}`（以及首 token `started`）时把该请求 route group 的 key 作为推测 GPU 条目登记到所选副本（events 模式副本 TTL 为 `--gpu-visibility-ms`，默认 2000；首 token 仍为 3 s；推测模式副本照旧长 TTL LRU），真实 `stored` 事件将其确认、`removed/cleared` 删除，snapshot 只替换已确认条目。`failed/cancelled` 与 hold 中结束的请求不登记。新指标 `kvpool_router_gpu_visibility_blocks_total`。同理负载上报可能晚于 `started`/`finished` 到达：已开始或已结束（30 s 内）的请求的条目不再计入该副本排队中的 prefill，否则会话的下一轮会被排在自己的前一轮之后而换副本。
32. **多模态 extras 规则下沉核心**：`kvpool_core::key::{multimodal_block_extras, multimodal_extra, MultimodalItem}`（SDK 再导出；Python `kvpool.multimodal_block_extras(items, block_tokens, num_tokens=None)`、`kvpool.multimodal_extra`）：满块、与之重叠的条目按 start 稳定排序，每条贡献 `[mm_hash, 块内相对偏移 i64 LE]`，`combine_extra` 合成；空 hash 为错误。两个适配层改为调用它（“无 hash 的条目使 prompt 不可 key”仍是适配层语义）。
33. **LoadReport 传输计数**：`TransferCounters` 增加 `h2d_failures`/`d2h_failures`（`serde(default)`；h2d = load + stage 失败，d2h = store 失败），Python `LoadReport(..., h2d_jobs, d2h_jobs, h2d_failures, d2h_failures)`，`kvpool_vllm` 从 `TransferEngine.stats()` 填入。Python/C `Reservation` 暴露 `present`/`full`。
34. **TransferEngine 后台写预触**：`EngineConfig.prefault_write`（默认开）/`prefault_bytes_per_sec`（默认 4 GiB/s，有 job 在途时 1/16），nice 19 线程按段 1 MiB 分块，优先 `MADV_POPULATE_WRITE`，否则每页一次原子无副作用写（`lock or byte [p], 0`），不改变页内容；`remap` 时对新视图重新开始。C：`kvpool_engine_config_t.prefault`（0 开 1 关）/`prefault_bytes_per_sec`；Python：`TransferEngine(..., prefault_write=True, prefault_mib_per_s=4096)`。指标 `kvpool_transfer_prefault_*`。
35. **网络面（J-rdma 实测缺陷）**：拉取后的数据 CRC 在各 rail 请求完成时并行校验（仍逐块完整 crc32c）；条带改为每 rail 一段连续区间；rail 请求超时按排队字节与实测带宽计算（下限 50 ms，上限 lease/2；对该 peer 首次成功前只受 lease 约束）；启动时单条 rail 失败降级启动；`kvpool_daemon_rail_up` 增加 `index` 标签。

### 集成决定（R4）

36. **写入方拥有的槽位**（K1 严重 1–3）：正在填充时被回收的条目保留到填充方报告；每个 daemon 填充一个独立令牌；`BlockIndex` 签名改为 `finish_fill(key, slot, parent, ok, now)`、`retire_fill(key, slot, now)`、`finish_promotion(&Promotion, ok, now)`、`finish_writeback(&WriteBack, ok, now)`，以交出的槽位（slot + generation）识别填充，复用死条目时上一生命周期的在途操作成为陈旧操作、完成时只结束自己（§3.1）。C1/C2 调用方随之传入 `PullJob` 的 `SlotRef`、`Promotion`、`WriteBack`。写回进行中的块不再作为写回候选；`drop_copy(Host)` 不动正在填充的 host 副本。
37. **隔离区**（集成者裁定）：reservation TTL 到期与会话关闭丢弃的槽位隔离 `IndexConfig.quarantine_ms`（`--quarantine-ms`，默认 30 s）后由 `tick` 回收；`close_session(holder, now)` 因此带时间；`ClassStats.quarantined_slots`、`kvpool_daemon_quarantined_slots`。commit（含 `ok = false`）立即释放，daemon 自行确认完成的填充不隔离（§2.6）。
38. **`retire_fill` 覆盖提升**：磁盘 ring 带在途 I/O 损坏时（`IoError::Stuck`，替代 `process::abort`），该批提升的 host 槽位退役，设备下线（§7）。
39. **`after_stream` 无依赖用 `None`**：Rust `Option<u64>`、C `KVPOOL_NO_STREAM`、Python `None`；0 是 legacy 默认流（§6）。适配层的测试替身签名需随之改为 `after_stream: int | None = None`。
40. **SDK/router**：注册暂时失败重连重试；超帧上限的延迟 op 分帧；wakeup 合并与上限（`SessionConfig.max_wakeups`，`kvpool_sdk_wakeups_dropped_total`）；RouterClient 锁外单飞建连（§5.1、§5.2）。router 跨节点同名副本按 (node, generation) 与 attached/新旧判定，缓冲 delta 缺口立即 resync（§4.6、§8）。

### 集成决定（R6，J-model 真实模型验证的发现）

41. **截止时间按 key 数放大**：`SessionConfig.deadline_per_key`（5 µs）/`max_deadline`（50 ms），对同步调用一律生效（§5.1）。`LeaseSnapshot.slots` 改为 `Arc<[u32]>`，Python 增加 `LeaseState.slots_range`（§5.1）。
42. **vLLM lookup 超时不判未命中**：一批 query+acquire 超时时，该请求该组的首个 key 回 `LookupResult.RETRY`（vLLM 推迟该请求，下一步重问），同一步其余 key 回 `MISS`；连续超时超过 `kvpool_lookup_retries`（默认 3）次才按未命中处理（记入 `miss_recheck_ms`）。lease 状态每步每 lease 至多读一次（lookup），load 时每 lease 读一次并只取用到的槽位段（`slots_range`）；key 的块位置按请求缓存。
43. **重连不 populate、旧映射后台解除**（§5.1 池映射）。
44. **worker 等待新 epoch**：scheduler 可能先于 worker 重连到重启后的 daemon 并在新 epoch 上预留。worker 收到自己尚未映射的 epoch 的 store（或非分片 load）时，若 worker 会话正处于断开/重连中，则挂起至多 `kvpool_epoch_wait_ms`（默认 5000），映射到该 epoch 后提交，否则失败；分片 load 需各 rank 一致，不等待，照旧失败并重算。
45. **传输耗时**：`TransferResult.transfer_time` 为 job 提交到最后一个 part 结束（分片 load：stage + all-gather + scatter），不再只取最后一个 part。vLLM 的 `vllm:kv_offload_{load,store}_{bytes,time,size}` 即此口径；带 `transfer_type` 标签的旧名 `vllm:kv_offload_total_bytes/total_time/size` 只对 `CPUOffloadingSpec` 更新，KvPoolSpec 下恒为 0（vllm-wzq `docs/wzq/kvpool-v2.md`）。
46. **token 字节输入**：`Schema.keys`、`chain_keys`、`KeyChain.extend` 的 token 参数也接受 little-endian 32 位 id 的 `bytes`（`.pyi` 类型 `Tokens = Sequence[int] | bytes`），vLLM 适配层把请求的 int32 token 缓冲（`Request.prefill_token_ids`）按字节交给 SDK：262,144 token 的 key 计算约 0.3 ms（list 路径约 4 ms）。GPU 事件中属于已算过 key 的请求的块直接取该请求的 key，不再哈希。
