# SGLang HiCache L3 接口到 kvpool v2 的映射

状态：B2 交付（包 I）。依据 design §4.3、§11 决策 4：v2.0.0 不交付 SGLang 适配器，只交付本映射说明与 mock 一致性测试（`tests/e2e/hicache_kvpool.py`、`tests/e2e/test_sglang_hicache.py`）。

SGLang 侧依据 `sgl-project/sglang` main 分支（2026-11-27）的三个文件：`python/sglang/srt/mem_cache/hicache_storage.py`（`HiCacheStorage`、`HiCacheStorageConfig`、`HiCacheStorageExtraInfo`、`PoolTransfer`）、`python/sglang/srt/managers/cache_controller.py`（prefetch、backup、TP 同步）、`python/sglang/srt/mem_cache/utils.py`（页哈希）。

## 1. 结论

- `HiCacheStorage` 的全部方法都能只用 kvpool 公共 API（`CacheSession` 的 worker 会话加 `PoolHandle`）实现，**不需要改核心**。mock 一致性测试用纯 Python 实现了这一映射，在真实 daemon 上跑通 `exists / get / set / batch_*`、零拷贝的 `batch_get_v1 / batch_set_v1`、MLA 单 rank 写、TP `all_reduce(MIN)` 对齐命中长度、跨节点 prefetch 的 `best_effort` 与 `wait_complete` 策略，以及 daemon 不可达时按未命中处理。
- 需要注意的语义差异有四处，下文逐一说明：key 规则（§3）、页大小与布局（§4）、host 池的共享方式与"零拷贝"的含义（§6）、写入时"已存在"与"无空间"只有计数、不区分到每个 key（§5.3）。
- 路由集成（`RouterClient`、GPU 事件）同样可以不改核心完成，前提是 frontend 也用 SGLang 的页哈希作 key，以 `RouteRequest(keys=..., group=...)` 输入（§8）。

## 2. SGLang 的 L3 调用方式（要点）

| 场景 | SGLang 调用 | 说明 |
|---|---|---|
| 命中查询 | prefetch 线程 `_storage_hit_query` → `batch_exists(hashes[i:i+128], extra_info)` | 返回前导连续存在的页数；按 128 页一批，某批不满即停 |
| TP 对齐 | `_sync_prefetch_hit_query`：命中 token 数 `all_reduce(MIN)` | 所有 rank 取最短命中，保证各 rank 读同样多的页 |
| 读取 | `_page_transfer` → `page_get_func`：零拷贝后端用 `batch_get_v1(keys, host_indices)`，否则 `batch_get(keys, dummy_pages)` 再拷进 host 池 | 某页失败即停；已完成 token 数再 `all_reduce(MIN)`（`_reduce_prefetch_ack`） |
| 预取终止 | `operation.mark_terminate()`；策略 `best_effort` / `wait_complete` / `timeout`（`--hicache-storage-prefetch-policy`） | best_effort：请求被调度时即可终止，用已到的部分；wait_complete：等全部完成；timeout：超时后终止 |
| 写入 | backup 线程 `_page_backup` → `batch_set_v1(keys, host_indices)` 或 `batch_set(keys, pages)` | 只有 `is_storage_writer` 的 rank 写（MLA 只由 rank 0 写；非 MLA 每个 rank 写自己的头分片） |
| 辅助池 | `batch_exists_v2 / batch_get_v2 / batch_set_v2(PoolTransfer)` | Mamba/SWA/indexer 等 sidecar 池，`hit_policy` 为 `all_pages` 或 `trailing_pages` |

## 3. key 规则

| 项 | SGLang | kvpool v2 | 映射 |
|---|---|---|---|
| 形式 | 页哈希：十六进制 SHA-256 字符串，链式（`get_hash_str(tokens, prior_hash)`，命名空间种子来自 `extra_key`/`cache_salt`） | 16 字节 `BlockKey`：`xxh3_128(ns ‖ parent ‖ tokens ‖ extra)`，只由 SDK 计算（contract §2.1） | **不透明 key**：`key = sha256_bytes[:16]`（全零时置首字节为 1，满足 key ≠ 0）。daemon 只把 key 当 128 位不透明值用，链关系由 `parents` 给出 |
| 链与父块 | 调用按链序给出 key，`extra_info.prefix_keys` 是该批之前的全部页哈希 | `reserve(keys, parents)` 的 parents 与 keys 平行 | 批内父块为前一个 key，批首父块取 `prefix_keys[-1]`（无则 0） |
| rank 维度 | 非 MLA 的 legacy key 带 `tp_config_suffix`（每个 rank 各存一份头分片）；MLA 全 rank 相同 | 一个 key 一个槽位；PerRank 组要求同一槽位的各分段一次 reserve、一次 commit | 非 MLA：`key = sha256(hash ‖ "tp:r/R")[:16]`，每个 rank 独立 reserve/commit 自己的 key，组为 `Replicated{ranks:1}`、`bytes_per_block` = 单 rank 页字节。不用 PerRank 组，因为 `HiCacheStorage` 各 rank 独立调用，没有协调点 |
| 隔离 | 模型名与配置后缀 | Schema `fingerprint` 不同即不共享，hello 时拒绝 | Schema 的 fingerprint 取模型、量化、KV 布局、page_size、tp_size（非 MLA）的哈希 |
| 多模态 | `extra_key` 进入命名空间种子 | 每块 `extra` 哈希 | 已由 SGLang 页哈希吸收，kvpool 侧不需要 extra |

差异：kvpool 的"key 只由 SDK 计算"在这条路径上不成立——key 来自 SGLang 的哈希。只走 L3 时这没有影响（daemon 不解析 key）；需要 router 前缀匹配时，见 §8。

## 4. 页大小与布局

- `page_size`（token）必须等于该组的 `block_tokens`（`GroupSpec.block_tokens` 可单独覆盖）；`bytes_per_block` = 一页的全部字节（所有层的 K/V，或 MLA 的 latent）。kvpool 槽位是该页数据加 512 字节头，数据从偏移 0 起（contract §2.5）。
- SGLang host 池布局：`page_first` / `page_first_direct` 下一页在 host 池中连续，`batch_get_v1/batch_set_v1` 可以用一次 `memcpy` 搬一页；`layer_first` 下一页分散在各层，只能走 `get_data_page / set_from_flat_data_page`（SGLang 自己打包），对应 `batch_get / batch_set`。kvpool 不关心页内布局，只要求同一 Schema 的读写方布局一致——布局应计入 fingerprint。
- `HiCacheStorageConfig.unified_suffixes`（按层/头切块的统一 key 方案）：每个 chunk 一个 key，等价于把一页拆成多个更小的块，需另设一个 `bytes_per_block` = chunk 字节的组；本映射未覆盖。
- MLA（`is_mla_model`，或 `rank_replicated`）：页在各 rank 相同，只有 `is_storage_writer`（rank 0）写，其余 rank 的 `set` 直接返回成功；所有 rank 读同一 key。kvpool 槽位天然可被多个会话同时 pin 读。

## 5. 方法逐项映射

| `HiCacheStorage` | kvpool v2 | 语义要点 |
|---|---|---|
| `__init__(storage_config)` | `CacheSession.connect(socket, schema, "worker", numa=...)`；`sess.pool()` 得到 `PoolHandle` | 每个 TP rank 一个 worker 会话（与该 rank 的 GPU 同 NUMA）。daemon 不可达时得到 detached 会话，不抛异常 |
| `register_mem_pool_host(host_pool)` | 记录 SGLang host 池的基址与 `page_bytes` | 只做校验：页字节须等于 `bytes_per_block` |
| `batch_exists(keys, extra_info)` | `sess.query(group, keys, prefetch=True, notify=tag)` → `ready + pending` | `pending` 只计已被接纳的磁盘提升与远端拉取（B3），因此"存在"的承诺可兑现；查询本身就发起了预取（相当于 L3 自带一级 prefetch） |
| `exists(key)` | 同上，单 key | |
| `batch_get_v1(keys, host_indices)` | 按策略等待 `query_ready{tag}`（`wakeup_fd`）→ `acquire(keys)` → 对前 `lease.ready` 个槽位 `memcpy(slot_addr → host 页)` → 校验 lease 未丢失 → `release` | 返回每页成功与否，从第一个未就绪页起为 False（与 SGLang "失败即停"一致）。拷贝期间 lease 已过期或随会话丢失时（`lease_state().lost`）整批作废 |
| `batch_get(keys, target_locations)` / `get` | 同上，目标是调用方给的缓冲 | 未命中的位置为 None |
| `batch_set_v1(keys, host_indices)` | `reserve(keys, parents)` → 对有槽位的 key `memcpy(host 页 → slot)` → `commit` | 返回每页成功与否（无槽位的页按 `Reservation.present/full` 判定，§5.3）；commit 由 daemon 写槽位头与 crc32c 后发布 |
| `batch_set(keys, values)` / `set` | 同上，源是调用方的页 | |
| `batch_exists_v2 / batch_get_v2 / batch_set_v2` | 每个 sidecar 池（`PoolName.MAMBA/SWA/INDEXER`）一个 kvpool 组：State 组、Sliding 组 | `all_pages` 即逐页同链；`trailing_pages` 只需末尾若干页，对应 `Sliding{window}` 组。`kv_hit_pages` 取各池最小值，与 kvpool 多组查询后取最小一致 |
| `clear()` | 不提供 | 驱逐由 daemon 统一负责；L3 不能删别人的块 |
| `close()` | `sess.close()` | 会话关闭即释放其全部 pin 与 reservation |
| `get_stats()` | `sess.stats()`（`kvpool_sdk_*`）加适配层自己的命中计数 | |

### 5.1 prefetch 策略

| 策略 | kvpool 侧 |
|---|---|
| `best_effort` | 不等待：`batch_get` 直接 `acquire`，只拿当下 ready 的前缀；pending 的块继续在后台填充到本节点 host 池，下一次查询直接命中 |
| `wait_complete` | 等 `query_ready{tag}`（daemon 至迟在 `--query-notify-timeout-ms`，默认 10 s 后推送），再 `acquire` |
| `timeout` | 等 `query_ready{tag}`，最长为 SGLang 的预取超时；超时后按 best_effort 取已就绪部分 |

`operation.is_terminated()` 时直接返回已完成的部分即可，未用的 pending 块不需要撤销（daemon 填充不属于任何会话）。

### 5.2 TP 对齐（`all_reduce(MIN)`）

每个 rank 的会话独立查询与读取，命中数可能不同（非 MLA 各 rank 的 key 不同；或某 rank 查询时块恰好被驱逐、拉取被拒）。SGLang 在命中查询后与读取完成后各做一次 `MIN`，kvpool 侧无需协调：各 rank 只读 MIN 之内的页，lease 各自独立 pin、各自释放。测试 `test_tp_ranks_agree_on_the_minimum_hit` 覆盖 MLA（rank 0 写、两 rank 读到同样 6 页）与非 MLA（rank 1 只存了 4 页，两 rank 都只取 4 页）。

### 5.3 写入时的"已存在"与"无空间"

`Reservation.slots` 中的 `None` 有两种原因：key 已存在（或正被别人写入），或池中没有空间；`Reservation.present` 与 `Reservation.full` 分别给出两者的个数（contract §4.4）。L3 `set` 需要前者算成功、后者算失败，映射直接按计数判定，不再额外查询：

- `full == 0`：所有无槽位的 key 都已存在，整批成功；
- `full > 0`：无槽位的 key 一律报失败。只有 `present == 0` 时这是精确的；两种原因混在同一批时计数不能对应到具体 key，已存在的页也报失败，SGLang 之后可能重写——重写时 `reserve` 会把它计入 `present`，结果仍正确，只多一次 `reserve`。

需要逐 key 精确区分时，可在 `Reservation` 上补每槽位原因，非必需。

## 6. host 池的共享方式与零拷贝

- SGLang 的 L2 host 池（`HostKVCache`）是 SGLang 自己分配的内存；kvpool 的 host 池是 daemon 的 memfd，由 worker 会话映射进本进程（`PoolHandle.slot_addr`）。两者是**两块内存**，所以 L3 路径上的 `batch_get_v1/batch_set_v1` 是一次 host→host `memcpy`（槽位 ↔ SGLang host 页），不经过 daemon、没有 RPC 搬数据；SGLang 所说的"zero-copy 接口"指的是后端直接写 host 池、不经中间张量，这一点成立。
- 真正省掉这次拷贝需要让 kvpool 槽位直接成为 L2，或用 `TransferEngine` 直接做 kvpool 槽位 ↔ GPU（跳过 SGLang 的 L2），两者都要改 SGLang 的 HiCache 控制器，不在 v2.0.0 范围。
- 同节点多个 SGLang 实例共享同一个 kvpool host 池（每个实例一个会话），跨节点经 daemon 的 RDMA 拉取；SGLang 的 L2 仍各自私有。
- NUMA：会话 hello 声明 `numa`，写入落在本 NUMA 分区（B25）；SGLang rank 应以其 GPU 所在 NUMA 连接。

## 7. 故障与生命周期

| 情况 | kvpool 行为 | 对 SGLang 的表现 |
|---|---|---|
| daemon 不可达 / 重启中 | 会话 detached，所有调用返回未命中（`status="detached"`），后台重连 | `batch_exists` 返回 0，`get` 为 None，`set` 为 False；不抛异常 |
| daemon 重启（新 epoch） | 断开时全部 lease/reservation 以 `gone` 丢失；重连后 `pool()` 返回新 `PoolHandle` | 适配层每次读写前取 `sess.pool()`，epoch 与 lease/reservation 的 epoch 不符即放弃 |
| lease 过期 | 会话本地按 TTL 标记 `lost="expired"` | 读后检查，丢失则整批作废 |
| 远端块只在对端磁盘 | 源端先提升再拉取（contract §4.5） | 对 `batch_exists` 透明，表现为 pending |

## 8. 路由与 GPU 事件（可选）

- `RouterClient.route(RouteRequest(id, schema, keys=..., group=...))` 接受 key 输入，router 不需要知道 key 是怎么算的。frontend 用 SGLang 同样的 `get_hash_str` 链算页哈希并按 §3 转换，即可与 L3 写入的 key 对上。
- GPU 视图：SGLang 的 KV events（BlockStored/BlockRemoved，带页哈希）按 §3 转成 `GpuEvent.stored(group, parent, keys)` / `removed`，随会话 `report` 上报；收到 `gpu_resync_requested` 时上报 `GpuEvent.snapshot`。这需要一个 scheduler 角色的会话（带 `ReplicaSpec`），与 L3 的 worker 会话分开。
- 若 frontend 不能算 SGLang 哈希，只能以 token 输入由 kvpool 规则算 key，此时 router 的前缀匹配与 L3 中的 key 不一致，只能做负载放置（`cacheable=False` 效果相同）。

## 9. 无需改核心 / 需要注意

| 类别 | 项 |
|---|---|
| 无需改核心 | 全部 `HiCacheStorage` 方法；三种 prefetch 策略；MLA 单 rank 写；TP `MIN` 对齐；跨节点命中（query 自带拉取）；磁盘层命中（query 自带提升）；故障时按未命中处理；router 的 key 输入与 GPU 事件 |
| 语义差异，需在适配层处理 | key 来自 SGLang 哈希而不是 SDK（§3）；非 MLA 用每 rank 独立 key 而不是 PerRank 组（§3）；page_size 与 block_tokens、页字节与 bytes_per_block 必须一致，布局计入 fingerprint（§4）；L3 读写是一次 host→host 拷贝（§6）；`clear` 不提供 |
| 建议的小改进（非必需） | `Reservation` 补每槽位的无槽位原因，使混合批次精确（§5.3） |
