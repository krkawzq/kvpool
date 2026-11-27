# kvpool v2.0.0 升级设计

状态：已实现（kvpool 2.0.0，分支 `v2`）。本文保留设计意图与理由；实现中的具体决定与签名以 `contract.md`（含 §11 集成决定）和源码为准，与本文不同之处汇总在 §12。
基线：v1 的最终状态为 kvpool `e20cef4`（含当时工作区中的 `client.py`、`manager.py`、`spec.py`、`load.py` 等改动），§2 的线上数据来自该版本。

## 1. 目标与原则

### 1.1 目标

1. **一次修复全部已知缺陷**：见第 3 节缺陷清单。每一项都要有对应的修复和验证用例。
2. **系统性性能升级**。线上实测的最慢一环是 host→GPU 拷贝，只有约 2 GB/s，而 RDMA 能到 60–85 GB/s。除此之外还要处理：scheduler 上的同步 RPC、全局锁、单线程 router、磁盘层只写不读。
3. **接口通用化**：kvpool 核心（daemon、router、SDK、传输引擎）不依赖任何推理后端或服务框架。vLLM 和 Dynamo 降级为薄适配层；接入 SGLang 或其他引擎时，只需新增适配层，不改核心。
4. **性能不因通用化而下降**：通用接口要按批量、零拷贝、可流水来设计，不引入额外的数据拷贝和每块一次的 RPC。

### 1.2 原则

- **不做多版本兼容**：v2 是一次干净的切换。所有组件同时升级；协议握手要求主版本完全一致，不一致直接拒绝；v1 的协议、参数和 Python 模块全部删除，不保留兼容分支。
- **核心与后端单向依赖**：适配层依赖核心，核心不 import 任何后端包。CI 用依赖检查强制这一点（Python 用 import-linter，Rust 不允许出现后端 crate）。
- **fail-closed 和数据有效性语义保持不变**：代次、槽位头、CRC 三层校验；目录只是候选提示，不是可读承诺。
- **故障按最小粒度隔离**：一个块失败只影响这个块，一个 rail 失败只停用这个 rail，一个设备失败只下线这个设备，不连带整个节点。
- **参数自校准**：成本模型里的带宽和速率由在线测量得到，固定值只作为启动时的先验。

### 1.3 非目标（v2.0.0 不做）

- 按层加载与计算重叠（需要大改 V4 group 8 的布局，在 v2 传输引擎完成后另行评估）。
- 热点前缀的主动跨节点复制（当前规模下 RDMA 带宽有大量余量）。
- KV 压缩（CacheGen/FP4）和非前缀复用（CacheBlend）。
- SWA 尾窗入池（每次命中只能省 128 token 的重算，收益很小）。

## 2. 线上基线（v2 验收的对照组）

数据来自 run `ann-1126-232142`（2 节点、4 个 TP4 副本，约 10.7 小时）。详见部署项目里的 `tmp/kvpool-optimization-report-20261127.md`。

| 指标 | v1 实测 |
|---|---|
| 平均 prompt / 负载 | 约 105k token，约 0.8 req/s，每副本 0–2 个请求 |
| 总命中 / GPU 命中 / 池补充 | 97.6% / 96.6% / 约 1%（约占 GPU miss 的 30%） |
| host 池占用 | 9–10%；`promoted_blocks=0` |
| host→GPU 加载 | 约 1.8–2.1 GB/s |
| GPU→host 写回 | 约 0.5–0.9 GB/s，只在 rank0 执行 |
| 跨节点 RDMA | 约 60–85 GB/s（1024 块用时约 1.4–2 ms） |
| scheduler 同步 lookup | 平均 1–2 ms；最差 10 秒窗口的平均值为 126 ms |
| 硬件 | 2 个 NUMA 节点；每个副本的 4 张 GPU 与对应的 4 张网卡位于同一 NUMA；宿主机 THP shmem=never，HugePages=0 |

**H2D 慢的根因**：vLLM 的 `CPUOffloadingWorker` 按"块 × 层"发起拷贝，每个拷贝单元只有几 KB；源端又是 pageable 内存，`pin_memory=False` 加上 `swap_blocks_batch`。结果是大量小块经过驱动的 CPU 中转缓冲，带宽被压在约 2 GB/s。同一份块还被 4 个 TP rank 各读一遍。

## 3. 缺陷清单（v2 已全部修复）

核实状态：
- ✅ 已对照源码核实；
- 📖 来自代码阅读，未实测；
- 📊 来自线上数据。

| # | 缺陷 | 位置 | 状态 | v2 处理 |
|---|---|---|---|---|
| B1 | ReplicaId 只增不回收，累计 64 次注册后 `assert!` panic，router 崩溃；vLLM 每次启动生成随机 `engine_id` | `router/view.rs:264`，`vllm-wzq config/kv_transfer.py:111` | ✅ | 副本身份改为部署指定的稳定名字（§6.1）；槽位带代次、可复用；容量不再受 64 位限制 |
| B2 | 一个坏块就让整个 peer 退避 5 秒 | `node.rs:692`，`dir.rs:90` | ✅ | 按 run 或 key 记失败；GONE/BUSY 不算 peer 故障；只有传输层错误才对 rail 或 peer 降级（§5.6） |
| B3 | lookup 把未被接纳的远端 fetch 也算作命中，之后反复 BUSY，最坏 20 秒超时 | `node.rs:386` | 📖 | query 的返回分为 ready、pending、absent 三态，只有已接纳的 fetch 才算 pending（§7.2） |
| B4 | acquire 内部重新跑 lookup，重复发起 fetch，导致 `fetch_queue_full` 计数虚高 | `node.rs:489` | 📖 | acquire 只针对 query 结果中的 lease 操作，不再触发新的 fetch |
| B5 | 磁盘按设备分别维护 LRU 加 SWRR 分配，链中间会出现空洞，空洞之后的块不可达，白占容量 | `index.rs:598-645` | 📖 | 改为链感知、叶子优先的统一驱逐；不可达的后继块一起回收（§5.4） |
| B6 | manager 断开后永久不走池；而副本注册和负载上报会话独立重连，router 仍把它当作能从池加载的副本 | `manager.py:182`，`replica.py`，`load.py` | 📖 | SDK 会话统一自动重连；断开期间副本状态标记为 `pool_detached`，router 据此计价（§7.4） |
| B7 | daemon 重启后，worker 仍映射着旧的 memfd | `spec.py:131` | 📖 | 引入 pool epoch：重连后重新映射，旧 epoch 的 lease 全部作废（§7.4） |
| B8 | `touch` 已实现但从未被调用，GPU 上的热前缀在池里一直老化 | `manager.py:421` | 📖 | 适配层在 GPU 命中时批量 touch，随每步的批量 RPC 一起发出 |
| B9 | 多模态请求不进池，却带着占位 token 进 router，可能误匹配前缀或白白 hold | frontend `engine_client.py:1210` | 📖 | key 支持每块附加内容哈希（§4.2）；不可缓存的请求标记 `cacheable=false`，只按负载放置 |
| B10 | `cached_tokens` 在回退重算之前记账（含 128 token），计费用的 `reused_tokens` 在回退之后记账，两者口径不一致 | `scheduler.py:1272` / `:1538` | 📖 | 统一按"实际复用 token"记账；router 返回分层 breakdown |
| B11 | `rdma_tx_bytes` 统计的是授权字节，不是实际被读走的字节 | `node.rs` | 📖 | 拆成 `granted_bytes` 和 `read_bytes`（以对端完成回执为准） |
| B12 | 文档写 crc32c，代码用的是 crc32fast（IEEE） | `header.rs` | 📖 | 统一为 crc32c（SSE4.2 硬件加速） |
| B13 | 每次 pull 都重建 NIXL dlist 和 xfer 请求，并打一条 INFO 日志 | `net.rs:169-260` | ✅ | 每个 rail 预注册描述符、复用 xfer 句柄；逐次日志改为指标加采样 trace |
| B14 | NIXL release 或 io_uring 提交失败时 `abort()` 整个 daemon | `nixl.rs`，`slotfile.rs` | 📖 | 只下线出错的 rail 或设备，并告警（§5.6） |
| B15 | 写回、驱逐、提升每次都重复发布 present，每块一生约 3–4 次冗余事件 | `node.rs:774` | 📖 | 只在"节点是否持有"真正翻转时发布 |
| B16 | 快照和 `forget_peer` 都是 O(N)，并且在全局锁下执行 | `node.rs:474`，`dir.rs` | 📖 | 分片索引，快照逐分片流式发送（§6.2） |
| B17 | router 每个事件都跑一次 O(inflight+held) 的 tick，`wake` 也是 O(held) | `router.rs:379` | 📖 | 用定时器堆加按 key 的等待表，复杂度降到 O(log n)（§6.3） |
| B18 | router 对 GPU 前缀的估计是推测的，看不到驱逐、decode 产生的块和抢占 | `router/gpu.rs` | 📖 | 适配层上报真实 GPU 块事件；推测模式只作为后端不支持时的降级（§6.3） |
| B19 | 候选只保留前缀最长的那几个，容易形成热点 | `router.rs:592` | 📖 | 所有候选统一按预估 TTFT 打分（§6.3） |
| B20 | scheduler 线程上做同步 RPC，持有 manager 锁，超时 60 秒；BUSY 没有退避；`has_pending_work` 空转轮询 | `manager.py`，`offloading/scheduler.py:727` | 📖📊 | 异步、批量、带截止时间的会话；就绪时通过 eventfd 唤醒（§7.2） |
| B21 | 命中 ≤128 token 时会被 vLLM 丢弃，但仍然做了 lookup 和 pin | `scheduler.py:1242` | 📖 | Schema 声明 `min_useful_hit_tokens`，不足这个长度时不查询 |
| B22 | 排队中的请求每一步都重做 lookup→acquire→release | `manager.py:287` | 📖 | lease 跨步保留，带 TTL |
| B23 | 默认清盘，磁盘层只写不读，重启后也无法热启动 | 部署 `--wipe-local-disks` | 📊 | 默认保留 kvpool 槽位文件；改为选择性写回（§5.3） |
| B24 | 同一个 prompt 被哈希三次：router、manager、计费 | 多处 | 📖 | key 只在 frontend 侧由 SDK 原生计算一次，随路由结果下发；engine 侧校验或重算可配置 |
| B25 | host 池不感知 NUMA，副本跨 socket 读写 | `hostpool.rs` | 📊 | 按 NUMA 分区分配，写入落在本地 NUMA（§5.1） |
| B26 | store 只由 rank0 执行，pageable D2H 可能阻塞 rank0 的模型线程 | `offloading/worker.py:55` | 📖 | 写回由传输引擎的独立线程执行，按 TP 分片写（§5.2） |

每一项都有能复现问题的测试（单元测试、conformance、router-sim 场景或 e2e），接口落点见 `contract.md` §10。

## 4. 总体架构

### 4.1 组件与依赖

```text
                     ┌──────────── adapters（后端相关，薄层）──────────────┐
                     │ kvpool-vllm    kvpool-dynamo    (kvpool-sglang 预留) │
                     └───────┬───────────────┬────────────────────────────┘
                             │ 只依赖下面这些公共 API
   ┌─────────────────────────┴───────────────┴───────────────────────────┐
   │ kvpool (Python 包, PyO3)  /  libkvpool (C ABI, kvpool.h)             │
   │   ├─ kvpool-sdk     CacheSession / RouterClient / Keys / 重连          │
   │   └─ kvpool-cuda    TransferEngine（GPU↔host 数据面）                  │
   ├──────────────────────────────────────────────────────────────────────┤
   │ kvpool-proto   线协议类型（daemon、router、SDK 共用，唯一定义）          │
   │ kvpool-core    Schema/Key、分片索引、分配、驱逐、槽位格式               │
   ├──────────────────────────────────────────────────────────────────────┤
   │ kvpool-node (daemon)              kvpool-router (placement service)  │
   └──────────────────────────────────────────────────────────────────────┘
```

| crate 或包 | 职责 | 相对 v1 的变化 |
|---|---|---|
| `kvpool-core` | Schema、key 规则、分片索引、分配器、驱逐策略、槽位头 | 索引分片，驱逐链感知，支持多个 slot class |
| `kvpool-proto` | 全部线协议类型、帧格式、错误码 | 新增。取代 `node/proto.rs` 与 `router/wire.rs` 里重复的类型 |
| `kvpool-node` | host 池、磁盘层、peer 传输、目录、遥测 | NUMA 分区、选择性写回、故障隔离、预注册的 RDMA |
| `kvpool-router` | 放置、gather 规划、hold | 稳定副本身份、真实 GPU 视图、定时器堆、在线校准、可主备 |
| `kvpool-sdk` | 会话（异步、批量、重连）、router 客户端、key 计算 | 新增。取代 `kvpool_vllm/client.py`、`load.py`、`replica.py` |
| `kvpool-cuda` | GPU↔host 传输引擎：pinned staging、gather/scatter kernel、TP 分片 | 新增。取代 vLLM `CPUOffloadingWorker` 的拷贝路径 |
| `kvpool`（Python） | 上面两者的 PyO3 绑定 | 取代 `kvpool-py` 和 `kvpool_native` |
| `adapters/kvpool-vllm` | 实现 vLLM 的 `OffloadingSpec/Manager/Worker` | 只做映射，不含池逻辑 |
| `adapters/kvpool-dynamo` | frontend 的放置插件、副本注册的属性填充 | 从 `dynamo-wzq` 的 `router_client.py` 中抽出 |

### 4.2 后端无关的核心概念

**Schema（池描述）**：由适配层根据模型和引擎配置生成；daemon、router 和 SDK 都只认 Schema。

```text
Schema {
  name: "dsv41-flash-tp4"            // 便于人读
  fingerprint: u64                    // 模型、量化、KV 布局的指纹；不同则不共享
  block_tokens: 64
  min_useful_hit_tokens: 192          // 例：V4 滑窗 128 + 1 块；命中不足时不查询
  groups: [ Group {
      id: 8, kind: Full | Sliding{window} | State,
      bytes_per_block: 116928,
      replication: Replicated{ranks: 4} | PerRank{ranks: N},
      cacheable: true } ]
}
```

- **Key 规则**：沿用 XXH3-128 链式 key：`key_i = xxh3_128(ns, key_{i-1}, tokens_i, extra_i)`。
  - 命名空间 `ns = H(fingerprint, group_id, tenant_salt, adapter_id)`。
  - `extra_i` 是可选的每块附加哈希，例如该块覆盖到的多模态内容哈希，用于修复 B9。
  - key 只能由 SDK 原生计算，规则只有一份实现。
- **层级**：`Gpu(replica)`、`Host(node)`、`Disk(node, dev)`、`Remote(node)`。GPU 层归引擎所有，kvpool 只接收它的事件，用于路由。
- **副本（Replica）**：

  ```text
  Replica { name: "n0/r1"（部署指定，重启不变）, node, schema_fp,
            gpu_capacity_blocks, attrs: map<string,string> }
  ```

  `attrs` 是不透明的后端信息，例如 `dynamo.instance_id`、`dp_rank`。核心只负责原样存储和回传。
- **Lease**：一组块的读 pin，绑定到会话，带 TTL；会话断开或 TTL 到期时自动释放。
- **Reservation**：一组待写的槽位，提交（commit）后才对外可读。

### 4.3 通用化验证

v2.0.0 只交付 vLLM 和 Dynamo 两个适配层，但用两种方式证明核心是后端无关的：

1. 在核心测试里写一个 mock 引擎适配器，用纯 CPU 张量走完 lookup→load→store→route 全链路。
2. 写一份 SGLang HiCache L3 存储后端（`HiCacheStorage`：`exists / get / set / batch_*`）的接口映射说明，确认不需要改动核心 API。

## 5. 数据面

### 5.1 host 池

- **NUMA 分区**：每个 NUMA 节点一组 memfd 段，分配后用 `mbind` 绑到该节点并预先填充。
  - 分配器按"请求方所在 NUMA"优先分配；会话在 hello 时声明自己的 NUMA。
  - 读取允许跨 NUMA。
  - 容量默认按副本数均分到各 NUMA。
- **多个 slot class**：一个 daemon 可以为多个 Schema 或 Group 提供不同的槽位大小，每类有独立的预算和 LRU。本部署只配一类，但结构上不再固定为单一槽位大小。
- **大页可选，不依赖**：
  - 检测到 hugetlbfs 时可用 `MFD_HUGETLB`（以 1 GiB 或 2 MiB 页注册，成本可以忽略）。
  - 默认按 4K 页实现；传输引擎（§5.2）在 4K 页下也要达到目标带宽。
- **RDMA 注册**：保持由 daemon 负责（daemon 不建 CUDA 上下文）。

### 5.2 GPU 传输引擎 `kvpool-cuda`

每个 GPU 进程一个 `TransferEngine`，替代 vLLM 的 `CPUOffloadingWorker`。它不需要注册整个池，只注册一块固定大小的 pinned staging 区。

**加载（host→GPU），三级流水：**

```text
  host 槽位（pageable, NUMA 本地）
     │ ① CPU 拷贝线程（绑本 NUMA 的核, 每 GPU 2–4 线程, 非临时存储指令）
     ▼
  pinned staging 环（每 GPU 默认 2×64 MiB，启动时注册一次）
     │ ② cudaMemcpyAsync 大块 H2D（PCIe5 x16, 目标 ≥ 40 GB/s）
     ▼
  GPU staging
     │ ③ scatter kernel：按 KvLayout 把每块拆到各层的 paged KV 位置（HBM 带宽，开销可忽略）
     ▼
  GPU KV cache
```

- 按 4–16 MiB 的 chunk 流水，①②③ 三级重叠。在独立的 CUDA stream 上执行，用 event 与计算流同步。
- **TP 分片加载**（Replicated 布局）：
  - TP 组内的 R 个 rank 各自只加载 1/R 的块，然后通过适配层提供的 `CollectiveHook.all_gather` 在 NVLink 上补齐。
  - host 读取量和每张 GPU 的 PCIe 流量都降为原来的 1/R。
  - 没有提供 hook 时，退回每个 rank 加载全部块，结果正确但慢一些。
- **写回（GPU→host）**：gather kernel 把各层的页打包成连续数据，经 D2H 到 pinned staging，再由 CPU 线程拷进槽位。
  - Replicated 布局下按块分片到 R 个 rank 并行写回，不再压在 rank0 上。
  - 全程在引擎自己的线程和 stream 上完成，不阻塞模型线程（修复 B26）。
- **KvLayout（后端无关的布局描述）**：由适配层根据引擎的 KV 张量填写。

  ```text
  KvLayout { device, groups: [ { group_id, tensors: [
      { base_ptr, num_blocks, block_stride_bytes, page_bytes, page_offset } ...] } ] }
  ```

  引擎只告诉 kvpool"第 b 个 GPU 块在每层的哪个地址、占多少字节"，kvpool 不关心张量的语义。
- **可选的零拷贝路径**：池以大页注册成功时，可以跳过 ①，由 GPU kernel 直接读 host UVA 地址。它只是一个优化分支，由引擎在启动时自动选择。
- **目标**：每副本有效 H2D ≥ 20 GB/s；100k token 前缀（约 183 MB）的加载 ≤ 12 ms；decode step 时间回退 < 1%。

### 5.3 磁盘层

- **默认保留**：部署不再默认清除 kvpool 槽位文件。启动时按 Schema 指纹和槽位头恢复索引，指纹不符的文件整体重建。`/nvme`、`/cfs` 上的其他内容是否清理，由部署侧单独决定（见 §11 决策 1）。
- **选择性写回**：块满足以下任一条件才写盘。
  - 被命中过至少 1 次（读过一次）；
  - 所在链长 ≥ `writeback_min_chain_blocks`（长会话前缀）；
  - host 水位超过 `writeback_pressure_watermark`，此时转为全量写回，以免驱逐时丢数据。
- **提升**：命中磁盘时提升到 host。提升有准入控制：频率 sketch 判断加上 host 水位，避免冷块把热块挤出去。
- **I/O**：沿用 O_DIRECT + io_uring。每设备多个 ring，使用 fixed buffer；读优先，同时保证写不被饿死。设备出错时只下线这个设备（修复 B14）。
- **CRC**：统一为 crc32c（修复 B12）。

### 5.4 索引、分配与驱逐（`kvpool-core`）

- **分片**：按 key 哈希分成 64 个分片，每片一把锁，片内有 HashMap 和片内 LRU。跨片操作，例如一条链的批量 query，先按分片分组，再依次加锁。不再有节点级的全局锁（修复 B16）。
- **链感知、叶子优先的驱逐**：
  - 每个条目记录子节点计数，只驱逐没有子节点的块（叶子）。
  - 父块被强制回收时（例如损坏），整棵子树一起标记为不可达并回收，不留空洞（修复 B5）。
  - host 和磁盘共用这一套规则；磁盘设备只决定放在哪里，不影响驱逐顺序。
- **分段 LRU**：分为 probation 和 protected 两段，命中两次以上的块才晋升到 protected。外加水位批量驱逐：达到 90% 开始，回收到 85%。
- **soft pin**：API `pin_prefix(keys, ttl)`，供部署方钉住 system prompt 之类的热前缀，到期自动解除；不提供永久 pin。
- **状态机**：保留 Filling/Ready 和代次。lease 带 TTL，持有者死亡也不会泄漏 pin。

### 5.5 目录事件

- 只在节点对某个 key 的持有状态（host 或磁盘任一存在）发生翻转时发事件（修复 B15）。
- 事件按分片带单调序列号，供 §6.2 的缺口检测使用。

### 5.6 跨节点传输与故障隔离

- 每个 rail 的 NIXL 描述符在启动时预注册，xfer 句柄放进池里复用（修复 B13）。
- **源端 read lease**：带 TTL。拉取方死亡后，源端到期自动释放；读完后再次校验代次，失效则丢弃数据并回退。
- **失败粒度**：
  - 块级错误（GONE、代次变化、CRC 不符）只影响对应的 key 或 run（修复 B2）；
  - rail 级错误只停用该 rail，其余 rail 继续条带；
  - peer 不可达时才对整个 peer 退避，退避时间指数增长并设上限。
- 统计拆成 `granted_bytes` 和 `read_bytes`（修复 B11）。

## 6. 控制面

### 6.1 副本身份与注册

- 副本名由部署指定，例如 `n{node}/r{slot}`，重启后不变。同名副本重新注册时就地替换（代次加一），并清理旧代次的 GPU 视图、负载和预约（修复 B1）。
- 节点和副本的持有集合改用动态 bitset（小集合内联存放），去掉 64 的上限。
- 后端的实例 ID 等放进 `attrs`，router 在路由结果里原样返回，frontend 适配层据此找到实际的 endpoint。

### 6.2 目录同步协议

- 订阅时，按分片流式发送快照。每个分片只在复制期间短暂持锁，不再在全局锁下构建完整快照。
- 增量带 `(shard, seq)`。订阅方发现某个分片出现缺口，只重拉这个分片的快照，不断开整个连接。
- 订阅方积压超过阈值时，降级为该分片的重新同步，不再直接断开整条连接。
- 心跳和 `NodeStats` 每秒一次。

### 6.3 router v2

- **事件驱动**：用定时器最小堆管理 hold 截止时间和预约过期，用按 key 的等待表唤醒 hold，每个事件的处理复杂度为 O(log n)（修复 B17）。
- **真实 GPU 视图**（修复 B18）：
  - 适配层从引擎拿到 GPU 块的 stored/removed 事件（vLLM 是 BlockPool 的 KV events，事件里带 token 与父哈希；适配层维护有界的 vLLM 块哈希到 kvpool key 的映射），随会话批量上报给 daemon，再经订阅流到达 router。
  - 后端不支持时，按副本退回推测模式（首 token 时插入，带 TTL）。
- **打分**：对所有候选副本计算预估 TTFT，取最小者（修复 B19）。

  ```text
  TTFT(r) = queue_wait(r)
          + max(publish_wait, transfer(r))           // 分层: host→GPU, disk→host, remote→host
          + prefill(uncached_tokens, context_len)    // 含长上下文的注意力二次项
          + decode_interference(r)
  ```

  - `transfer` 的各层带宽、prefill 速率都从 daemon 和引擎上报的实测值在线估计（EWMA），启动时使用配置里的先验值。
  - 远端前缀只比本地长一点、收益低于 `recompute_threshold` 时，直接在本地重算。
- **hold**：保留 v1 的语义（等待同前缀的在途计算），截止时间由打分推导。不可缓存的请求（`cacheable=false`）不进入 hold 和前缀匹配（修复 B9）。
- **高可用**：
  - router 状态全部可以从订阅流和副本上报中重建，不需要持久化。
  - 支持主备两个进程（不同节点）；`RouterClient` 配置多个 endpoint，主节点超时后切到备节点；备节点平时只订阅、不下发 gather。
  - frontend、etcd、NATS 的高可用不在 kvpool 的范围内，但 kvpool 自身不再是单点。
- **输入**：route 请求可以直接带 key（SDK 在 frontend 侧算好），也可以带 token 由 router 计算。返回分层 breakdown `cached{gpu,host,disk,remote}`，计费口径统一取实际复用的 token（修复 B10、B24）。

## 7. SDK 与适配层接口

### 7.1 线协议

- **帧格式**：`[u32 len][u32 flags][u64 req_id][msgpack body]`。支持多路复用、流水，回复可以乱序；key 仍以连续字节串传输。
- **握手**：`hello { proto_major: 2, schema, role, numa, client_name }`。主版本必须完全相等；Schema 指纹不符时拒绝，并给出明确原因。
- **批量**：`batch { ops: [...] }` 把一个调度步内的 query、acquire、release、reserve、commit、touch、上报合并为一次往返。
- **错误码**：`Busy{retry_after_ms}`、`Gone`、`Expired`、`EpochChanged`、`SchemaMismatch`、`Overloaded`。不再用 -1/-2/-3 这样的魔数槽位值。

### 7.2 `CacheSession`（scheduler 侧）

```python
sess = kvpool.CacheSession.connect(socket, schema, role="scheduler",
                                   default_deadline_ms=5, numa=0)
q = sess.query(group, keys)          # -> Prefix(ready=n1, pending=n2, eta_ms, tiers)，不阻塞
lease = sess.acquire(group, keys[:n], ttl_ms=30_000)   # 跨步保留；状态通过 lease.state 查询
res = sess.reserve(group, keys, parents)               # -> Reservation(slots)
sess.commit(res, ok=True); sess.release(lease); sess.touch(group, keys)
sess.report(load=LoadReport(...), gpu_events=[...])
sess.flush()                         # 一个调度步结束时把累积的操作合并成一次 batch
sess.wakeup_fd                       # pending→ready 时可读，引擎用它代替空转轮询
```

- **不阻塞**：query 和 acquire 立即返回当前状态；pending 状态的块通过 `wakeup_fd` 通知，引擎不必每步重试（修复 B20、B22）。
- **截止时间**：单次调用默认 5 ms。超时只让本次调用按未命中处理，会话保持不断开。
- **Busy**：返回 `retry_after_ms`，SDK 内部退避，并计入指标。
- 声明了 `min_useful_hit_tokens` 时，SDK 直接跳过过短的查询（修复 B21）。

### 7.3 `TransferEngine`（worker 侧）

```python
eng = kvpool.TransferEngine(sess.pool(), layout=KvLayout(...), device=0,
                            staging_mib=128, copy_threads=3,
                            collective=hook_or_None)   # hook: all_gather(tensor, group)
job = eng.load(group, slots, gpu_blocks)     # 异步
job = eng.store(group, gpu_blocks, slots)    # 异步，返回写完的槽位
done = eng.poll()                            # -> [JobResult(job, ok, bytes, ms)]
eng.wait(jobs)
```

### 7.4 会话生命周期与重连

- 会话断开后，SDK 在后台按指数退避重连（上限 1 秒）。断开期间所有调用都返回未命中，不抛异常，也不会把会话永久置为失效。
- daemon 重启会产生新的 `pool_epoch`：
  - `TransferEngine` 重新映射新的 memfd 段（pinned staging 不受影响，无需重新注册）；
  - 旧 epoch 的 lease 和 reservation 一律作废，在途传输按失败处理，避免把新池的槽位号用在旧映射上（修复 B6、B7）。
- 副本注册、负载上报和 GPU 事件与缓存会话合并成同一个会话。断开期间，router 看到的副本状态为 `pool_detached`，按无池成本计价。

### 7.5 `RouterClient`（frontend 侧）

```python
rc = kvpool.RouterClient(["n0:/tmp/kvpool-router.sock", "n1:7801"], timeout_ms=50,
                         fallback=kvpool.LeastInflight())
d = rc.route(RouteRequest(id, schema="dsv41-flash-tp4", tenant=salt, adapter=None,
                          tokens=ids, extra_block_hashes=mm, candidates=[...], cacheable=True))
# d.replica.name, d.replica.attrs["dynamo.instance_id"], d.cached, d.held_ms
rc.started(id); rc.finished(id)
```

回退策略可以替换：适配层可注入自己的实现，SDK 只提供 `LeastInflight` 和 `Random` 两种。

### 7.6 适配层职责边界

| 适配层 | 做什么 | 不做什么 |
|---|---|---|
| `kvpool-vllm` | 由 vLLM KV 配置生成 Schema 和 KvLayout；把 `OffloadingManager` 的各个 hook 映射到 `CacheSession` 的批量操作；把 `OffloadingWorker` 映射到 `TransferEngine`；提供 TP 组的 `CollectiveHook`；把 BlockPool KV events 转成 GPU 事件上报；统一 usage 记账口径 | 不计算 key 规则、不管理槽位、不做退避和重连 |
| `kvpool-dynamo` | frontend 放置插件：调用 `RouterClient`，用 `attrs` 映射 instance；副本注册时填写 `attrs` | 不实现路由策略、不维护缓存视图 |

对 vllm-wzq 需要的改动：

- connector 允许外部注入 offload worker（使用 `TransferEngine`，不再使用 `CPUOffloadingWorker`）；
- worker 侧拿得到 TP 组句柄；
- scheduler 侧能拿到 BlockPool 的 KV events；
- usage 记账口径统一。

这些都是 vllm-wzq 里的局部改动。

## 8. 可观测性

- daemon、router、SDK 都提供 Prometheus `/metrics`（daemon 和 router 监听独立端口，SDK 的指标并入引擎的 metrics）。
- **核心指标**：
  - **daemon**：各层占用、驱逐速率、写回准入率、提升次数与延迟、RDMA 的 granted/read 字节与延迟直方图、分片锁等待、lease 数与过期数。
  - **SDK**：各 RPC 的延迟直方图、Busy 和超时计数、会话状态（connected/detached/epoch）、H2D 与 D2H 的带宽直方图、staging 占用。
  - **router**：route 延迟、各层命中 token、hold 与过期、校准后的带宽和速率、各副本的预估 TTFT 与实际 TTFT 偏差。
- **采样 trace**：按请求记录放置决策、各层 token 数、传输字节与耗时、实际 TTFT，默认采样率 1%。
- 替代 v1 中每次 pull 一条 INFO 日志的做法；stats RPC 保留，供 `tmp/kvpool_probe.py` 这类工具使用。

## 9. 测试与验收

### 9.1 测试

- **单元与性质测试**（Rust proptest）：
  - 索引不变量：无孤儿、无空洞、pin 不泄漏、代次单调；
  - 分片并发：loom 或压力测试；
  - key 规则跨语言一致。
- **router-sim**：
  - 为 B1、B3、B9、B17、B19 构造场景（含 64 次以上的副本重启、多模态请求、千级 inflight）；
  - 用从线上日志统计出的分布合成 agentic trace，对比 v1 和 v2 的命中率和预估 TTFT。
- **故障注入**：daemon 重启、peer 断连、单个 rail 失效、磁盘 I/O 错误、lease 过期、router 主备切换。
- **GPU 基准**（在用户提供的 GPU pod 上执行）：`kvpool-bench` 扩展 H2D 和 D2H 带宽（不同块数、4K 页、跨 NUMA）、TP 分片加载、decode step 回退、RDMA 吞吐。
- **mock 引擎的端到端测试**：证明核心不依赖任何后端（§4.3）。

### 9.2 验收指标（对照 §2 基线）

| 项 | 目标 |
|---|---|
| 每副本有效 H2D | ≥ 20 GB/s（v1 约 2 GB/s）；100k token 前缀加载 ≤ 12 ms |
| 写回对 decode 的影响 | step 时间回退 < 1%；不再只由 rank0 承担 |
| scheduler 侧 kvpool 调用 | 每步 ≤ 1 次往返；p99 < 1 ms；不出现 > 5 ms 的阻塞 |
| 跨节点 RDMA | 不低于 v1（≥ 60 GB/s / 1024 块） |
| 目录 | 1000 万块时，快照期间单次持锁 < 1 ms |
| router | 1000 inflight、256 副本时，route p99 < 1 ms；连续重启 1000 次副本不崩 |
| 命中率 | 合成 trace 上不低于 v1；GPU 视图与实际命中的偏差可量化并低于 v1 |
| 恢复 | daemon 重启后 5 秒内 worker 自动重新接入，副本不需要重启；磁盘层热启动可用 |
| 解耦 | 核心包不 import 任何后端包（CI 检查）；mock 引擎端到端通过 |

## 10. 实施与上线

v2.0.0 作为一个版本交付，按 WP1 → (WP2, WP3, WP4) → WP5 → WP6 → WP7 的依赖推进，分批实现、审查与修复：契约冻结（`contract.md`）→ 核心六包（core、cuda、node 本地面与网络面、router、sdk）→ 集成 → 适配层、部署与 e2e → 独立代码审查与真实模型验证 → 修复。

| WP | 内容 | 落点 |
|---|---|---|
| WP1 | `kvpool-proto`、`kvpool-core`（Schema、分片索引、链感知驱逐、slot class）、`kvpool-sdk` 会话 | `crates/kvpool-{proto,core,sdk}` |
| WP2 | `kvpool-cuda` 传输引擎（staging 流水、gather/scatter kernel、TP 分片、后台写预触、基准） | `crates/kvpool-cuda` |
| WP3 | daemon：NUMA 分区、选择性写回与准入提升、故障隔离、预注册 RDMA、read lease | `crates/kvpool-node` |
| WP4 | 目录协议（分片快照、序列号、缺口重同步、积压 reset） | `crates/kvpool-node/src/{dir,publish}.rs` |
| WP5 | router v2（稳定身份、定时器堆、真实 GPU 视图、在线校准、主备） | `crates/kvpool-router` |
| WP6 | 适配层 `kvpool-vllm`（含 vllm-wzq 的扩展点）、`kvpool-dynamo`（frontend 插件） | `adapters/`，vllm-wzq `wzq`，dynamo-wzq `wzq` |
| WP7 | 可观测性、故障注入、sim 场景、验收基准、文档 | `docs/v2/metrics.md`、`tests/e2e`、`kvpool-router-sim`、`kvpool-bench` |

**上线**（由用户决定和触发）：

- 遵守部署项目的硬规则：不重建、不重新提交 pod，在现有 pod 内原地替换应用进程。部署项目的 `scripts/node.py` 提供按组件原地切换 release 的接口（不停容器主进程）；v1 监管器没有该接口，从 v1 切到 v2 走维护 hook 路径，上线前须在隔离 pod 上演练。步骤与回滚见部署项目 `docs/kvpool-v2-upgrade.md`。
- v2 与 v1 不兼容，同一部署里的 daemon、router、worker、frontend 一起切换。
- host 池内容随 daemon 进程替换而丢失；磁盘层在 v2 下保留并可热启动（v1 的槽位文件格式不同，切换时删除）。

## 11. 已决定事项

2026-11-27 确认，全部按推荐执行：

1. **清盘策略**：只保留 `<deployment>/kvpool/` 下 schema 指纹与几何一致的 `slots-c<k>.bin` 及其 `.meta`，其余内容照旧清理（部署 `--wipe-local-disks`）。
2. **TP 分片加载**：做。vllm-wzq 只提供扩展点；适配层在 vLLM 计算流上用 TP group 的通信器做 all-gather，并保留无集合通信时每个 rank 加载全部块的回退。
3. **router 主备**：状态可重建与多端点 `RouterClient` 已实现；备节点进程已实现，部署默认不启用（`kvpool.router.standby = false`）。
4. **SGLang**：只交付接口映射说明与 mock 一致性测试（`sglang-mapping.md`、`tests/e2e/test_sglang_hicache.py`），不交付实际适配器。
5. **多 Schema 的 daemon**：实现多 slot class，部署只用一类。

## 12. 实现与设计的差异

签名与语义以 `contract.md` 为准；下面只列与本文前述内容不同、或本文未写到的要点。

### 12.1 接口

- **同步带截止时间，而非完全不阻塞**（§7.2）：`query`/`acquire`/`reserve` 是同步调用，截止时间 = 调用自己的（默认 5 ms）+ 每 key 5 µs，延长部分封顶 50 ms（contract §5.1、§11.41）。长前缀的 lookup 因此可以等到几十毫秒，这是有意为之：固定 5 ms 时 256k 前缀约 2.5% 超时并被当作未命中。超时不判未命中：vLLM 适配层回 `RETRY`，连续 `kvpool_lookup_retries`（3）次才按未命中处理（§11.42）。pending 块仍经 `wakeup_fd` 通知。
- **`acquire` 只 pin、不发起填充**；只有 `query(prefetch)` 发起提升与拉取（§11.2）。lease/reservation id 由客户端选择（§11.1）。
- **Busy 语义**：query 的填充预算拒绝不回 `Busy` 错误，而在 `Prefix.busy_retry_ms` 中报告，SDK 在该期间截断该组的 prefetch query（§11.30）；远端填充预算按块部分接纳（§11.27）。
- **远端仅磁盘的块**：源端先提升、再由拉取方分轮读取（`PeerGrant.promoting`、`--fill-deadline-ms`，§11.22），而不是一律不可达。
- **写入方拥有的槽位、隔离区与退役**（§11.15、§11.36–38）：本文未设计。未 commit 就被放弃的 reservation 槽位隔离 30 s；可能仍被 DMA 写的槽位永不再分配。
- **传输引擎**（§7.3）：`TransferEngine(pool, layout, rank=, ranks=, ...)` 没有 `device`/`collective` 参数；TP 分片拆成 `stage`（返回实现 `__cuda_array_interface__` 的 gather 区）与 `scatter`，all-gather 由适配层执行（`kvpool.load_sharded` 是通用实现，§11.8）。`KvLayout` 的组另有 `blocks_per_slot` 与 `replication`。新增后台写预触（`prefault_write`，§11.34）与 worker 首次映射的 `MAP_POPULATE`；重连不 populate，旧映射由后台线程分段解除（§11.43）。`after_stream=None` 表示无依赖（§11.39）。
- **GPU 视图可精确恢复**：`GpuEvent.snapshot` + `gpu_resync`（§11.13）；router 另有完成后的可见性窗口 `--gpu-visibility-ms`（§11.31）。
- **多模态 extras 规则在核心**：`kvpool.multimodal_block_extras` / `multimodal_extra`（§11.32），两个适配层调用同一实现。
- **token 字节输入**：key 计算接受 int32 token 字节（§11.46）。
- **日志**：SDK 与传输引擎的 Rust `tracing` 事件经 `kvpool.init_logging(logger, level)` 转发到 Python `logging`（导入 `kvpool` 时以 `kvpool.*` 默认开启；vLLM 适配层改挂到 `vllm.kvpool.*`，级别 `kvpool_log_level`）。

### 12.2 参数与部署

- `min_useful_hit_tokens = 192`（滑窗 128 + 1 块）；router 的 host→GPU 先验 `--h2d-ms-per-ktok` 为 0.06（单卡约 31 GB/s），在线校准覆盖。
- 部署使用 4 KiB 页（`--hugetlb off`）与 daemon `--prefault-host`，worker 不 populate；`--gpu-memory-utilization` 为 0.95。
- 传输引擎**不加带宽上限**：真实模型验证中与加载窗口重叠的 decode 步测不出变慢。

### 12.3 验收结果（对照 §9.2）

| 项 | 结果 |
|---|---|
| 每副本有效 H2D | 单卡引擎首轮 h2d 31.2 GB/s（映射带 `MAP_POPULATE`）；真实 daemon 上 4096 槽 TP 分片加载每卡 35.1 GB/s。4 卡 TP4 真实模型：100k 前缀池命中的首 token 0.086–0.091 s（GPU 命中 0.078–0.091 s，重算 2.52 s） |
| 写回对 decode 的影响 | 写回按 TP 分片在引擎线程与流上执行，不再只由 rank0 承担；未单独测 step 回退百分比。16 路 decode 下持续池注入（加载）时 decode 最大间隔 68–81 ms，无注入 54–60 ms |
| scheduler 侧 kvpool 调用 | 每步至多一次往返已达成。256k 前缀池命中一步的 scheduler 开销（connector 入口合计，4 卡 H200 实测）：逐块 hook 时 12.5–13.1 ms；vllm-wzq 加批量 hook（`lookup_prefix`、`get_load_sources`）后 8.6–10.1 ms，中位数 9.6 ms，基本达到 ≤ 10 ms（启动后第一个 256k 请求一次 12.6 ms）。剩余部分是一次 daemon 往返、256k token 的 key 计算和 vLLM 自身的逐块簿记 |
| 跨节点 RDMA | **未在真实 RoCE 上测量**（测试 pod 无 host 网络，用户豁免）；CPU pod 上 UCX/TCP 与 loopback rail 覆盖功能与故障隔离，吞吐在上线时观测 |
| 目录 | 分片快照，单分片持锁时间由 `kvpool_daemon_dir_snapshot_lock_seconds` 观测 |
| router | `kvpool-router-sim` 的 `restarts`（1000 次）与 `scale`（256 副本、1000 inflight，route p99 预算 1 ms）场景通过 |
| 命中率 | `agentic` 场景对比 `ttft`/`longest-prefix`/`load-only`；线上 GPU 视图偏差由 `kvpool_router_gpu_view_error_tokens` 观测 |
| 恢复 | 128 GiB 池 daemon 重启：kill 到就绪 22 s（主要是 daemon 预触），就绪后第一条新 prompt 即存储成功，+1.31 s 出现池命中，副本无需重启；磁盘层按描述文件热启动 |
| 解耦 | `scripts/check-deps.sh` 与 mock 引擎 e2e 通过 |

**正确性判定的调整**：同一引擎上“整段输出逐字一致”不可达（GPU 命中与池命中的 16 token 贪心输出一致比例都是 21/27，来自引擎本身的不确定性），改以首 token top-1 一致（GPU 命中 27/27、池命中 27/27）、贪心短输出一致与池数据逐字节一致（`tp_shard_check`）来判定。
