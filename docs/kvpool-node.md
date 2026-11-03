# kvpool-node：节点 KV 池守护进程

每个节点一个进程，节点上所有 vLLM 副本共享它管理的 host 池与磁盘。源码：`crates/kvpool-core`（数据结构）与 `crates/kvpool-node`（进程）。

## 块与 key

- 粒度：DeepSeek-V4.1 只有 64-token 的压缩 KV 组（KV group 8）需要按前缀卸载；其余组（8 个 32-token 滑动窗口组、8-token 压缩器环形缓冲）不进池。
- 一块数据 116,928 B（单份，TP rank 间相同，见 [vllm-integration.md](vllm-integration.md)），槽位 118,784 B，槽位末尾 512 B 是槽位头。
- key（`kvpool-core::key`）：对每个完整块做 XXH3-128 链式哈希，`key_i = xxh3_128(ns ‖ key_{i-1} ‖ tokens_i)`，0 保留为“无父块”。
- 命名空间：`ns = xxh3_64(fingerprint ‖ salt ‖ "\0kvgroup:<group>")`。salt 是 vLLM 请求的 `cache_salt`（Dynamo worker 收到的形式为 `dynamo-cache-salt:<salt>`；无 salt 为空）；LoRA 再追加 `\0lora:<name>\0<path>`。当前指纹 `d5f41a64`。
- 不同模型、布局、租户的块不会共用 key；128 位使误撞可忽略。目录与 router 只用低 64 位（误撞只会多一次失败的拉取，数据都按槽位头校验）。

## host 池

- 一组 memfd（最多 64 段，每段 ≥1 GiB、512 槽对齐即 2 MiB 对齐），在同一段预留地址上首尾相接映射，对 CUDA 与 RDMA 是一整块连续内存；尺寸已封印（seal），副本无法改大小。
- 拆段的原因：内核对单个 shmem 文件的缺页插入是串行的，单文件 1.2 TB 用 32 线程预分配要 265 s。
- 分配时机：默认在第一个 worker 以 `hello{populate:true}` 连接时，按段并行分配整池并在完成后才回复；这发生在副本加载完权重之后，加载期间页缓存不被池挤占。`--prefault-host` 改为启动即分配。RDMA 注册线程也先走同一次分配。
- 大页：映射做了 2 MiB 对齐并 `MADV_HUGEPAGE`，但集群内核（5.10.25-nvidia-gpu）看起来没有透明大页，日志 `shmem_huge_pages` 字段给出实际情况。

## 磁盘槽位文件

- 每个设备一个预分配文件（`--disk path:GiB:weight`，当前 `/nvme` 权重 1、`/cfs` 权重 2，各取设备总容量的 80%），O_DIRECT + io_uring，默认只 `fallocate`（`--prezero` 可选预写零）。
- 槽位头（magic、版本、指纹、key、父 key、数据长度、crc32c、代次）最后写；启动扫描槽位头重建索引，新建的文件跳过扫描。只对恢复出来的块校验 CRC（`--no-verify-crc` 可关）。
- 每个设备的 I/O 线程：读（关键路径上的提升）优先，但连续读满 8 个就让一次写，写回不会饿死。

## 索引与驱逐（`kvpool-core::index`）

- 每块：host 副本 / 磁盘副本（各带状态 Filling/Ready 与代次）、父 key、LRU tick、pin 计数、filler（正在写的 session）。
- pin：读按 session 计数；session 断开即释放其 pin 并放弃其未完成的写。
- 每个发布的块都在后台写回磁盘；写回失败的块保留 host 副本并带退避重试。磁盘选择按权重轮转，首选设备无可回收槽时换设备。
- 驱逐：同一次访问按链深度倒序打时间戳（链尾先走），不会出现链头被删、链尾残留；host 优先驱逐已在盘上的块；按批进行。

## 副本侧操作（控制 Unix socket `/tmp/kvpool-<node>.sock`）

帧格式：u32 小端长度 + MessagePack（命名字段），请求按 `op`、回复按 `kind` 区分，key 列表为 16 字节小端 key 的连接。

| op | 作用 |
| --- | --- |
| `hello{client, populate}` | 返回池几何（槽位数、槽位大小、`segment_slots`、数据长度、指纹），附带全部段 memfd（SCM_RIGHTS） |
| `lookup{keys}` | 本节点连续命中数与 host 命中数；本地缺失时按目录从持有最长续接的单个对端发起拉取，在途块计入命中 |
| `acquire{keys}` / `poll{keys}` | pin 并返回 host 槽位；-1 = 已 pin 仍在填充（磁盘提升或拉取），-2 = 块已不在且未 pin（调用方按未命中重算） |
| `release` / `store` / `commit` / `touch` | 释放 pin；为新块预留槽位（-1 = 已存在或无槽）；发布或放弃；刷新 LRU |
| `register_replica{engine_id, instance_id, dp_rank, endpoint, gpu_kv_tokens}` | Dynamo worker 注册副本，session 存续期间有效 |
| `report_load{...}` | 副本每个 scheduler step 上报一次队列快照（字段见 [router.md](router.md)） |

## 跨节点（peer TCP 端口 `--listen 0.0.0.0:7701`）

- 只接受 loopback 与 `--peers` 列表里的 IP；peer 只能用 `net_hello`、`subscribe`、`acquire`/`poll`/`release`、`stats`、`gather`。
- RDMA：NIXL C API，每个网卡（`--rails mlx5_0,...`）一个 agent（NIXL 单 agent 默认只用约 2 个 rail）；拉取流程为对端 `acquire`（pin）→ 按 rail 条带化 RDMA READ → 校验槽位头 → 本地发布 → 对端 `release`。15 万 token 约 7.6 ms。
- rail 注册在第一个请求到来时于后台进行（`--rails-at-start` 改为启动即注册）；未就绪时本地缺失不拉取、对端被告知稍后重试。
- 目录复制：每个 daemon 订阅所有对端，先收快照再收存在性增量；订阅断开即遗忘该对端的条目。多个对端持有同样长的前缀时轮换拉取源。
- `subscribe{telemetry:true}`（router 用）额外推送 `replicas`、`replica_load`（每副本 ≥20 ms 合并）、`node_stats`（1 s，RDMA 收发与磁盘提升字节累计、host 槽位）。慢订阅者会被断开，重连后重新拿快照。
- `gather{keys, parents, sources}`：router 选定副本后让该节点立即开始磁盘提升与按段从指定对端拉取，不替调用方保留 pin，与副本随后的 lookup 幂等。

## 启动顺序与日志

`recovered slot files`（扫描）→ `host pool ready`（建 memfd，未分配）→ `listening socket` →（第一个 worker hello）`host pool allocated secs=…` →（第一个请求）rail 注册。日志用 `KVPOOL_LOG` 控制级别，启动脚本设 `NO_COLOR=1` 便于 grep。
