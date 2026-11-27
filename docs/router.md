# kvpool-router

一个 router 放置部署里的每个请求，并持有集群的 KV 缓存拓扑视图。它是软状态：全部状态都能从 daemon 订阅流与副本上报重建，不持久化，重启后几秒内恢复。源码 `crates/kvpool-router`（模块概览见 `src/lib.rs`），线协议见 [v2/contract.md](v2/contract.md) §4.7–4.9、§8，指标见 [v2/metrics.md](v2/metrics.md)。

## 规则

1. **已缓存的前缀不重算。** 集群任何一处（副本 GPU、节点 host 池或磁盘）有的块都加载；另一个请求正在计算的同一前缀，在其截止时间内等它发布（hold）。
2. **prefill 速度不决定“算还是取”。** 它只用来把各副本的排队量换成预计等待时间；只有远端扩展比本地前缀多出的部分省下的时间低于 `--recompute-threshold-ms`（5 ms）时，才在本地重算这一小段。
3. **按预估 TTFT 选副本。** 所有候选统一打分取最小，不只看前缀最长的几个（避免热点）。
4. **缓存位置只通过带宽起作用。** GPU 命中几乎免费，节点池命中花 PCIe 时间，远端命中花 RDMA 时间（含源端磁盘提升时间）；链路接近饱和时，本地持有更多前缀的副本自然胜出。会话粘性不是规则，平手时才倾向会话的上一个副本。

## 集群视图

| 状态 | 来源 |
| --- | --- |
| 各节点持有的块（host 或磁盘） | daemon 目录订阅：按分片快照 + 带 `(shard, seq)` 的增量，缺口只 resync 该分片 |
| 副本（名字、generation、节点、attached、GPU 容量、attrs） | daemon 的 `replicas` 遥测 |
| 副本负载（排队与 prefill 中的请求、decode 数与 KV token、上一步 token 数与耗时、传输计数） | 副本 scheduler 每步 `report_load`，经 daemon `replica_load` 转发 |
| 副本 GPU 前缀 | 副本上报的 `gpu_events`（stored/removed/cleared/snapshot）；不上报事件的副本退回推测模式 |
| 在途请求（已放置、prefill 中、decode 中） | router 自己的 route/started/finished 记账 |
| 节点带宽（提升、RDMA 拉取）与 host 用量 | daemon 每秒的 `node_stats` |

- **副本身份**：部署指定的稳定名字（`n<rank>/r<slot>`，1–64 字节）+ daemon 分配的 generation。同名重新注册就地替换，清理旧代的 GPU 视图、负载与预约；同名副本在多个节点都有注册时取 attached 优先、注册较新者。节点与副本的持有集合用动态 bitset，没有 64 的上限。
- **attached**：副本的 scheduler 会话断开期间为 detached，router 按无池成本计价（不能从池加载），重连后恢复。
- daemon 订阅断开即移除该节点的副本与目录条目；`--daemons ADDR=PEER_ADDR` 中的 `PEER_ADDR` 是 gather 计划里称呼该 daemon 的地址，须与各 daemon `--peers` 的拼写一致（本节点 daemon 只接受 loopback 与 peer 列表内的 IP，所以 router 常经 loopback 连本节点）。

## 打分

```text
TTFT(r) = queue_wait(r) + max(publish_wait, transfer(r)) + prefill(uncached, context) + decode_interference(r)
```

- `queue_wait`：最近一次负载上报加之后放置的请求，按校准的 prefill 速率换成秒；每个排队请求另加固定开销 `--request-overhead-s`。
- `transfer`：分层计价。GPU 已有的部分 `--gpu-ms-per-ktok`（0.1）；host→GPU `--h2d-ms-per-ktok`（0.06，即单卡约 31 GB/s）；仅在磁盘的块加提升时间（`--disk-gbps` 先验 6）；远端块按 gather 分条：总字节 / 目的端可用接收带宽与每个源的分担 / 其可用发送带宽取大者，每个源再加其仅磁盘部分的提升时间（`--pull-gbps` 36、`--nic-gbps` 200 为先验）。
- `prefill`：未缓存 token 的计算（`--prefill-ms-per-ktok` 26.8 先验，含长上下文的注意力二次项）。
- `decode_interference`：`--decode-s-per-mtok`（0.25）× 副本正在 decode 的 KV token。
- 在线校准：带宽来自 `node_stats` 的 `bytes/busy_us` 与负载上报中的 h2d/d2h 计数，prefill 速率来自 `step_prefill_tokens/step_ms`，EWMA 并限制在先验的若干倍之内（`kvpool_router_calibrated_*`）。
- `--policy ttft`（默认）；`longest-prefix`（只在前缀最长的候选里取最小，旧规则）与 `load-only`（只看排队）用于对照。
- `RouteRequest.cacheable = false`（多模态缺内容哈希、无 token 等）不做前缀匹配、不 hold、不 gather，只按负载放置。

## hold、gather 与记账

- **hold**：另一个仍在 prefill 的请求持有比已缓存前缀更长（多于阈值）的同一前缀时，route 先回 `held{until_ms}`，等前驱首 token 且块在目录中发布后再放置；截止时间由打分推导（前驱预计首 token + 余量），总时长不超过 `--max-hold-s`（30），hold 可比重算多花至多 `--hold-slack-s`。前驱失败、截止到期或请求被 `finished` 都结束 hold（后者以 `error{gone}` 结束 route 流）。`--no-holds` 关闭。
- **gather**：选定副本后向其节点 daemon 发 `gather`：仅磁盘的块提升，远端块按各源的可用发送带宽分条拉取（最小分条 `min_stripe_blocks`）；副本随后的 query 看到它们在途或已就绪。`--no-gather` 关闭。只有 active 的 router 发 gather。
- **预约**：放置后把请求计入副本排队，直到其负载上报出现该请求；上报一直未出现（5 s）的预约不再计入。负载上报晚于 `started`/`finished` 到达时，不再把该请求算回排队。
- **回复**：`routed{replica{name, node, generation, attrs}, cached{gpu, host, disk, remote}, prompt_tokens, held_ms, est_ttft_ms, keys, gathering}`。`cached` 是所选副本将实际复用的分层 token（`disk` 由 `node_stats` 的 host 用量按比例估算）；输入为 token 时 `keys` 返回 route group 的 key 供引擎复用。计费以 worker 实际复用为准，`cached` 只用于观测。

## GPU 视图

- 副本上报 `gpu_events` 时视图来自真实事件；事件序号出现缺口时继续应用后续事件、把视图标为可疑（按推测条目计价），发 `gpu_resync`，收到 `snapshot` 后整体替换。
- 推测条目：首 token（`started`）与 `finished{completed}` 时把该请求 route group 的 key 登记到所选副本。上报事件的副本用短 TTL（首 token 3 s；完成后 `--gpu-visibility-ms`，默认 2000），覆盖 `stored` 事件到达前的间隙，让紧接着的下一轮仍能选中持有历史的副本；不上报事件的副本按 TTL 与容量（`--default-gpu-capacity-blocks`）做 LRU。`stored` 确认条目，`removed`/`cleared` 删除，`snapshot` 只替换已确认条目。

## 主备

- 两个 router 进程（不同节点）都订阅全部 daemon。`RouterClient` 按序使用端点，连续超时 `failover_after` 次切到下一个，每秒探测前面的端点、可用即切回。
- 最近 5 秒处理过 route 的 router 为 active，只有 active 发 gather；`HelloReply.active` 与 `kvpool_router_active` 报告该状态。切换期间两个都可能发 gather，gather 是幂等预取，无害。`--standby` 只是指标标签。
- router 不可达时 SDK 的 `Fallback`（默认 `LeastInflight`）在候选中放置，服务不中断。

## 接口

- frontend 端口：Unix socket `--socket`（默认 `/tmp/kvpool-router.sock`，`""` 关闭）与可选 TCP `--tcp`；同一连接可多路复用，回复乱序；每连接在途 route 上限 `--max-inflight`。
- 请求：`route`、`started`、`finished{outcome: completed|failed|cancelled}`、`stats`（键名即指标名）。
- daemon 侧：以 `role = router` 连各 daemon 的 peer 端口，同一连接上 `subscribe`（目录 + 遥测）、`resync`、`gather`、`gpu_resync`。
- Prometheus：`--metrics`（如 `0.0.0.0:9465`）。采样 trace：`--trace-sample`（0.01），target `kvpool::trace`，按请求记录候选的预估分解、所选副本、分层命中、gather 与实际 TTFT。

## 离线评估

`kvpool-router-sim` 用同一套放置核心跑模拟场景：`restarts`（同名副本重启 1000 次）、`multimodal`、`scale`（64 节点、256 副本、1000 inflight，route p99 预算 1 ms）、`gpu-gap`、`expiry`、`failover`、`agentic`（合成多轮会话，对比 `ttft`/`longest-prefix`/`load-only` 的命中率与 TTFT）。任一场景失败即非零退出。
