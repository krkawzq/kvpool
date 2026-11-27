# kvpool-dynamo（Dynamo frontend 适配层，B2 包 G）

从 `dynamo-wzq` 的 `router_client.py` 抽出的薄层。依赖 `kvpool==2.0.0` 与 Dynamo（dynamo-wzq 分支 `kvpool-v2`）。

## 职责

- **放置插件**：每个请求构造 `kvpool.RouteRequest` 并调用 `RouterClient.route`（asyncio 下用 `kvpool.aio.route`）；`endpoints` 配置主备多个 router；回退策略默认 `LeastInflight`，可注入自定义 `kvpool.Fallback`。
- **key 只算一次**（B24）：frontend 侧用 `Schema` 原生计算 route group 的 key（`RouterClient(schemas=[...])` 自动完成），决策里的 `keys` 下发给引擎侧复用。
- **多模态**（B9）：每块附加内容哈希 `extra_block_hashes=[(block, kvpool.combine_extra([...]))]`；无法给出内容哈希的请求标记 `cacheable=False`，只按负载放置。
- **副本映射**：`RouteDecision.attrs["dynamo.instance_id"]`（及 `dp_rank`）→ Dynamo 实例；副本注册时由引擎侧适配层填写 `ReplicaSpec.attrs`。
- **生命周期**：首 token 调 `started(id)`，完成/失败/取消调 `finished(id, outcome)`。
- **计费**：`RouteDecision.cached`（gpu/host/disk/remote）只用于观测；计费以引擎回报的实际复用 token 为准（B10）。

## 不做

不实现路由策略，不维护缓存视图，不计算 key 规则以外的哈希。
