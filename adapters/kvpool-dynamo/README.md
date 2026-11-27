# kvpool-dynamo（Dynamo frontend 适配层，B2 包 G）

Dynamo frontend 的放置插件。依赖 `kvpool==2.0.0`；不 import Dynamo 或 vLLM，由 dynamo-wzq（分支 `kvpool-v2`）的 `dynamo.frontend` 调用。

## 结构

| 模块 | 内容 |
|---|---|
| `placement` | `Placer`：构造 `kvpool.RouterClient`，`place()` 生成 `RouteRequest` 并把 `RouteDecision` 映射成 Dynamo instance；`started`/`finished`/`observe_reused`；`stats()` |
| `directory` | 副本名 ↔ Dynamo instance：`replica_attrs()`（worker 侧填写）、`parse_attrs()`、`LearnedDirectory`（默认）、`ReplicaDirectory` 协议（可替换） |
| `identity` | 与引擎侧共用的缓存身份规则：`tenant_bytes`、`adapter_id`、`block_extras`、`MediaSpan` |
| `testing` | Python 假 router（v2 线协议，Unix socket），供本包和 dynamo-wzq 的测试使用；需要 `msgpack` |

## 用法

```python
placer = kvpool_dynamo.Placer(
    ["n0:/tmp/kvpool-router.sock", "n1:7801"],   # 主、备
    schema=kvpool.Schema.from_json(text),          # 或只给 schema 名
    timeout_ms=50, failover_after=2,
    endpoint="dynamo.backend.generate",
    route_threads=128,                             # 独立线程池；或 executor=...；都省略则用 kvpool.aio.route（默认 executor）
)
p = await placer.place(attempt_id, instance_ids, tokens=prompt, tenant=engine_salt,
                       lora=(name, path), media=[MediaSpan(offset, length, mm_hash)],
                       session=session_id)
# p.instance_id / p.dp_rank → Dynamo direct()；p.cached（router 预估）；p.keys
placer.started(attempt_id)                      # 首 token
placer.observe_reused(attempt_id, worker_cached_tokens)
placer.finished(attempt_id, "completed" | "failed" | "cancelled")
```

`place()` 一定返回 `instance_ids` 中的一个实例：

- `source="router"`：router 选定，`cached` 为分层预估。
- `source="fallback"`：router 超时/拒绝/不可达，由 SDK 的 `Fallback`（默认 `kvpool.LeastInflight`，可注入任意 `kvpool.Fallback`）在候选副本名中选择。候选名按随机顺序发出，因此平手时随机（与 v1 一致）。
- `source="local"`：没有可用的候选名而 router 也不可用，或 router 选中的副本不在本 frontend 可达范围内；按本 frontend 在途最少、平手随机放置。router 选中但不用的请求立刻以 `cancelled` 通知 router。

held 的 route 会占用一个线程直到 router 回答，因此 frontend 应给插件独立的线程池（`route_threads` 或 `executor`），避免挤占 `asyncio.to_thread` 的默认线程池。长 prompt（默认 ≥ 16384 token）的 `RouteRequest` 也在该线程池中构造。route 期间协程被取消时，决定到达后自动 `finished(id, "cancelled")`。

## key 与缓存身份（B24、B9）

- 给出 `kvpool.Schema` 时，`RouterClient(schemas=[schema])` 在 frontend 本地计算 route group 的 key，router 不再哈希；`Placement.keys` 返回这些 key。只给 schema 名时，router 计算并在决定中返回 key。
- `tenant` = 引擎 cache salt（含 Dynamo worker 加的 `dynamo-cache-salt:` 前缀）；`adapter` = `lora_name ‖ "\0" ‖ lora_path`（与 v1 逐字节相同，contract §2.1）。
- 多模态：route group 的每个满块，若与某个多模态条目的占位区间重叠，就附加 `combine_extra(parts)`。`parts` 按条目在 prompt 中的顺序（offset 升序，相同时按请求顺序）依次放入该条目的内容哈希（vLLM `mm_hash`，UTF-8）和条目相对块起点的偏移（8 字节小端有符号整数）。这对应 vLLM 自己的块哈希附加键 `("mm", mm_hash, offset - block_start)`。规则本身由核心 `kvpool.multimodal_block_extras` 实现，`block_extras` 只负责把 `MediaSpan` 转成条目，并在有条目缺内容哈希时返回 `None`（整个 prompt 不可 key）。
- 无法给出 key 的请求按 `cacheable=False` 发出，只按负载放置：任一多模态条目没有内容哈希，只知道 schema 名而不知块大小（`block_tokens` 未给）时的多模态请求，以及没有 token 的请求（如 prompt embeds）。
- **引擎侧（F）必须按同一规则计算**，否则 frontend 的 key 与 daemon 中的 key 对不上。frontend 发给 worker 的 `mm_hashes` 是 `mm_hash or identifier`，worker 侧应使用 `mm_feature.mm_hash`（不含 LoRA 前缀的 identifier）作为内容哈希。

## 副本名 ↔ Dynamo instance（需要 worker 侧发布的内容）

副本名（如 `n0/r1`）由部署指定、重启不变；Dynamo instance id 每次 worker 启动都会变。映射由 worker 注册副本时附带的 `ReplicaSpec.attrs` 提供，router 在每个决定中原样回传：

| attr | 值 | 必需 |
|---|---|---|
| `dynamo.instance_id` | `Endpoint.connection_id()`，十进制（也接受 `0x` 十六进制） | 是 |
| `dynamo.namespace`、`dynamo.component`、`dynamo.endpoint` | 该 instance 所服务的 endpoint 路径的三段（如 `dynamo`/`backend`/`generate`） | 建议（frontend 据此忽略其他 endpoint 的副本；只给 `dynamo.endpoint` 时按完整路径比较） |
| `dynamo.dp_rank` | 该副本的 DP rank | DP > 1 时 |
| `dynamo.dp_size` | 该 instance 注册的副本数（本地 DP 数），默认 1 | DP > 1 时 |

部署（H）把副本名 `n{rank}/r{slot}`、`kvpool_node_name` 与静态 attrs（`deployment.name/rank/slot`、`dynamo.namespace/component/endpoint`）写进 worker 的 `kv_connector_extra_config`（`kvpool_replica_name`、`kvpool_node_name`、`kvpool_replica_attrs`）。`dynamo.instance_id` 只有 Dynamo worker 运行时才知道：dynamo-wzq 的 `components/src/dynamo/vllm/kvpool.py` 在创建 vLLM 引擎之前把它（及 DP rank）并入 `kvpool_replica_attrs`，vLLM 适配层（F）原样传给 `ReplicaSpec.attrs`。`kvpool_dynamo.replica_attrs(instance_id, "ns.component.endpoint", dp_rank=..., dp_size=...)` 生成同样的 Dynamo 部分，供测试与其他部署使用。

`LearnedDirectory` 从 router 决定中学习 `name → (instance, rank)`：

- 本 frontend 当前可达的每个 instance 都已学全（名数 ≥ `dynamo.dp_size`）时，请求带精确候选名；否则不带候选（任意副本），由 router 引入新副本，插件校验其 instance 是否可达。
- 同名副本以新 instance 重新注册、或一个 instance 换了名字时，旧映射被替换；`retain(instances)` 丢弃已注销的 instance。
- 也可用 `directory.publish(name, attrs)` 从其他来源（如 Dynamo discovery 元数据）预先填充；或注入自己的 `ReplicaDirectory`。

## 观测与计费口径（B10）

- 计费和 usage 的 `cached_tokens` 以 worker 回报的实际复用 token 为准（引擎侧 F 保证其包含 GPU 与 kvpool 各层加载的 token）；`Placement.cached` 只用于观测。
- `observe_reused(id, n)` 对比 router 预估与 worker 实际，计入下列指标。`Placer.stats()` 返回 SDK 指标（`kvpool_sdk_route_*`、`kvpool_sdk_router_*`，即 `RouterClient.stats()`）与本插件指标，格式同 SDK 的扁平 `series → value`：

| 指标 | 类型 | 标签 | 含义 |
|---|---|---|---|
| `kvpool_dynamo_placements_total` | counter | `source`(`router`/`fallback`/`local`) | 放置数 |
| `kvpool_dynamo_route_misses_total` | counter | `reason`(`unknown_replica`/`unreachable_replica`) | router 选中但本 frontend 不能用 |
| `kvpool_dynamo_uncacheable_total` | counter | `reason`(`media_without_hash`/`media_without_schema`/`no_tokens`/`caller`) | 按 `cacheable=False` 发出 |
| `kvpool_dynamo_reuse_compared_total` | counter | | 有 worker 实际值可比的 router 决定数 |
| `kvpool_dynamo_cached_tokens_total` | counter | `source`(`router`/`worker`) | 上述请求的预估与实际复用 token |
| `kvpool_dynamo_cached_tokens_error_total` | counter | `direction`(`over`/`under`) | 预估多于/少于实际的 token |
| `kvpool_dynamo_inflight` | gauge | | 已放置未结束 |
| `kvpool_dynamo_directory_replicas` | gauge | | 已学到的副本数 |

## 测试

```sh
pytest adapters/kvpool-dynamo/tests   # 需要已安装的 kvpool wheel 与 msgpack
```

测试用 `kvpool_dynamo.testing.FakeRouter`（真实 `RouterClient` 与之通信），覆盖本地 key、多模态 extras、不可缓存请求、候选学习、超时/不可达回退、注入 fallback、hold、取消、主备切换与指标。

## 不做

不实现路由策略，不维护缓存视图，不计算 key 规则以外的哈希（计费的 `blake2b16-v1` 链属于 dynamo-wzq 计费服务，见其 `cache_billing.py`）。
