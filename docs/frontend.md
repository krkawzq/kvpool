# 前端接入：`kvpool_dynamo` 与 `dynamo.frontend`

放置插件在 `adapters/kvpool-dynamo`（包 `kvpool_dynamo`，只依赖 `kvpool==2.0.0`，不 import Dynamo 或 vLLM），由 dynamo-wzq 的 `dynamo.frontend` 调用。完整用法、attrs 约定与指标见该目录的 `README.md`。

## dynamo.frontend 的结构（dynamo-wzq `components/src/dynamo/frontend/`）

- 它就是 vllm-wzq 的服务栈：路由、鉴权、API profile、OpenAI/Anthropic/Responses 转换都是 vllm-wzq 自己的，引擎换成 `DynamoEngineClient`。prompt 由模型目录的官方编码器渲染，进程不建 CUDA 上下文、不加载权重。
- `DynamoEngineClient` 把 prompt 变成 token ids 与多模态输入，向 `kvpool_dynamo.Placer` 要实例，经 Dynamo 运行时发给该 worker，输出用 vLLM 的 OutputProcessor 解码。首个输出前 worker 失败时换实例重试（`--worker-retries`，默认 1）。
- 与 kvpool 相关的参数：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--kvpool-router-endpoints` | 空 | router 端点，按优先级逗号分隔（`/path`、`label:/path`、`host:port`），后面的是备节点；为空时本地放置 |
| `--kvpool-schema-file` | — | worker 使用的 schema JSON；给出时 frontend 本地计算 key，每个请求只算一次 |
| `--kvpool-schema` | — | 只给 schema 名；key 由 router 计算并在决定中返回 |
| `--router-timeout-ms` | 50 | 在 router 宣布的 hold 之外再等多久，超时由回退策略放置 |
| `--router-failover-after` | 2 | 连续超时多少次切到下一个端点 |
| `--router-threads` | 128 | 等待路由决定的独立线程池（held 的请求占一个线程） |

给出端点时必须给 `--kvpool-schema-file` 或 `--kvpool-schema` 之一。

## Placer

```python
placer = kvpool_dynamo.Placer(endpoints, schema=kvpool.Schema.from_json(text),
                              timeout_ms=50, failover_after=2,
                              endpoint="dynamo.backend.generate", route_threads=128)
p = await placer.place(attempt_id, instance_ids, tokens=prompt, tenant=engine_salt,
                       lora=(name, path), media=[MediaSpan(offset, length, mm_hash)], session=sid)
placer.started(attempt_id); placer.observe_reused(attempt_id, worker_cached_tokens)
placer.finished(attempt_id, "completed" | "failed" | "cancelled")
```

- `place()` 一定返回 `instance_ids` 中的一个实例：`source="router"`（router 选定，`cached` 为分层预估）、`"fallback"`（router 超时/拒绝/不可达，由 SDK 的 `Fallback` 在候选副本名中选，默认 `kvpool.LeastInflight`）、`"local"`（没有可用候选名且 router 不可用，或 router 选中的副本不在本 frontend 可达范围；router 选中但不用的请求立即以 `cancelled` 通知 router）。
- 副本名 ↔ Dynamo 实例：worker 注册副本时的 `ReplicaSpec.attrs` 带 `dynamo.instance_id`（dynamo-wzq `components/src/dynamo/vllm/kvpool.py` 在创建引擎前并入）、`dynamo.namespace/component/endpoint`、DP>1 时的 `dynamo.dp_rank`/`dynamo.dp_size`；router 在每个决定中原样回传。`LearnedDirectory` 从决定中学习 `name → (instance, rank)`；本 frontend 可达的实例都学全时请求带精确候选名，否则不带候选，由 router 引入新副本、插件校验其可达。
- route 期间协程被取消时，决定到达后自动 `finished(id, "cancelled")`；对 hold 中的请求发 `finished` 会让 router 结束该 route（`Gone`，不走回退）。

## key 与缓存身份

- `tenant` = 引擎看到的 cache salt（含 Dynamo worker 加的 `dynamo-cache-salt:` 前缀）；`adapter` = `lora_name ‖ "\0" ‖ lora_path`。
- 多模态：route group 的每个满块若与某个多模态条目的占位区间重叠，附加 `combine_extra([mm_hash, i64le(条目相对块起点的偏移), ...])`，规则由核心 `kvpool.multimodal_block_extras` 实现，与引擎侧逐位一致。任一条目没有内容哈希、只知 schema 名而不知块大小的多模态请求、没有 token 的请求，按 `cacheable=False` 发出，只按负载放置。
- 计费与 usage 的 `cached_tokens` 以 worker 回报的实际复用为准；`Placement.cached` 只用于观测，`observe_reused` 对比两者（`kvpool_dynamo_cached_tokens_*`）。

## 观测

`Placer.stats()` 返回 SDK router 客户端指标（`kvpool_sdk_route_*`、`kvpool_sdk_router_*`）与插件指标（`kvpool_dynamo_*`），扁平 `series → value`，名字见 [v2/metrics.md](v2/metrics.md)。插件自身的 logger 为 `kvpool_dynamo.*`；SDK 原生日志在导入 `kvpool` 时以 `kvpool.sdk.*` 接入 Python `logging`（`kvpool.init_logging`，级别默认取 `KVPOOL_LOG`）。

## 测试

`adapters/kvpool-dynamo/tests` 用 `kvpool_dynamo.testing.FakeRouter`（v2 线协议的假 router），覆盖本地 key、多模态 extras、不可缓存请求、候选学习、超时/不可达回退、注入 fallback、hold、取消、主备切换与指标注册表核对。dynamo-wzq 的 frontend 测试在其 `components/src/dynamo/frontend/tests/`。
