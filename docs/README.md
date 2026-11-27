# kvpool 文档（v2.0.0）

kvpool 是 DeepSeek-V4.1-Flash 自建部署的 KV 缓存与路由系统：每个节点一个池守护进程（`kvpool-node`），全集群一个路由器（`kvpool-router`，可选备节点），引擎和前端通过 SDK（Rust / C ABI / Python 包 `kvpool`）接入。核心不依赖任何推理后端；vLLM 和 Dynamo 只是 `adapters/` 下的薄适配层。

| 文档 | 内容 |
| --- | --- |
| [architecture.md](architecture.md) | 组件、依赖方向、进程与数据流、仓库职责 |
| [kvpool-node.md](kvpool-node.md) | 节点 daemon：slot class、host 池、磁盘层、索引与驱逐、会话、跨节点传输、目录同步、指标 |
| [router.md](router.md) | router：副本身份、集群视图、TTFT 打分、hold、gather、GPU 视图、主备 |
| [vllm-integration.md](vllm-integration.md) | `kvpool_vllm` 适配层与 vllm-wzq 的扩展点 |
| [frontend.md](frontend.md) | `kvpool_dynamo` 放置插件与 dynamo-wzq `dynamo.frontend` 的接入 |
| [deployment.md](deployment.md) | 构建、测试与各二进制的启动参数 |
| [v2/design.md](v2/design.md) | v2 设计：目标、缺陷清单 B1–B26、架构、验收表，以及实现与设计的差异 |
| [v2/contract.md](v2/contract.md) | 接口契约（权威）：线协议、索引、SDK、传输引擎、daemon 内部边界、集成决定（§11） |
| [v2/metrics.md](v2/metrics.md) | 指标注册表（权威）与采样 trace |
| [v2/sglang-mapping.md](v2/sglang-mapping.md) | SGLang HiCache L3 接口到 kvpool 的映射（不交付适配器） |

约定：
- 接口语义以 `v2/contract.md` 与其列出的源码为准，指标名以 `v2/metrics.md` 为准；本目录其余文档是面向使用者的概览，与之冲突时以契约为准并修正概览。
- 部署方式（release、配置、原地切换）在部署项目 `dynamo-vllm-kvpool-deepseek-v4.1-flash-h200-tp4xN/docs/` 中，本目录只描述组件本身。
- 改动设计、协议或参数时同步更新对应文档；协调与进度类记录不放在本目录。
