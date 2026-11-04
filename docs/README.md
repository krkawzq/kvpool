# kvpool 文档

kvpool 是 DeepSeek-V4.1-Flash 自建部署的路由与 KV 缓存管理项目：每个节点一个 KV 池守护进程（`kvpool-node`），全集群一个路由器（`kvpool-router`）。它与两个自维护分支一起构成整套服务：vllm-wzq（推理引擎与对外协议）、dynamo-wzq（运行时与前端）。

| 文档 | 内容 |
| --- | --- |
| [architecture.md](architecture.md) | 整体架构、进程与数据流、各仓库职责、已被取代的旧实现 |
| [kvpool-node.md](kvpool-node.md) | 节点守护进程：host 池、槽位文件、索引与驱逐、key 规则、目录复制、RDMA、遥测与 gather |
| [router.md](router.md) | kvpool-router 的放置规则、集群视图与全部线协议（权威定义） |
| [vllm-integration.md](vllm-integration.md) | vLLM 接入层 `kvpool_vllm`、scheduler 负载快照、单份 KV 布局 |
| [frontend.md](frontend.md) | dynamo-wzq 的 `dynamo.frontend`：对外协议、指纹、官方模板渲染、与 router 的协作 |
| [deployment.md](deployment.md) | 启动参数、资源规划、研究/验证脚本、上线前检查 |
| 维护日志 | 整套系统共用一份：部署项目 `nvidia-dynamo-deepseek-v4.1-flash-h200-16gpu-agg-tp4xN/docs/log.md` |

约定：
- 当前设计以本目录为准。部署项目 `nvidia-dynamo-deepseek-v4.1-flash-h200-16gpu-agg-tp4x4` 里的 `RESEARCH-32g-kvcache-throughput.md` 是按时间记录的实验日志，用来查数据与结论来源，不作为操作说明。
- 每次改动设计、协议或部署方式，同步更新对应文档，并在维护日志末尾追加一条记录。
