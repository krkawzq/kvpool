# 整体架构

## 目标与原则

- **永不重算已缓存的前缀。** 集群里任何一处（某个副本的 GPU、任一节点的 host 池或磁盘）有的 KV 块，无论请求放到哪个副本，都要加载而不是重算。另一个请求正在计算的同一前缀，等它算完发布再用。
- **GPU 算力最珍贵。** prefill 速度从不参与“算还是取缓存”的决策；它只用于把各副本的排队量换算成预计等待时间。
- **用实际成本决定去处。** 任何副本都能加载任何缓存块；路由同时计算排队、host→GPU 加载、远端拉取和解码负载。GPU 已有的前缀免去 host 加载，远端拉取再按网卡余量计算。
- **严格遵循模型官方模板。** prompt 只由模型自带的官方编码器生成，不做任何 messages 预处理；唯一例外是剥离 Anthropic Claude Code 的 billing 行（它每个请求都不同，会毁掉前缀缓存）。
- **与下游网关完全隔离。** new-api 等下游网关自行负责请求格式转换；本部署只提供标准格式响应与指纹模拟（vllm-wzq API profile）。
- **自维护分支，就地重构。** vllm-wzq、dynamo-wzq 都是独立维护的 `wzq` 分支；被取代的实现直接删除，不在旁边另起一套。

## 进程与数据流

```
 客户端/下游网关
      │ OpenAI / Anthropic / Responses
      ▼
 dynamo.frontend（n0，CPU）──route(token ids, 候选实例)──▶ kvpool-router（n0）
   vllm-wzq 服务栈：                ◀── instance id ─────────┘      │ 订阅目录、副本负载、节点统计
   API profile + 官方编码器渲染                                    │ 下发 gather 计划
      │ token ids（Dynamo 运行时：etcd 发现 + TCP 请求面）           ▼
      ▼                                                    kvpool-node（每节点一个）
 vLLM worker（每节点 2 个 TP4 副本）◀── 共享 host 池（memfd）── host 池 + 磁盘槽位文件 + 目录副本
   KvPoolSpec / KvPoolManager ── 每步负载上报、lookup/acquire/store ──▶  RDMA（NIXL，8 rail）跨节点拉块
```

- **dynamo.frontend**（dynamo-wzq）：vllm-wzq 自己的 OpenAI/Anthropic/Responses 服务栈，不带本地引擎。渲染、分词后向 kvpool-router 要副本，再经 Dynamo 运行时把 token 发给该副本的 vLLM worker；输出用 vLLM 的 OutputProcessor 解码。详见 [frontend.md](frontend.md)。
- **kvpool-router**（kvpool）：全集群唯一的放置者，拥有缓存拓扑视图。详见 [router.md](router.md)。
- **kvpool-node**（kvpool）：每节点一个，管理节点共享的 host 池与磁盘槽位，跨节点拉块，向 router 推送目录与遥测。详见 [kvpool-node.md](kvpool-node.md)。
- **vLLM worker**（dynamo-wzq 的 `dynamo.vllm` + vllm-wzq 引擎）：GPU KV 为各副本私有；卸载层是 `kvpool_vllm.KvPoolSpec`，读写节点共享 host 池。详见 [vllm-integration.md](vllm-integration.md)。

## 仓库与职责

| 仓库（`/mnt/shared-storage-user/dnacoding/wangzhongqi/Code/Project/`） | 分支 | 职责 |
| --- | --- | --- |
| `kvpool` | `master` | `kvpool-core`（host 池、槽位文件、索引、key 规则）、`kvpool-node`（守护进程）、`kvpool-router`、`kvpool-py`（Python 绑定 `kvpool_native`）、`python/kvpool_vllm`（vLLM 接入层）、本文档 |
| `vllm-wzq` | `wzq` | 推理引擎；API profile；DeepSeek-V4.1 官方编码器接入；scheduler 负载快照；单份 KV 布局；gpuidle 保活；mHC 实验 kernel |
| `dynamo-wzq` | `wzq` | Dynamo 运行时（发现、请求面、流式、取消）；新的 `dynamo.frontend`；vLLM worker 的 kvpool 注册 |
| `nvidia-dynamo-deepseek-v4.1-flash-h200-16gpu-agg-tp4xN` | `master` | 新架构的部署项目：`config/deployment.json`、构建（`scripts/build.sh`）、每节点监管（`scripts/node.py`）、rjob 提交、系统文档与维护日志 |
| `nvidia-dynamo-deepseek-v4.1-flash-h200-16gpu-agg-tp4x4` | `wzq` | 现网两个 16 卡部署的运行目录（`.venv`、`runtime/`、`scripts/`、`config/`、`logs/`、`state/`、`tmp/rjob-runs/`）；研究脚本在 `tmp/research-32g-20261102/` |

## 已被取代、不要在其上开发

- dynamo-wzq 原 `dynamo.frontend`（Rust HTTP 服务的启动器、vllm/sglang 预处理器）——已删除。
- dynamo-wzq 的 Rust HTTP 层与预处理器、Dynamo KV router（含 `lib/router-plugins`、`lib/kv-router` 的 router 部分、global router、mocker 回放）、`dynamo.router` / `dynamo.global_router` 等组件、worker 侧 router 功能（KV 事件、state agent、KV hint、first-token 事件、router 参数）——已删除（dynamo-wzq `71511385e5`…`3a2872087d`）。剩下的 `lib/kv-router` 只含 worker 与 bindings 仍用的类型和 publisher；bindings 的 `RouterConfig`/`KvRouterConfig` 只为 sglang/trtllm 的参数保留。
- vllm-wzq 的 DeepSeek-V4.1 编码器移植版——已删除，改为加载模型目录的官方 `encoding/encoding.py`。
- 旧部署目录（`…-agg-tp4x4`）的 `scripts/gateway.py`、official policy、`config/official-contract.json`——现网仍在用，新架构（`…-agg-tp4xN`）上线后下线。
- 一期方案（vLLM 自带 CPU/fs 二级缓存 + SQLite 目录、Dynamo KV router 调参）——只在研究日志中保留记录。
