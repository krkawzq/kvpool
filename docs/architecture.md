# 整体架构

## 原则

- **已缓存的前缀不重算。** 集群里任何一处（某个副本的 GPU、任一节点的 host 池或磁盘）有的块都加载而不是重算；另一个请求正在计算的同一前缀，等它算完发布再用（router 的 hold）。
- **按预估 TTFT 选副本。** router 对所有候选估算排队、各层传输、未缓存部分的 prefill 与 decode 干扰，取最小者；带宽和速率在线校准，配置值只是先验。
- **核心与后端单向依赖。** daemon、router、SDK、传输引擎不 import 任何推理后端；`scripts/check-deps.sh` 检查这一点。接入新引擎只需新增适配层。
- **fail-closed。** 代次、槽位头、crc32c 三层校验；目录只是候选提示，不是可读承诺。故障按最小粒度隔离：一个块失败只影响该块，一个 rail 失败只停用该 rail，一个设备失败只下线该设备。
- **不做多版本兼容。** 握手要求协议主版本相等（`PROTO_MAJOR = 2`），同一部署的 daemon、router、worker、frontend 一起切换。

## 组件与依赖

```text
   adapters（后端相关）     kvpool-vllm（vLLM OffloadingSpec）   kvpool-dynamo（frontend 放置插件）
                                   │ 只依赖下面的公共 API
   kvpool（Python 包，PyO3 模块 kvpool._native）/ libkvpool（C ABI，include/kvpool.h）
     ├─ kvpool-sdk    CacheSession、RouterClient、key 计算、重连、日志桥接
     └─ kvpool-cuda   TransferEngine（GPU↔host 数据面）
   kvpool-proto       线协议类型（daemon、router、SDK 共用的唯一定义）
   kvpool-core        Schema、key 规则、分片索引、分配与驱逐、槽位头
   kvpool-node（daemon）              kvpool-router（放置服务）
```

| crate / 包 | 职责 |
| --- | --- |
| `kvpool-core` | Schema 与 key 规则（唯一实现）、64 分片索引（链感知叶子优先驱逐、SLRU、soft pin、lease TTL、隔离区）、多 slot class、槽位头（crc32c） |
| `kvpool-proto` | 帧格式 `[u32 len][u32 flags][u64 req_id][msgpack]`、全部消息与错误码 |
| `kvpool-node` | host 池（NUMA 分区 memfd）、磁盘层、会话服务、选择性写回与准入提升、跨节点 RDMA（NIXL）、目录发布、遥测、`/metrics` |
| `kvpool-router` | 放置、hold、gather 规划、GPU 视图、在线校准、主备；`kvpool-router-sim` 回放场景 |
| `kvpool-sdk` | `CacheSession`（批量、带截止时间、Busy 退避、wakeup fd、自动重连、epoch）、`RouterClient`（多端点、可替换回退）、C ABI |
| `kvpool-cuda` | `TransferEngine`：pinned staging 流水、gather/scatter kernel、TP 分片 stage/scatter、后台写预触；`kvpool-bench` |
| `kvpool-py` / `python/kvpool` | PyO3 绑定与纯 Python 层（`CollectiveHook`、`load_sharded`、`Fallback`、`aio`），`_native.pyi` 是权威签名 |
| `adapters/kvpool-vllm` | vLLM `OffloadingSpec/Manager/Worker` 的映射，见 [vllm-integration.md](vllm-integration.md) |
| `adapters/kvpool-dynamo` | Dynamo frontend 的放置插件，见 [frontend.md](frontend.md) |
| `tests/e2e` | mock 引擎全栈测试（多 daemon、router 主备、故障注入、指标注册表核对、SGLang 映射一致性） |

## 进程与数据流

```text
 客户端 ──▶ dynamo.frontend（节点 0，CPU）
              vllm-wzq 服务栈 + 官方编码器渲染 + 分词
              kvpool_dynamo.Placer ──route(keys, 候选副本名)──▶ kvpool-router（节点 0；可选备节点）
                     ◀── replica{name, attrs["dynamo.instance_id"]}, cached{gpu,host,disk,remote} ──┘
              │ Dynamo 运行时（etcd 发现 + TCP 请求面）              │ 订阅目录/副本/负载/GPU 事件/节点统计
              ▼                                                     │ 下发 gather（提升 + 拉取）
 dynamo.vllm worker（每节点 2 个 TP4 副本，副本名 n<rank>/r<slot>） ▼
   KvPoolSpec：scheduler 一个 CacheSession，                 kvpool-node（每节点一个）
   每个 TP rank 一个 worker 会话 + TransferEngine ◀─ memfd ─ host 池 + 磁盘槽位 + 目录副本
                                                              ◀── RDMA READ（NIXL，每网卡一 rail）──▶ 其他节点
```

- scheduler 侧每步至多一次往返：query/acquire 同步带截止时间，release/commit/touch/report 延迟到步末 `flush()` 合并成一个 `batch`。副本注册、负载上报、GPU 事件与缓存操作走同一会话。
- worker 侧数据不经 daemon：传输引擎直接读写映射进来的 host 池；daemon 只负责分配、发布（commit 时写槽位头）、驱逐、磁盘与跨节点。
- daemon 重启产生新的 pool epoch：SDK 后台重连，worker `remap` 新池，旧 epoch 的 lease/reservation 作废；断开期间副本为 detached，router 按无池成本计价。

## 仓库与职责

| 仓库（`/mnt/shared-storage-user/dnacoding/wangzhongqi/Code/Project/`） | 分支 | 职责 |
| --- | --- | --- |
| `kvpool` | `v2` | 上表全部 crate 与包、本文档 |
| `vllm-wzq` | `wzq` | 推理引擎；为 kvpool 提供的 offloading 扩展点与记账口径（`docs/wzq/kvpool-v2.md`）；API profile、DeepSeek-V4.1 官方编码器接入 |
| `dynamo-wzq` | `wzq` | Dynamo 运行时；`dynamo.frontend`（调用 `kvpool_dynamo`）；`dynamo.vllm` worker 把 Dynamo 实例 id 并入副本 attrs |
| `dynamo-vllm-kvpool-deepseek-v4.1-flash-h200-tp4xN` | `master` | 部署项目：`config/deployment.json`、release 构建（`scripts/build.sh`）、每节点监管（`scripts/node.py`）、原地切换、部署文档 |

## 与 v1 的关系

v2 与 v1 的协议、参数与 Python 模块不兼容，也不保留兼容分支；同一部署整体切换。key 规则在无 extra 时与 v1 逐字节相同（contract §2.1），但磁盘槽位文件格式不同，v1 的槽位文件不复用。
