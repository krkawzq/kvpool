# kvpool v2.0.0 实施计划

依据 `docs/v2/design.md`，§11 的决策已于 2026-11-27 全部确认：

| 决策 | 结论 |
|---|---|
| 清盘 | 只保留指纹匹配的 kvpool 槽位文件 |
| TP 分片加载 | 做；vllm-wzq 的改动放在独立分支，由 vLLM agent 合并进 v0.34 |
| router 主备 | 做，但默认不启用 |
| SGLang | 不写实际适配器，只交付接口映射说明和 mock 一致性测试 |
| 多 Schema | 实现多 slot class，部署仍只用一类 |

## 1. 分支与工作区

| 仓库 | 集成分支 | 基点 | 工作区 |
|---|---|---|---|
| kvpool | `v2` | `e20cef4`，见下方说明 | 每个 WP 一个 worktree：`Project/kvpool-wt/<wp>`，分支 `v2-<wp>` |
| vllm-wzq | `kvpool-v2` | `wzq`（53172afe69） | `Project/vllm-wzq-wt/kvpool-v2`。不得触碰已锁定的 `vllm-wzq-v034/main` worktree（`wzq-v0.34`） |
| dynamo-wzq | `kvpool-v2` | `wzq`，见下方说明 | `Project/dynamo-wzq-wt/kvpool-v2` |
| 部署项目 | `kvpool-v2` | 当前 HEAD | `Project/deploy-wt/kvpool-v2` |

基点说明：

- **kvpool**：主工作区里还有未提交的 v1 改动（`load.py` 等）。v2 会重写这些 Python 接入层，所以从 `e20cef4` 切出不受影响；这批文件只作为参考，从主工作区只读。
- **dynamo-wzq**：主工作区里还有未提交的 frontend 改动（`engine_client.py`、`main.py`、`cache_billing.py`）。G 包开工前，需要先确认这批改动已经提交，否则要基于它们的内容开发。

**合并规则**：

- 各 WP 在自己的分支上提交，不 push。
- 我负责审阅、在 CPU pod 上跑测试，然后按依赖顺序合并进 `v2`。
- 每个 WP 只改自己负责的目录；workspace 根目录的 `Cargo.toml` 和 `Cargo.lock` 归 B0 包。后续 WP 需要新的 workspace 依赖时，在报告里列出，由我统一合并。
- vllm-wzq 的改动要尽量收敛：新增文件，加少量 hook 点，不改动 v0.34 合并时可能冲突的大段逻辑，方便 vLLM agent 合并。

## 2. 执行环境（所有 subagent 必须遵守）

- 开发机只做读代码、写代码、git 操作。cargo build/test、nvcc、maturin、pytest 一律在 CPU pod 上执行：`ssh ws-cc46b33038424860-worker-h7q4v.wangzhongqi.ailab-dnacoding.pod@h.pjlab.org.cn`（32 核、390G，有 cargo、nvcc、maturin、uv）。
- 进入 pod 前用 `realpath` 取共享盘的绝对路径。
- 编译产物放到 pod 本地盘：`CARGO_TARGET_DIR=/nvme/wangzhongqi/kvpool-v2-target/<wp>`。每个 WP 用 `CARGO_BUILD_JOBS=6` 限制并发，保证同一批最多 5 个包同时编译。
- 禁止自行申请 pod；pod 不可用时停止并回报。
- 用户已提供两台 GPU pod：
  - `worker-pool-1127-112400`：2 卡、40 核、440G。B1 期间给 B 包做早期 GPU 验证（kernel 正确性、H2D/D2H 带宽、2 卡 TP 分片 all_gather）。
  - `worker-pool-1127-112731`：4 卡、80 核、880G。供 B3 的 J 包使用（4 卡单副本 vLLM 冒烟、decode 回退），也可作为 B1/B2 的额外编译机。
  - SSH 地址用 `lsjob --ssh` 输出的整行。
  - pod 上如果已有 `gpuidle` 在运行，直接忽略：它会在外部 CUDA 任务出现时自动让出，不要 stop 它或杀进程。
- GPU 测试只能在用户另行提供的 GPU pod 上运行。禁止使用 `dsv41-*`、`ann-*` 等正在服务的部署 pod，也禁止触碰任何运行中的部署进程和 `releases/` 目录。
- 需要外网时，在 pod 上先 `mypon`（或按 CLAUDE.md 设置代理）。
- 代码风格：
  - 注释只写设计意图，不写演进历史；
  - 测试验证当前行为，不写回归哨兵；
  - Python 一律用 uv。
- 禁止使用 Artifact 工具。

## 3. 批次

```text
B0 契约冻结 ──▶ B1 核心并行实现(6) ──▶ B2 集成与适配(4) ──▶ B3 GPU 验证 + 审查(3) ──▶ B4 文档与发布
   (串行)          A  B  C1  C2  D  E        F  G  H  I            J   K1  K2            L
```

每一批结束都有一道闸门：我审阅、跑测试、合并，确认通过后才进入下一批。

### B0：契约与骨架（1 个 agent，串行）

产出（分支 `v2-contract`）：

1. **workspace 布局**：
   - Rust crate：`kvpool-proto`、`kvpool-core`、`kvpool-node`、`kvpool-router`、`kvpool-sdk`、`kvpool-cuda`、`kvpool-py`；
   - Python：`python/kvpool`（纯 Python 层加 `.pyi`）、`adapters/kvpool-vllm`、`adapters/kvpool-dynamo`；
   - C 头文件：`include/kvpool.h`；
   - 端到端测试：`tests/e2e`。
   - 版本号统一为 2.0.0；v1 的 Python 包和多余的 crate 删除。
2. **`kvpool-proto` 完整实现**（不是骨架）：
   - 帧格式（`len|flags|req_id|msgpack`）和编解码；
   - 全部消息：session、batch 操作、peer、subscribe 及分片序列号、router 的 frontend 与 daemon 两侧；
   - 错误码；
   - 编解码 round-trip 测试。
3. **`kvpool-core` 的公共类型和 trait**：
   - `Schema` / `GroupSpec` / `Replication`；
   - key 规则（含 `extra_i`）的完整实现和测试，必须与 v1 链式规则一致（extra 为空时 key 不变）；
   - `ReplicaName` / `ReplicaSpec` / `LoadReport` / `GpuEvent` / `PoolEpoch` / `LeaseId`；
   - 索引 trait `BlockIndex`（供 A 实现、C1 使用），附一个仅供测试的单锁参考实现。
4. **`kvpool-sdk` 的公共 API**：Rust 签名，函数体为 `todo!()`；Python 的 `.pyi`；C ABI 声明。
   - `CacheSession`、`RouterClient`、`Fallback` trait、`wakeup_fd`、epoch 语义。
5. **`kvpool-cuda` 的公共 API**：
   - `TransferEngine`、`KvLayout`；
   - 把"分片阶段 `stage`"和"补齐后 `scatter`"拆开，由适配层在两者之间做 all_gather；
   - 指针和 stream 一律以整数传递，核心不依赖 torch。
6. **文档**：`docs/v2/contract.md`（每个接口的语义、错误、线程模型）、`docs/v2/metrics.md`（指标名注册表）。
7. **依赖检查**：`scripts/check-deps.sh`。核心 crate 和 `python/kvpool` 中不得出现 vllm、dynamo、sglang、torch；适配层除外。
8. **闸门**：`cargo check --workspace` 和 `kvpool-proto`、`kvpool-core` 的测试在 CPU pod 上通过；Python 的 `.pyi` 能被 mypy 解析。

### B1：核心实现（6 个 agent 并行，各自负责不同目录）

| 包 | 负责目录 | 内容 | 覆盖的缺陷 |
|---|---|---|---|
| **A** core | `crates/kvpool-core` | 64 分片索引；链感知、叶子优先驱逐；SLRU；soft pin；lease TTL；slot class；NUMA 分配类；crc32c 槽位头；只在持有状态翻转时产生事件；proptest 不变量 | B5、B12、B15、B16（部分） |
| **B** cuda | `crates/kvpool-cuda` | 三级流水（CPU 线程 → pinned staging → H2D → scatter kernel）；写回走 gather kernel、D2H、CPU 线程；`stage`/`scatter` 支持 TP 分片；NUMA 绑核；`kvpool-bench h2d/d2h` 基准；不需要 GPU 的部分写单元测试，GPU 测试加 `#[ignore]`，留到 B3 | B26、H2D |
| **C1** node 本地面 | `crates/kvpool-node`：server、session、hostpool、disk、writeback | 多路复用的 batch 服务端；会话 epoch；NUMA host 池（mbind）；多 slot class；选择性写回；带准入控制的提升；磁盘保留与恢复；设备级故障隔离；stats 与 Prometheus | B3、B4、B7、B11、B14（磁盘）、B23 |
| **C2** node 网络面 | `crates/kvpool-node`：net、nixl、dir | 每个 rail 预注册描述符；read lease 及读后校验；按 run 记失败、rail 级隔离；目录分片快照、序列号、缺口只重同步对应分片 | B2、B13、B14（rail）、B16 |
| **D** router | `crates/kvpool-router` | 稳定副本名加代次；动态 bitset；定时器堆和按 key 等待表；按预估 TTFT 给全部候选打分；在线校准；接收 GPU 事件，不支持时退回推测；`cacheable` 标记；主备模式；sim 场景（重启 1000 次不崩、多模态、1000 inflight） | B1、B9（router 侧）、B10、B17、B18、B19 |
| **E** sdk | `crates/kvpool-sdk`、`crates/kvpool-py`、`python/kvpool` | `CacheSession`（异步、批量、截止时间、Busy 退避、wakeup fd、后台重连、epoch）；`RouterClient`（多 endpoint、可替换的回退策略）；原生 key 计算；PyO3 绑定；C ABI；用假的 daemon 和 router 做测试 | B6、B20、B21、B22、B24 |

C1 和 C2 在同一个 crate 里，按模块划分归属：`node.rs` 和 `lib.rs` 由 C1 负责，C2 只通过 B0 定义的接口接入。

**B1 闸门**：

- 各包的单元测试通过；
- 合并进 `v2` 后 `cargo test --workspace` 通过；
- 用 mock 引擎跑通 node、router、sdk 的 CPU 端到端冒烟测试（UCX 走 TCP 或共享内存传输）。

### B2：集成与适配（4 个 agent 并行）

| 包 | 仓库与目录 | 内容 | 覆盖的缺陷 |
|---|---|---|---|
| **F** vllm | kvpool `adapters/kvpool-vllm`，以及 vllm-wzq 分支 `kvpool-v2` | 生成 Schema 和 KvLayout；hook 映射到 batch；用 `TransferEngine` 替换 `CPUOffloadingWorker`（vllm-wzq 只改 worker 注入点、暴露 TP 组句柄、导出 BlockPool KV events、统一 usage 记账口径）；`CollectiveHook`；在 GPU 命中时 touch | B8、B10、B21、B26（接入） |
| **G** dynamo | kvpool `adapters/kvpool-dynamo`，以及 dynamo-wzq 分支 `kvpool-v2` | frontend 放置插件；key 只算一次；多模态按块附加哈希，或标记 `cacheable=false`；副本 `attrs`；router 多 endpoint | B9、B24 |
| **H** deploy | 部署项目分支 `kvpool-v2` | v2 启动参数；稳定的副本名；清盘时保留 kvpool 槽位文件；metrics 端口；router 备节点（默认关闭）；`node.py` 按组件原地切换 release（不终止容器主进程）；`submit.sh` 和预检适配 | B23（部署侧） |
| **I** e2e | kvpool `tests/e2e` | 2 个 daemon、router、主备、SDK、mock 引擎的全栈测试；故障注入（daemon 重启、peer 断连、rail 失效、磁盘错误、lease 过期、router 切换）；mock 引擎证明核心不依赖后端 | 全部（端到端验证） |

**B2 闸门**：全栈 CPU 测试和故障注入通过；`check-deps.sh` 通过；F、G 两个分支能干净 rebase 到各自的基点。

### B3：GPU 验证与审查（需要用户提供 GPU pod）

| 包 | 内容 |
|---|---|
| **J** GPU 验证 | 在用户提供的 H200 pod（建议 4 卡，至少 2 卡用于 TP 分片测试）上执行：<br>- `kvpool-cuda` 的正确性测试（随机 KvLayout 做 round-trip）；<br>- H2D/D2H 带宽：4K 页、跨 NUMA、不同块数；<br>- TP 分片的 all_gather；<br>- 4 卡单副本的 vLLM 冒烟（真实模型）和 decode step 回退测试；<br>- 对照 §9.2 验收表出具报告 |
| **K1** 代码审查 | 独立审查 Rust crate（并发、unsafe、锁顺序、lease 与 epoch 竞态），逐项核对 B1–B26 是否修复 |
| **K2** 代码审查 | 独立审查适配层和 vllm-wzq、dynamo-wzq 的改动（hook 语义、TP 一致性、记账口径、与 v0.34 合并时的冲突面） |

审查发现的问题由对应 WP 的 agent 修复（通过 SendMessage 续用原 agent），然后复测。

### B4：文档与发布（1 个 agent）

| 包 | 内容 |
|---|---|
| **L** | 把 kvpool `docs/` 全部重写为 v2（删除 v1 的描述）；部署项目文档同步更新；`scripts/build.sh` 构建 v2 的 release 目录；写上线手册（原地切换步骤、回滚方式、观测项） |

**上线本身由用户决定和触发**：要按部署硬规则原地替换进程，不重建 pod。

## 4. 风险与应对

| 风险 | 应对 |
|---|---|
| WP B 的 4K 页 CPU 拷贝到不了 20 GB/s | B1 期间先在 CPU pod 上单独测 memcpy 吞吐（多线程、NUMA 本地）；B3 实测不达标时，启用 TP 分片（host 读取量降为 1/4）作为主要手段，并评估让部署侧开启 hugetlbfs |
| vllm-wzq 改动和 v0.34 冲突 | F 只加 hook 点；K2 专门审查冲突面；改动清单写进分支的 `WZQ.md` 供 vLLM agent 参考 |
| 并行 agent 的接口漂移 | B0 冻结契约，B1 不得修改 `kvpool-proto` 和公共 trait；确实需要改时回报给我，由我统一修改后再分发 |
| CPU pod 编译资源争用 | 每个包 `CARGO_BUILD_JOBS=6`，target 目录各自独立 |
| 没有 GPU pod | B3 的 J 阻塞，直到用户提供 GPU pod；B0–B2 不依赖 GPU |
