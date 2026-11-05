# vLLM 接入

## kvpool_vllm（`python/kvpool_vllm`，不改 vLLM 源码即可选用）

在 `kv_transfer_config` 里选用：

```json
{"kv_connector": "OffloadingConnector", "kv_role": "kv_both",
 "kv_connector_extra_config": {"spec_name": "KvPoolSpec", "spec_module_path": "kvpool_vllm.spec",
   "kvpool_socket": "/tmp/kvpool-n0.sock", "kvpool_fingerprint": "d5f41a64",
   "blocks_per_chunk": 1, "canonical_layout": false}}
```

| 模块 | 作用 |
| --- | --- |
| `spec.py` `KvPoolSpec` | vLLM `OffloadingSpec`：启动时校验 daemon 指纹与每行字节数；scheduler 拿 `KvPoolManager`，worker 拿基于共享池的 `CPUOffloadingWorker` |
| `region.py` `KvPoolRegion` | worker 侧把 daemon 发来的各段 memfd 首尾相接映射成一块区域；vLLM chunk id = daemon 槽位号；随后由 vLLM 自己 `cudaHostRegister` 并用其拷贝内核 |
| `manager.py` `KvPoolManager` | scheduler 侧 `OffloadingManager`：`lookup` 连续查询并 pin 命中块；磁盘上或在途拉取的块返回 HIT_PENDING，-2（已不在）立即按未命中处理；`prepare_store/complete_store` 写回；每步 `on_schedule_end` 上报负载 |
| `client.py` | 控制 socket 客户端（hello 接收段 fd，`populate=True` 时无超时等待整池分配） |
| `replica.py` `ReplicaRegistration` | 后台线程持有注册 session，daemon 重启后自动重新注册 |
| `keys.py` | 与 daemon、router 一致的 key 规则 |

- 只卸载前缀查询型的 KV 组（DeepSeek-V4.1 为组 8）；滑动窗口组与环形缓冲不进池。
- 多模态和 prompt-embeds 请求不进池。
- worker 用同一池首段 memfd 上的进程锁串行完成 CUDA host 注册；锁描述符从 `/proc/self/fd` 重新打开，使不同 worker 真正互斥，不依赖共享盘文件锁。等待每 30 秒记录一次，最长 30 分钟；进程退出会自动释放锁。池容量、槽位编号与各 rank 的映射保持一致，启动完成后不再持锁。
- vllm-wzq 将单次 host 注册限制为最多 1 GiB（按槽位边界对齐），每 10 秒记录一次完成量，并记录总耗时。返回失败或抛出异常时回滚已完成的注册。缩小注册块和串行初始化用于限制启动压力，不能替代真实 GPU 上的注册耗时与稳定性验证。
- token ids、salt、LoRA 与多模态输入取自 `ReqContext.request`（vllm-wzq 为 offloading manager 提供的调度中请求；不在 scheduler 内时为 None，此时请求不入池）。
- daemon 退出或重启时副本不会崩溃：manager 检测到连接断开后进入脱离状态，此后查询一律未命中、不再写回，已准备的加载照常完成（worker 映射的 host 池内存在 daemon 退出后仍有效）。要重新使用池需重启 vLLM（共享池映射与 CUDA 注册不能热替换）；`ReplicaRegistration` 会把副本重新登记到新 daemon，router 仍会把请求放到它上面，这期间该副本按无缓存重算。

## vllm-wzq 中的配套改动

- **单份 KV 布局**：DeepSeek-V4.1 的 KV 投影在 TP rank 间复制，各 rank KV 相同，`max_tp_shards=1` 让每块只存一份（一份 116,928 B，而不是每个 rank 一份）；所有 rank 从同一槽位加载。
- **scheduler 负载快照**：core scheduler 在配置了 KV connector 时每步计算 `SchedulerLoad`（等待中与仍在 prefill 的请求及其 prompt/已算 token、解码请求数与其 KV token、KV 占用、上一步 token 数与耗时），经 `ScheduleEndContext.load` 交给 offloading manager；kvpool 上报给 daemon，router 用它做真实队列估计。`req_id` 是 vLLM 的请求 id，以前端发出的 id 开头。
- **gpuidle**：`--gpuidle 0.9` + `VLLM_WZQ_GPUIDLE_POWER=1` 在 worker 内用低优先级 kernel 保持功率，模型调用前让出、安静两秒后恢复；模型加载期间也运行（平台按 2 小时平均功率 <40% 回收），在显存 profiling 前停止。

## Dynamo vLLM worker（dynamo-wzq `components/src/dynamo/vllm`）

- worker 以 token 模式注册（前端只发 token ids，`extra_args.vllm_tito`）。
- `kvpool.py`：配置了 KvPoolSpec 时，在 serve 之前向本节点 daemon `register_replica`（Dynamo 实例 id、vLLM `engine_id`、dp rank、端点、GPU KV 容量 = vLLM 按组计算的 `kv_cache_size_tokens`）。
- usage 遵循 vllm-wzq 的 DeepSeek-V4.1 规则（输出不计末尾 EOS，推理只计可见思考文本）；需要 `--trust-remote-code`，因为 worker 也加载 V4.1 tokenizer。
- worker 不要传 `--router-mode`（否则模型卡上的 router 配置会覆盖前端）。
