# 前端：dynamo-wzq 的 `dynamo.frontend`

源码：dynamo-wzq `components/src/dynamo/frontend/`（`main.py`、`app.py`、`engine_client.py`、`router_client.py`、`tests/`）。

## 结构

- **它就是 vllm-wzq 的服务栈。** `build_frontend_app` 与 `vllm serve` 完全相同（`build_app` + `init_app_state`），路由、API key 鉴权、API profile、Anthropic/Responses 转换都是 vllm-wzq 自己的，只把引擎换成 `DynamoEngineClient`。进程不建 CUDA context。
- **DynamoEngineClient**：用 vLLM 的 InputProcessor 把 prompt 变成 `EngineCoreRequest`，注册到 vLLM 的 OutputProcessor（与 AsyncLLM 相同）；向 worker 发送 token ids、完整采样参数与图像张量；worker 输出经 OutputProcessor 解码（detokenize、stop 字符串、logprobs、缓存命中计数）。
- **放置**：向 kvpool-router `route`（salt 为引擎实际看到的 `dynamo-cache-salt:<salt>`，候选为 Dynamo client 当前实例）。router 不可用、超时或给出非候选时，选本前端在途请求最少的实例；首个输出前 worker 失败，换一个实例重试一次。`held` 帧延长等待（router 在等同前缀算完）。首 token 发 `started`，结束/失败/取消发 `finished`；客户端断开时停止 Dynamo 流。
- 主要参数：vLLM 标准参数（`--model --served-model-name --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice --trust-remote-code --api-profile deepseek --api-profile-config … --hidden-errors`）加 `--dyn-namespace/--dyn-component/--dyn-endpoint`、`--router-socket`、`--router-deadline-ms`、`--worker-retries`、`--api-key-file`。

## 协议规则

- **标准格式与指纹**：vllm-wzq API profile（`native` / `official` / `deepseek` + 配置文件）决定 id、`system_fingerprint`、header、SSE 事件序列、usage 字段、推理与工具调用呈现、错误体、路由与模型别名。
- **不做 messages 预处理**：Anthropic/Responses 只做协议结构转换，保持内容与顺序；Anthropic 行内 system 原位保留；唯一被剥离的内容是 Claude Code 的 `x-anthropic-billing-header` 块。最后一条是 assistant 的 Anthropic 请求按协议视为 prefill（`continue_final_message`）。
- **请求格式转换属于下游网关**：本前端不移植任何网关策略（字段白名单、effort 映射、采样改写、按 user 生成 salt、媒体代理等）；salt 只取标准 `cache_salt` 字段。

## DeepSeek-V4.1 渲染（vllm-wzq `vllm/tokenizers/deepseek_v41*.py`、`vllm/renderers/deepseek_v4.py`）

- prompt 由模型目录自带的官方 `encoding/encoding.py` 生成（按路径加载，需 `--trust-remote-code`）；vLLM 只把 API 结构映射为官方输入，不保留第二份编码实现。
- 映射：角色 `system/user/assistant/tool/latest_reminder`；`content` 文本原样、图像转官方 image block（顺序取自 `return_multi_modal_data`）；tools 与 tool_calls 用官方的 OpenAI 格式转换；thinking 默认开启，`reasoning_effort` 接受 `low/high/max` 或 1–100（默认 75），`none` 为 chat 模式；`continue_final_message` 对应官方 `wo_eos`。
- 官方编码器表达不了的请求返回 400，例如 `developer` 角色、`minimal/medium/xhigh` effort、最后一条不是 assistant 却要求续写。
- 每个对话都以 system 消息开头：请求没有 system 时插入一条空 system（官方只在开头的 system 上声明 tools 与系统提示）。thinking 模式下渲染结果不变（effort 前缀本就开启 system 段），chat 模式多一个 `<｜System｜>`。`response_format` 尚未映射，见维护日志待办。

## 测试

`tests/test_engine_client.py`（假 Dynamo client 与假 router socket：放置、回退、重试、生命周期、取消）、`tests/test_app.py`（假引擎下逐字比对 worker 收到的 token 与官方渲染结果；billing 行剥离；developer 400；鉴权）。测试用的桩模型目录带一份官方编码器拷贝（路径可用 `DEEPSEEK_V41_ENCODER` 覆盖）。
