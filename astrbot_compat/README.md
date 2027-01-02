# `astrbot_compat/`

AstrBot 适配层集中处理事件、消息组件、模型类型及 conversation 读写。`src/` 优先复用上游逻辑，仍有直接使用宿主日志、会话锁和模型能力的入口。调用位置以函数名和源码为准。

发送后续判沿用宿主 `AgentWakeupEvent`、`PlainInput` 和 `TurnStatus`，由 `ChatRuntime` 管理，`main.py` 注册事件并校验会话。完整行为与限制见[收尾文档](../docs/final-alignment.md)。

## 目录

| 目录 | 职责 |
| --- | --- |
| `core/` | entry 构建、交接、图片、快速反应、设置、页面接口、工具接入 |
| `event/` | 宿主事件 → `SessionMessage`、正文装饰、分段补发与成功回执 |
| `adapters/` | 宿主原语：日志、数据目录、视觉模型、图片嵌入、图片字节读取与动图拆帧 |
| `utils/` | 提示词渲染、conversation 读写、合并转发展开、planner 记录、schema |

---

## `core/`

### `core/entries.py` — entry 的构建与准备

一条已入队的消息就是一个 entry。`blocks` 走 AstrBot 原生
`ProviderRequest.assemble_context()`，因此 `system_reminder`（含发送者 User ID
与 Nickname）与 `消息id：` 标记的形态与核心一致，落库后核心与其他插件都能读。

| 符号 | 用途 | 调用处 |
| --- | --- | --- |
| `is_skipped_message()` | 空消息与命令消息不进入防抖批次；含图片的一律不跳过 | `main.py` 起的入口判定、`forward.py` |
| `prepare_entry()` | 组装正文、引用与提醒。`components` 保留原链供附图等工具使用，`unrecognized_images` 只含仍需放行的正文图片 | `src/maisaka/runtime.py::register_message()` |
| `extra_blocks_of()` | 取 entry 除正文块外的附加 block（深拷贝，防污染历史） | `core/handover.py` |
| `guide_part()` | 构造挂在目标消息上的回复提示块，只对本次请求可见 | `core/handover.py` |
| `_build_blocks()` | 走宿主 `assemble_context()` 生成用户消息 blocks | 内部 |
| `_append_quote_message()` | 把被引用消息挂到 request 上，补消息 id | 内部 |
| `_quoted_image_refs()` | 收集引用消息里的图片地址 | 内部 |
| `_quoted_image_captions()` | 分别返回引用图片的描述和未识别的引用，只有后者需要传图 | 内部 |
| `_reply_sees_images()` | 判定回复模型能否直接看图 | 内部、`core/handover.py::inject()` |

### `core/handover.py` — 交接

把选中的消息交回 AstrBot 主流程生成回复。状态写在事件对象上
（`event.set_extra`），由后续钩子消费。

| 符号 | 用途 | 调用处 |
| --- | --- | --- |
| `Handover.prepare()` | 接收场景 `frequency` 与会话 `quote_context`，写入本轮交接状态 | `ChatRuntime.prepare_reply()` |
| `Handover.inject()` | 把批次消息与回复提示注入本次请求 | `main.py` |
| `Handover.apply_quote()` | 使用 `src/maisaka/quote/rules.py::decide_quote()`，按需在链首插入引用 | `main.py` |
| `Handover.state_of()` | 读取事件上的交接状态 | `main.py` |
| `_prompt_with_prefix()` | 套用会话级 `prompt_prefix`，避免覆盖 prompt 时丢前缀 | 内部 |
| `_core_handles_quote()` | 核心是否会在 ResultDecorateStage 自行加引用 | 内部 |

### `core/settings.py` — 插件配置的读写

除三个模型选择（`planner_provider_id` / `vision_provider_id` /
`learn_provider_id`）留在 schema 顶层由 AstrBot 原生配置页渲染外，其余配置收在
`webui_config` 分组。`_conf_schema.json` 是唯一字段定义来源。

| 符号 | 用途 | 调用处 |
| --- | --- | --- |
| `PluginSettings.get()` | 读取配置项（分组 → 扁平键 → schema 默认） | 全仓取值入口，700+ 处 |
| `PluginSettings.snapshot()` | 设置页渲染用的字段列表（含提示词内置文本覆盖） | `PageApi.get_settings()` |
| `PluginSettings.snapshot_values()` | 全部字段的当前值，键为点分路径 | `core/plugin_host.py`（灌进 `src/config/config.py::reload()`） |
| `PluginSettings.apply()` | 保存一批「点分路径 → 值」更新 | `PageApi.save_settings()` |
| `coerce()` | 按 schema 类型转换前端传来的值 | 内部 |
| `_builtin_prompt()` | 提示词字段的内置文本（读 `prompts/*.prompt`） | 内部 |

### `core/page_api.py` — 插件可视化视图的后端 API

`PageApi.register_routes()` 按 `_ROUTES` 注册 `/maibot/` 下的接口，视图通过
`bridge` 使用相对路径。设置、记忆、Planner 记录分别见 D90、D88、D89。

| 符号 | 用途 | 调用处 |
| --- | --- | --- |
| `PageApi.register_routes()` | 按路由名绑定处理方法 | `main.py` |
| `PageApi.get_settings()` / `save_settings()` | 读写 `webui_config` 字段 | `views/settings/app.js`、`views/settings/page-settings.js` |
| `PageApi.get_status()` | 运行时状态摘要 | 路由表 |
| `PageApi._session_names()` | 将会话标识映射到手动别名或平台名称，标明私聊 | `list_expressions()`、`list_jargons()`、`memory_stats()`、`list_planner_traces()` |
| `PageApi.list_expressions()` / `list_jargons()` | 先按 `session_id`、审核或分类状态与 `search` 筛选，再按 `limit`、`offset` 分页，返回 `session_names` 和 `has_more` | `views/settings/learning-list.js`、`views/settings/page-expression.js`、`views/settings/page-jargon.js` |
| `PageApi.list_planner_traces()` / `get_planner_trace()` | `planner-traces?view=sessions` 返回会话概览，默认按 `session_id` 筛选记录，两种列表均附带 `session_names` | `views/settings/page-planner-traces.js` |
| `PageApi._query_memory_records()` | 在工作线程内执行带会话、关键词、来源和分页参数的查询，多取一条判断 `has_more` | 段落、画像及下表五个查询接口 |
| `MetadataStore.query()` | 在 v31 内核上执行带参数的 SQL，归属由 `PARAGRAPH_SCOPE_CTE` 和会话条件限定 | `PageApi._query_memory_records()`、`PageApi.memory_stats()` |
| `_thumbnail()` | 图片缩成正方形缩略图，返回 base64 | 表情包管理接口 |
| `_limit()` | 读取 `limit` 并限制在 1 至 500 之间 | 表达、黑话、记忆与 Planner 记录列表 |

`views/settings/page-memory.js` 通过 `memory/stats` 读取统计和会话名称。段落与画像
列表用 `keyword` 搜索，下表接口用 `query` 搜索。七个列表均接受 `chat_id`、
`limit`、`offset`，返回 `items` 和 `has_more`。段落、情节和综合搜索可按 `source`
精确过滤。省略该参数查询所有来源，空字符串只匹配「无来源」。

| GET 相对路径 | `PageApi` 处理方法 | 查询范围 |
| --- | --- | --- |
| `memory/records/search` | `search_memory_records()` | 用 `types` 指定逗号分隔的 `paragraph`、`entity`、`relation`、`episode`，省略时合并四类记录 |
| `memory/graph` | `get_memory_graph()` | 用 `node` 查实体的入边和出边，`include_inactive=true` 包含冻结关系。支撑段落限同一会话 |
| `memory/timeline` | `get_memory_timeline()` | `time_start` 和 `time_end` 使用 Unix 秒，按事件时间倒序返回。删除事件的正文为空 |
| `memory/episodes` | `list_memory_episodes()` | 按 `source` 过滤情节，附关联段落数和时间范围 |
| `memory/sources` | `list_memory_sources()` | 按会话和来源汇总有效段落、情节数量及最近写入时间 |

画像维护页通过桥接传入所选记录的 `person_id` 和 `chat_id`。后端将二者组合成会话内人物键；证据、画像覆写和人工别名均不按昵称跨会话合并。纠错、保存别名和恢复别名的响应中，`refreshed` 表示本次是否生成了新画像。`refresh_error` 非空时，页面会提示写入已成功、刷新失败。

| 方法及相对路径 | `PageApi` 处理方法 | 行为 |
| --- | --- | --- |
| `GET memory/profiles/<person_id>/evidence` | `profile_evidence()` | 读取有效证据，`limit` 控制条数，`force_refresh` 请求重新生成自动画像 |
| `POST memory/profiles/<person_id>/evidence/correct` | `correct_profile_evidence()` | 核对 `evidence_type` 和 `hash` 后软删除段落或停用关系，返回操作记录编号和 `refreshed_evidence` |
| `GET memory/profiles/<person_id>/aliases` | `profile_aliases()` | 读取自动、候选、人工及生效别名 |
| `POST memory/profiles/<person_id>/aliases` | `set_profile_aliases()` | 用 `aliases` 整组替换人工别名，也接受 `PUT` |
| `POST memory/profiles/<person_id>/aliases/delete` | `delete_profile_aliases()` | 清除人工别名，也支持 `DELETE memory/profiles/<person_id>/aliases` |
| `POST memory/profiles/override` | `set_profile_override()` | 覆写选中会话的画像，传入空正文撤销 |

### `core/memory_scope.py`、`core/memory_tools.py` — 记忆接入

`PluginHost` 用宿主设置构造 `MemoryScope`，按完整会话 ID、群目标或发送者精确匹配名单，调用 `sharing_group_service` 解析共享范围。`private:` 沿用发送者规则，不限于私聊。`MemoryTools` 负责向 AstrBot 注册和撤销 `search_memory`、`ingest_text`、`get_person_profile`、`memory_stats`，不向模型开放管理操作。

多会话同文段落的归属查询由 `src/A_memorix/core/storage/metadata_store.py` 提供 `PARAGRAPH_SCOPE_CTE`，管理页、迁移脚本和服务端使用相同口径。`core/utils/metadata.py` 按 `dedup_chat_bindings` 投影当前会话的元数据，检索和删除都不能把其他会话的证据当成本会话来源。

### `core/astrbot_tools.py` — AstrBot 已注册工具的接入层

把宿主已注册的工具（含 MCP）转成 planner 循环可用的声明与执行入口。

| 符号 | 用途 | 调用处 |
| --- | --- | --- |
| `available_tools()` | 取当前会话可用工具，按名字索引 | `src/maisaka/reasoning_engine.py` |
| `specs_of()` | 转成循环用的工具声明（`parameters` 深拷贝） | `src/maisaka/reasoning_engine.py` |
| `execute()` | 执行一次工具，返回值压成文本 | `src/maisaka/builtin_tool/` |
| `_overrides_call()` / `_context_of()` / `_collect()` | 兼容工具的不同 `call` 签名与同步/异步返回 | 内部 |
| `_render()` / `_has_result_chain()` / `_content_texts()` | 把执行产物压成模型可读文本 | 内部 |

### `core/planner_tools.py` — 内置工具与宿主调度

`query_memory`、`query_person_profile`、`query_image_memory`、`read_tool_result`、`view_forward_message`、`tool_search`、`wait`、`reply`、`schedule` 由 `builtin_tool/__init__.py` 注册，经过 `MaisakaBuiltinToolProvider.invoke()` 调用。`build_specs()` 按会话能力筛选声明，将 `ToolSpec` 的 `parameters_schema` 转为 `parameters`。`PlannerToolRuntime` 向 Planner 返回可读结果与控制字段。记忆反馈在 trace 写入成功后按调用编号交给当前插件的 `MemoryService`，结构化命中不写进 trace 或 conversation。`PlannerTurn` 保存宿主事件与本轮可见消息，`reply` 记录回复意向，由宿主生成正文和发送。轻量私聊仅在开放 `future_task` 时声明 `schedule`，按会话和创建者管理单次任务。

### `core/tooling.py` — 模型与工具的类型入口

AstrBot 模型与工具类型由本模块转出，
`planner_output_items()` 将宿主响应转成同一逻辑轮次的上游 Item，`src/maisaka/tool_arguments.py` 和宿主执行入口复用 `src/core/tooling.py` 的 `filter_tool_arguments()` 按声明过滤顶层参数，`build_tool_set()` 构造声明，`build_tool_exchange()` 只序列化已执行调用，使用宿主 `ToolCallsResult.to_openai_messages()` 生成完整往返。

### `core/errors.py` — 模型请求层的异常转出

上游 `EmptyResponseException` 对应宿主的 `EmptyModelOutputError`。插件绕过核心
runner 直连 provider，因此在本层转出同一异常类型并自行重试。纯重导出。

---

## `event/`

### `event/reply.py` — 回复装饰和补发

`ReplyEvents._split_reply()` 调用 `process_llm_response_segments_async()`，只处理连续正文。宿主保留首段，`_send_remaining_segments()` 按 `plan_chunk_pace()` 补发。`_mark_reply_sent()` 在发送确认后才记录场景回复，引用计数与门控状态都归当前 `ChatRuntime`。入站在 `register_message()` 以 `SessionMessage` 登记，出站按首段、补发段的成功顺序登记；首段复用同一消息对象交给学习与记忆。

### `event/receive.py`、`event/image_processor.py` — 宿主入站适配

`ReceiveEvents` 展开转发、准备语音文件、暂存原图、收集表情、按名单攒学习批次，并构造 Planner entry。`image_processor.py` 负责从宿主取图和描述回填。迁移等待、Hook、过滤、会话登记和回执关联在 `src/chat/message_receive/bot.py`，不把宿主事件留在聊天流中。

`plugin.feature_store.hooks.listeners` 的 `chat.receive.before_process` 与 `chat.receive.after_process` 回调顺序处理消息副本。回调可修改组件或处理后正文，返回 `False` 只中止 MaiBot。作者、路由和到达时间以入口为准。命名 Hook 由 `HookDispatcher` 串行分发，也可返回 `HookHandlerExecutionResult`，使用 `modified_kwargs` 更新参数、`custom_result` 附带结果、`action="abort"` 和 `custom_result.reason` 标明中止及原因。

`plugin.component_query_service.commands` 只容纳显式注册的 `CommandInfo`，默认空、默认要求管理员。宿主命令优先且不二次执行。实例内先检查启用状态和会话限制；同一命令先试正则，再试 `aliases` 的前缀匹配，别名命中时捕获组为空。实例命令执行器接收 `message`、`plugin_config`、`matched_groups`，返回 `(success, response, intercept_message_level)`，自行处理回复。`chat.command.before_execute` 可中止或改写捕获组；`chat.command.after_execute` 可返回字典调整 `continue_process` 等结果字段。命令不参与学习、记忆及原文归档。

### `event/message_adapter.py` — 消息组件 → 可见文本

上游处理的是自己的 `MessageSequence`；插件处理 AstrBot 的组件对象，函数集合是
「组件渲染」与「图片引用提取」，与上游不是一一对应，只是同一层的同等位置。

| 符号 | 用途 | 调用处 |
| --- | --- | --- |
| `component_text()` | 把单个组件渲染成可见文本片段 | 同文件 `compose_message_text()` |
| `is_image_component()` | 跨构造方式识别图片组件 | `astrbot_compat/event/image_processor.py`、`src/maisaka/builtin_tool/reply.py`、同文件 `image_refs_of()` 等 |
| `has_image_components()` | 判断当前消息是否含图片 | `core/entries.py::prepare_entry()` |
| `compose_message_text()` | 渲染整条消息链，图片位置放占位 | `core/entries.py`、`utils/person_view.py`、`utils/forward.py` |
| `image_refs_of()` | 取组件的图片地址，不解析不加载 | `core/handover.py::inject()`、`utils/persist.py::image_content_blocks()` |

### `event/person_view.py` — 宿主事件 → 上游 `SessionMessage`

| 符号 | 用途 | 调用处 |
| --- | --- | --- |
| `to_session_message()` | 宿主事件转成上游形状的 `SessionMessage` | `src/chat/message_receive/bot.py`、`src/maisaka/memory/image_injector.py` |
| `_sender_cardname()` / `_group_info()` / `_message_components()` | 群名片、群信息、上游 `MessageSequence` 的顶层文字、@ 与引用组件 | 内部 |

---

## `adapters/`

### `adapters/compaction.py` — Planner 压缩请求

`ResponseRequest` 保存宿主的文本前缀和工具声明，`project_messages()` 将宿主历史映射为 `src/maisaka/context/messages.py` 的消息对象。`core/history_compressor.py` 只在会话、历史前缀和 Provider 仍匹配时使用快照；摘要追加资料与失败重试由 `src/maisaka/context/compaction.py` 负责。

### `adapters/memory_model.py` — 记忆模型

`LLMServiceClient.generate_response()` 将内核请求交给 AstrBot 的学习模型，未指定学习模型时使用 Planner 模型。摘要窗口与回复后人物事实的调度在 `src/services/memory_flow_service.py`，不由模型适配器保存会话或决定人物归属。

### `adapters/media.py` — 图片组件字节的读取与动图静帧化

| 符号 | 用途 | 调用处 |
| --- | --- | --- |
| `read_image_bytes()` | 读图片组件字节；动图交宿主 `prepare_model_image()` 拆成 3x3 静帧拼图，静态图原样返回 | `ChatBot._write_image_memory()`、`ImageMemoryInjector.build_injection_message()`（未完成入库的组件） |

`asset_store` 只收静态 JPEG/PNG/WEBP/BMP，GIF 等动图由 AstrBot 的
`prepare_model_image()` 抽取关键帧拼成 JPEG 后再入库。静态图必须原样返回：
资产按原始字节的 SHA-256 存，重新编码会让已入库图片的同图召回失效。

### `adapters/logging.py` — 宿主原语的唯一出口

| 符号 | 用途 | 调用处 |
| --- | --- | --- |
| `raw_logger` | 宿主分配的插件日志器，`get_logger(name)` 按模块绑定 `logger_name` | `src/common/logger.py` |
| `get_instance_root()` | 宿主分配给本插件的数据目录 | `src/common/paths.py` 导出 |

### `adapters/vision.py` — 视觉模型调用

上游 `LLMServiceClient` 从模型配置挑 VLM 任务并直连；插件把「给一张图要一段
描述」翻译成宿主的 `prepare_request_images()` + `provider.text_chat()`。上游按
base64 交字节，宿主按**路径**装配，因此这里先落临时文件。

| 符号 | 用途 | 调用处 |
| --- | --- | --- |
| `describe_image()` | 让指定 provider 描述一张图片，返回纯文本 | `astrbot_compat/event/image_processor.py` |
| `is_vlm_configured()` | 判断 provider 是否可用作视觉模型 | `astrbot_compat/event/image_processor.py` |
| `_TempFileTracker` | 只提供 `track_temporary_local_file()` 的调用上下文 | 内部 |
| `_require_vision_provider()` | 取 provider，不满足条件时抛错 | 内部 |

### `adapters/image_embedding.py` — 图片嵌入模型调用

| 符号 | 用途 | 调用处 |
| --- | --- | --- |
| `build_image_embedding_transport()` | 构造图片嵌入传输；provider 调用时解析，配置变更即时生效 | `src/A_memorix/core/runtime/services/runtime_lifecycle_service.py` |
| `AstrBotImageEmbeddingTransport.__call__()` | 传输入口 | `src/A_memorix/core/image/embedder.py` 的 `HostImageEmbedder._request()` |
| `_post_native()` / `_post_compatible()` | 原生协议与 OpenAI 兼容模板协议 | 内部 |
| `_auth_headers()` | 鉴权头 | 内部 |
| `_compatible_protocol_hash()` | 与上游默认指纹算法一致 | 内部 |
| `_render_template()` | 递归替换模板里的受控占位符 | 内部 |

### `adapters/image_embedding_protocols.py` — 百炼 / 豆包 / 硅基流动官方协议适配

23 个模块级函数，按协议族分组：`_build_dashscope_payload()` /
`_build_doubao_payload()` 等构造请求体，`_parse_*_response()` 解析响应，
`*_fingerprint()` 算向量空间归属指纹。仅 `build_image_embedding_transport()`
（在 `image_embedding.py`）按 provider 配置选择协议，本文件全部是内部实现。

> 注：`build_native_image_embedding_diagnostic_payload()` 目前无调用处（上游用它
> 在失败快照里给 Data URI 打码，插件未移植失败快照），见文末「已知遗留」。

---

## `utils/`

### `utils/context.py` — 提示词渲染与 planner 结果键

| 符号 | 用途 | 调用处 |
| --- | --- | --- |
| `render_template()` | 一次替换 `{{key}}`，不再解释传入文本中的占位符 | `core/entries.py` 等 |
| `apply_overrides()` | 从 schema 的 `prompt_*` 字段重建覆盖表 | `core/plugin_host.py` |
| `get_prompt()` | 取生效的提示词（覆盖值优先，否则读 `prompts/zh-CN/` 下的模板） | `main.py` 与各提示词消费模块 |
| `is_overridden()` | 该提示词是否有非空用户覆盖 | `core/settings.py` 等 |

### `utils/persist.py` — conversation 数据表读写

写入侧是 `core/entries.py::prepare_entry()`，定位侧是 `fill_content()`。两者共用
消息 id 块的形态。`_anchor_of()` 只按用户消息尾部标记定位；`entry_blocks()` 与 `build_history_message()` 为 Planner 单独渲染前缀与短编号，不修改落库内容。

| 符号 | 用途 | 调用处 |
| --- | --- | --- |
| `load_history()` / `text_history()` | 读取活动历史，去除图片块并保留占位或描述 | `core/history_compressor.py`、`core/handover.py` 等 |
| `save_entries()` | 批量追加消息，返回写入的会话 ID | `ChatRuntime._save()` |
| `replace_history()` | 核对会话与原历史前缀，仅替换已读部分，保留并返回并发追加的尾部 | `core/history_compressor.py::maintain_history()` |
| `fill_content()` | 按会话和独立消息编号定位，向正文补写尚未出现的图片描述 | `event/receive.py::_fill_image_blocks()` |
| `append_sent_image_blocks()` | 将已发送图片的文字描述或占位补到 assistant 消息 | `event/reply.py::_writer_of_sent_images()` |
| `context_summary_text()` | 读取插件持久化的上下文摘要 | `core/history_compressor.py` 等 |
| `image_content_blocks()` | 按核心组装流程为批内未识别图片生成临时图片块 | `core/handover.py::inject()` |
| `_open()` / `_decode()` / `_mutate()` | 与主会话共用会话锁，按事件版本写回。版本冲突时重读并重新校验前缀；会话切换、重置或原文编辑时拒绝旧摘要 | 内部 |

### `utils/forward.py` — 合并转发的展开

| 符号 | 用途 | 调用处 |
| --- | --- | --- |
| `expand_forward_components()` | 展开消息链里的合并转发，正文写回链与消息字符串 | `event/receive.py::prepare_incoming()` |
| `forward_content_of()` | 按 `msg_id` + `path` 取转发内容，供 `view_forward_message` 工具 | `src/maisaka/builtin_tool/view_forward_message.py` |
| `_expand_nodes_text()` / `_join_node_lines()` / `_node_marker()` | 把 `Node`/`Nodes` 展开成上游【合并转发消息】形态 | 内部 |
| `_fetch_forward_texts()` / `_parse_forward_payload()` | 拉取并解析 `get_forward_msg` 返回 | 内部 |
| `_browser_lines()` / `_nested_of()` / `_resolve_path()` | 浏览器的分层展开与嵌套定位 | 内部 |
| `_replace_chain()` / `_component_to_text()` / `_segment_to_text()` | 消息链就地替换与文本化 | 内部 |

### `utils/planner_trace.py` — planner 工具循环记录落盘

| 符号 | 用途 | 调用处 |
| --- | --- | --- |
| `PlannerTraceStore.begin_trace()` | 为一次决策建档，复制起始工具列表 | `src/maisaka/reasoning_engine.py` |
| `PlannerTraceStore.write_trace()` | 原子更新请求、响应和工具执行结果 | `src/maisaka/reasoning_engine.py` |
| `build_trace_summary()` | 读取时汇总动作与回复指导状态，动作补全只计一次 | `PlannerTraceStore.list_traces()`、`PlannerTraceStore.read_trace()` |
| `PlannerTraceStore.list_traces()` | 按时间倒序列出摘要，可限定会话。`sessions_only=True` 时按最近一次推理倒序返回各会话的 `session_id`、`timestamp`、`timestamp_unix` 和保留记录数 `count` | `PageApi.list_planner_traces()` |
| `PlannerTraceStore.read_trace()` | 按 `trace_id` 读取完整记录并附加摘要 | `PageApi.get_planner_trace()` |
| `_filename()` / `_json_default()` | 按时间命名、把对象展开成纯 JSON | 内部 |

### `utils/schema.py` — `_conf_schema.json` 的读取与展开

| 符号 | 用途 | 调用处 |
| --- | --- | --- |
| `load_schema()` | 读取插件 schema（按 mtime 缓存） | 内部 |
| `field_specs()` | `webui_config` 分组的字段定义（设置页渲染） | `core/settings.py` |
| `root_field_specs()` | schema 顶层字段定义（三个模型选择） | `core/settings.py` |
| `prompt_defaults()` | 加载内置文本，将 `FORMAT_PROMPTS` 中的上游格式字段转换为设置页的 `{{key}}`，保留已有配置键和 JSON 示例 | `core/settings.py`、`utils/context.py` |
| `_flatten()` | 展开嵌套 object 成点分路径 | 内部 |

---
