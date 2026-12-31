# AstrBot 消息运行链与配置审计

本文是消息链参考，不是内核源码移植的验收标准。开发路线、移植前基线和 D 编号归档见[主文档](README.md)。

## 配置项审计

配置项审计的做法：展开 `_conf_schema.json` 的叶子键，逐个在 `src/`（不含
`src/config/` 的映射层）搜同名标识符；未命中的再看 `src/config/config.py` 里映射
到哪个字段、该字段是否被引用。原审计的已知误报见文末附录，不能把移植前的消费方统计当作当前覆盖率。

当前 `webui_config.items` 的 201 项均匹配设置页分组规则。新增的 `memory_person_fact_writeback_enabled` 位于「记忆整理」，映射到 `a_memorix.integration.person_fact_writeback_enabled`，由收发事件及写回服务读取。顶层三个模型选择由 AstrBot 原生配置页展示。见 P30、P32。
基础页复用聊天和记忆的 6 项常用设置，修改清单按原配置键去重。
设置说明统一取自 `_conf_schema.json` 的 `hint`，在控件、手机编辑页和搜索结果中显示。175 项普通设置（含 53 个开关）和 26 项提示词均有说明。别名、备用风格、标题开关和移动端文本行使用专用布局，更新组件时需同时检查。
表达和黑话列表按实际会话归属筛选，名称、分页与管理页验证见 D91、D93。

## 当前运行链

1. `main.py` 的消息钩子接收 AstrBot 事件并交给 `ChatRuntime.register_message()`。
2. `ChatRuntime` 按会话收集消息。决策期间的缓存先等防抖收齐，随后并入工具循环、回复上下文或下一轮判断；取走后重置窗口。回复交接后，新消息用自己的事件开下一批，防抖与上轮发送同时计时。上轮 AstrBot 事件任务结束后才可再次判断，取消、异常或无输出也会解锁。
3. `ChatRuntime.dispatch()` 先判静默（频率为 0 / 私聊暂停）——命中即按到达顺序落库、不进入判断，对齐 `_handle_silent_turn()`。
4. `Decider.decide()` 调用当前场景创建的 `MessageTurnScheduler.schedule_message_turn()`。群聊按强制触发、空闲退避、动态门控的顺序判断；私聊不走群聊退避和门控。
5. 放行后进入 `Decider._run_planner_loop()`；每轮请求前重判静默，频率中途归零则本轮转静默接收。并入新消息后，按当轮模式和人格重新渲染系统提示词，真实 `@` 同步更新本会话的平台昵称和群名片。
6. 轻量私聊跳过自动参考并使用专属被动提示，工具收窄见 H11；普通模式下 `_build_planner_injected_user_messages()` 先按会话权限生成自动参考，工具往返复用；快速反应合并后刷新批次。正文阶段按选中消息取发送者、内容和组件，不修改 leader 的权限身份。
7. `reply` 交给 AstrBot 生成和发送正文。主动、被动、轻量与发送后续判均只交接本次决策实际执行的工具结果；与回复指导分开，用 `_no_save` 临时块传递，详见 [P33](upstream-differences.md)。独立 `wait` 未填秒数即结束，填 0 立即再判，正数可超时或被消息唤醒。发送后调度另见下表及 [H10](upstream-differences.md)。

上游调度器（`turn_trigger/scheduler.py` + `scenes/*/scheduling.py`）的判定流水线在插件里分散在同一条事件链上，逐点对应：

| 上游判定（`MessageTurnScheduler._evaluate()`） | 插件位置 |
| --- | --- |
| 消息防抖未收齐 → `delay` | `ChatRuntime._wait_for_message_quiet_period()`，新消息重算截止时刻；配置热更新保留原窗口，关闭防抖时唤醒等待 |
| `wait` 中收到消息 → 按概率续接或保留缓存 | `wait_for_wake()` 收齐群聊防抖窗口后由 `_resume_wait_on_message()` 按 `p = 0.16t²+0.08t` 抽一次。未命中时保留缓存、结束当前窗口，不重置原定时器。私聊直接唤醒 |
| `wait` 中变静默 → `_enter_stop_state()` | `register_message()` 只通知有新输入；`wait_for_wake()` 在批次就绪时检查静默，静默时不抽签，下一轮静默接收 |
| 频率静默 → 触发但不进 Planner | `dispatch()` 的静默分支 |
| 强制触发（@/提及）→ 绕过退避和门控 | `GroupTurnScheduler._evaluate_scene()` 按配置判断，调用 `DynamicReplyTurnGate.record_forced_turn()` 记账 |
| 空闲退避 → `delay` | `IdleBackoffController.get_delay_seconds()`，调度器异步等待超时或新消息唤醒 |
| 场景门控（群聊动态阈值 / 私聊直放） | `DynamicReplyTurnGate.evaluate()`，私聊与强制触发绕过 |

AstrBot 适配边界位于 `astrbot_compat/`：事件 entry、Provider、宿主工具、conversation 读写与回复交接。插件自己的记忆、学习、表情、图片处理和页面能力保留在各自模块。

## 消息与学习能力对照

| 上游 v1.4.5 能力 | 插件位置 | 说明 |
| --- | --- | --- |
| Logistic 概率估计与动态阈值 | `src/maisaka/turn_trigger/reply_likelihood.py`、`src/maisaka/turn_trigger/gates.py` | 使用 AstrBot entry、会话状态和历史特征；保留强制回合预估及实际回复反馈。 |
| 空闲退避 | `src/maisaka/turn_trigger/idle_backoff.py`、`src/maisaka/scenes/group/scheduling.py` | 指数秒级退避、连续空闲计数、积压绕过、非空闲结束清零；等待可被新消息打断并重算剩余时间。 |
| Planner 动作补全 | `src/maisaka/chat_loop_service.py`、`src/maisaka/planner_action_judge.py` | 主动模式非空正文且无工具调用、同时声明 `reply` 和 `wait` 时，从本轮选中历史和已接入消息取最近五条真实聊天分类，不重读会话。快速反应模式下，`await_task_with_interrupt()` 取消包含动作判断在内的整次请求任务；动作复用工具执行循环，记录模型、耗时及用量。 |
| 滚动上下文摘要 | `src/maisaka/context/compaction.py` | 复用成功的 Planner 请求前缀；`message_text_for_compaction()` 只编码未覆盖的消息、引用、工具参数与执行结果，不按字符截断。没有快照时只选取近期窗口，不提交裁切。五类状态只接受字符串数组；拒绝带工具调用的模型输出，追加纠正指令重试一次。生成仍失败时保留上份摘要并裁切本批旧原文。提交成功后清除快照。 |
| 戳一戳 | `astrbot_compat/event/message_adapter.py::component_text()` | 读 `Poke.target_id()` 标出戳的对象：戳机器人自己渲染成 `[戳一戳 你]`，其余为 `[戳一戳 <QQ号>]`，无对象时退回 `[戳一戳]`。给不出昵称是宿主载荷边界，见 [P26](upstream-differences.md)。 |
| 已发送图片的后台识图 | `astrbot_compat/event/reply.py::_writer_of_sent_images()` | 对齐上游 `runtime.py::_schedule_sent_image_recognition()`：把发出消息链里的图片（表情包为主）登记进 `images` 表并后台构建描述（`wait_for_build=False`），同一张图再出现时不必重复调 VLM。主链由 `on_after_message_sent` 触发，宿主尾部组件和独立发送成功的附件由 `on_split_reply_sent` 触发。写入 assistant 历史时逐张保留占位与可用的描述。 |
| 静默与观望 | `src/maisaka/runtime.py::dispatch()` | 按到达顺序追加，落库后维护宿主窗口。静默不调用模型，观望和回复复用 Planner 摘要。写入冲突时不推进位点。 |
| 发送后续判 | `ChatRuntime.schedule_followup()`、`continue_after_reply()` | Agent 正常结束和正文发送确认都到达后启动，按会话锁等待提交；`continue` 立即、`wait` 按指定秒数，默认无秒数结束。续判沿用原 `logical_turn_id`，新消息取消旧任务并开启新轮次。 |
| 固定内部轮次上限 | `src/maisaka/runtime.py` | v1.4.5 的 16 轮上限。 |
| 轮次之间并入新消息 | `src/maisaka/reasoning_engine.py` | 对齐 `_ingest_pending_messages()`：每轮请求前取走待处理 entry，按 `message_id` 去重后并入上下文与落库批次。 |
| Planner 快速反应打断 | `src/maisaka/reasoning_engine.py` | `PlannerInterruptController` 只绑定一次群聊流式请求，重试前解绑。`src/llm_models/model_client/adapter_base.py::await_task_with_interrupt()` 在中断或外层取消时回收子任务；中断片段只作为文本带入重试，不执行半截工具调用，也不充当真实聊天消息。与上游相同，被打断的请求不计入 16 轮；无新消息可接入时结束本轮。 |
| 定时等待结束后续思 | `src/maisaka/reasoning_engine.py`、`prompts/zh-CN/instructions/planner_wait_completed.prompt` | 独立 `wait` 到期或被唤醒时，先收齐防抖窗口内的消息，再消费等待状态，按 `planner_wait_completed` 生成与原调用 ID 配对的工具回执；新消息排在回执之后。独立等待与回复后等待共用 `_enter_counted_wait_state()`，均绑定原工具调用和逻辑轮次。回复成功回执不重复写入，等待完成提示单独作为续判上下文。不带秒数结束本轮。 |
| 冷启动恢复 | `ChatRuntime`、`astrbot_compat/core/history_compressor.py` | 对齐 `runtime._restore_recent_context_from_db()`：未满窗首次构造时取最近 `ceil(max_context_size × 0.5)` 条真实收发消息，后续只按位点累计。历史摘要单独读取；插件保留 0 不截断语义。 |
| 消息前缀与短编号 | `src/maisaka/context/planner_messages.py`、`message_id_alias.py`、`astrbot_compat/core/entries.py` | 新消息从 `SessionMessage` 取时间、昵称、群名片与引用。历史从独立编号块和身份块恢复，缺逐条时间时不补造时间。模型看到的长编号为稳定短别名，工具和补充器按本轮可见消息还原，宿主落库与实际发送始终用原编号。 |
| 上下文选窗与裁切 | `src/maisaka/chat_loop_service.py`、`astrbot_compat/core/history_compressor.py` | 保留上游选窗系数、保留下限和整轮工具配对。插件以历史聊天和已完成工具消息总数触发压缩；聊天保留 `max(5, floor(窗口 × 0.2))` 条，工具从最新触发消息开始整组保留，最多同等条数且不让保留工具使历史再次满窗。共享快照提交后冷启动位点归零。 |
| 黑话挖掘与三段式推断 | `src/learners/jargon_learner.py`、`src/learners/jargon_miner.py` | 黑话缓冲只计入真实用户的顶层文字，排除黑话参考，按 `<message id="…" user="…">` 编号。候选校验原文与来源行，不按长度或条数截断。推断在 4、8、25、100 次触发；模型输出无效不推进次数，明确 `no_info` 则等待下一档。最多并发三个推断，学习批次等待全部完成，按会话、词、旧释义和证据缓存 50 条结果。见 P7、P9。 |
| 黑话注入 | `src/maisaka/jargon_context_matcher.py::build_jargon_reference_message()` | 与动作判断共用 `project_chat_messages()`，按消息编号去重，只匹配真实用户正文。注入前保留 `ReferenceMessage.jargon_entries`，宿主请求使用 `<jargon>` 文本。已有系统参考中的词条在排序截取后排除。只对命中词条按本会话 `features.db.high_frequency_terms` 加权，词频每会话最多保留 1000 项，按存储实例和会话缓存 60 秒。候选缓存与注入共享范围分离，见 P6、P10。 |
| 黑话人工固定 | `src/storage/store.py::upsert_jargon()`、`views/settings/page-jargon.js` | 对齐上游 `created_by=MANUAL`：固定时一并置 `is_jargon=true`，之后 AI 不再改写释义、不再涨出现次数、不再推断；面板提供固定 / 取消固定，无释义时不可固定。`is_jargon` 按上游建成可空列（`NULL` = 尚未判定），列表按上游 `/list` 的 `jargon_status` 分档、统计对齐 `/stats` 六项，页面页签为 总数量 / 已确认黑话 / 无黑话 / 手动黑话 / 推断完成。管理员可单独将词条设为全局共享，见 P10。 |
| 表达学习 | `src/learners/expression_learner.py`、`src/learners/expression_utils.py`、`src/common/llm_json.py` | 请求和来源校验使用同一份顶层文字副本，保留 SELF 语境和原始行号。`_filter_expressions()` 按真实来源行、黑名单和机器人身份过滤，`_check_expression_before_upsert()` 逐条审核。最近 2000 条 AI 自检与人工恢复事件存于 `expression_reviews`。复用上游列表/快速审核和日志恢复组件，恢复按原会话、情境与风格定位。 见 P13。 |
| 表达注入 | `astrbot_compat/event/reply.py::_pick_expressions()` | 精细档默认关闭。启用后按文本缓存向量，学习模型仅从当前会话的候选编号中选择，不生成正文。见 P14。 |
| 模型 JSON 解析 | `src/common/llm_json.py` | 对齐上游同路径模块：`normalize_llm_json()` 剥完整代码围栏、`parse_llm_json(repair=True)` 启用 `json_repair`，`validate_llm_json()` 校验摘要和回复编排；`builtin_tool/reply.py` 与表达 / 黑话学习共用此实现。 |
| AstrBot 侧工具接入 | `astrbot_compat/core/astrbot_tools.py` | 对齐上游「非内置工具进 deferred、`tool_search` 唯一发现入口」：工具池 = 注册表（插件工具、MCP 工具）+ 按会话 `computer_use_runtime` 装配的执行与文件类工具（shell / python / 文件读写 / grep / shell_session），后者取自宿主 `FunctionToolExecutor._get_runtime_computer_tools()`，执行走 `call(AgentContextWrapper, **args)` 与核心 `_execute_local()` 同路径。排除 `send_message_to_user`（避免抢发言）及本插件注册的 `search_memory` 和 `get_person_profile`（内置工具已覆盖）。精确名称加 1000 分，仍按 `limit` 返回其他相关工具。`_build_action_tool_definitions` 每轮重新取工具池，`runtime.py` 按当前窗口内成对的发现记录恢复执行表，同一轮的搜索调用只消费一条回执。当前可用声明（含按需加载工具）用于过滤工具顶层参数，执行、推理记录和回放使用同一份过滤结果。`tool_search_tail_loading` 与上游一样默认关闭，回执只列名称和发现状态，下一轮把命中定义加入顶层声明并从目录移除；开启时定义只附在 JSON 回执中，搜索不改变顶层声明与目录。目录作为当次临时 `user` 消息注入，不进入系统提示和历史。宿主工具描述为英文，`specs_of()` 追加中文关键词供中文检索。见 P35、P38。 |
| 表情包登记、打标与发送 | `src/emoji_system/emoji_manager.py`、`semantic_match.py`、`emoji_cache_cleanup.py` | `ensure_emoji_saved()` 按哈希加锁缓存并在后台打标。启动时先检查文件，清理缺文件的注册记录并保留未注册描述缓存，再回填已注册表情的标签和向量；维护任务默认每 10 分钟检查一次，开启自动注册且有空位或允许替换时扫描 `emojis/`，每轮至多尝试注册一张。`EmojiTags` 校验后由 `semantic_match.py` 建立向量索引。`replace_an_emoji_by_llm()` 满额替换提示词使用 `prompt_emoji_replace_prompt`。独立维护表保存 `vlm_processed`、`is_banned`，禁用时同时取消注册。缓存清理独立运行，默认每 6 小时检查一次，只删除缓存目录内未受注册记录保护的图片。实际发送成功后调用 `update_emoji_usage_by_hash()`。见 P15、P16。 |
| Gemini 回复兼容 | `main.py::on_llm_response()`、`src/chat/replyer/gemini_output.py` | 默认关闭。启用后在宿主写入历史前解析 MaiBot 的完整助手回复，裁切文本时保留其他组件，不处理工具调用和流式片段。无法提取正文时清空本次回复。见 P40。 |
| 回复分段与打字时间 | `src/chat/utils/utils.py`、`src/chat/utils/llm_sentence_splitter.py`、`astrbot_compat/event/reply.py` | 规则模式按 `features_remove_bracket_content` 清理括号，支持颜文字保护。模型模式校验分段并映射回原文，合并时恢复分隔符。补发等待按 `features_typing_speed` 倍率计算，0 时用固定间隔。见 P39。 |
| 错别字生成与纠正 | `src/plugins/built_in/chinese_typo/typo_generator.py`、`dictionary_typo.py`、`main.py::on_typo_decorating_result` | 对齐 `chinese_typo` 内置插件两模式：规则模式逐字按 `error_rate*0.7**(len-1)` 抽签、字频 `exp(-3*diff/max_freq_diff)`、候选降序取 5，纠正建议优先整词错误；词库模式按整次回复抽签，合并各段计算引文和代码块保护范围，再按词边界和相邻字筛选，最多替换一处；词表资源与上游逐字节一致。纠错概率模型与词库纠正率差异见 `upstream-differences.md` P18–P19。 |
| 学习名单与黑名单 | `src/common/utils/utils_learning.py` | 对齐 `LearningItem` + `ChatConfigUtils.find_learning_config_item()`：`platform` 与 `item_id` 分别把 `*` 视为留空，两者都为空才是全局默认；命中顺序为「指定会话（平台+尾号，平台空则任意平台）> 平台默认 > 全局默认（先取类型一致，否则第一条）」，命中前者不看后者。学习黑名单对齐 `LearningBlacklistUser`，按「平台 + 用户 ID」精确匹配、与具体会话无关。文本录入形态差异见 `upstream-differences.md` P20。 |
| 多模态图片限制 | `src/maisaka/visual/message_limiter.py`、`chat_history_refresher.py` | 当前批次和中途并入的未识别图只交给支持图片的 Planner，不写入会话、摘要快照或 Planner 调试记录。原生 Item 按图片片段计数，视觉请求按 `image_url` 与 `<image_content>` 计数；纯文本 Planner 不裁描述。只裁本次请求，保留旧图占位和引用结构；回填时不把引用中的图片当作正文图片。 |
| 图片识别 | `src/chat/message_receive/image_processor.py`、`image_receive_compressor.py`、`src/common/utils/utils_image.py`、`src/chat/image_system/image_manager.py` | `process_received_images_in_message()` 按视觉配置压缩或丢弃过大图片。压缩图由 AstrBot 分配缓存路径，识图与回复模型按相同的字节和哈希处理，原消息链保留给 `attach_pic`。按消息和哈希绑定在 Planner 读历史时补描述，不重写宿主对话。`periodic_image_cache_cleanup()` 分别读取图片文件与无文件识别记录的保留期。见 P21。 |
| `reply`、`schedule` 工具协议 | `src/maisaka/builtin_tool/`、`astrbot_compat/core/planner_tools.py` | 使用上游 `ToolSpec`、`ToolInvocation` 和 `ToolExecutionResult` 经内置 Provider 调用。群聊按场景开放 `attach_at`；`reply` 成功表示已交接意向，发送完成后才续判。轻量私聊日程由宿主 `future_task` 执行，不提供完成记录。 |
| `reply` 的附件参数 | `src/maisaka/builtin_tool/context.py`、`src/maisaka/context/image_attachment.py`、`astrbot_compat/core/handover.py` | `BuiltinToolRuntimeContext` 统一解析附件。支持当前批次、可见历史用户消息及当轮工具图片。历史提及依赖身份块，图片依赖原哈希和实际文件，普通图片逐张独立发送，最后单发表情；允许引用未注册的上下文表情，发送调用成功后才计入已有表情记录。见 P4、P22。 |
| 记忆管理 | `views/settings/page-memory.js`、`astrbot_compat/core/page_api.py`、`src/A_memorix/core/storage/metadata_store.py` | 按会话查阅段落、情节、图谱、时间线、来源和画像。综合搜索覆盖段落、实体、关系和情节。图谱只显示同会话中仍有效的支撑段落。可用数据范围见 P28。 |
| Planner 决策记录 | `views/settings/page-planner-traces.js`、`astrbot_compat/utils/planner_trace.py`、`src/maisaka/reasoning_engine.py` | 一次决策关联 AstrBot 请求与发送详情，可回看，不重放工具或模型。 见 P29。 |

## 策略差异（行为等价，实现手段不同）

| 上游 v1.4.5 实现 | 插件对应做法 |
| --- | --- |
| `runtime.py` 队列式运行时：内部循环 + `message`/`timeout`/`proactive` 触发队列 + 周期状态机 | 由 AstrBot 消息协程 + `ChatRuntime` 承担同等职责：防抖与批次在 `register_message()`，串行由 `_deciding` 和 `_reply_finished` 协调，等待在 `wait_for_wake()`，`timeout` 触发由「等待到期后继续进入 Planner」复现。可观察行为一致：何时开始思考、等多久、何时再判。 |
| `chat_loop_service.py` 的请求快照（`PlannerRequestSnapshot`）与通用请求组装 | `ChatRuntime` 按会话保留最近一次成功请求的 Provider、系统提示、文本上下文和工具声明。`history_compressor.py` 复核 conversation ID、历史前缀和 Provider 后映射覆盖对象。摘要请求把拆出的 `prompt` 补回原位，不强制调工具，不携带图片二进制。 |
| `reply_supplement.py` 的并行富文本编排（模型输出结构化编排 JSON） | 保留 `ReplySupplementPlan` 的节点和单正文校验。提及、原图、工具媒体与表情只读请求时快照，重试原因作为单独的用户消息追加。AstrBot 交接要先确定目标，所以补充器先完成，宿主再生成正文。群聊按开关允许正文前后 @，引用遵守频率，图片、表情按编排顺序在正文后逐张发送。不支持前置图片、前置表情和上游插件扩展参数。 |
| `context/messages.py` 的 typed 消息类层次 | 宿主 conversation 使用 AstrBot `Message` 字典；压缩时由 `astrbot_compat/adapters/compaction.py` 投影为上游 `SessionBackedMessage`、`ModelOutputContextMessage`、`ToolResultMessage` 等。缺失的时间或执行状态不补造。 |
| `context/history.py` 的工具配对清理 | `normalize_tool_call_result_pairs()` 在同一条 `assistant` 的多次调用内按声明顺序补齐回执，清掉孤立、重复回执和未回答的调用。不同轮次复用编号时不跨轮取结果。 |
| `memory/heuristic_injector.py` 的启发式召回 | 基于宿主真实收发消息和未提交批次组装窗口，按消息编号去重。初选 `min(20, 4 × limit)`，按来源、参与人和哈希筛选。缓存默认 300 秒，0 关闭；缓存命中后重新检查当前参与人。人物画像与聊天印象共用本轮消息视图。正文另作普通检索并排除已注入的命中。见 P27。 |
| `planner_action_judge.py` 的模型档位与 Focus 路由 | 判定口径一致（10s 超时、严格校验 JSON、`reply` 补 `chat_anlyze`）。判断器按 `reply` 与 `wait` 的 `session_id` 枚举交集校验路由。插件仍只声明当前会话工具，不开启 Focus；独立判断与工具结果整理均使用配置的 Planner Provider。 |
| 引用完全按概率抽签（`quote/rules.py::decide_quote()`） | 已指定引用目标且频率不是 `never` 时，决策期间收到缓存消息可触发必引。`features_cache_forced_quote` 默认开启，关闭后按公式抽签，见 P2。 |
| 重复回复同一目标的消息提醒从聊天历史反查（`_find_recent_reply_to_target()`） | 上游从 `guided_reply` 消息的 `raw_message` 里提取引用目标；AstrBot 的模型消息不含发送阶段插入的引用组件。插件在发送成功后给那条 assistant 发言补一个 `<Quoted Message>` 块（块内用 `消息id：` 标出被引用消息），反查时扫历史、按上游同样的倒序遍历取最近一次正文。范围由核心的历史决定，与上游 `_chat_history` 一致地不另行淘汰。 |
| 回复侧 system prompt 只有人设、会话注意事项与注意力漂移 | `behavior_style` 只进 Planner（`reasoning_engine._build_chat_system_prompt()`），回复侧不重复注入，与上游 `maisaka_replyer.prompt` 不含 `{behavior_style}` 一致。 |

## 不移植的上游实现

桌宠日程后端、上游子任务运行时、Focus 多会话路由、CLI 与监控服务不随插件运行。轻量私聊的 `schedule` 由宿主单次任务承载，历史识图和限图由插件实现。详见[差异台账](upstream-differences.md)第三节。

## 附录：配置审计的 6 个已知误报

| 配置项 | 实际读取位置 |
| --- | --- |
| `features_behavior_style` | `src/config/personality_service.py:31`，`self.config.get("features_behavior_style")` |
| `features_reply_style` | 同上 `:34` |
| `features_multiple_reply_style` | 同上 `:37` |
| `features_multiple_probability` | 同上 `:44` |
| `features_expression_learning_list` | `src/common/utils/utils_learning.py:54`，按 `features_{group}_learning_list` 拼接键名 |
| `features_jargon_learning_list` | 同上 |

## 约束

- 不用 v1.4.6+ 的纯概率查看门控替代 v1.4.5 的 Logistic 动态阈值。
- `astrbot_compat/core/history_compressor.py` 在宿主锁内取快照，锁外生成摘要，再校验会话 ID、版本与历史。按 `origin=plugin` 写入摘要和近期消息，交由宿主清理已失效的插件快照。
- 新增上游模块时，先确认其服务依赖，再把宿主差异放入 adapter；没有调用点的复制模块不作为已移植功能。
- 新增配置项必须同时有读取点，否则不进 schema。
