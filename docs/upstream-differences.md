# 上下游差异台账

比较基准为 MaiBot 1.4.5（`478f671e`）。H 记录宿主接入和运行边界，P 记录插件策略及仍需说明的适配。编号保留，不代表待办顺序。另见[12 个目录的同路径文件复核](source-size-review.md)。旧 D 编号见[主文档](README.md)所列 `81a7733` 快照。

## 一、宿主接入与运行边界

区分宿主提供的能力与插件在此基础上采取的做法。运行流程见[消息运行链](maisaka-parity.md)。

| 编号 | 差异 | 上游做法 | 插件做法 | 行为影响 |
| --- | --- | --- | --- | --- |
| H1 | 发言的引用目标 | `raw_message` 保留 `Reply` 组件，`_find_recent_reply_to_target()` 从组件反查 | 宿主保存模型消息，不会自动保存发送阶段插入的引用。`persist.mark_sent_reply_quote()` 在最近一条 assistant 消息中补写 `<Quoted Message>` 和目标 `消息id：` | 写入成功后可跨重启反查，范围限于尚未移出历史的消息 |
| H2 | 历史格式与改写 | 自持 `_chat_history` | 通过 `conversation_manager` 读取和整段写回，支持追加、补写及摘要替换。`_ensure_message_to_dicts()` 会透传一般字典字段 | 不在传给模型的消息上存插件私有字段。引用用文本块，图片绑定另存，见 H1、P36 |
| H3 | 回复正文 | 上游 `Replyer` 生成并发送 | 插件交接指导与选中对象，宿主生成正文，插件装饰消息链 | 支持提及、图片与表情，不重建 Replyer 或语音生成，见 P22 |
| H4 | 引用补写时机 | 发送后直接写入运行时历史 | 核心在 turn 结束时提交回复，`persist._mutate()` 等会话锁释放后再读改写 | 发送与补写不是同一事务；补写不另建一条 assistant 消息，见 H6 |
| H5 | 历史多模态块 | `SessionBackedMessage` 保留 `MessageSequence` | `astrbot_compat/core/entries.py::_normalise_content()` 把历史 `image_url`、`audio_url` 转为 `[图片]`、`[音频]` | Planner 可按图片绑定补充描述，不从历史重发原始媒体，见 P21 |
| H6 | 会话写入互斥 | 上游自持历史 | `_mutate()` 与宿主共用 `session_lock_manager`，摘要生成在锁外，提交前校验会话和历史前缀，使用重读时的版本提交 | 宿主消息提交后与 Planner 共用同一份滚动摘要和近期原文。静默不请求摘要模型；保留同时追加的消息。会话切换、重置或原文改写时，后台放弃旧摘要，Planner 按新历史重新选窗 |
| H7 | 清空会话 | `/clear` 逐出运行时并设置历史清理点 | AstrBot 内置 `/reset` 停止当前会话的其他活动事件，默认 Agent 清空会话历史，不直接重置 `ChatRuntime`。`trim_history()` 按前缀长度和消息 ID 锚点检查旧位点 | 下次读历史时废弃失效位点，按仍可见的用户消息保留工具链；不等于重建整个运行时 |
| H8 | 工具历史与冷启动 | 上游运行时保留工具链，工具不计入裁切阈值，启动仅从消息表恢复半窗真实消息 | 未满窗首次恢复半窗；按用户消息 ID 在 `ChatRuntime` 保留工具链，已完成的调用消息和回执与宿主工具消息一起计入共享窗口。长链可整组进入摘要而保留触发它的聊天原文。推理记录独立落盘；旧 SQLite 工具行不读取、不迁移 | 保留宿主中的滚动摘要与图片绑定，不将宿主 Agent 工具链当作 Planner 历史；窗口设为 0 时不截断真实消息 |
| H9 | Dashboard 嵌入宿主 | 上游使用独立路由、服务和浏览器存储 | 插件在 AstrBot 沙箱内通过桥接调用 `PageApi`，配置手动保存，钉固只在当前页面实例生效 | 不提供独立服务的公共设置、学习资源上传及推理重放。表情包按插件的注册状态和文件存在性筛选 |
| H10 | 回复后续判 | 上游在自己的聊天循环中直接继续或等待 | 当前回复结束同批工具执行，后续调用保留原编号并补齐未执行回执，不交给正文模型。宿主确认发送且 Agent 正常完成后，另开 Planner 轮次，需要发言才通过 `context.agent.run_turn()` 提交 | 不重放同批剩余工具。新消息走正常入站并取消旧任务；没有主动发送能力或发送回调不续判，详见[验收记录](final-alignment.md) |
| H11 | 轻量私聊 | `src/maisaka/lightweight.py`、`maisaka_chat_lightweight.prompt`，桌宠日程走 `ScheduleService` | 仅匹配的私聊启用。按 AstrBot 标识匹配用户、平台或星号。正文仍由宿主生成，补充器在正文前运行，见 P22 | 宿主允许工具、主动发送与定时任务时才提供 `schedule`。仅管理当前会话和创建者的单次日程，完成或取消即移除，见 P37 |
| H12 | 记忆后台巡检 | 周期执行真实嵌入探测；跳过已有待刷新任务的人物，对其余活跃人物强制刷新 | `background_task_service.py` 保留周期检查，仅在启动、降级、指纹待确认或配置与已启用向量库不一致时探测。人物巡检复用有效快照，成功后只移除本次检查的活动标记 | 新证据刷新队列、手动强制刷新与向量补齐独立运行，不因空闲巡检暂停 |
| H13 | 图片记忆写回 | 持久化写回日志，失败时按消息 ID 重取组件 | 宿主没有原图历史。`image_writeback.sqlite3` 在同一事务保存任务和原图，成功后删除组件，保留任务键去重。 | 自动退避重试，重启恢复。记忆维护页可重试或清除失败任务。仅对成功暂存的原图有效。 |
| H14 | 引用、转发与画像 | 递归展开引用与转发，画像回查 `PersonInfo` | `pending.sqlite3` 分开保存平台类型、会话 ID 和精简组件。优先查同窗引用；允许回查时用平台、会话和消息 ID 查询原文，未命中才用平台附带正文。引用不重复展开更早引用，转发最多 5 层。`MaiBot.db` 的 `person_info` 按平台实例和用户 ID 绑定，以 JSON 数组保存键，按群保存名片。 | 不按昵称合并人物，不跨会话回查引用；不凭空恢复宿主未提供的正文和群名片。 |
| H15 | 入站表情 | 表情组件可携带图片及语义描述 | 优先取 `Face` 名称或平台原始段描述，其次显示表情 ID。真实表情图片可使用表情库标签。 | 平台 ID 不参与图片哈希匹配；未判定为表情的普通图片走原识图流程。 |
| H16 | 接收与聊天流 | `ChatBot`、`SessionMessage`、`ChatManager` 处理消息、注册聊天流 | `message_process` 从宿主事件取得平台时间和实际到达时间，复用 `unified_msg_origin`。`chat_sessions` 保存会话身份、名称与活跃时间，按实例加载和回收；宿主别名优先。 | 不另算路由 ID。`receive_message` 在对应聊天流迁移期间等待。接收前后 Hook 可中止或改写插件消息副本。宿主命令、适配器启停、会话重置仍由 AstrBot 执行；命令前后 Hook 只作用于本实例显式注册的命令。 |
| H17 | 原文与回执 | `mai_messages` 保存消息序列，适配器上报最终 ID | `memory_store_messages` 默认关闭，独立于长期记忆与自动摘要。开启后按记忆名单保存普通入站组件、正文和有成功平台 ID 的出站文字，按平台、会话、消息 ID 去重。 | 不回填历史，不存媒体二进制；启用记忆过滤时不从旧原文解析引用。首段由宿主发送，`UniversalMessageSender` 处理补发、引用、等待和失败短路。首段和补发通过 `echo_message_process` 关联本次唯一成功回执；不启动独立 WebUI 广播、maim_message 或 API Server。 |
| H18 | 记忆生命周期 | 独立配置文件、异步启动与启动期 JSONL 写队列 | AstrBot 管理配置。请求等待内核就绪，热更新在入口锁内排空旧请求；初始化期间配置变化就关闭过期实例，禁用时写入不计成功。 | 聊天摘要和图片由各自的 SQLite 队列恢复，不另建通用重放队列。模型变更须在排空前通知向量重建任务。 |
| H19 | 图片文件归属 | 自建图片目录，登记和清理时可操作磁盘文件 | `image_manager.py` 通过 `ensure_image_saved()` 登记宿主文件，`_get_image_record()` 查询记录，`get_image_description()` 调度识图，`await_description()` 等待结果。 | 不创建独立图片副本，不移植会删除宿主共享文件的 `delete_image()` 或无效描述清理流程。 |
| H20 | 记忆模型路由 | 任务配置与独立模型客户端 | 文本任务默认使用学习模型或规划模型，单模型选择器按 AstrBot 文本 Provider ID 固定本次调用。嵌入使用宿主同模型、同维度的候选集合。 | 嵌入请求只向宿主传文本，维度参数由宿主模型页控制；内核负责校验结果及隔离缓存。 |
| H21 | 记忆初始化 | 生产入口由 `SDKMemoryKernel` 调用 `MemoryRuntimeLifecycleService`；旧 `lifecycle_orchestrator.py` 仅供 `A_memorix/scripts/runtime_self_check.py` 使用 | 沿用生产入口，不打包独立自检脚本及其编排器 | 内核初始化、后台任务和停机只有一套生命周期。 |
| H22 | 聊天流记忆迁移 | `src/services/chat_migration_service.py` 协调整个实例的迁移，记忆部分交给 `memory_chat_migration` | `MemoryService.chat_migration()` 通过宿主分发到 `ChatMemoryMigration`，支持 `snapshot`、`apply` 和 `restore`。按会话复制同文证据，归档引用不列入会话。 | 仅插件内部的长期记忆操作，不提供上游整套在线迁移任务、启动恢复或 WebUI；不同于旧库转换脚本。 |
| H23 | 实体匹配 | 原生库默认不返回重叠命中，Python 实现统计全部命中 | `ahocorasick-rs` 随附加依赖安装，原生查询与计数显式开启 `overlapping=True` | 切换匹配器时不会漏掉相互重叠的实体。 |

## 二、插件策略与行为差异

「否」表示没有单独切换此差异的开关，不代表整个功能不能关闭。已对齐的部分只保留与剩余差异相关的说明。

| 编号 | 差异 | 插件位置 | 行为影响 | 相关开关或条件 |
| --- | --- | --- | --- | --- |
| P2 | 缓存消息时强制引用 | `astrbot_compat/core/handover.py` | 决策期间有缓存消息、已明确引用目标且引用频率不是 `never` 时才强制引用。关闭后按引用公式抽签 | `features_cache_forced_quote`，默认开启 |
| P3 | 历史与本批之间的分隔提示 | `src/maisaka/chat_loop_service.py`（`BATCH_MARKER`） | 插件在历史与本次入站批次之间额外标出「本批新消息」边界 | 否 |
| P4 | 表情指定 | `src/maisaka/builtin_tool/reply.py` | 主动模式使用 `attach_emoji`，被动及轻量模式由补充器按指导选择 `emoji` 节点。省略、传整数 0、指定失效时不发表情；语义选择只使用已注册、未禁用且有相应向量的表情。已移除概率设置及自动选图路径。 | 否 |
| P5 | 防抖上限 | `src/chat/debounce/controller.py` | 上游固定整批 8 秒、提及 1 秒。插件允许分别设置；非正数使用对应的上游常量，不表示关闭防抖 | `features_debounce_max_seconds`、`features_debounce_mention_seconds` |
| P6 | 黑话候选与词频 | `src/learners/jargon_miner.py`、`src/maisaka/jargon_context_matcher.py::build_jargon_reference_message()` | 进程内 50 条 LRU 按原会话和词条校验，重启清空；推断另有缓存。`high_frequency_terms` 按宿主学习批次从原消息顶层文字统计出现至少 2 次的词和词组，按原会话与消息 ID 去重，上限每会话 1000；读取 SQLite 时按功能库和会话缓存 60 秒 | 否 |
| P7 | 推断并发 | `src/learners/jargon_miner.py` | 同时最多三个推断，学习批次等待全部完成，按会话、词、旧释义和证据缓存 50 条结果。 | 否 |
| P8 | 黑话证据 | `src/storage/store.py` | 按词条和会话保存最近 35 条消息 ID 与原文片段，每条最多 300 字，非完整消息库。 | 否 |
| P9 | 黑话候选来源 | `src/learners/jargon_learner.py` | 与上游一样不按 12 字或每批 30 条硬截断。插件另要求词条出现在指定行的用户原文中（忽略大小写），保留来源校验、单字过滤和去重 | 否 |
| P10 | 黑话共享范围 | `src/storage/store.py` | 默认按会话隔离，支持显式共享组与管理员指定的全局释义。同名异义分开，不共享证据 | `features_jargon_groups`、词条全局标记 |
| P11 | 学习 Hook | `src/common/feature_hooks.py` | 学习与表情扩展使用实例内异步回调，不加载上游插件运行时。`expression.learn.after_extract` 在来源过滤前接收含 `source_id` 的 `items`，超额批次传空列表；`expression.learn.before_upsert` 在逐条 AI 审核前接收 `item`，返回 False 跳过该条审核和写入。 | 否 |
| P12 | 学习素材 | `astrbot_compat/event/receive.py`、`src/learners/` | 宿主收发时按会话攒批，不等待历史裁切。表达学习保留已发送的顶层文字作 SELF 语境；黑话在入队前排除自身发言、通知和黑话参考，按有效用户素材触发。学习请求与来源校验只使用原消息顶层文字。 | 否 |
| P13 | 表达审核 | `src/storage/store.py` | 最近 2000 条 AI 自检与人工恢复事件存于 `expression_reviews`。复用上游列表/快速审核和日志恢复组件，恢复按原会话、情境与风格定位。 | 否 |
| P14 | 表达精细档 | `src/learners/expression_learner.py`、`src/chat/replyer/expression_vector_index.py` | 移植上游全库持久化索引、探针标定、历史回填、增量维护、聚类和 MMR。`src/services/expression_vector_service.py` 按插件实例管理索引和配置通知，改读 `features.db` 的 `weight` 与宿主 Provider，存于插件数据目录 `expression_selection/`。精细档索引未就绪时不注入，不切换到随机抽样。 | `features_expression_use_vector_expression`，默认关闭 |
| P15 | 表情标签与索引 | `src/emoji_system/semantic_match.py`、`emoji_manager.py`、`src/storage/store.py` | 新识别的表情沿用上游 `EmojiTags`：去空白、去重，每组最多 5 项，内容标签至少 1 项。上游单独使用 `emoji_semantic_index.sqlite3`，插件把标签和向量分别放在功能库的 `emojis`、`emoji_vectors`。`_index_emoji()` 和 `backfill_emoji_index()` 为已注册的无标签记录补打标签，按维度补算向量，模型或标签改变时丢弃在途旧向量。同一表情在索引期间多次编辑时，当前任务按最新标签再补算一次，不必等待定时维护。满额替换读取 `prompt_emoji_replace_prompt` | 不单设存储开关 |
| P16 | 表情状态 | `src/storage/store.py` | 独立维护表保存 vlm_processed、is_banned，禁用时同时取消注册。满额时在同一事务内注销旧表情并注册新表情。正常登记无需替换模型。维护循环扫描插件 `emojis/`，每轮至多尝试注册一个新候选，缓存清理独立运行。 | `features_emoji_cache_check_hours` 默认 6 小时 |
| P17 | 表情 Hook | `src/emoji_system/emoji_manager.py` | 开放缓存前、描述后、注册前的本地取消点。 | 否 |
| P18 | 规则模式的错字与纠正 | `src/plugins/built_in/chinese_typo/typo_generator.py`、`main.py::on_typo_decorating_result` | 在已生成错字的段中，上游 50% 只保留错字，25% 保留错字并纠正，25% 恢复原文。插件保留已生成的错字，是否补发纠正独立决定 | `features_typo_correction_enabled`、`features_typo_correction_probability`（默认 0.5） |
| P19 | 词库模式的分段与纠正 | `src/plugins/built_in/chinese_typo/dictionary_typo.py`、`main.py::on_typo_decorating_result` | 复用上游 `create_dictionary_typo()`，按整次回复抽一次，从全部合格位置选一处，跨段保护引文和代码块。宿主首条可能有多个 `Plain`，它们的纠正都归到首条。上游纠正率固定为 1/3，插件沿用 P18 的独立设置 | `features_typo_dictionary_probability` 控制整次替换概率；纠正见 P18 |
| P20 | 学习名单与黑名单 | `src/common/utils/utils_learning.py`、`_conf_schema.json` | 上游为结构化条目，插件为竖线分隔行。平台与会话 ID 各自把 `*` 视为留空；依次匹配同平台指定会话、任意平台指定 ID、平台默认、全局默认。三字段简写不限定会话类型。黑名单由 `src/config/config.py` 映射为两个学习器共用的 `LearningBlacklistUser` 列表，按平台和用户 ID 精确匹配；重载时清除被排除的待学素材，不限制使用 | 否 |
| P21 | 历史识图与缓存 | `src/maisaka/visual/chat_history_refresher.py`、`visual/message_limiter.py`、`src/chat/image_system/image_cache_cleanup.py` | 当前批次未识别图按消息临时传给视觉 Planner，历史按消息 ID 和哈希补描述，不重发原图。限图时裁旧描述或图片块，保留占位。清理周期和保留期沿用上游：默认每 6 小时检查，文件保留 14 天，缺图识别记录保留 30 天；按最后使用或记录时间计算，不从文件删除后重新计时 | `features_image_cache_retention_days`、`features_image_cache_no_file_retention_days` |
| P22 | 回复附件 | `src/maisaka/builtin_tool/reply.py` | 历史消息必须在可见窗口内有独立 ID 块，`attach_at` 回查需有身份块；主动模式图片逐张单发，最后单发表情。被动与轻量模式只支持正文后的媒体编排，群聊 @ 可紧邻正文前后，私聊禁止 @。不加载上游 `plugin_options`。上游按表情组件编号，可使用未注册的上下文表情；宿主历史没有独立表情组件，插件按原图片序号校验哈希，允许未注册表情，拒绝禁用项。没有表情库记录时按完整哈希读取可见消息的原图，不自动注册。工具结果图只在当轮有效。不支持通用音视频附件 | 否 |
| P23 | 表达意图 | `src/maisaka/builtin_tool/reply.py` | 只在精细档向 `reply` 声明 `expression_intent`，不引入 `plugin_options` | 跟随 P14 |
| P24 | 纠正消息的引用 | `astrbot_compat/event/reply.py::_send_typo_correction`、`astrbot_compat/utils/sent_messages.py` | 错别字只处理 `LLM_RESULT`，不修改命令回执和错误结果。`quote_previous` 优先取含错字那段的出站 ID；缺少编号时才按正文回查 OneBot 历史，未找到则不引用，不使用入站 ID。引用频率 `never` 时不回查、不引用。 | 否 |
| P25 | 回复实验档与后处理 Hook | `main.py::on_feature_decorating_result`、`on_typo_decorating_result` | 正文由 AstrBot 生成，不移植上游 Replyer 的 `reply_cache` 和 `super_creative_mode`。被动及轻量模式复用 Planner 请求进行补充编排，不是正文缓存。其他插件可在更高优先级的装饰钩子中写入事件标记，跳过后处理、分段或错字 | `planner_skip_post_process`、`planner_disable_splitter`、`planner_disable_chinese_typo`（事件标记） |
| P26 | 戳一戳目标 | `astrbot_compat/event/message_adapter.py::component_text()` | 上游由平台适配器格式化通知。OneBot 适配器将 `target_id` 写入 `Poke`；同步渲染只显示「你」或目标 QQ 号，取不到目标时仅显示 `[戳一戳]` | 否 |
| P27 | 启发式召回 | `src/maisaka/reasoning_engine.py` | 需同时开启长期记忆和自动注入。决策前准备聊天印象，观望轮也可能调用模型。会话缓存默认 300 秒，0 关闭跨轮缓存；本轮复用独立于 TTL | `memory_heuristic_recall_enabled`，默认关闭 |
| P28 | 记忆管理 | `astrbot_compat/core/page_api.py` | 仅开放指定操作，不提供任意管理命令。支持查询事实、反馈和任务状态，预览向量重建；撤回或恢复事实、回滚反馈、补段落向量和执行重建须确认。另有画像覆写、证据纠错、别名管理和段落删除接口 | 否 |
| P29 | 跨阶段记录 | `main.py`、`astrbot_compat/utils/sent_messages.py` | `send_results` 从首段起逐项记录序号、片段、组件、引用、调用结果和出站 ID，`sent_message_ids` 只收集平台返回的编号。OneBot 事件使用当前回复的适配器发送回执；宿主主动唤醒等无编号路径不推断送达。补发失败保留前面成功项，停止本批和续判。不重放工具或模型。 | 否 |
| P30 | 设置页分组 | `views/settings/config-groups.js` | `webui_config.items` 有 201 项，均命中 23 条分组规则之一。`configIndex()` 将 26 项提示词单列，其余 175 项分布在 8 个大区、22 个分组。顶层三个模型选择由宿主展示 | 否 |
| P31 | 主动 Planner 强制选择工具 | `src/maisaka/reasoning_engine.py` | 上游依靠行动提示和动作判断器。插件主动模式指定 `tool_choice="required"`，可用 `reply`、`wait` 或其他工具。该要求不传给生成正文的 AstrBot 主流程 | 被动和轻量模式使用 `auto`，不单设开关 |
| P32 | 人物事实写回 | `main.py`、`src/services/memory_flow_service.py` | 需启用长期记忆和自动写回。每会话保留最近 8 条符合条件的发言，读取时再核对权限；截至回复目标最多取 3 条同人发言作为事实证据。证据按 `session_id` 校验归属，`platform` 保存适配器类型。旧事实仅重验可归属的记录，按批保存游标，扫描结束后每天复查 | `memory_person_fact_writeback_enabled`，默认开启 |
| P33 | 正文模型的工具参考 | `reasoning_engine.py` → `runtime.py` → `handover.py` | `query_memory` 独立构造 `replyer_memory_reference`，含查询、实际检索模式、命中标题/类型及可读正文；跨会话来源和放宽条件单独标注，单次上限 2800 字。仅 Planner 预览包含原文回读编号。插件将本轮非控制工具的可读结果单独交给 AstrBot，去重后共用 5600 字临时预算。只附记忆检索条件、画像人物、图片与转发定位字段，失败回执标明失败；不转交宿主工具参数、思考、工具发现声明或历史工具链；`AstrBot 请求` 记录 `tool_result_chars`。 | 不单设开关 |
| P34 | 人物定向记忆 | `builtin_tool/query_memory.py`、`memory_search_service.py` | 用户 ID 在平台内解析，显式昵称须在当前会话唯一解析，歧义或无匹配时报错。私聊省略人物时优先对端，未建立身份则不限定人物。按段落归属和人物绑定筛选，不把组合键用作实体名子串。仅在人物检索成功、未被过滤、无命中且有关键词时放宽检索，保留会话权限并明示不限定人物和时间 | 跟随长期记忆开关 |
| P35 | 工具发现与回执 | `src/maisaka/tool_discovery.py`、`reasoning_engine.py`、`astrbot_compat/core/astrbot_tools.py` | 按当前窗口内配对的 `tool_search` 调用和回执恢复工具，兼容旧版 `## 名称`。精确名称加 1000 分，其余按名称、前缀和描述累计评分，按 `limit` 返回。每轮复核宿主工具池，不恢复禁用工具，不重复提供插件自己的记忆和画像工具。超时、MCP 错误、参数错误和执行异常按失败处理。未展开工具失败时提示通过 `tool_search` 查看参数，轻量模式只对目录内的工具提示。整理前省略内联媒体，图片仅本轮有效；关键词回读正文共用 2800 字预算 | `planner_host_tools_enabled`、`tool_result_condense_enabled` |
| P36 | 转发和图片定位 | `astrbot_compat/utils/forward.py`、`core/entries.py`、`builtin_tool/context.py`、`context/planner_history.py` | 合并转发继续展开为入口正文，摘要另存精简组件；Planner 的节点树只在本轮批次按消息编号保存，中途并入的消息也可逐层查看。仅含 ID 的嵌套转发按路径拉取。不同于上游，宿主历史不保存转发树。图片组件路径随图片哈希绑定，Planner 查询时只展示消息编号和路径，旧记录只有哈希时不推断路径。 | 否 |
| P37 | 控制工具 | `builtin_tool/reply.py`、`wait.py`、`schedule.py` | 区分 `wait.seconds` 与 `reply.wait_seconds`，参数写反时允许更正，不直接结束本轮。单次日程的无时区 `due_at` 采用 AstrBot 会话设置的时区，未配置则使用系统时区。 | 沿用轻量私聊日程条件 |
| P38 | 工具定义末尾加载 | `src/maisaka/builtin_tool/context.py`、`tool_search.py`、`reasoning_engine.py` | 与上游一样默认关闭。有待搜索目录时才临时附加 `user` 消息，不写入历史。默认回执列出名称与发现状态，下一轮将定义加入顶层 `tools` 并从目录移除。开启时完整定义仅在 JSON 回执内，搜索不改变目录或顶层声明；只允许调用已声明工具的模型可能重复搜索。宿主 `ToolSet` 仅在声明变化时重建 | `tool_search_tail_loading` |
| P39 | 回复后处理和补发 | `src/chat/utils/`、`src/chat/message_receive/uni_message_sender.py`、`astrbot_compat/event/reply.py` | 沿用上游分段、原文映射和打字倍率。模型模式仅在长度或规则分段数超过阈值时调用学习模型。宿主发送首段，尾部组件只跟随最后一段，错字纠正与独立附件分开发送。 | `features_remove_bracket_content` 默认开启；`features_typing_speed` 默认 0，补发文本使用 `features_splitter_interval` |
| P40 | Gemini 回复兼容 | `src/chat/replyer/gemini_output.py`、`main.py::on_llm_response` | 在宿主写入历史前处理 MaiBot 完整回复，与分段开关无关。AstrBot 响应钩子不提供原模型重试入口，无法提取正文时清空可见回复，不另选模型重试。已发送的流式片段无法撤回。 | `features_gemini_reply_compatibility` 默认关闭 |
| P41 | 学习批次与异常 | `astrbot_compat/event/receive.py` | 表达与黑话只使用接收侧素材缓冲，按会话串行、跨会话共享信号量。与上游相同，拿到名额后先消费快照，失败的批次不自动重放。表达与黑话分别记录异常，不阻塞另一类学习或新到的达标批次。 | `features_expression_max_learners` |
| P42 | Planner 的重试与静默 | `src/maisaka/reasoning_engine.py` | 空输出最多请求 3 次，间隔指数退避。快速反应取消整个请求任务，中断重试不占用内部轮次。插件在每次请求前重判静默，同一事件可复用参考内容。 | 快速反应仅适用于群聊 |
| P43 | 共享组与嵌入 | `src/services/sharing_group_service.py`、`embedding_service.py` | 记忆相通组存入 `MaiBot.db`，旧配置按内容同步。只共享直接命中的组，保留黑话独立范围。嵌入按显式宿主 Provider 顺序请求；整组均为瞬态网络故障才退避重试。索引沿用候选组主配置指纹，实际响应端点与缓存按 Provider 区分。维度请求由宿主模型页控制。 | `memory_shared_enabled`、`memory_shared_groups`、`memory_embedding_provider_ids` |

## 三、明确不移植

以下只列不移植的上游实现。插件提供的同名工具或替代路径另行注明。

| 不移植的上游部分 | 依赖及插件边界 |
| --- | --- |
| 桌宠日程后端 | 不接入 `desktop_pet` 的 `todos.json`、`ScheduleService` 与内部投递。轻量私聊的 `schedule` 使用宿主单次任务，见 H11、P37 |
| `builtin_tool/subagent.py`、`subagent_tasks.py` | 上游 agent 子任务运行时与 `ACPPlannerSnapshot`。不提供 `subagent`、`subagent_status`、`subagent_stop`；普通模式下宿主授权的代理工具走 P35 |
| `focus/*` | Focus 共享会话与多会话回复路由 |
| `display/*`、`monitor/*` | 不移植上游 CLI、预览和事件监控服务。插件另有推理记录，见 P29 |
| Planner 请求中的延迟编码与表情缩图 | `visual/deferred_images.py` 和 `visual/emoji_image_cache.py` 已移植，供原生消息构造使用。宿主 Planner 选窗按文本构建 Item，不启用上游延迟编码作用域和表情缩图。历史描述刷新与限图见 P21 |

不移植的连带影响：`reply` 的多会话路由参数、Focus 相关决策分支不生效。这些在
`_conf_schema.json` 中不应出现对应开关；出现即视为缺口。

## 维护及数据库约定

新宿主边界、主动偏离及消费方变化直接记录行为及原因，编号不复用。复用内核以源码对比和真实链路共同验收，独立实现不伪装成原版。

`src/storage/store.py` 新建的 `features.db` 不再创建旧 `memories`、`entities`、`relations` 表，也不删除已有表或数据。功能库结构变更使用显式、人工确认的迁移；不在启动时自行回填旧结构。A_memorix 使用独立数据目录，其原生 schema 升级只针对自身格式，不处理插件旧 `memory.db`。迁移边界见[主文档](README.md)。
