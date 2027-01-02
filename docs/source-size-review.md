# 12 个目录的同路径文件复核

上游 `478f671e`，插件审查前 `385f099`。按 `src/` 下完整相对路径匹配，不跨包匹配同名文件。单位为字节，差值取绝对值。145 个同路径文件含 142 个 Python 文件和 3 个词典资源；81 个差值 ≤307 B 的文件跳过常规复核，并不表示内容相同。其余 64 个生成统一 diff，28 个差值 ≥3072 B 的文件另复制上游源码作为适配基准。表中“保留”指没有净代码变动，不表示恢复上游独立服务。

`core` 两个文件均在跳过范围。`storage` 在上游没有对应目录；插件的 `store.py` 与 `__init__.py` 不是漏比。同路径以外的文件不按空文件计算差值。两处关联改动：实例回调的命名分发从 `common/feature_hooks.py` 归回 `plugin_runtime/host/hook_dispatcher.py`；`services/person_fact_verifier.py` 随证据窗口一同改为校验真实 `session_id`。

| 相对路径 | 上游 | 插件原值 | 差值 | 处理 | 复核结论 |
| --- | ---: | ---: | ---: | --- | --- |
| `common/data_models/image_data_model.py` | 9506 | 10008 | 502 | 保留 | 不为宿主缓存文件改扩展名；表情仍由插件管理。 |
| `common/data_models/mai_message_data_model.py` | 9397 | 4887 | 4510 | 调整 | 恢复经 MessageUtils 转换原始组件，保留宿主到达时间与账号身份。 |
| `common/data_models/message_component_data_model.py` | 24272 | 21943 | 2329 | 保留 | 消息链交给事件适配层，未引入 maim_message 的 Seg 序列化。 |
| `common/database/database.py` | 8939 | 3316 | 5623 | 调整 | 从上游保留建库、会话与五个适用的运行期索引；不挂全局引擎监听、不建工具统计表。 |
| `common/database/database_model.py` | 24005 | 12673 | 11332 | 调整 | 索引统一在启动时检查，保留独立 ORM registry、消息唯一键及已使用表。 |
| `common/logger.py` | 37511 | 575 | 36936 | 保留 | 宿主负责日志处理器及轮转；保留按名称绑定。 |
| `common/paths.py` | 2685 | 154 | 2531 | 保留 | 数据目录由 StarTools 分配，不套独立实例目录。 |
| `common/prompt_i18n.py` | 16023 | 911 | 15112 | 保留 | 模板从设置快照及用户覆盖读取，不扫描上游独立语言包目录。 |
| `common/utils/image_path.py` | 1505 | 3003 | 1498 | 保留 | 宿主缓存文件和插件自管文件分别解析。 |
| `common/utils/utils_config.py` | 25201 | 10921 | 14280 | 调整 | 恢复当前规则组与目标、时段优先级；裸 ID 和 * 提示不再被跳过。 |
| `common/utils/utils_image.py` | 11186 | 2914 | 8272 | 保留 | 三个接收压缩方法与上游一致，GIF 拆帧等走宿主媒体链。 |
| `common/utils/utils_message.py` | 38778 | 5911 | 32867 | 调整 | 恢复 MessageUtils 组件二进制互转；词表和关键词反应仍按实例配置。 |
| `config/config.py` | 39086 | 21658 | 17428 | 调整 | 统一解析规则和消息的 UMO，完整保留含冒号的目标和含竖线的提示。 |
| `config/official_configs.py` | 188820 | 19902 | 168918 | 调整 | 恢复 active_group 与组名校验；宿主设置页仍映射到默认组，不引入上游 TOML 编辑器。 |
| `config/personality_service.py` | 4007 | 2341 | 1666 | 保留 | 人设库沿用宿主，仅保留本地风格选择。 |
| `emoji_system/emoji_cache_cleanup.py` | 11208 | 10788 | 420 | 调整 | 补齐孤立文件与缺失文件记录的清理说明，保留目录边界。 |
| `emoji_system/emoji_manager.py` | 63604 | 34743 | 28861 | 调整 | 按哈希复用后台识别；取消单个等待者不取消共同任务。 |
| `emoji_system/semantic_match.py` | 13931 | 11520 | 2411 | 保留 | 分组标签与向量复用 features.db，不维护第二份索引。 |
| `learners/expression_learner.py` | 43399 | 20691 | 22708 | 调整 | 恢复写入前规范化查重，复用原条目和人工审核状态，按原始键同步向量。 |
| `learners/expression_review_store.py` | 7223 | 5164 | 2059 | 保留 | 审核记录写入本地 SQLite 而非独立 JSON 文件。 |
| `learners/jargon_learner.py` | 27054 | 14020 | 13034 | 调整 | 剥除素材开头自带的 message 标签，来源编号和姓名只取真实消息。 |
| `learners/jargon_miner.py` | 38482 | 26255 | 12227 | 调整 | 第三阶段采用完整的已校验释义，不截断到 200 字。 |
| `llm_models/exceptions.py` | 5074 | 1319 | 3755 | 保留 | 流式中断相关实现一致；供应商错误由宿主客户端处理。 |
| `llm_models/model_client/__init__.py` | 802 | 0 | 802 | 保留 | 不主动加载上游独立模型客户端。 |
| `llm_models/model_client/adapter_base.py` | 13824 | 3212 | 10612 | 保留 | 中断等待逻辑一致；Provider 请求执行由 AstrBot 接管。 |
| `maisaka/builtin_tool/__init__.py` | 9308 | 7021 | 2287 | 保留 | 工具目录按宿主可用能力组装，不注册上游子代理工具。 |
| `maisaka/builtin_tool/context.py` | 22277 | 9681 | 12596 | 调整 | 保留原消息图序及文件哈希校验，受控中止不得被当作可选表情错误。 |
| `maisaka/builtin_tool/query_image_memory.py` | 4390 | 4047 | 343 | 保留 | 使用当前可见图片及实例权限、数据范围。 |
| `maisaka/builtin_tool/query_memory.py` | 13056 | 14712 | 1656 | 保留 | 显式人物按会话映射解析，限制预览及跨会话归属提示。 |
| `maisaka/builtin_tool/read_tool_result.py` | 6233 | 6588 | 355 | 保留 | 增加关键词及返回片段总长度限制。 |
| `maisaka/builtin_tool/reply.py` | 44405 | 12959 | 31446 | 保留 | 参数解析及回复意向保持；宿主生成正文和实际发送，避免重复发送。 |
| `maisaka/builtin_tool/schedule.py` | 4743 | 5783 | 1040 | 保留 | 使用宿主单次任务，仅允许操作当前会话、当前发送者的任务。 |
| `maisaka/builtin_tool/view_forward_message.py` | 4876 | 3974 | 902 | 保留 | 合并转发按本批原始节点展开。 |
| `maisaka/chat_loop_service.py` | 75182 | 41056 | 34126 | 调整 | 保留宿主请求及零值不限长语义，对齐整数转换与历史视觉刷新入口。 |
| `maisaka/context/compaction.py` | 12126 | 9284 | 2842 | 保留 | 摘要由宿主 Provider 处理，不使用 ACP 与独立预览。 |
| `maisaka/context/history.py` | 13571 | 12948 | 623 | 保留 | 兼容宿主消息字典、引用编号与工具回执配对。 |
| `maisaka/context/image_attachment.py` | 2735 | 3094 | 359 | 保留 | 从宿主引用或已核验的绑定加载历史图片。 |
| `maisaka/context/messages.py` | 34036 | 32305 | 1731 | 保留 | 区分宿主 assistant 历史；媒体在入口处理。 |
| `maisaka/jargon_context_matcher.py` | 13271 | 10347 | 2924 | 保留 | 按插件共享范围取候选，保留机械匹配及词频加权。 |
| `maisaka/memory/heuristic_injector.py` | 16006 | 14247 | 1759 | 保留 | 宿主消息窗口、回忆开关与权限过滤。 |
| `maisaka/memory/person_profile.py` | 8614 | 8091 | 523 | 保留 | 仅用真实用户 ID 定位，排除自身。 |
| `maisaka/reasoning_engine.py` | 111824 | 81247 | 30577 | 调整 | 按上游组件接口加载视觉数据，继续由宿主驱动工具循环与回复交接。 |
| `maisaka/reply_supplement.py` | 16334 | 12245 | 4089 | 调整 | 补充器和表情解析透传受控中止，避免错误重试。 |
| `maisaka/runtime.py` | 93417 | 50902 | 42515 | 调整 | 命令排除于防抖；保留宿主批次锁、唤醒和单调时钟。 |
| `maisaka/scenes/group/behavior.py` | 4629 | 3990 | 639 | 保留 | 沿用群聊门控，支持零值不限长，不引入 Focus 会话。 |
| `maisaka/scenes/group/mentions.py` | 3484 | 2475 | 1009 | 保留 | 按宿主结构化提及及事件标记判定。 |
| `maisaka/scenes/private/behavior.py` | 4560 | 3922 | 638 | 保留 | 沿用私聊配置继承及暂停开关。 |
| `maisaka/turn_trigger/gates.py` | 7155 | 5818 | 1337 | 保留 | 最近活动取自宿主会话记录，不扫描独立历史。 |
| `maisaka/turn_trigger/scheduler.py` | 3898 | 2428 | 1470 | 保留 | 复用宿主事件唤醒，不另启消息循环。 |
| `maisaka/utils/tool_record_payload.py` | 5707 | 6394 | 687 | 保留 | 省略工具结果中内联媒体。 |
| `maisaka/visual/chat_history_refresher.py` | 11450 | 2897 | 8553 | 调整 | 按用户消息的可靠绑定刷新副本，不向同编号助手消息写入用户图片说明。 |
| `maisaka/visual/message_limiter.py` | 2751 | 5291 | 2540 | 保留 | 限制原生图片和宿主描述块，保留工具选择图。 |
| `person_info/person_info.py` | 23179 | 2290 | 20889 | 保留 | 保留平台实例与用户 ID 组成的现有身份键和原子登记；不切换上游散列键。 |
| `plugin_runtime/component_query.py` | 35610 | 1424 | 34186 | 调整 | 恢复命令别名前缀匹配，正则优先，禁用检查在前。 |
| `plugin_runtime/host/hook_dispatcher.py` | 27570 | 1872 | 25698 | 调整 | 恢复命名 Hook 分发、规格超时、结构化结果与中止原因；不启动插件子进程。 |
| `plugins/built_in/chinese_typo/plugin.py` | 4254 | 1899 | 2355 | 保留 | 由宿主装饰阶段触发，按插件配置控制纠正概率。 |
| `plugins/built_in/chinese_typo/typo_generator.py` | 16698 | 13035 | 3663 | 保留 | 保留同音与词频候选；纠正概率只在调用方计算一次。 |
| `services/embedding_service.py` | 10210 | 9254 | 956 | 保留 | 按宿主候选组执行嵌入，不加载上游模型配置。 |
| `services/image_writeback_journal.py` | 4547 | 6656 | 2109 | 保留 | 保存图片组件的独立写回任务与重试索引。 |
| `services/memory_flow_service.py` | 48313 | 31724 | 16589 | 调整 | 恢复历史事实分类游标与周期复查，证据独立保存适配器及会话 ID。 |
| `services/memory_service.py` | 21763 | 22795 | 1032 | 保留 | 保留禁用态写入失败、跨会话来源及有界输出。 |
| `services/message_word_frequency_service.py` | 15939 | 17348 | 1409 | 保留 | 词频由 MemoryStore 按会话累计，保留上游排序与分词。 |
| `services/person_fact_reverification.py` | 3847 | 4462 | 615 | 调整 | 区分新旧证据元数据，仍需同时通过人物、会话及权限校验。 |
| `services/sharing_group_service.py` | 13173 | 11960 | 1213 | 保留 | 相通组由宿主配置同步，只共享记忆能力。 |
