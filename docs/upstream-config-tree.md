# 上游 WebUI 配置分类与高级项

基准：`/tmp/maibot-1.4.5/src/config/official_configs.py`（v1.4.5）。

分类树由 dataclass 的四个类属性决定：

| 属性 | 作用 |
| --- | --- |
| `__ui_label__` | 大区/分组的显示名 |
| `__ui_order__` | 大区在侧栏的顺序，越大越靠后 |
| `__ui_parent__` | 归入哪个大区（填父级在根配置对象里的字段名）；留空即独立大区 |
| `__ui_use_subtabs__` | 该大区是否用子 Tab 分组 |
| `__ui_sub_label__` | 作为子 Tab 时显示的名字 |
| `__ui_advanced__` | 整组默认收进「高级设置」 |

字段级高级项另有标记：`Field(json_schema_extra={"advanced": True})`，与大区/分组标记是两套，互不替代。

> 含插件未实现的子系统（网络 / 插件 / 调试 / 记忆的部分子项），仅作对照，不代表已移植。

## 基础（order 10）

| 子 Tab | 配置类 | 字段数 | 字段级高级 | 整组高级 |
| --- | --- | --- | --- | --- |
| 基础 | `BotConfig` | 5 | 1 |  |
| 人格 | `PersonalityConfig` | 7 | 2 |  |

## 聊天（order 20，使用子 Tab）

| 子 Tab | 配置类 | 字段数 | 字段级高级 | 整组高级 |
| --- | --- | --- | --- | --- |
| 聊天 | `ChatConfig` | 6 | 0 |  |
| 回复频率 | `ChatReplyTimingConfig` | 13 | 3 |  |
| 如何发言 | `ChatReplyStyleConfig` | 5 | 0 |  |

## 能力（order 30）

| 子 Tab | 配置类 | 字段数 | 字段级高级 | 整组高级 |
| --- | --- | --- | --- | --- |
| 能力 | `CapabilitiesConfig` | 4 | 1 |  |
| 视觉 | `VisualConfig` | 7 | 1 |  |
| 语音 | `VoiceConfig` | 1 | 0 | 是 |
| 群聊注意力漂移 | `GroupAttentionDriftConfig` | 0 | 0 |  |
| 私聊注意力漂移 | `PrivateAttentionDriftConfig` | 0 | 0 |  |

## 学习（order 40，使用子 Tab）

| 子 Tab | 配置类 | 字段数 | 字段级高级 | 整组高级 |
| --- | --- | --- | --- | --- |
| 表达 | `ExpressionConfig` | 9 | 3 |  |
| 黑话 | `JargonConfig` | 3 | 0 |  |
| 表情包 | `EmojiConfig` | 7 | 3 |  |

## 记忆（order 50）

| 子 Tab | 配置类 | 字段数 | 字段级高级 | 整组高级 |
| --- | --- | --- | --- | --- |
| 记忆 | `AMemorixConfig` | 15 | 0 |  |

## 消息处理（order 70，整区高级）

| 子 Tab | 配置类 | 字段数 | 字段级高级 | 整组高级 |
| --- | --- | --- | --- | --- |
| 消息处理 | `MessageReceiveConfig` | 2 | 0 | 是 |
| 后处理 | `ResponsePostProcessConfig` | 3 | 1 | 是 |

## 网络（order 110，整区高级）

| 子 Tab | 配置类 | 字段数 | 字段级高级 | 整组高级 |
| --- | --- | --- | --- | --- |
| 网络 | `WebUIConfig` | 2 | 0 | 是 |

## 插件（order 120，整区高级）

| 子 Tab | 配置类 | 字段数 | 字段级高级 | 整组高级 |
| --- | --- | --- | --- | --- |
| 插件 | `PluginConfig` | 6 | 0 | 是 |
| 运行时 | `PluginRuntimeConfig` | 7 | 0 |  |

## 调试（order 130，整区高级）

| 子 Tab | 配置类 | 字段数 | 字段级高级 | 整组高级 |
| --- | --- | --- | --- | --- |
| 调试 | `LogConfig` | 18 | 2 | 是 |
| 其他 | `DebugConfig` | 8 | 0 |  |

## 实验性功能（order 140，整区高级）

| 子 Tab | 配置类 | 字段数 | 字段级高级 | 整组高级 |
| --- | --- | --- | --- | --- |
| 实验性功能 | `ExperimentalConfig` | 13 | 0 | 是 |


## 附录：字段明细

「高级」列标 `✓` 的项，上游默认收进高级设置。

### `BotConfig`（基础）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `platform` | 备用主平台 | `""` |  |
| `qq_account` | 备用 QQ 账号 | `""` |  |
| `platforms` | 其他备用平台 | `` |  |
| `nickname` | 机器人昵称 | `"麦麦"` |  |
| `alias_names` | 别名 | `` | ✓ |

### `PersonalityConfig`（人格）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `profiles` | — | `` |  |
| `selected_profile` | — | `` |  |
| `personality` | 人格设定 | `"是女大学生，现在正在上网聊天。一般不包容且善良，但有时` |  |
| `behavior_style` | 行为风格 | `(` |  |
| `reply_style` | 表达风格 | `"你的风格平淡简短，可以参考贴吧的回复风格。不滥用比喻或` |  |
| `multiple_reply_style` | 备用表达风格 | `` | ✓ |
| `multiple_probability` | 临时风格注入概率 | `0` | ✓ |

### `PersonalityProfile`（-）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `name` | — | `` |  |
| `personality` | — | `` |  |
| `behavior_style` | — | `` |  |
| `reply_style` | — | `` |  |
| `group_chat_prompt` | — | `` |  |
| `private_chat_prompts` | — | `` |  |
| `multiple_reply_style` | — | `` |  |
| `multiple_probability` | — | `` |  |

### `ChatConfig`（聊天）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `creative_mode` | 创意模式 | `True` |  |
| `enable_reply_at` | 允许回复时 @ 用户 | `True` |  |
| `max_context_size` | 群聊上下文 | `50` |  |
| `max_private_context_size` | 私聊上下文 | `75` |  |
| `reply_timing` | — | `` |  |
| `reply_style` | — | `` |  |

### `ChatReplyTimingConfig`（回复频率）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `message_debounce_mode` | 群聊消息防抖 | `"natural"` |  |
| `private_message_debounce_mode` | 私聊消息防抖 | `"natural"` |  |
| `planner_message_steering` | 快速反应模式 | `False` |  |
| `talk_value` | 群聊频率 | `1` |  |
| `private_reply_paused` | 暂停私聊回复 | `False` |  |
| `private_reply_pause_rules` | 单个私聊暂停规则 | `` |  |
| `mentioned_bot_reply` | 提及必回复 | `True` |  |
| `inevitable_at_reply` | At 必回复 | `True` |  |
| `no_action_backoff_base_seconds` | 空闲退避基准 | `15` |  |
| `no_action_backoff_cap_seconds` | 空闲退避上限 | `300` | ✓ |
| `no_action_backoff_start_count` | 空闲退避起点 | `2` | ✓ |
| `no_action_backoff_bypass_pending_count` | 空闲退避绕过消息数 | `6` | ✓ |
| `talk_rule_groups` | 动态发言规则组 | `` |  |

### `ChatReplyStyleConfig`（如何发言）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `group_quote_frequency` | 群聊引用频率 | `"occasionally"` |  |
| `private_quote_frequency` | 私聊引用频率 | `"occasionally"` |  |
| `group_chat_prompt` | 群聊提示词 | `(` |  |
| `private_chat_prompts` | 私聊提示词 | `(` |  |
| `chat_prompts` | 额外 Prompt | `` |  |

### `CapabilitiesConfig`（能力）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `files` | 文件功能 | `False` |  |
| `tool_result_condense` | 超长工具结果整理 | `False` |  |
| `tool_result_condense_threshold` | 工具结果整理阈值 | `3000` | ✓ |
| `planner_subagent` | 子代理任务派发 | `False` |  |

### `VisualConfig`（视觉）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `image_quality` | 图片画质 | `"normal"` |  |
| `max_image_num` | 多模态最大图片数 | `64` | ✓ |
| `wait_image_recognize_max_time` | 识图最长等待时间 | `32` |  |
| `handle_oversized_images` | 是否处理过大图片 | `True` |  |
| `max_image_size_mb` | 最大图片大小(MB) | `16.0` |  |
| `oversized_image_handle_method` | 过大图片处理方法 | `"compress"` |  |
| `image_cache_cleanup` | — | `` |  |

### `VoiceConfig`（语音）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `enable_asr` | 启用语音识别 | `False` |  |

### `ExpressionConfig`（表达）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `expression_checked_only` | 仅使用精选表达 | `False` |  |
| `expression_self_reflect` | 优化表达方式学习 | `True` |  |
| `use_vector_expression` | 表达选择 | `False` |  |
| `expression_vector_index_path` | 表达向量索引路径 | `"data/expression_selection/e` | ✓ |
| `expression_vector_candidate_pool_size` | 向量候选上限 | `50` | ✓ |
| `max_expression_learner` | 表达学习最大并发 | `3` | ✓ |
| `learning_list` | 学习配置 | `` |  |
| `expression_groups` | 共享共享组 | `` |  |
| `learning_blacklist` | — | `` |  |

### `JargonConfig`（黑话）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `learning_list` | 学习配置 | `` |  |
| `jargon_groups` | 黑话共享组 | `` |  |
| `learning_blacklist` | — | `` |  |

### `EmojiConfig`（表情包）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `max_reg_num` | 最大注册数量 | `64` |  |
| `do_replace` | 满额后替换旧表情 | `True` | ✓ |
| `check_interval` | 检查间隔 | `10` |  |
| `steal_emoji` | 自动注册表情包 | `True` |  |
| `max_emoji_size_mb` | 收集表情大小上限（MB） | `5.0` | ✓ |
| `content_filtration` | 启用内容过滤 | `False` | ✓ |
| `cache_cleanup` | — | `` |  |

### `AMemorixConfig`（记忆）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `plugin` | 记忆系统 | `` |  |
| `integration` | 聊天中使用记忆 | `` |  |
| `storage` | 存储 | `` |  |
| `image_memory` | 图片记忆 | `` |  |
| `embedding` | 记忆向量化 | `` |  |
| `retrieval` | 检索 | `` |  |
| `threshold` | 阈值 | `` |  |
| `filter` | 过滤 | `` |  |
| `global_memory_sharing_enabled` | 全局共享记忆 | `False` |  |
| `shared_memory_groups` | 共享记忆组 | `` |  |
| `episode` | Episode | `` |  |
| `person_profile` | 人物画像 | `` |  |
| `memory` | 记忆演化 | `` |  |
| `advanced` | 高级 | `` |  |
| `web` | Web 运维 | `` |  |

### `MessageReceiveConfig`（消息处理）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `ban_words` | — | `` |  |
| `ban_msgs_regex` | — | `` |  |

### `ResponsePostProcessConfig`（后处理）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `enable_response_post_process` | 启用回复后处理 | `True` |  |
| `remove_bracket_content` | 清理括号内容 | `True` |  |
| `typing_speed` | 打字速度 | `1.0` | ✓ |

### `WebUIConfig`（网络）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `webui_style` | 界面风格 | `2` |  |
| `enforce_public_outbound_url` | 强制公网出站 URL 校验 | `True` |  |

### `PluginConfig`（插件）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `permission` | 插件管理权限 | `` |  |
| `command_require_self_mention` | 命令含 @ 时须提及自己 | `False` |  |
| `silent_permission_denied` | 不显示无权限提示 | `False` |  |
| `command_permissions` | — | `` |  |
| `usage_permissions` | — | `` |  |
| `disabled_commands` | — | `` |  |

### `PluginRuntimeConfig`（运行时）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `enabled` | 启用插件运行时 | `True` |  |
| `health_check_interval_sec` | 健康检查间隔秒数 | `30.0` |  |
| `max_restart_attempts` | 最大重启次数 | `3` |  |
| `runner_spawn_timeout_sec` | Runner 启动超时秒数 | `30.0` |  |
| `hook_blocking_timeout_sec` | 阻塞 Hook 超时秒数 | `60` |  |
| `ipc_socket_path` | 通信 Socket 路径 | `""` |  |
| `render` | 浏览器渲染 | `` |  |

### `LogConfig`（调试）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `date_style` | 日期格式 | `"m-d H:i:s"` |  |
| `log_level_style` | 日志等级样式 | `"lite"` |  |
| `color_text` | 控制台颜色 | `"full"` |  |
| `log_level` | 全局日志级别 | `"INFO"` |  |
| `console_log_level` | 控制台日志级别 | `"INFO"` |  |
| `file_log_level` | 文件日志级别 | `"DEBUG"` |  |
| `log_file_max_bytes` | 单个日志大小 | `5 * 1024 * 1024` |  |
| `max_log_files` | 日志文件保留数 | `30` |  |
| `log_cleanup_days` | 日志保留天数 | `30` |  |
| `llm_request_snapshot_limit` | 请求快照保留数 | `128` |  |
| `maisaka_prompt_preview_limit` | Prompt 预览保留数 | `256` |  |
| `memory_diagnostics_enabled` | — | `` |  |
| `memory_diagnostics_deep_enabled` | — | `` |  |
| `memory_diagnostics_interval_seconds` | — | `` |  |
| `event_loop_watchdog_enabled` | 事件循环卡顿看门狗 | `False` |  |
| `event_loop_watchdog_warn_seconds` | 卡顿告警阈值（秒） | `0.5` |  |
| `suppress_libraries` | 屏蔽库日志 | `` | ✓ |
| `library_log_levels` | 库日志级别 | `` | ✓ |

### `DebugConfig`（其他）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `gemini_reply_compatibility` | 兼容 Gemini 回复输出 | `False` |  |
| `enable_console_input` | 启用终端输入 | `True` |  |
| `show_maisaka_thinking` | 显示终端思考大框 | `False` |  |
| `save_maisaka_reasoning` | 保存推理记录 | `True` |  |
| `keep_prompt_preview_json_base64` | 保留预览图片数据 | `False` |  |
| `record_tool_structured_content` | 记录工具结构化内容 | `False` |  |
| `enable_llm_cache_stats` | 记录模型缓存统计 | `False` |  |
| `force_plugin_compatibility` | 强制插件兼容 | `False` |  |

### `ExperimentalConfig`（实验性功能）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `tool_search_tail_loading` | 工具定义末尾加载 | `False` |  |
| `desktop_pet_exploration_enabled` | 桌宠自由探索 | `False` |  |
| `super_creative_mode` | 超级创意模式 | `False` |  |
| `super_creative_language` | 超级创意生成语言 | `"ja-JP"` |  |
| `passive_replyer` | 被动式 replyer | `False` |  |
| `lightweight_private_chats` | 轻量私聊 | `` |  |
| `reply_cache` | 回复缓存模式 | `False` |  |
| `group_attention_drift` | 群聊注意力漂移 | `` |  |
| `private_attention_drift` | 私聊注意力漂移 | `` |  |
| `focus_mode` | Focus 模式 | `False` |  |
| `focus_on_private` | 私聊启用 Focus | `False` |  |
| `focus_chat_whitelist` | Focus 白名单 | `` |  |
| `focus_groups` | Focus 共享组 | `` |  |

## 附录 B：其余含高级项的配置类

这些类多数属于插件未实现的子系统（记忆的检索/纠错、MCP、插件权限等），
列出仅为让「上游一共哪些字段算高级」这个数字可核对。

### `MCPClientConfig`（插件）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `client_name` | 客户端名称 | `"MaiBot"` | ✓ |
| `client_version` | 客户端版本 | `"1.0.0"` | ✓ |
| `roots` | Roots 能力 | `` | ✓ |
| `sampling` | Sampling 能力 | `` | ✓ |
| `elicitation` | Elicitation 能力 | `` | ✓ |

### `MCPConfig`（插件）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `client` | 客户端高级能力 | `` | ✓ |

### `MCPElicitationConfig`（插件）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `enable` | 启用 Elicitation（暂未支持） | `False` | ✓ |
| `allow_form` | 允许表单请求 | `True` | ✓ |
| `allow_url` | 允许 URL 请求 | `False` | ✓ |

### `ResponseSplitterConfig`（消息处理）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `enable_kaomoji_protection` | 保护颜文字 | `False` | ✓ |
| `enable_overflow_return_all` | 超限保留全文 | `False` | ✓ |

### `AMemorixEpisodeConfig`（记忆）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `disabled_source_types` | 跳过来源类型 | `` | ✓ |

### `AMemorixIntegrationConfig`（记忆）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `heuristic_memory_recall_window_size` | 印象窗口消息数 | `20` | ✓ |
| `heuristic_memory_recall_limit` | 自然拉起记忆条数 | `3` | ✓ |
| `heuristic_memory_recall_max_chars` | 自然拉起文本上限 | `900` | ✓ |
| `heuristic_memory_recall_min_interval_seconds` | 自然拉起冷却秒数 | `180` | ✓ |
| `heuristic_memory_recall_min_new_messages` | 自然拉起新增消息阈值 | `60` | ✓ |
| `heuristic_memory_recall_cache_ttl_seconds` | 自然拉起缓存秒数 | `300` | ✓ |
| `heuristic_memory_group_to_private_enabled` | 私聊拉起群聊记忆 | `False` | ✓ |
| `heuristic_memory_private_to_group_enabled` | 群聊拉起私聊记忆 | `False` | ✓ |
| `chat_summary_writeback_message_threshold` | — | `36` | ✓ |
| `chat_summary_writeback_context_length` | — | `36` | ✓ |
| `fuzzy_modify_enabled` | — | `True` | ✓ |
| `fuzzy_modify_auto_execute_enabled` | — | `False` | ✓ |
| `fuzzy_modify_confirm_threshold` | — | `0.85` | ✓ |
| `fuzzy_modify_candidate_limit` | — | `20` | ✓ |
| `fuzzy_modify_max_targets` | — | `5` | ✓ |
| `fuzzy_modify_allow_global_scope` | — | `False` | ✓ |
| `feedback_correction_enabled` | — | `False` | ✓ |
| `feedback_correction_window_hours` | — | `12.0` | ✓ |
| `feedback_correction_check_interval_minutes` | — | `30` | ✓ |
| `feedback_correction_batch_size` | — | `20` | ✓ |
| `feedback_correction_auto_apply_threshold` | — | `0.85` | ✓ |
| `feedback_correction_max_feedback_messages` | — | `30` | ✓ |
| `feedback_correction_prefilter_enabled` | — | `True` | ✓ |
| `feedback_correction_paragraph_mark_enabled` | — | `True` | ✓ |
| `feedback_correction_paragraph_hard_filter_enabled` | — | `True` | ✓ |
| `feedback_correction_profile_refresh_enabled` | — | `True` | ✓ |
| `feedback_correction_profile_force_refresh_on_read` | — | `True` | ✓ |
| `feedback_correction_episode_rebuild_enabled` | — | `True` | ✓ |
| `feedback_correction_episode_query_block_enabled` | — | `True` | ✓ |
| `feedback_correction_reconcile_interval_minutes` | — | `5` | ✓ |
| `feedback_correction_reconcile_batch_size` | — | `20` | ✓ |

### `AMemorixPersonProfileConfig`（记忆）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `refresh_debounce_seconds` | 刷新静默期 | `120` | ✓ |
| `refresh_queue_interval_seconds` | 刷新队列间隔 | `60` | ✓ |
| `refresh_queue_batch_size` | 刷新队列批量 | `10` | ✓ |
| `refresh_retry_backoff_seconds` | 刷新重试等待 | `300` | ✓ |
| `max_retry` | 刷新最大重试 | `3` | ✓ |

### `AMemorixWebImportConfig`（记忆）

| 字段 | 名称 | 默认 | 高级 |
| --- | --- | --- | --- |
| `default_narrative_window_size` | 默认叙事抽取窗口 | `1600` | ✓ |
| `default_narrative_overlap` | 默认叙事重叠字符 | `400` | ✓ |
| `default_factual_target_size` | 默认事实分块目标 | `1200` | ✓ |
| `max_chunk_chars` | 分块字符上限 | `3200` | ✓ |
