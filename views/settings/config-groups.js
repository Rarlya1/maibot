// 「路径前缀 -> 分组」与显式字段名单，顺序即页面顺序。
// 分组命名与归属参照 MaiBot 的配置树：基础 / 聊天 / 学习 / 能力 / 消息处理。
// 分组顺序与命名对齐上游 `docs/upstream-config-tree.md`：大区、子 Tab 名取自
// `official_configs.py` 的 `__ui_label__` / `__ui_sub_label__`，顺序取自
// `__ui_order__` 与类内字段顺序。插件独有的分组（提示词、各记忆子项、错别字、
// 屏蔽与应答、诊断）在上游没有独立分组，就近并入语义相同的大区。
export const GROUP_RULES = [
  // 上游 `BotConfig`
  { title: "基础", keys: ["nickname", "nickname_aliases"] },
  // 上游 `PersonalityConfig`：人格设定 → 行为风格 → 表达风格 → 备用风格池
  {
    title: "人格",
    keys: [
      "personality",
      "features_behavior_style",
      "features_reply_style",
      "features_multiple_reply_style",
      "features_multiple_probability",
    ],
  },
  // 插件独有：上游提示词是散落的 prompt 文件，插件集中成一个可编辑分组
  { title: "提示词", also: ["prompt_"], keys: ["group_chat_prompt"] },
  // 上游 `ChatConfig`
  {
    title: "聊天",
    keys: [
      "talk_value",
      "max_context_size",
      "max_private_context_size",
    ],
  },
  {
    // 上游 `ChatReplyTimingConfig`(子 Tab「回复频率」)：防抖档位 →
    // 提及/At 必回复 → 空闲退避四参数，再补插件自己的防抖上限。
    title: "回复频率",
    keys: [
      "features_debounce_mode",
      "features_private_debounce_mode",
      "features_planner_steering",
      "mentioned_bot_reply",
      "inevitable_at_reply",
      "features_no_action_backoff_base_seconds",
      "features_no_action_backoff_cap_seconds",
      "features_no_action_backoff_start_count",
      "features_no_action_backoff_bypass_pending_count",
      "features_debounce_max_seconds",
      "features_debounce_mention_seconds",
    ],
  },
  // 上游 `ChatReplyStyleConfig`(子 Tab「如何发言」)
  {
    title: "如何发言",
    keys: [
      "features_group_quote_frequency",
      "features_private_quote_frequency",
      "features_cache_forced_quote",
      "features_chat_prompts",
      "features_private_chat_prompts",
      "features_enable_reply_at",
      "features_talk_rules",
      "features_private_reply_paused",
      "features_private_pause_rules",
    ],
  },
  // 上游 `CapabilitiesConfig` / `VisualConfig` / `VoiceConfig` 都挂在 capabilities 下
  {
    title: "能力",
    keys: [
      "tool_result_condense_enabled",
      "tool_result_condense_threshold_chars",
      "planner_host_tools_enabled",
    ],
  },
  {
    title: "视觉",
    keys: [
      "features_image_quality",
      "features_image_max_num",
      "features_image_wait_timeout",
      "features_image_handle_oversized",
      "features_image_max_size_mb",
      "features_image_oversized_method",
      "features_image_cache_cleanup_enabled",
      "features_image_cache_check_hours",
      "features_image_cache_retention_days",
      "features_image_cache_no_file_retention_days",
    ],
  },
  { title: "语音", keys: ["features_enable_asr"] },
  {
    // 上游 `GroupAttentionDriftConfig` / `PrivateAttentionDriftConfig` 的
    // `__ui_parent__` 都是 capabilities；插件群聊与私聊共用同一组配置。
    title: "注意力漂移",
    keys: [
      "features_attention_drift_enabled",
      "features_attention_drift_level",
      "features_attention_drift_anchor",
      "features_attention_drift_reaction",
    ],
  },
  // 上游「学习」大区下是三个并列子 Tab：表达 / 黑话 / 表情包
  {
    // 上游 `ExpressionConfig` / `JargonConfig` 各有一个 `learning_blacklist` 字段，
    // 插件合并成一份，归在「表达」组并注明两者共用。
    title: "表达",
    prefix: "features_expression_",
    also: ["features_learning_blacklist"],
  },
  { title: "黑话", prefix: "features_jargon_" },
  { title: "表情包", prefix: "features_emoji_" },
  // 上游 `AMemorixConfig`
  {
    title: "记忆",
    keys: [
      "memory_enabled",
      "memory_write_on_message",
      "memory_store_messages",
      "memory_write_min_chars",
      "memory_persona_id",
      "memory_agent_tools_enabled",
      "memory_query_default_limit",
      "memory_profile_injection",
      "memory_profile_injection_max",
      "memory_debug",
    ],
  },
  {
    // 上游 a_memorix.embedding「记忆向量化」下的 paragraph_vector_backfill；
    // 该字段组在上游带 x-collapsed-by-default，这里同样归到默认折叠的分组。
    title: "记忆向量化",
    advanced: true,
    keys: [
      "memory_embedding_provider_ids",
      "memory_vector_backfill_enabled",
      "memory_vector_backfill_interval_seconds",
      "memory_vector_backfill_batch_size",
      "memory_vector_backfill_max_retry",
    ],
  },
  {
    title: "记忆召回",
    keys: [
      "memory_inject_recall",
      "memory_inject_top_k",
      "memory_inject_max_chars",
      "memory_top_k_paragraphs",
      "memory_top_k_relations",
      "memory_top_k_final",
      "memory_alpha",
      "memory_sparse_enabled",
      "memory_sparse_candidate_k",
      "memory_fusion_method",
      "memory_fusion_rrf_k",
      "memory_fusion_vector_weight",
      "memory_fusion_bm25_weight",
      "memory_enable_ppr",
      "memory_ppr_alpha",
      "memory_ppr_timeout_seconds",
      "memory_graph_recall_enabled",
      "memory_graph_recall_max_hop",
      "memory_graph_recall_candidate_k",
      "memory_threshold_enabled",
      "memory_threshold_min",
      "memory_threshold_max",
      "memory_threshold_percentile",
      "memory_threshold_std_multiplier",
      "memory_threshold_min_results",
      "memory_heuristic_recall_enabled",
      "memory_heuristic_recall_limit",
      "memory_heuristic_cache_ttl_seconds",
      "memory_heuristic_window_size",
      "memory_heuristic_min_interval",
      "memory_heuristic_min_new_messages",
      "memory_heuristic_max_chars",
    ],
  },
  {
    title: "记忆整理",
    keys: [
      "memory_episode_enabled",
      "memory_episode_min_messages",
      "memory_episode_max_chars",
      "memory_episode_window_hours",
      "memory_profile_enabled",
      "memory_person_fact_writeback_enabled",
      "memory_profile_refresh_minutes",
      "memory_lifecycle_enabled",
      "memory_half_life_hours",
      "memory_prune_threshold",
      "memory_revive_threshold",
      "memory_freeze_duration_hours",
      "memory_access_reinforcement_alpha",
      "memory_access_reinforcement_cooldown_minutes",
      "memory_lifecycle_batch_size",
      "memory_lifecycle_interval_minutes",
    ],
  },
  {
    title: "记忆范围",
    keys: [
      "memory_filter_enabled",
      "memory_filter_mode",
      "memory_filter_chats",
      "memory_shared_enabled",
      "memory_shared_groups",
      "memory_cross_chat_enabled",
      "memory_heuristic_private_to_group_enabled",
      "memory_heuristic_group_to_private_enabled",
    ],
  },
  // 上游 `MessageReceiveConfig`(子 Tab「消息处理」)
  {
    title: "消息处理",
    keys: [
      "features_ban_words",
      "features_ban_msgs_regex",
      "features_keyword_rules",
      "features_regex_rules",
    ],
  },
  // 上游 `ResponsePostProcessConfig`(子 Tab「后处理」)：总闸 + 分割器 + 打字速度
  {
    title: "后处理",
    keys: [
      "features_response_post_process",
      "features_remove_bracket_content",
      "features_typing_speed",
      "features_splitter_enabled",
      "features_splitter_max_length",
      "features_splitter_max_sentence_num",
      "features_splitter_max_split_num",
      "features_splitter_kaomoji_protection",
      "features_splitter_overflow_return_all",
      "features_splitter_mode",
      "features_splitter_interval",
    ],
  },
  // 上游内置插件 `chinese_typo`，挂在消息处理之后
  { title: "错别字", prefix: "features_typo_" },
  // 上游 `ExperimentalConfig`(子 Tab「实验性功能」)。整区已标 advanced，
  // 区内分组不必再标——字段会从大区继承。
  { title: "实验性功能", keys: ["tool_search_tail_loading", "passive_replyer", "lightweight_private_chats"] },
  // 上游 `DebugConfig` 与 `log.maisaka_prompt_preview_limit`
  { title: "调试", keys: ["features_gemini_reply_compatibility", "features_planner_trace_limit"] },
];

// 大区与子 Tab 命名对齐上游 `docs/upstream-config-tree.md`。
// `advanced: true` 的大区或分组对应上游 `__ui_advanced__` / `x-collapsed-by-default`，
// 默认收进「高级设置」。上游的「网络 / 插件 / 运行时 / 其他」在插件里没有对应字段，
// 不建空大区。
export const NAV_SECTIONS = [
  {
    title: "基础",
    hint: "设置机器人的身份和说话风格。这里的聊天和记忆开关与对应设置页同步。",
    groups: ["基础", "人格", "提示词"],
  },
  {
    title: "聊天",
    hint: "群聊和私聊分别设置。先选择聊天类型，再调整回复节奏和触发条件。",
    groups: ["聊天", "回复频率", "如何发言"],
  },
  {
    title: "能力",
    hint: "设置决策模型能使用的工具，以及图片、语音的处理方式。模型在 AstrBot 插件配置中选择。",
    groups: ["能力", "视觉", "语音", "注意力漂移"],
  },
  {
    title: "学习",
    hint: "这里控制学什么、在哪里使用。要审核表达、修改黑话或管理表情包，请进入「学习」工作区。",
    groups: ["表达", "黑话", "表情包"],
  },
  {
    title: "记忆",
    hint: "写入决定存什么，召回决定回答时参考什么。跨会话共享和过滤名单在「记忆范围」设置。",
    groups: ["记忆", "记忆向量化", "记忆召回", "记忆整理", "记忆范围"],
  },
  {
    title: "消息处理",
    hint: "消息过滤和关键词规则作用于收到的内容；后处理和错别字作用于发出的回复。",
    advanced: true,
    groups: ["消息处理", "后处理", "错别字"],
  },
  {
    title: "实验性功能",
    hint: "调整工具定义的加载方式和回复流程。切换前请确认模型支持相应的工具调用方式。",
    advanced: true,
    groups: ["实验性功能"],
  },
  {
    title: "调试",
    hint: "在「推理过程」查看每次决策的提示词、工具调用和发送结果。",
    advanced: true,
    groups: ["调试"],
  },
];

export const OTHER = "其他";

// 传给 Dashboard 组件的字段名。提交时一律使用插件 schema 的原始 path。
const upstreamNames = {
  nickname_aliases: "alias_names",
  features_debounce_mode: "message_debounce_mode",
  features_private_debounce_mode: "private_message_debounce_mode",
  features_planner_steering: "planner_message_steering",
  features_talk_rules: "talk_rule_groups",
  features_private_pause_rules: "private_reply_pause_rules",
  tool_result_condense_enabled: "tool_result_condense",
  tool_result_condense_threshold_chars: "tool_result_condense_threshold",
  features_image_max_num: "max_image_num",
  features_image_wait_timeout: "wait_image_recognize_max_time",
  features_image_handle_oversized: "handle_oversized_images",
  features_image_max_size_mb: "max_image_size_mb",
  features_image_oversized_method: "oversized_image_handle_method",
};
const owners = {
  基础: "bot", 人格: "personality", 聊天: "chat", 回复频率: "chat", 如何发言: "chat",
  能力: "capabilities", 视觉: "visual", 语音: "voice", 表达: "expression", 黑话: "jargon", 表情包: "emoji",
};
const quick = new Set(["max_context_size", "talk_value", "mentioned_bot_reply", "inevitable_at_reply",
  "max_private_context_size", "private_reply_paused"]);
const types = { text: "textarea", list: "array", bool: "boolean", int: "integer", float: "number" };

export function configIndex({ fields, personas }) {
  const byKey = new Map();
  const schemas = {};
  const prompts = [];
  const sections = [];
  for (const field of fields) {
    const { path } = field;
    const rule = GROUP_RULES.find(item => item.keys?.includes(path)
      || (item.prefix && path.startsWith(item.prefix))
      || item.also?.some(prefix => path.startsWith(prefix)));
    let group = rule?.title || OTHER;
    if (path === "features_private_chat_prompts" || path === "group_chat_prompt") group = "人格";
    const section = NAV_SECTIONS.find(item => item.groups.includes(group));
    field.group = group;
    field.section = section?.title || OTHER;
    field.advanced = field.section !== "基础" && Boolean(field.advanced || rule?.advanced || section?.advanced);
    if (path.startsWith("prompt_")) {
      field.section = "Prompt管理";
      prompts.push(field);
      continue;
    }
    const owner = owners[group] || group;
    const name = upstreamNames[path] || (owners[group] ? path.replace(/^features_/, "") : path);
    field.name = name;
    field.key = `${owner}.${name}`;
    field.owner = owner;
    const schema = { name, label: field.label, type: types[field.type] || "string", default: field.default,
      description: field.hint, "x-description-display": "inline", advanced: field.advanced };
    if (field.type === "list") schema.items = { type: "string" };
    if (owner === "bot") schema["x-row"] = "bot-identity";
    if (field.slider) Object.assign(schema, {
      "x-widget": "slider", minValue: field.slider.min, maxValue: field.slider.max, step: field.slider.step,
    });
    if (field.special === "select_persona") {
      // Radix Select 保留空串用于清空选择。人格选项用序号表示，保存仍传人格 ID。
      const options = [{ id: "", label: "跟随会话默认" }, ...personas];
      if (field.value && !options.some(item => item.id === field.value)) {
        options.push({ id: field.value, label: `${field.value}（已删除）` });
      }
      field.personas = options.map(item => item.id);
      schema.options = options.map((_, i) => String(i));
      schema["x-option-labels"] = Object.fromEntries(options.map((item, i) => [i, item.label]));
      schema["x-widget"] = "select";
    } else if (field.options) {
      schema.options = field.options;
      schema["x-option-labels"] = Object.fromEntries(field.options.map((key, i) => [key, field.labels[i]]));
      schema["x-widget"] = owner === "chat" || name === "image_quality" ? "discrete-slider" : "select";
    }
    if (owner === "chat") {
      field.scope = name.includes("private") ? "private" : "group";
      if (name === "chat_prompts") field.dialog = "聊天流prompt";
      else {
        const layout = { scope: field.scope, quick: quick.has(name) };
        if (name === "talk_rule_groups") layout.dialog = "动态发言规则";
        schema["x-chat-settings"] = layout;
        if (["max_context_size", "max_private_context_size", "no_action_backoff_base_seconds"].includes(name)) {
          schema["x-layout"] = "inline-right";
        }
      }
    }
    const bucket = schemas[owner] ??= { className: owner, uiLabel: group, fields: [] };
    bucket.fields.push(schema);
    byKey.set(field.key, field);
  }
  for (const section of NAV_SECTIONS) {
    const groups = section.groups.filter(group => fields.some(field => field.group === group && field.section === section.title));
    if (groups.length) sections.push({ ...section, groups });
  }
  if (schemas[OTHER]) sections.push({ title: OTHER, groups: [OTHER] });
  return { fields, sections, prompts, schemas, byKey };
}
