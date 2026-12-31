"""对齐上游 `src/config/`：模块级 `global_config` 与重建入口。

上游的 `config.py` 从 `config/bot_config.toml` 反序列化到 `global_config`；
插件的字段定义来自 `_conf_schema.json`，由设置页写入宿主配置，映射过程在
`src/config/config.py` 只保留与上游同名的模块级对象，让
`src/` 里的取值写法（`global_config.chat.reply_style.group_chat_prompt`）与
上游一字不差。

`reload()` 原地重建字段而非替换对象：取值处持有的是模块属性，替换对象会让
它们读到旧实例，因此热重载必须复用同一份 `GlobalConfig`。
"""

from typing import Any, Dict, List

from .official_configs import (
    AttentionDriftConfig,
    BotConfig,
    CapabilitiesConfig,
    ChatConfig,
    ChatReplyStyleConfig,
    ChatReplyTimingConfig,
    DEFAULT_GROUP_CHAT_PROMPT,
    DEFAULT_PRIVATE_CHAT_PROMPTS,
    EmojiCacheCleanupConfig,
    EmojiConfig,
    ExperimentalConfig,
    ExpressionConfig,
    ExtraPromptItem,
    GlobalConfig,
    ImageCacheCleanupConfig,
    JargonConfig,
    LearningBlacklistUser,
    MemoryAdvancedConfig,
    MemoryConfig,
    MemoryEmbeddingConfig,
    MemoryEpisodeConfig,
    MemoryIntegrationConfig,
    MemoryParagraphVectorBackfillConfig,
    MemoryPersonProfileConfig,
    MemoryPluginConfig,
    MemoryTuningConfig,
    PersonalityConfig,
    PlannerToolsConfig,
    PrivateReplyPauseRule,
    ProviderSelectionConfig,
    ResponsePostProcessConfig,
    ResponseSplitterConfig,
    TalkRuleGroup,
    TalkRuleGroups,
    TalkRulesItem,
    TargetItem,
    TypoConfig,
    VisualConfig,
    VoiceConfig,
    DebugConfig,
)

_SEPARATOR = "|"
_GROUP_TYPES = ("group", "groupmessage")
_PRIVATE_TYPES = ("private", "friendmessage")


def _text(values: Dict[str, Any], key: str, default: str = "") -> str:
    value = values.get(key, default)
    return default if value is None else str(value)


def _int(values: Dict[str, Any], key: str, default: int) -> int:
    """读取整数配置；只有缺失或 None 才用默认值。

    不能用 `value or default`：`max_context_size = 0`（不截断）、
    `max_private_context_size = 0`（沿用群聊项）、`image_max_num = 0`（不保留
    图片描述）都以 0 表达「关闭」，被默认值顶替后这些取值全部失效。
    """
    value = values.get(key, default)
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _float(values: Dict[str, Any], key: str, default: float) -> float:
    """读取浮点配置；只有缺失或 None 才用默认值，`0.0` 是有效取值。"""
    value = values.get(key, default)
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _bool(values: Dict[str, Any], key: str, default: bool) -> bool:
    value = values.get(key, default)
    return bool(default if value is None else value)


def _rows(values: Dict[str, Any], key: str) -> List[List[str]]:
    """把配置拆成字段列表，跳过空行与字段不足的行。"""
    raw = values.get(key)
    if isinstance(raw, str):
        raw = raw.splitlines()
    rows: List[List[str]] = []
    for line in raw or []:
        text = str(line).strip()
        if not text:
            continue
        fields = [field.strip() for field in text.split(_SEPARATOR)]
        if len(fields) >= 2:
            rows.append(fields)
    return rows


def _split_session_id(session_id: str) -> tuple[str, str, str]:
    """把 umo 拆成 `(platform, item_id, rule_type)`。

    `qq:GroupMessage:12345` → `("qq", "12345", "group")`。取不到三段时整段当
    `item_id`，`platform` 留空——上游匹配时 `platform` 为空视为「任意平台」。
    """
    parts = str(session_id or "").split(":")
    if len(parts) < 3:
        return "", str(session_id or "").strip(), ""
    platform = parts[0].strip()
    message_type = parts[1].strip().lower()
    item_id = parts[-1].strip()
    if message_type in _GROUP_TYPES:
        return platform, item_id, "group"
    if message_type in _PRIVATE_TYPES:
        return platform, item_id, "private"
    return platform, item_id, ""


parse_session_id = _split_session_id
"""公开别名：`src/common/utils/utils_config` 与场景层都按同样的口径拆 umo。"""


def _extra_prompt(fields: List[str]) -> ExtraPromptItem:
    """`会话ID | 提示词` → `ExtraPromptItem`。"""
    platform, item_id, rule_type = _split_session_id(fields[0])
    return ExtraPromptItem(
        platform=platform,
        item_id=item_id,
        rule_type=rule_type,
        prompt=fields[1],
    )


def _talk_rule(fields: List[str]) -> TalkRulesItem:
    """`会话ID | 时段 | 值` → `TalkRulesItem`。

    值写错时按 0 处理：优先级更高的规则即使值非法也压住低优先级的规则，
    这条口径在上游同样由 `float()` 失败后回退体现。
    """
    platform, item_id, rule_type = _split_session_id(fields[0])
    try:
        value = min(1.0, max(0.0, float(fields[2])))
    except (IndexError, TypeError, ValueError):
        value = 0.0
    rule_time = fields[1] if len(fields) > 1 else ""
    return TalkRulesItem(
        enabled=True,
        platform=platform,
        item_id=item_id,
        rule_type=rule_type or "group",
        time=rule_time,
        value=value,
    )


def _pause_rule(fields: List[str]) -> PrivateReplyPauseRule:
    """`会话ID | true|false` → `PrivateReplyPauseRule`。"""
    platform, item_id, _ = _split_session_id(fields[0])
    return PrivateReplyPauseRule(
        platform=platform,
        item_id=item_id,
        paused=fields[1].lower() in ("true", "1", "yes", "是"),
    )


# 与上游同名：模块级配置对象，`src/` 的取值处直接读它。
global_config = GlobalConfig()


def reload(values: Dict[str, Any]) -> GlobalConfig:
    """按插件配置快照重建 `global_config`。

    `values` 的键是 `_conf_schema.json` 里的字段名（扁平，含 `features_` 前缀）。
    """
    # 注意力漂移只有一组开关，群聊与私聊共用同一份取值
    drift = AttentionDriftConfig(
        enabled=_bool(values, "features_attention_drift_enabled", False),
        drift_level=_text(values, "features_attention_drift_level", "scattered"),
        anchor_policy=_text(values, "features_attention_drift_anchor", "balanced"),
        reaction_style=_text(values, "features_attention_drift_reaction", "lively"),
    )
    global_config.bot = BotConfig(
        nickname=_text(values, "nickname", "BOT"),
        alias_names=[
            str(alias).strip()
            for alias in values.get("nickname_aliases") or []
            if str(alias).strip()
        ],
    )
    global_config.personality = PersonalityConfig(
        personality=_text(values, "personality"),
    )
    global_config.chat = ChatConfig(
        enable_reply_at=_bool(values, "features_enable_reply_at", True),
        max_context_size=_int(values, "max_context_size", 50),
        max_private_context_size=_int(values, "max_private_context_size", 75),
        reply_style=ChatReplyStyleConfig(
            group_quote_frequency=_text(
                values, "features_group_quote_frequency", "occasionally"
            ),
            private_quote_frequency=_text(
                values, "features_private_quote_frequency", "occasionally"
            ),
            group_chat_prompt=_text(
                values, "group_chat_prompt", DEFAULT_GROUP_CHAT_PROMPT
            ),
            private_chat_prompts=_text(
                values, "features_private_chat_prompts", DEFAULT_PRIVATE_CHAT_PROMPTS
            ),
            chat_prompts=[_extra_prompt(fields) for fields in _rows(values, "features_chat_prompts")],
        ),
        reply_timing=ChatReplyTimingConfig(
            message_debounce_mode=_text(values, "features_debounce_mode", "natural"),
            private_message_debounce_mode=_text(values, "features_private_debounce_mode"),
            talk_value=min(1.0, max(0.0, _float(values, "talk_value", 1.0))),
            planner_message_steering=_bool(values, "features_planner_steering", False),
            debounce_max_seconds=_float(values, "features_debounce_max_seconds", 8.0),
            debounce_mention_seconds=_float(
                values, "features_debounce_mention_seconds", 1.0
            ),
            no_action_backoff_base_seconds=_float(
                values, "features_no_action_backoff_base_seconds", 15.0
            ),
            no_action_backoff_cap_seconds=_float(
                values, "features_no_action_backoff_cap_seconds", 300.0
            ),
            no_action_backoff_start_count=max(
                1, _int(values, "features_no_action_backoff_start_count", 2)
            ),
            no_action_backoff_bypass_pending_count=max(
                0, _int(values, "features_no_action_backoff_bypass_pending_count", 6)
            ),
            private_reply_paused=_bool(values, "features_private_reply_paused", False),
            private_reply_pause_rules=[
                _pause_rule(fields) for fields in _rows(values, "features_private_pause_rules")
            ],
            mentioned_bot_reply=_bool(values, "mentioned_bot_reply", True),
            inevitable_at_reply=_bool(values, "inevitable_at_reply", True),
            talk_rule_groups=TalkRuleGroups(
                groups=[
                    TalkRuleGroup(
                        rules=[
                            _talk_rule(fields) for fields in _rows(values, "features_talk_rules")
                        ]
                    )
                ]
            ),
        ),
    )
    global_config.experimental = ExperimentalConfig(
        group_attention_drift=drift,
        private_attention_drift=drift,
        tool_search_tail_loading=_bool(values, "tool_search_tail_loading", False),
        passive_replyer=_bool(values, "passive_replyer", False),
        lightweight_private_chats=[
            TargetItem(*parse_session_id(line.strip()))
            for line in _text(values, "lightweight_private_chats").splitlines() if line.strip()
        ],
    )
    global_config.capabilities = CapabilitiesConfig(
        tool_result_condense=_bool(values, "tool_result_condense_enabled", False),
        tool_result_condense_threshold=max(
            500, _int(values, "tool_result_condense_threshold_chars", 3000)
        ),
    )
    global_config.visual = VisualConfig(
        image_quality=_text(values, "features_image_quality", "normal"),
        max_image_num=_int(values, "features_image_max_num", 64),
        wait_image_recognize_max_time=_float(
            values, "features_image_wait_timeout", 32.0
        ),
        handle_oversized_images=_bool(
            values, "features_image_handle_oversized", True
        ),
        max_image_size_mb=_float(values, "features_image_max_size_mb", 16.0),
        oversized_image_handle_method=_text(
            values, "features_image_oversized_method", "compress"
        ),
        image_cache_cleanup=ImageCacheCleanupConfig(
            enabled=_bool(values, "features_image_cache_cleanup_enabled", True),
            check_interval_hours=_float(
                values, "features_image_cache_check_hours", 6.0
            ),
            image_file_retention_days=_int(
                values, "features_image_cache_retention_days", 14
            ),
            no_file_result_retention_days=_int(
                values, "features_image_cache_no_file_retention_days", 30
            ),
        ),
    )
    global_config.emoji = EmojiConfig(
        max_reg_num=_int(values, "features_emoji_max_reg_num", 64),
        do_replace=_bool(values, "features_emoji_do_replace", True),
        check_interval=_int(values, "features_emoji_check_interval", 10),
        steal_emoji=_bool(values, "features_emoji_collect_enabled", True),
        max_emoji_size_mb=_float(values, "features_emoji_max_size_mb", 5.0),
        content_filtration=_bool(values, "features_emoji_content_filtration", False),
        cache_cleanup=EmojiCacheCleanupConfig(
            enabled=_bool(values, "features_emoji_cache_cleanup_enabled", True),
            check_interval_hours=_float(values, "features_emoji_cache_check_hours", 6.0),
            emoji_file_retention_days=_float(
                values, "features_emoji_file_retention_days", 30.0
            ),
            no_file_record_retention_days=_float(
                values, "features_emoji_record_retention_days", 30.0
            ),
        ),
    )
    learning_blacklist = [
        LearningBlacklistUser(platform, user_id)
        for platform, user_id, *_ in _rows(values, "features_learning_blacklist")
        if platform and not platform.startswith("#") and user_id
    ]
    global_config.expression = ExpressionConfig(
        expression_learn_enabled=_bool(
            values, "features_expression_learn_enabled", True
        ),
        expression_checked_only=_bool(
            values, "features_expression_checked_only", False
        ),
        expression_self_reflect=_bool(
            values, "features_expression_self_reflect", True
        ),
        use_vector_expression=_bool(values, "features_expression_use_vector_expression", False),
        expression_vector_candidate_pool_size=max(1, _int(values, "features_expression_vector_candidate_pool_size", 50)),
        inject_count=_int(values, "features_expression_inject_count", 3),
        min_messages=_int(values, "features_expression_min_messages", 10),
        max_expression_learner=max(
            1, _int(values, "features_expression_max_learners", 2)
        ),
        learning_list=_text(values, "features_expression_learning_list"),
        learning_blacklist=learning_blacklist,
    )
    global_config.jargon = JargonConfig(
        learn_enabled=_bool(values, "features_jargon_learn_enabled", True),
        inject_count=_int(values, "features_jargon_inject_count", 5),
        min_messages=_int(values, "features_jargon_min_messages", 10),
        learning_list=_text(values, "features_jargon_learning_list"),
        jargon_groups=_text(values, "features_jargon_groups"),
        learning_blacklist=learning_blacklist,
    )
    global_config.voice = VoiceConfig(
        enable_asr=_bool(values, "features_enable_asr", False)
    )
    global_config.response_post_process = ResponsePostProcessConfig(
        enable_response_post_process=_bool(
            values, "features_response_post_process", True
        ),
        remove_bracket_content=_bool(values, "features_remove_bracket_content", True),
        typing_speed=max(0.0, _float(values, "features_typing_speed", 0.0)),
    )
    global_config.response_splitter = ResponseSplitterConfig(
        mode=_text(values, "features_splitter_mode", "rule"),
        splitter_interval=max(
            0.0, _float(values, "features_splitter_interval", 0.8)
        ),
        enable=_bool(values, "features_splitter_enabled", False),
        max_length=_int(values, "features_splitter_max_length", 512),
        max_sentence_num=_int(values, "features_splitter_max_sentence_num", 8),
        max_split_num=_int(values, "features_splitter_max_split_num", 3),
        enable_kaomoji_protection=_bool(
            values, "features_splitter_kaomoji_protection", False
        ),
        enable_overflow_return_all=_bool(
            values, "features_splitter_overflow_return_all", False
        ),
    )
    global_config.a_memorix = MemoryConfig(
        plugin=MemoryPluginConfig(enabled=_bool(values, "memory_enabled", True)),
        integration=MemoryIntegrationConfig(
            person_fact_writeback_enabled=_bool(values, "memory_person_fact_writeback_enabled", True),
            heuristic_memory_private_to_group_enabled=_bool(
                values, "memory_heuristic_private_to_group_enabled", False
            ),
            heuristic_memory_group_to_private_enabled=_bool(
                values, "memory_heuristic_group_to_private_enabled", False
            ),
        ),
        embedding=MemoryEmbeddingConfig(
            paragraph_vector_backfill=MemoryParagraphVectorBackfillConfig(
                enabled=_bool(values, "memory_vector_backfill_enabled", True),
                interval_seconds=max(
                    10.0,
                    _float(values, "memory_vector_backfill_interval_seconds", 60),
                ),
                batch_size=max(
                    1, _int(values, "memory_vector_backfill_batch_size", 64)
                ),
                max_retry=max(1, _int(values, "memory_vector_backfill_max_retry", 5)),
            )
        ),
        episode=MemoryEpisodeConfig(
            enabled=_bool(values, "memory_episode_enabled", True),
            max_chars_per_call=_int(values, "memory_episode_max_chars", 6000),
            source_time_window_hours=_float(
                values, "memory_episode_window_hours", 24.0
            ),
        ),
        person_profile=MemoryPersonProfileConfig(
            enabled=_bool(values, "memory_profile_enabled", True),
            refresh_interval_minutes=_int(
                values, "memory_profile_refresh_minutes", 30
            ),
        ),
        advanced=MemoryAdvancedConfig(
            debug=_bool(values, "memory_debug", False),
        ),
    )
    global_config.provider = ProviderSelectionConfig(
        planner_provider_id=_text(values, "planner_provider_id"),
        vision_provider_id=_text(values, "vision_provider_id"),
        learn_provider_id=_text(values, "learn_provider_id"),
    )
    global_config.planner_tools = PlannerToolsConfig(
        host_tools_enabled=_bool(values, "planner_host_tools_enabled", True),
    )
    global_config.debug = DebugConfig(
        gemini_reply_compatibility=_bool(values, "features_gemini_reply_compatibility", False),
        maisaka_prompt_preview_limit=max(
            1, _int(values, "features_planner_trace_limit", 256)
        ),
    )
    global_config.typo = TypoConfig(
        enabled=_bool(values, "features_typo_enabled", True),
        mode=_text(values, "features_typo_mode", "rule"),
        correction_enabled=_bool(values, "features_typo_correction_enabled", True),
        correction_probability=min(
            1.0, max(0.0, _float(values, "features_typo_correction_probability", 0.5))
        ),
        correction_quote_enabled=_bool(
            values, "features_typo_correction_quote_enabled", True
        ),
        correction_quote_probability=min(
            1.0,
            max(
                0.0,
                _float(values, "features_typo_correction_quote_probability", 1.0),
            ),
        ),
        dictionary_probability=min(
            1.0, max(0.0, _float(values, "features_typo_dictionary_probability", 0.1))
        ),
        error_rate=_float(values, "features_typo_error_rate", 0.01),
        word_replace_rate=_float(values, "features_typo_word_replace_rate", 0.006),
        tone_error_rate=_float(values, "features_typo_tone_error_rate", 0.1),
        min_freq=_int(values, "features_typo_min_freq", 9),
    )
    global_config.memory_tuning = MemoryTuningConfig(
        persona_id=_text(values, "memory_persona_id"),
        write_on_message=_bool(values, "memory_write_on_message", True),
        write_min_chars=_int(values, "memory_write_min_chars", 2),
        inject_recall=_bool(values, "memory_inject_recall", True),
        inject_top_k=_int(values, "memory_inject_top_k", 6),
        inject_max_chars=_int(values, "memory_inject_max_chars", 1200),
        episode_min_messages=_int(values, "memory_episode_min_messages", 20),
        agent_tools_enabled=_bool(values, "memory_agent_tools_enabled", True),
        query_default_limit=_int(values, "memory_query_default_limit", 5),
        profile_injection=_bool(values, "memory_profile_injection", True),
        profile_injection_max=_int(values, "memory_profile_injection_max", 3),
        heuristic_recall_enabled=_bool(
            values, "memory_heuristic_recall_enabled", False
        ),
        heuristic_cache_ttl_seconds=max(0, _int(values, "memory_heuristic_cache_ttl_seconds", 300)),
        heuristic_window_size=_int(values, "memory_heuristic_window_size", 20),
        heuristic_min_interval=_int(values, "memory_heuristic_min_interval", 180),
        heuristic_min_new_messages=_int(
            values, "memory_heuristic_min_new_messages", 60
        ),
        heuristic_max_chars=_int(values, "memory_heuristic_max_chars", 900),
        heuristic_recall_limit=max(
            1, _int(values, "memory_heuristic_recall_limit", 3)
        ),
        cross_chat_enabled=_bool(values, "memory_cross_chat_enabled", False),
    )
    return global_config


__all__ = [
    "AttentionDriftConfig",
    "BotConfig",
    "CapabilitiesConfig",
    "ChatConfig",
    "ChatReplyStyleConfig",
    "ChatReplyTimingConfig",
    "EmojiCacheCleanupConfig",
    "EmojiConfig",
    "ExperimentalConfig",
    "ExpressionConfig",
    "ExtraPromptItem",
    "GlobalConfig",
    "ImageCacheCleanupConfig",
    "JargonConfig",
    "MemoryAdvancedConfig",
    "MemoryConfig",
    "MemoryEmbeddingConfig",
    "MemoryEpisodeConfig",
    "MemoryIntegrationConfig",
    "MemoryParagraphVectorBackfillConfig",
    "MemoryPersonProfileConfig",
    "MemoryPluginConfig",
    "PersonalityConfig",
    "PrivateReplyPauseRule",
    "ResponsePostProcessConfig",
    "ResponseSplitterConfig",
    "TalkRuleGroup",
    "TalkRuleGroups",
    "TalkRulesItem",
    "VisualConfig",
    "VoiceConfig",
    "global_config",
    "parse_session_id",
    "reload",
]
