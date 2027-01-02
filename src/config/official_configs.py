"""配置数据模型，对齐上游 `src/config/official_configs.py`。

上游用 pydantic 的 `ConfigBase` 从 TOML 加载；插件的字段定义来自
`_conf_schema.json`，由设置页写入宿主配置对象，因此这里只用 dataclass 承载
`maisaka/` 需要读取的那部分结构。类名、字段名与嵌套位置与上游一一对应，
`maisaka/` 里的读取写法（`global_config.chat.reply_style.group_chat_prompt`）
因此与上游完全一致。

上游同一份配置还带大量 UI 元数据（`json_schema_extra`）与插件用不到的字段
（`use_token_limit`、`max_context_tokens` 等），这里不复制：`astr/` 只负责把
插件配置映射成上游的形状，多余字段没有消费方。
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class PersonalityConfig:
    """对齐上游 `PersonalityConfig`：当前人设。

    字段顺序与上游一致。`profiles` / `selected_profile` 供 WebUI 切换人设库，
    插件的人设复用 AstrBot，不移植。`behavior_style` / `reply_style` /
    `multiple_*` 四项目前由 `PersonaStyles` 直接从配置 dict 读（键名
    `features_*`），不经本 dataclass；此处按上游补齐声明只是为了字段表完整，
    与那四个键一一对应。
    """

    # 不移植：人设库，插件复用 AstrBot 的人设管理
    # profiles: List[PersonalityProfile] = field(default_factory=list)
    # selected_profile: str = ""
    personality: str = ""
    behavior_style: str = ""
    reply_style: str = ""
    multiple_reply_style: List[str] = field(default_factory=list)
    multiple_probability: float = 0.0


@dataclass
class BotConfig:
    """对齐上游 `BotConfig`：昵称与别名。

    字段顺序与上游一致；上游还有平台账号三项，插件从事件对象取账号身份
    （`event.get_self_id()` 等），不读配置，因此保留为不移植。
    """

    # 不移植：账号身份取自事件，不读配置
    # platform: str = ""
    # qq_account: str = ""
    # platforms: List[str] = field(default_factory=list)
    nickname: str = "BOT"
    alias_names: List[str] = field(default_factory=list)


@dataclass
class ExtraPromptItem:
    """对齐上游 `ExtraPromptItem`：给单个聊天追加的额外要求。"""

    platform: str = ""
    item_id: str = ""
    rule_type: str = ""
    prompt: str = ""


# 上游 `ChatReplyStyleConfig.group_chat_prompt` / `private_chat_prompts` 的默认值，
# 逐字照抄，避免插件自带一份改写过的文案。
DEFAULT_GROUP_CHAT_PROMPT = (
    "下面是聊天中的的内容，聊天中包含文字，图片和表情包等消息。\n"
    "回复尽量简短一些。最好一次对一个话题进行回复，但必须考虑不同群友发言之间的交互，免得啰嗦或者回复内容太乱。\n"
    "根据聊天内容自由发挥，但是要日常不浮夸，不要刻意找话题。请不要输出违法违规内容，不要输出色情，暴力，政治相关内容，如有敏感内容，请规避。\n"
    "不用刻意回复其他人发送的表情包。你可以适当发送表情包表达情绪。如果有人不喜欢你或者不理你，就不要强行回复，回复前读空气。不要每个人的消息都回复，适当回复其他话题。可以适当回过头回复之前用户的消息。\n"
)

DEFAULT_PRIVATE_CHAT_PROMPTS = (
    "你正在聊天，下面是正在聊的内容，其中包含聊天记录和聊天中的图片。\n"
    "回复尽量简短一些。请注意把握聊天内容。\n"
    "请考虑对方的发言频率，想法，思考自己何时回复以及回复内容。\n"
)


@dataclass
class ChatReplyStyleConfig:
    """对齐上游 `ChatReplyStyleConfig`：提示词、引用频率与额外要求。"""

    group_quote_frequency: str = "occasionally"
    private_quote_frequency: str = "occasionally"
    group_chat_prompt: str = DEFAULT_GROUP_CHAT_PROMPT
    private_chat_prompts: str = DEFAULT_PRIVATE_CHAT_PROMPTS
    chat_prompts: List[ExtraPromptItem] = field(default_factory=list)


@dataclass
class TalkRulesItem:
    """对齐上游 `TalkRulesItem`：一条发言频率覆盖规则。"""

    enabled: bool = True
    platform: str = ""
    item_id: str = ""
    rule_type: str = "group"
    time: str = ""
    value: float = 1.0


@dataclass
class PrivateReplyPauseRule:
    """对齐上游 `PrivateReplyPauseRule`：单个私聊的暂停覆盖。"""

    platform: str = ""
    item_id: str = ""
    paused: bool = False


@dataclass
class TalkRuleGroup:
    """对齐上游 `TalkRuleGroup`。"""

    name: str = "default"
    rules: List[TalkRulesItem] = field(default_factory=list)


@dataclass
class TalkRuleGroups:
    """已保存的动态发言规则组。"""

    active_group: str = "default"
    groups: List[TalkRuleGroup] = field(default_factory=lambda: [TalkRuleGroup()])

    def __post_init__(self) -> None:
        names = [group.name for group in self.groups]
        if any(not name.strip() or name != name.strip() for name in names) or len(names) != len(set(names)):
            raise ValueError("动态发言规则组名称须非空、无首尾空白且唯一")
        if self.active_group not in names:
            raise ValueError(f"找不到启用的动态发言规则组：{self.active_group}")


@dataclass
class ChatReplyTimingConfig:
    """对齐上游 `ChatReplyTimingConfig`：防抖、频率与强制回复开关。"""

    message_debounce_mode: str = "natural"
    private_message_debounce_mode: str = ""
    talk_value: float = 1.0
    private_reply_paused: bool = False
    private_reply_pause_rules: List[PrivateReplyPauseRule] = field(default_factory=list)
    mentioned_bot_reply: bool = True
    inevitable_at_reply: bool = True
    talk_rule_groups: TalkRuleGroups = field(default_factory=TalkRuleGroups)
    planner_message_steering: bool = False
    debounce_max_seconds: float = 8.0
    debounce_mention_seconds: float = 1.0
    no_action_backoff_base_seconds: float = 15.0
    no_action_backoff_cap_seconds: float = 300.0
    no_action_backoff_start_count: int = 2
    no_action_backoff_bypass_pending_count: int = 6


@dataclass
class ChatConfig:
    """对齐上游 `ChatConfig`。私聊项留空表示沿用群聊项。

    字段顺序与上游一致。`creative_mode` 属 `super_creative_mode` 那一套
    （外语生成再翻译），上游自己也已废弃，插件不移植。
    """

    # 不移植：`super_creative_mode` 系（见差异 P25）
    # creative_mode: bool = False
    enable_reply_at: bool = True
    max_context_size: int = 50
    max_private_context_size: int = 75
    reply_timing: ChatReplyTimingConfig = field(default_factory=ChatReplyTimingConfig)
    reply_style: ChatReplyStyleConfig = field(default_factory=ChatReplyStyleConfig)


@dataclass
class ImageCacheCleanupConfig:
    """对齐上游 `visual.image_cache_cleanup`：图片缓存自动清理。"""

    enabled: bool = True
    check_interval_hours: float = 6.0
    image_file_retention_days: int = 14
    no_file_result_retention_days: int = 30


@dataclass
class VisualConfig:
    """对齐上游 `VisualConfig`：多模态图片处理口径。"""

    image_quality: str = "normal"
    max_image_num: int = 64
    wait_image_recognize_max_time: float = 32.0
    handle_oversized_images: bool = True
    max_image_size_mb: float = 16.0
    oversized_image_handle_method: str = "compress"
    image_cache_cleanup: ImageCacheCleanupConfig = field(
        default_factory=ImageCacheCleanupConfig
    )


@dataclass
class EmojiCacheCleanupConfig:
    """对齐上游 `emoji.cache_cleanup`：表情包缓存自动清理。"""

    enabled: bool = True
    check_interval_hours: float = 6.0
    emoji_file_retention_days: float = 30.0
    no_file_record_retention_days: float = 30.0


@dataclass
class EmojiConfig:
    """对齐上游 `EmojiConfig`。"""

    max_reg_num: int = 64
    do_replace: bool = True
    check_interval: int = 10
    steal_emoji: bool = True
    max_emoji_size_mb: float = 5.0
    content_filtration: bool = False
    cache_cleanup: EmojiCacheCleanupConfig = field(
        default_factory=EmojiCacheCleanupConfig
    )


@dataclass(frozen=True)
class LearningBlacklistUser:
    """按平台和用户 ID 精确匹配学习来源，不影响正常聊天。"""

    platform: str
    user_id: str


@dataclass
class ExpressionConfig:
    """对齐上游 `ExpressionConfig`：表达方式学习与注入。

    上游用 `learning_list` 承载「哪些聊天学、哪些聊天用」，插件同名字段由
    `LearningScope` 解析成同样的 learn/use 语义；`inject_count` 与
    `min_messages` 是插件侧的学习阈值与注入条数，上游由内部常量固定。
    """

    # 插件自有：学习总开关与注入条数（上游没有这两个键，学习阈值由内部常量固定）
    expression_learn_enabled: bool = True
    inject_count: int = 3
    min_messages: int = 10
    expression_checked_only: bool = False
    expression_self_reflect: bool = True
    use_vector_expression: bool = False
    expression_vector_candidate_pool_size: int = 50
    # 默认值取插件 `_conf_schema.json` 的当前值（2）；上游是 3，schema 未同步
    max_expression_learner: int = 2
    learning_list: str = ""
    # 不移植：跨会话共享组（见差异 P10 同类）
    # expression_groups: List[ChatStreamGroup] = field(default_factory=list)
    learning_blacklist: List[LearningBlacklistUser] = field(default_factory=list)


@dataclass
class JargonConfig:
    """对齐上游 `JargonConfig`：黑话学习与注入。

    上游只有三项作用域字段（`learning_list` / `jargon_groups` /
    `learning_blacklist`）；`learn_enabled` / `inject_count` / `min_messages`
    是插件自有的学习开关与阈值。字段顺序按上游在前、插件补充在后。
    """

    learning_list: str = ""
    jargon_groups: str = ""
    learning_blacklist: List[LearningBlacklistUser] = field(default_factory=list)
    # 插件自有：学习开关与注入/门槛条数
    learn_enabled: bool = True
    inject_count: int = 5
    min_messages: int = 10


@dataclass
class VoiceConfig:
    """对齐上游 `VoiceConfig`：语音转文字。"""

    enable_asr: bool = False


@dataclass
class ResponsePostProcessConfig:
    """对齐上游 `ResponsePostProcessConfig`：回复后处理与打字速度。"""

    enable_response_post_process: bool = True
    remove_bracket_content: bool = True
    typing_speed: float = 0.0


@dataclass
class ResponseSplitterConfig:
    """对齐上游 `ResponseSplitterConfig`：分条发送。

    上游在分割器内部按字数与句数切分，插件把切分阈值与分条时序都挂在
    本分组下，键名沿用上游的字面含义。
    """

    mode: str = "rule"
    splitter_interval: float = 0.8
    # 字段名与上游 `ResponseSplitterConfig` 逐字对应（`enable` 系列带前缀）。
    enable: bool = False
    max_length: int = 512
    max_sentence_num: int = 8
    max_split_num: int = 3
    enable_kaomoji_protection: bool = False
    enable_overflow_return_all: bool = False


@dataclass
class CapabilitiesConfig:
    """对齐上游 `CapabilitiesConfig`：超长工具结果整理。

    字段顺序与上游一致。`files` 是文件工具、`planner_subagent` 是 Planner 子
    代理，两者对应上游专有子系统，插件不移植。
    """

    # 不移植：文件工具（宿主已有 astrbot_file_read_tool）
    # files: bool = False
    tool_result_condense: bool = False
    tool_result_condense_threshold: int = 3000
    # 不移植：Planner 子代理（见 parity「明确不移植」）
    # planner_subagent: bool = False


@dataclass
class AttentionDriftConfig:
    """对齐上游 `AttentionDriftConfig`：注意力漂移实验功能。"""

    enabled: bool = False
    drift_level: str = "scattered"
    anchor_policy: str = "balanced"
    reaction_style: str = "lively"


@dataclass
class MemoryIntegrationConfig:
    """跨会话可见性与人物事实写入，对齐上游 `a_memorix.integration`。"""

    person_fact_writeback_enabled: bool = True

    heuristic_memory_private_to_group_enabled: bool = False
    heuristic_memory_group_to_private_enabled: bool = False


@dataclass
class MemoryEpisodeConfig:
    """对齐上游 `a_memorix.episode` 里插件用到的部分。"""

    enabled: bool = True
    max_chars_per_call: int = 6000
    source_time_window_hours: float = 24.0


@dataclass
class MemoryPersonProfileConfig:
    """对齐上游 `a_memorix.person_profile` 里插件用到的部分。"""

    enabled: bool = True
    refresh_interval_minutes: int = 30


@dataclass
class MemoryParagraphVectorBackfillConfig:
    """对齐上游 `a_memorix.embedding.paragraph_vector_backfill`。"""

    enabled: bool = True
    interval_seconds: int = 60
    batch_size: int = 64
    max_retry: int = 5


@dataclass
class MemoryEmbeddingConfig:
    """对齐上游 `a_memorix.embedding` 里插件用到的部分。"""

    paragraph_vector_backfill: MemoryParagraphVectorBackfillConfig = field(
        default_factory=MemoryParagraphVectorBackfillConfig
    )


@dataclass
class MemoryAdvancedConfig:
    """对齐上游 `a_memorix.advanced` 里插件用到的部分。"""

    debug: bool = False


@dataclass
class MemoryPluginConfig:
    """对齐上游 `a_memorix.plugin`：长期记忆系统总开关。"""

    enabled: bool = True


@dataclass
class MemoryConfig:
    """对齐上游 `a_memorix` 中 `maisaka` 用到的部分。"""

    plugin: MemoryPluginConfig = field(default_factory=MemoryPluginConfig)
    integration: MemoryIntegrationConfig = field(default_factory=MemoryIntegrationConfig)
    embedding: MemoryEmbeddingConfig = field(default_factory=MemoryEmbeddingConfig)
    episode: MemoryEpisodeConfig = field(default_factory=MemoryEpisodeConfig)
    person_profile: MemoryPersonProfileConfig = field(
        default_factory=MemoryPersonProfileConfig
    )
    advanced: MemoryAdvancedConfig = field(default_factory=MemoryAdvancedConfig)


@dataclass
class TargetItem:
    platform: str
    item_id: str
    rule_type: str


@dataclass
class ExperimentalConfig:
    """对齐上游 `ExperimentalConfig` 里 `maisaka` 用到的部分。

    上游群聊与私聊各有独立的漂移配置。Focus 模式不移植，因此上游的
    `focus_on_private` 在这里没有对应字段。
    """

    # 开启后只随搜索结果加载定义，保持顶层声明不变，需要模型支持按回执调用未声明工具。
    tool_search_tail_loading: bool = False
    # 不移植：桌宠探索任务
    # desktop_pet_exploration_enabled: bool = False
    # 不移植：super_creative 系（外语生成再翻译，见差异 P25）
    # super_creative_mode: bool = False
    # super_creative_language: str = "ja-JP"
    passive_replyer: bool = False
    lightweight_private_chats: List[TargetItem] = field(default_factory=list)
    # 不移植：回复缓存模式（复用 Planner 请求快照，见差异 P25）
    # reply_cache: bool = False
    group_attention_drift: AttentionDriftConfig = field(default_factory=AttentionDriftConfig)
    private_attention_drift: AttentionDriftConfig = field(default_factory=AttentionDriftConfig)
    # 不移植：Focus 共享会话与多会话回复路由
    # focus_mode: bool = False
    # focus_on_private: bool = False
    # focus_chat_whitelist: List[str] = field(default_factory=list)
    # focus_groups: List[ChatStreamGroup] = field(default_factory=list)


@dataclass
class ProviderSelectionConfig:
    """插件自有的模型选择：决策、图片识别、学习各用一个 provider。

    上游按 `model_task_config` 给不同任务配模型，插件直接选 AstrBot 已注册的
    provider id，因此不复用上游结构。
    """

    planner_provider_id: str = ""
    vision_provider_id: str = ""
    learn_provider_id: str = ""


@dataclass
class DebugConfig:
    """对齐上游 `DebugConfig`。

    Planner 记录限制保留数，默认不保存工具结构化内容。
    """

    gemini_reply_compatibility: bool = False
    # 不移植：以下六项均为上游 CLI / 预览 / 兼容性开关，插件无对应前端，
    # 默认值照抄上游
    # enable_console_input: bool = True
    # show_maisaka_thinking: bool = False
    # save_maisaka_reasoning: bool = True
    # keep_prompt_preview_json_base64: bool = False
    # enable_llm_cache_stats: bool = False
    # force_plugin_compatibility: bool = False
    record_tool_structured_content: bool = False
    maisaka_prompt_preview_limit: int = 256


@dataclass
class PlannerToolsConfig:
    """插件自有的 planner 工具池开关。"""

    host_tools_enabled: bool = True


@dataclass
class TypoConfig:
    """插件自有的错别字后处理。

    上游把错别字放在内置插件 `chinese_typo` 里，不属于主配置；插件内联实现，
    生成参数与纠正开关都收在这里。
    """

    enabled: bool = True
    mode: str = "rule"
    correction_enabled: bool = True
    correction_probability: float = 0.5
    # 纠正消息是否引用出现错字的那条消息，以及引用概率。对齐上游
    # `chinese_typo` 的 `enable_correction_quote` / `correction_quote_probability`。
    correction_quote_enabled: bool = True
    correction_quote_probability: float = 1.0
    dictionary_probability: float = 0.1
    error_rate: float = 0.01
    word_replace_rate: float = 0.006
    tone_error_rate: float = 0.1
    min_freq: int = 9


@dataclass
class MemoryTuningConfig:
    """插件自有的记忆调优项。

    上游 `a_memorix` 只暴露总开关与检索参数，写入时机、注入条数、启发式召回
    的窗口与间隔都是插件为 AstrBot 宿主补的调度口径，因此单列一组。
    """

    persona_id: str = ""
    write_on_message: bool = True
    write_min_chars: int = 2
    inject_recall: bool = True
    inject_top_k: int = 6
    inject_max_chars: int = 1200
    episode_min_messages: int = 20
    agent_tools_enabled: bool = True
    query_default_limit: int = 5
    profile_injection: bool = True
    profile_injection_max: int = 3
    heuristic_recall_enabled: bool = False
    heuristic_cache_ttl_seconds: int = 300
    heuristic_window_size: int = 20
    heuristic_min_interval: int = 180
    heuristic_min_new_messages: int = 60
    heuristic_max_chars: int = 900
    # 启发式召回自己的条数上限，与普通注入的 `inject_top_k` 是两回事：
    # 上游 `heuristic_memory_recall_limit` 默认 3，粗排时取它的 4 倍。
    heuristic_recall_limit: int = 3
    cross_chat_enabled: bool = False


@dataclass
class GlobalConfig:
    """对齐上游 `global_config` 的顶层结构。"""

    bot: BotConfig = field(default_factory=BotConfig)
    personality: PersonalityConfig = field(default_factory=PersonalityConfig)
    chat: ChatConfig = field(default_factory=ChatConfig)
    capabilities: CapabilitiesConfig = field(default_factory=CapabilitiesConfig)
    experimental: ExperimentalConfig = field(default_factory=ExperimentalConfig)
    visual: VisualConfig = field(default_factory=VisualConfig)
    expression: ExpressionConfig = field(default_factory=ExpressionConfig)
    jargon: JargonConfig = field(default_factory=JargonConfig)
    emoji: EmojiConfig = field(default_factory=EmojiConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    response_post_process: ResponsePostProcessConfig = field(
        default_factory=ResponsePostProcessConfig
    )
    response_splitter: ResponseSplitterConfig = field(
        default_factory=ResponseSplitterConfig
    )
    a_memorix: MemoryConfig = field(default_factory=MemoryConfig)
    provider: ProviderSelectionConfig = field(default_factory=ProviderSelectionConfig)
    planner_tools: PlannerToolsConfig = field(default_factory=PlannerToolsConfig)
    typo: TypoConfig = field(default_factory=TypoConfig)
    memory_tuning: MemoryTuningConfig = field(default_factory=MemoryTuningConfig)
    debug: DebugConfig = field(default_factory=DebugConfig)
