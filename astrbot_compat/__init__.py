"""AstrBot 侧适配层：把宿主的事件、配置与消息提供成 `src/` 可直接读的形态。

这一层上游 MaiBot **没有对应物**：它是插件为适配 AstrBot 新增的一层，
是本插件唯一允许 `import astrbot` 的地方。`src/` 只从这里取宿主能力，
保证推理域与宿主可分离、可自测。

业务模块按上游 `src/` 的位置放在插件的 `src/` 下，与这里平级：

- `src/A_memorix/`     长期记忆内核
- `src/learners/`      表达与黑话学习
- `src/emoji_system/`  表情包
- `src/chinese_typo/`  错别字生成
- `src/chat/`          回复分句
- `src/storage/`       表达、黑话、表情包的持久化
- `src/maisaka/`       Maisaka 推理域

本层只做「把宿主能力翻译成 `src/` 需要的形状」：

- `common/`  ↔ `src/common/`：`MessageFilter`（上游 `MessageUtils` 的过滤词部分）
- `adapters/`：宿主原语（logger、数据目录），供 `src/common/` 转发
- `core/`：AstrBot 事件交接、请求装配与设置页接口。上游这部分散在
  `src/chat/` 的运行态与 `src/webui/`，依赖进程级对象，无法同名搬迁。
- `event/`   ↔ `src/chat/message_receive/`：消息链适配
- `utils/`：模板渲染、提示词覆盖与 schema 解析

改动某个模块前先确认它是否需要宿主能力：需要才放这里，纯业务逻辑放 `src/`。
不要在 docstring 里凭印象写「对齐上游 `xxx`」。

不在这里预先导入子包：`src/` 在导入期就会用到本层，若此处先把 `core/`
`event/` 一并拉起来，会形成「`src.common.logger` → 本层 → `core.entries` →
`event` → `src.chat` → `src.common.logger`」的循环。子包按需导入即可，
调用方一律写 `from .astrbot_compat.utils import ...` 这类显式路径。
"""