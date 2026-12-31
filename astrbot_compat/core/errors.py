"""对齐上游 `src/llm_models/exceptions.py`：模型请求层的异常转出。

上游把「响应里既无正文、也无思考内容、也没有工具调用」定义为
`EmptyResponseException`，并在 `llm_models/utils_model.py:1116` 单独重试：
空回复通常只是临时问题，按可重试错误处理，耗尽后抛 `ModelAttemptFailed`，
由调用点当作**已知的模型请求失败**安静退避（保留输入、等新消息），而不是
当成代码故障记 `logger.error`。

AstrBot 侧的对应异常是 `astrbot.core.exceptions.EmptyModelOutputError`，由
`provider/sources/{openai,openai_responses,anthropic,gemini}_source.py` 在解析
出空结果时抛出；核心 agent runner（`tool_loop_agent_runner.py:576`）同样对它
做了 3 次指数退避重试。插件绕过核心 runner 直连 provider，因此需要在本层
转出同一个异常类型并自行重试。
"""

from astrbot.core.exceptions import EmptyModelOutputError

__all__ = ["EmptyModelOutputError"]