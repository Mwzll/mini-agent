"""
模型访问层。
对上层屏蔽 OpenAI 兼容服务之间的字段差异：
循环层只认 ChatResult / Usage，换供应商只需要改这个文件。
"""

import time
from dataclasses import dataclass

from openai import OpenAI

from ..config import app_config


@dataclass
class Usage:
    """一次模型调用的 token 消耗统计。"""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass
class ChatResult:
    """
    模型回复的统一形态。

    text: 文本回复（纯工具调用轮次可能为 None）
    calls: 拍平后的工具调用列表 [{id, name, arguments}]，无调用时为 None
    stop_reason: 供应商返回的停止原因（stop / tool_calls / length ...）
    usage: token 统计
    model: 实际使用的模型名
    reasoning_content: 思考过程（仅推理类模型提供，其余为 None）
    """
    text: str | None
    calls: list[dict] | None
    stop_reason: str
    usage: Usage
    model: str
    reasoning_content: str | None = None


# 进程级客户端：随本模块首次导入创建，读取当时的环境配置
_openai_client = OpenAI(
    api_key=app_config.llm_api_key,
    base_url=app_config.llm_base_url,
)


def ask_model(
    messages: list[dict],
    tools: list[dict] | None = None,
    max_retries: int = 2,
    temperature: float = 0.0,
) -> ChatResult:
    """
    发起一次对话补全并归一化返回。

    参数:
        messages: OpenAI 格式的消息列表
        tools: function calling 定义列表；None 表示本轮不给模型任何工具
        max_retries: 网络/服务端故障的重试次数
        temperature: 采样温度，默认 0 保证 Agent 决策稳定

    返回:
        ChatResult

    异常:
        RuntimeError: 重试耗尽仍失败
    """
    payload_tools = tools if tools else None
    tool_choice = "auto" if tools else None

    for attempt in range(max_retries + 1):
        try:
            raw = _openai_client.chat.completions.create(
                model=app_config.llm_model,
                messages=messages,
                tools=payload_tools,
                tool_choice=tool_choice,  # type: ignore[arg-type]
                temperature=temperature,
            )  # type: ignore[call-overload]

            message = raw.choices[0].message
            usage = raw.usage

            # 供应商的 tool_calls 嵌套过深，这里拍平成 {id, name, arguments}
            calls = None
            if message.tool_calls:
                calls = [
                    {
                        "id": item.id,
                        "name": item.function.name,
                        "arguments": item.function.arguments,
                    }
                    for item in message.tool_calls
                ]

            return ChatResult(
                text=message.content,
                calls=calls,
                stop_reason=raw.choices[0].finish_reason or "unknown",
                usage=Usage(
                    prompt_tokens=usage.prompt_tokens if usage else 0,
                    completion_tokens=usage.completion_tokens if usage else 0,
                    total_tokens=usage.total_tokens if usage else 0,
                ),
                model=raw.model,
                reasoning_content=getattr(message, "reasoning_content", None),
            )

        except Exception as exc:
            if attempt < max_retries:
                time.sleep(2 ** attempt)  # 指数退避: 1s → 2s
                continue
            raise RuntimeError(
                f"模型调用失败（已重试 {max_retries} 次）: {type(exc).__name__}: {exc}"
            ) from exc

    raise RuntimeError("模型调用未能完成")
