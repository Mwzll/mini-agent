"""
上下文压缩模块。
双层上限：对话轮数与 token 预算；以"整轮"为单位删除，
保证 assistant(tool_calls) 与 tool 结果永远成对出现；system 提示永不删除。
"""

import tiktoken

from ..config import app_config

# tiktoken 首次使用需要加载编码表（可能触发下载）；
# 离线环境加载失败时退化为字符数估算，保证压缩逻辑在任何环境可用。
_ENCODER = None
_ENCODER_UNAVAILABLE = False


def _encoder():
    """按需加载编码器；加载失败则记忆状态，后续直接走估算。"""
    global _ENCODER, _ENCODER_UNAVAILABLE
    if _ENCODER is None and not _ENCODER_UNAVAILABLE:
        try:
            _ENCODER = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _ENCODER_UNAVAILABLE = True
    return _ENCODER


def estimate_tokens(messages: list[dict]) -> int:
    """估算消息列表的 token 总量（编码器不可用时按字符数计）。"""
    total = 0
    for msg in messages:
        text = _text_of(msg)
        enc = _encoder()
        if enc is not None:
            total += len(enc.encode(text, disallowed_special=()))
        else:
            total += len(text)
    return total


def compact_history(
    messages: list[dict],
    round_cap: int | None = None,
    token_cap: int | None = None,
) -> list[dict]:
    """
    原地压缩历史消息，返回同一个列表。

    规则（按顺序执行）:
    1. user 消息条数超过 round_cap → 从最早的整轮开始删
    2. token 总量超过 token_cap → 继续按整轮删，删无可删即停
    3. messages[0] 的 system 提示永不参与删除
    """
    if round_cap is None:
        round_cap = app_config.history_round_cap
    if token_cap is None:
        token_cap = app_config.history_token_cap

    while _turn_count(messages) > round_cap:
        _drop_oldest_turn(messages)

    while estimate_tokens(messages) > token_cap:
        before = len(messages)
        _drop_oldest_turn(messages)
        if len(messages) == before:
            break  # 只剩 system，无从再删，防止死循环

    return messages


def recent_turns_digest(messages: list[dict]) -> str:
    """
    极简摘要：取最近几条用户输入拼成概览（基础方案，不做 LLM 压缩）。
    当前主流程未接线，保留给后续滚动摘要方案使用。
    """
    asked = [_text_of(m) for m in messages if _role_of(m) == "user" and _text_of(m)]
    if len(asked) <= 1:
        return ""

    lines = ["[历史对话摘要]"]
    for i, text in enumerate(asked[-5:], 1):
        short = text[:80] + "..." if len(text) > 80 else text
        lines.append(f"  {i}. {short}")
    return "\n".join(lines)


def _turn_count(messages: list[dict]) -> int:
    """轮数 = user 消息的条数。"""
    return sum(1 for m in messages if _role_of(m) == "user")


def _drop_oldest_turn(messages: list[dict]) -> None:
    """
    删除最早的一整轮：从第一个 user 起，到下一个 user 之前为止。
    一轮内 user → assistant(tool_calls) → tool → 回答 作为一个整体删除，
    避免拆散 tool_call_id 配对。只剩 system 时无从删起，直接返回。
    """
    if len(messages) <= 1:
        return

    start = 1  # 跳过 system
    while start < len(messages) and _role_of(messages[start]) != "user":
        start += 1
    if start >= len(messages):
        return

    end = start + 1
    while end < len(messages) and _role_of(messages[end]) != "user":
        end += 1

    del messages[start:end]


def _role_of(msg) -> str:
    """取消息角色，兼容 dict 与对象两种形态。"""
    if isinstance(msg, dict):
        return msg.get("role", "")
    return getattr(msg, "role", "")


def _text_of(msg) -> str:
    """取消息文本；content 为多段列表时拼接其中文本片段。"""
    if isinstance(msg, dict):
        content = msg.get("content", "")
    else:
        content = getattr(msg, "content", "")

    if isinstance(content, list):
        return "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return str(content or "")
