"""
Agent 自主循环（ReAct 模式）。
核心编排：接收输入 → 交给模型 → 解析意图 → 执行工具 → 回灌结果 → 循环，直到给出最终回答。

不依赖任何 agent 框架，全部手写；循环本身不持有状态，
session 的消息历史以引用传入并被原地追加——历史即记忆。
"""

import json

from ..config import app_config
from ..context.trimmer import compact_history
from ..llm.client import ask_model
from ..tools.registry import ToolBox
from .tracer import TraceRecorder


def run_react_agent(
    user_text: str,
    toolbox: ToolBox,
    history: list[dict],
    todo_store: list[dict] | None = None,
    tracer: TraceRecorder | None = None,
) -> str:
    """
    执行一轮完整的 ReAct 编排。

    流程:
        1. 用户输入追加进消息历史
        2. compact_history 压缩上下文（轮次 + token 双上限）
        3. ask_model 携带工具 Schema 调用模型——是否调用工具由模型决定
        4a. 模型只要文本 → 这就是最终答案，落历史并返回
        4b. 模型发起 tool_calls → 解析参数、执行工具、结果回灌 → 回到 2
        5. 连续重复调用被指纹检测拦截，或步数耗尽 → 注入提示强制模型总结

    参数:
        user_text: 用户输入
        toolbox: 工具箱（已登记全部可用工具）
        history: session 的消息历史，原地修改（这就是"记忆"的落点）
        todo_store: session 的待办列表，原地修改（todo 工具的数据本体）
        tracer: 轨迹记录器，传 None 则不记录

    返回:
        最终文本回复
    """
    # --- 1) 用户输入进入历史 ---
    history.append({"role": "user", "content": user_text})

    # --- 2) 进模型前先压缩一次 ---
    compact_history(history)

    # --- 3) 首次调用模型 ---
    specs = toolbox.specs()
    model_reply = ask_model(messages=history, tools=specs)
    reasoning = _pull_reasoning(model_reply)

    # --- 4) ReAct 循环：模型还要工具就一直执行-回灌-再问 ---
    rounds = 0
    recent_plans: list[tuple[str, ...]] = []  # 最近每轮的工具调用指纹

    while model_reply.calls and rounds < app_config.tool_round_cap:
        rounds += 1

        # assistant 的 tool_calls 请求先入历史，后面的 tool 消息才能按 id 配对
        history.append(_assistant_message(model_reply, reasoning))

        for call in model_reply.calls:
            tool_name = call["name"]
            try:
                tool_args = json.loads(call["arguments"])
            except (json.JSONDecodeError, TypeError):
                tool_args = {}  # 参数畸形时给空参，让工具层报错、模型下轮自行修正

            if tracer:
                tracer.begin_call(rounds, tool_name, tool_args)

            # todo 的数据本体挂在 session 上，这里按名注入，工具保持无状态
            if tool_name == "todo" and todo_store is not None:
                tool_args["todo_list"] = todo_store

            outcome = toolbox.run(tool_name, **tool_args)

            if tracer:
                # 约定：所有错误文本都以"错误"开头
                status = "error" if outcome.startswith("错误") else "success"
                tracer.end_call(rounds, outcome, status)

            history.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": outcome,
            })

        # 原地打转检测：最近 repeat_guard 轮指纹完全一致 → 注入提示并跳出
        recent_plans.append(tuple(_fingerprint(c) for c in model_reply.calls))
        if len(recent_plans) >= app_config.repeat_guard:
            window = recent_plans[-app_config.repeat_guard :]
            if all(plan == window[0] for plan in window):
                history.append({
                    "role": "user",
                    "content": (
                        "你连续多轮发起了完全相同的工具调用，已停止执行。"
                        "请依据已获取的信息，直接给出最终回答。"
                    ),
                })
                break

        # 压缩 → 下一轮模型调用
        compact_history(history)
        model_reply = ask_model(messages=history, tools=specs)
        reasoning = _pull_reasoning(model_reply)

    # --- 5) 步数耗尽仍在要工具 → 收走工具，强制总结 ---
    if model_reply.calls and rounds >= app_config.tool_round_cap:
        history.append(_assistant_message(model_reply, reasoning))
        history.append({
            "role": "user",
            "content": (
                "工具调用次数已达上限。请汇总以上全部工具结果，"
                "直接给出最终回答，不要再发起调用。"
            ),
        })
        compact_history(history)
        model_reply = ask_model(messages=history, tools=None)  # 不带工具，只能说话

    # --- 收尾：最终回答落历史，供后续追问 ---
    answer = model_reply.text or ""
    history.append({"role": "assistant", "content": answer})

    if tracer:
        tracer.close(answer)

    return answer


def _fingerprint(call: dict) -> str:
    """
    生成一次工具调用的指纹：工具名 + 参数排序序列化。
    键序无关，用于识别"同一件事反复做"；解析失败退化为字符串拼接。
    """
    raw = call.get("arguments", "{}")
    try:
        normalized = json.dumps(
            json.loads(raw) if isinstance(raw, str) else raw,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, json.JSONDecodeError):
        normalized = str(raw)
    return f"{call.get('name', '')}:{normalized}"


def _assistant_message(reply, reasoning: str | None = None) -> dict:
    """
    把模型回复组装回 OpenAI 协议的 assistant 消息。
    tool_calls 存在时，arguments 统一序列化成字符串（协议要求）；
    有思考过程时先放进 content，后续轮次仍能看到。
    """
    msg: dict = {"role": "assistant"}

    if reasoning:
        msg["content"] = reasoning

    if reply.calls:
        msg["tool_calls"] = [
            {
                "id": call["id"],
                "type": "function",
                "function": {
                    "name": call["name"],
                    "arguments": (
                        call["arguments"]
                        if isinstance(call["arguments"], str)
                        else json.dumps(call["arguments"], ensure_ascii=False)
                    ),
                },
            }
            for call in reply.calls
        ]
    elif reply.text:
        msg["content"] = reply.text

    return msg


def _pull_reasoning(reply) -> str | None:
    """提取思考过程；不同供应商支持程度不一，缺省 None。"""
    return getattr(reply, "reasoning_content", None)
