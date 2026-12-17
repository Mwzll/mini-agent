"""
Agent 循环行为测试。
模型层全部 mock（patch src.agent.loop.ask_model），不碰网络。
"""

import json
from unittest.mock import patch

import src.agent.loop as loop_module
from src.agent.loop import run_react_agent
from src.agent.tracer import TraceRecorder
from src.llm.client import ChatResult, Usage
from src.tools.registry import ToolBox


def _reply(text=None, calls=None, stop="stop"):
    """快捷构造 ChatResult。"""
    return ChatResult(
        text=text,
        calls=calls,
        stop_reason=stop,
        usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        model="mock-model",
    )


def _call(name, args, cid="call_1"):
    """快捷构造拍平的工具调用条目。"""
    return {
        "id": cid,
        "name": name,
        "arguments": json.dumps(args, ensure_ascii=False),
    }


class TestBasicFlow:
    """基本对话流程"""

    @patch("src.agent.loop.ask_model")
    def test_plain_text_reply(self, mock_model, toolbox):
        """纯文本回复：模型直接给 content，不触发工具"""
        mock_model.return_value = _reply(text="你好，需要我做什么？")

        history = [{"role": "system", "content": "你是助手"}]
        reply = run_react_agent("你好", toolbox, history)

        assert "你好" in reply
        assert mock_model.call_count == 1

    @patch("src.agent.loop.ask_model")
    def test_one_tool_then_answer(self, mock_model, toolbox):
        """单次工具调用：先要工具，执行后拿到最终文本"""
        mock_model.side_effect = [
            _reply(calls=[_call("calculator", {"expression": "1+2"})], stop="tool_calls"),
            _reply(text="1+2 的结果是 3"),
        ]

        history = [{"role": "system", "content": "你是助手"}]
        run_react_agent("帮我算 1+2", toolbox, history)

        assert mock_model.call_count == 2
        tool_msgs = [m for m in history if m["role"] == "tool"]
        assert len(tool_msgs) == 1
        assert "3" in tool_msgs[0]["content"]

    @patch("src.agent.loop.ask_model")
    def test_two_tool_rounds(self, mock_model, toolbox):
        """连续两轮工具调用，结果都进历史"""
        mock_model.side_effect = [
            _reply(calls=[_call("calculator", {"expression": "2+2"})], stop="tool_calls"),
            _reply(calls=[_call("calculator", {"expression": "3*3"})], stop="tool_calls"),
            _reply(text="两道都算完了"),
        ]

        history = [{"role": "system", "content": "你是助手"}]
        run_react_agent("算 2+2 和 3*3", toolbox, history)

        assert len([m for m in history if m["role"] == "tool"]) == 2


class TestGuards:
    """步数与错误防线"""

    @patch("src.agent.loop.ask_model")
    def test_round_cap_forces_summary(self, mock_model, toolbox):
        """步数耗尽：模型一直要工具时，最终被收走工具强制总结"""
        looping = _reply(
            calls=[_call("calculator", {"expression": "1+1"}, "c1")],
            stop="tool_calls",
        )
        mock_model.side_effect = [looping, looping, _reply(text="基于已有结果，答案是 2")]

        original = loop_module.app_config.tool_round_cap
        loop_module.app_config.tool_round_cap = 2
        try:
            history = [{"role": "system", "content": "你是助手"}]
            run_react_agent("请计算", toolbox, history)
            assert mock_model.call_count >= 3  # 两轮工具 + 一次强制总结
        finally:
            loop_module.app_config.tool_round_cap = original

    @patch("src.agent.loop.ask_model")
    def test_tool_failure_does_not_crash_loop(self, mock_model, toolbox):
        """工具出错：错误文本回灌，循环继续"""
        mock_model.side_effect = [
            _reply(calls=[_call("calculator", {"expression": "1/0"})], stop="tool_calls"),
            _reply(text="除数不能为零，请检查表达式"),
        ]

        history = [{"role": "system", "content": "你是助手"}]
        run_react_agent("1 除以 0", toolbox, history)

        tool_msgs = [m for m in history if m["role"] == "tool"]
        assert len(tool_msgs) == 1
        assert "除数" in tool_msgs[0]["content"]

    @patch("src.agent.loop.ask_model")
    def test_plain_chat_without_tools(self, mock_model):
        """空工具箱 + 闲聊：一轮即结束"""
        mock_model.return_value = _reply(text="你好呀")

        reply = run_react_agent(
            "你好", ToolBox(), [{"role": "system", "content": "你是助手"}]
        )

        assert reply == "你好呀"
        assert mock_model.call_count == 1


class TestTraceRecording:
    """轨迹记录"""

    @patch("src.agent.loop.ask_model")
    def test_records_call(self, mock_model, toolbox):
        """轨迹应包含 session ID 与工具名"""
        mock_model.side_effect = [
            _reply(calls=[_call("calculator", {"expression": "2+3"})], stop="tool_calls"),
            _reply(text="结果是 5"),
        ]

        recorder = TraceRecorder(session_id="t-trace")
        run_react_agent(
            "算 2+3", toolbox, [{"role": "system", "content": "你是助手"}], tracer=recorder
        )

        log = recorder.render()
        assert "t-trace" in log
        assert "calculator" in log
        assert "2+3" in log or '"2+3"' in log

    @patch("src.agent.loop.ask_model")
    def test_zero_calls_trace(self, mock_model, toolbox):
        """无工具调用时轨迹也应正常收尾"""
        mock_model.return_value = _reply(text="好的")

        recorder = TraceRecorder(session_id="t-calm")
        run_react_agent(
            "随便聊聊", toolbox, [{"role": "system", "content": "你是助手"}], tracer=recorder
        )

        assert "t-calm" in recorder.render()
        assert "calls=0" in recorder.render()
