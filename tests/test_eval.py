"""
场景评估测试：按真实用户剧本串起多轮对话（mock 模型），
覆盖追问保持上下文、工具链式调用、多窗口隔离、错误恢复。
"""

import json
from unittest.mock import patch

from src.agent.loop import run_react_agent
from src.llm.client import ChatResult, Usage
from src.session.manager import SessionStore


def _reply(text=None, calls=None):
    return ChatResult(
        text=text,
        calls=calls,
        stop_reason="tool_calls" if calls else "stop",
        usage=Usage(),
        model="mock",
    )


def _call(name, args, cid="c1"):
    return {
        "id": cid,
        "name": name,
        "arguments": json.dumps(args, ensure_ascii=False),
    }


# =============================================================================
# 场景 1: 计算 → 追问 → 再计算
# =============================================================================


class TestChainCalculation:
    """用户的追问依赖上一轮的计算结果。"""

    @patch("src.agent.loop.ask_model")
    def test_calculate_then_followup(self, mock_model, toolbox):
        """
        用户: 1+2 等于多少 → Agent 调 calculator → 答 3
        用户: 再乘以 4 呢   → Agent 调 calculator(3*4) → 答 12
        """
        mock_model.side_effect = [
            _reply(calls=[_call("calculator", {"expression": "1+2"})]),
            _reply(text="1+2 等于 3"),
            _reply(calls=[_call("calculator", {"expression": "3*4"})]),
            _reply(text="3 乘以 4 等于 12"),
        ]

        history = [{"role": "system", "content": "你是助手"}]
        reply1 = run_react_agent("1+2 等于多少", toolbox, history)
        assert "3" in reply1

        reply2 = run_react_agent("再乘以 4 呢", toolbox, history)
        assert "12" in reply2

        user_msgs = [m for m in history if m["role"] == "user"]
        assert len(user_msgs) == 2
        assert "1+2" in user_msgs[0]["content"]
        assert "再乘以 4" in user_msgs[1]["content"]


# =============================================================================
# 场景 2: 搜索 → 追问细节
# =============================================================================


class TestSearchFollowup:
    """搜索之后的追问应能关联上下文。"""

    @patch("src.agent.loop.ask_model")
    def test_search_then_deep_dive(self, mock_model, toolbox):
        mock_model.side_effect = [
            _reply(calls=[_call("search", {"query": "docker"})]),
            _reply(text="Docker 是一个容器化平台..."),
            _reply(calls=[_call("search", {"query": "镜像 容器 区别"})]),
            _reply(text="镜像是只读模板，容器是运行实例..."),
        ]

        history = [{"role": "system", "content": "你是助手"}]
        reply1 = run_react_agent("什么是 Docker", toolbox, history)
        assert "Docker" in reply1

        reply2 = run_react_agent("那镜像和容器有什么区别", toolbox, history)
        assert "镜像" in reply2


# =============================================================================
# 场景 3: 待办全生命周期
# =============================================================================


class TestTodoLifecycle:
    """add → list → done → 再查，全程走 session 的待办列表。"""

    @patch("src.agent.loop.ask_model")
    def test_todo_full_lifecycle(self, mock_model, toolbox):
        todo_list: list = []

        mock_model.side_effect = [
            # 记三件事
            _reply(calls=[
                _call("todo", {"action": "add", "task": "买菜"}, "c1"),
                _call("todo", {"action": "add", "task": "写周报"}, "c2"),
                _call("todo", {"action": "add", "task": "健身"}, "c3"),
            ]),
            _reply(text="已添加三条待办"),
            # 查看待办
            _reply(calls=[_call("todo", {"action": "list"}, "c4")]),
            _reply(text="你有三条待办：1.买菜 2.写周报 3.健身"),
            # 完成第二条
            _reply(calls=[_call("todo", {"action": "done", "task": "2"}, "c5")]),
            _reply(text="已标记完成 #2 写周报"),
            # 追问未完成
            _reply(calls=[_call("todo", {"action": "list"}, "c6")]),
            _reply(text="未完成的有：买菜、健身"),
        ]

        history = [{"role": "system", "content": "你是助手"}]

        reply1 = run_react_agent("帮我记三件事：买菜、写周报、健身", toolbox, history, todo_list)
        assert "三条" in reply1 or "添加" in reply1
        assert len(todo_list) == 3

        reply2 = run_react_agent("我的待办有哪些", toolbox, history, todo_list)
        assert "买菜" in reply2

        reply3 = run_react_agent("把写周报标记完成", toolbox, history, todo_list)
        assert "完成" in reply3
        assert todo_list[1]["done"] is True

        reply4 = run_react_agent("还有哪些没完成", toolbox, history, todo_list)
        assert "买菜" in reply4 or "健身" in reply4


# =============================================================================
# 场景 4: 多窗口完全隔离（端到端）
# =============================================================================


class TestMultiWindow:
    """两个窗口各自完整对话，历史与待办互不干扰。"""

    @patch("src.agent.loop.ask_model")
    def test_two_windows_complete_isolation(self, mock_model, toolbox):
        store = SessionStore()
        win1 = store.spawn("窗口1-天气")
        win2 = store.spawn("窗口2-工作")

        # --- 窗口 1: 查天气 → 记待办 → 追问 ---
        mock_model.side_effect = [
            _reply(calls=[_call("search", {"query": "北京天气"})]),
            _reply(text="北京今天 15°C 阴天"),
            _reply(calls=[_call("todo", {"action": "add", "task": "买伞"})]),
            _reply(text="已添加待办：买伞"),
            _reply(text="建议带伞，阴天可能下雨"),
        ]
        r1 = run_react_agent("北京天气怎么样", toolbox, win1.messages)
        assert "15" in r1

        r1b = run_react_agent("记个待办买伞", toolbox, win1.messages, win1.todo_list)
        assert "买伞" in r1b or "添加" in r1b

        r1c = run_react_agent("需要带伞吗", toolbox, win1.messages)
        assert "伞" in r1c

        # --- 窗口 2: 记待办 → 追问周报格式 ---
        mock_model.side_effect = [
            _reply(calls=[_call("todo", {"action": "add", "task": "交周报"})]),
            _reply(text="已添加待办：交周报"),
            _reply(text="周报格式：本周完成、下周计划、风险点"),
        ]
        r2 = run_react_agent("记个待办交周报", toolbox, win2.messages, win2.todo_list)
        assert "交周报" in r2 or "添加" in r2

        r2b = run_react_agent("周报要写什么内容", toolbox, win2.messages)
        assert "周报" in r2b

        # --- 隔离验证 ---
        assert len(win1.todo_list) == 1
        assert win1.todo_list[0]["task"] == "买伞"
        assert len(win2.todo_list) == 1
        assert win2.todo_list[0]["task"] == "交周报"

        win1_text = str(win1.messages)
        assert "交周报" not in win1_text

        win2_text = str(win2.messages)
        assert "买伞" not in win2_text
        assert "天气" not in win2_text


# =============================================================================
# 场景 5: 错误恢复
# =============================================================================


class TestErrorRecovery:
    """工具失败后 Agent 应继续服务而非崩溃。"""

    @patch("src.agent.loop.ask_model")
    def test_calculator_error_then_continue(self, mock_model, toolbox):
        """
        100/0 报错 → Agent 解释原因 → 100/5 正常返回 20
        """
        mock_model.side_effect = [
            _reply(calls=[_call("calculator", {"expression": "100/0"})]),
            _reply(text="除数不能为零，请检查你的表达式"),
            _reply(calls=[_call("calculator", {"expression": "100/5"})]),
            _reply(text="100 除以 5 等于 20"),
        ]

        history = [{"role": "system", "content": "你是助手"}]
        reply1 = run_react_agent("100除以0", toolbox, history)
        assert "不能为零" in reply1 or "检查" in reply1

        reply2 = run_react_agent("那100除以5呢", toolbox, history)
        assert "20" in reply2


# =============================================================================
# 场景 6: 混合工具链
# =============================================================================


class TestMixedTools:
    """一轮对话内先后使用 search + calculator。"""

    @patch("src.agent.loop.ask_model")
    def test_search_then_calculate(self, mock_model, toolbox):
        mock_model.side_effect = [
            _reply(calls=[_call("search", {"query": "docker 镜像 大小"})]),
            _reply(calls=[_call("calculator", {"expression": "2.5/5"})]),
            _reply(text="每个镜像平均 500MB"),
        ]

        history = [{"role": "system", "content": "你是助手"}]
        reply = run_react_agent(
            "Docker 镜像平均多大，5个镜像2.5G平均多少", toolbox, history
        )
        assert "500" in reply or "0.5" in reply


# =============================================================================
# 场景 7: 长对话上下文保持
# =============================================================================


class TestContextPersistence:
    """五轮对话后仍能回忆起最开始的内容。"""

    @patch("src.agent.loop.ask_model")
    def test_long_conversation_context(self, mock_model, toolbox):
        session = SessionStore().spawn("长对话")

        # 预排 8 次模型调用: 轮1 纯文本, 轮2-4 各一次工具+回答, 轮5 纯文本
        mock_model.side_effect = [
            # 第 1 轮: 自我介绍
            _reply(text="我是 AI 助手"),
            # 第 2 轮: 计算
            _reply(calls=[_call("calculator", {"expression": "100+200"})]),
            _reply(text="100+200=300"),
            # 第 3 轮: 搜索
            _reply(calls=[_call("search", {"query": "fastapi"})]),
            _reply(text="FastAPI 是一个 Python Web 框架"),
            # 第 4 轮: 记待办
            _reply(calls=[_call("todo", {"action": "add", "task": "学习 FastAPI"})]),
            _reply(text="已添加待办：学习 FastAPI"),
            # 第 5 轮: 追问最初的问题
            _reply(text="你一开始问我是谁，我说我是 AI 助手"),
        ]

        r1 = run_react_agent("你是谁", toolbox, session.messages)
        assert "AI" in r1

        r2 = run_react_agent("帮我算 100+200", toolbox, session.messages)
        assert "300" in r2

        r3 = run_react_agent("FastAPI 是什么", toolbox, session.messages)
        assert "FastAPI" in r3

        r4 = run_react_agent(
            "帮我记下来：学习 FastAPI", toolbox, session.messages, session.todo_list
        )
        assert "FastAPI" in r4

        r5 = run_react_agent("我最开始问了你什么", toolbox, session.messages)
        assert "AI" in r5 or "你是谁" in r5

        user_msgs = [m["content"] for m in session.messages if m["role"] == "user"]
        assert len(user_msgs) == 5
