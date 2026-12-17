"""
会话层测试：数据模型、多窗口隔离、占用标记与 API 层并发行为。
"""

import time
from unittest.mock import patch

from src.session.manager import Session, SessionStore


class TestSessionModel:
    """Session 数据模型"""

    def test_defaults(self):
        """新 session 的字段默认值"""
        s = Session(id="abc", title="测试")
        assert s.id == "abc"
        assert s.title == "测试"
        assert s.messages == []
        assert s.todo_list == []
        assert s.state == "idle"

    def test_ping_bumps_activity(self):
        """ping 刷新活跃时间"""
        s = Session(id="abc", title="测试")
        before = s.last_active
        time.sleep(0.01)
        s.ping()
        assert s.last_active > before


class TestSessionStore:
    """SessionStore 增删查"""

    def test_spawn_injects_system_prompt(self):
        """新窗口的消息历史以 system 开头"""
        store = SessionStore()
        s = store.spawn("窗口")
        assert s.id
        assert s.title == "窗口"
        assert len(s.messages) >= 1
        assert s.messages[0]["role"] == "system"

    def test_fetch_existing_and_missing(self):
        store = SessionStore()
        s = store.spawn()
        assert store.fetch(s.id).id == s.id
        assert store.fetch("ghost") is None

    def test_resolve_new_when_blank(self):
        """ID 为空/None 都应开新窗口"""
        store = SessionStore()
        a = store.resolve(None)
        b = store.resolve("")
        assert a.id != b.id

    def test_resolve_reuses_existing(self):
        """传入已有 ID 应返回同一窗口，而不是新建"""
        store = SessionStore()
        s = store.spawn("已有")
        assert store.resolve(s.id).id == s.id

    def test_drop(self):
        store = SessionStore()
        s = store.spawn()
        assert store.drop(s.id) is True
        assert store.fetch(s.id) is None
        assert store.drop("ghost") is False

    def test_all_sessions_recent_first(self):
        """按最后活跃时间倒序"""
        store = SessionStore()
        store.spawn("旧")
        time.sleep(0.02)
        newer = store.spawn("新")
        assert store.all_sessions()[0].id == newer.id


class TestWindowIsolation:
    """多窗口隔离（核心用例）"""

    def test_two_windows_fully_isolated(self):
        """
        窗口1: 查天气 + 待办"买伞"
        窗口2: 写周报 + 待办"交周报"
        两个窗口的历史与待办互不可见。
        """
        store = SessionStore()

        w1 = store.spawn("窗口1")
        w1.messages.append({"role": "user", "content": "查天气"})
        w1.messages.append({"role": "assistant", "content": "福州 25°C 雷暴雨"})
        w1.todo_list.append({"id": 1, "task": "买伞", "done": False})

        w2 = store.spawn("窗口2")
        w2.messages.append({"role": "user", "content": "写周报"})
        w2.todo_list.append({"id": 1, "task": "交周报", "done": False})

        s1 = store.fetch(w1.id)
        s2 = store.fetch(w2.id)

        assert len(s1.messages) == 3  # system + user + assistant
        assert s1.todo_list[0]["task"] == "买伞"

        assert len(s2.messages) == 2  # system + user
        assert s2.todo_list[0]["task"] == "交周报"

        # 窗口 2 看不到窗口 1 的任何内容
        assert "查天气" not in str(s2.messages)
        assert "买伞" not in str(s2.todo_list)

    def test_follow_up_keeps_history(self):
        """同一窗口继续对话，历史完整保留"""
        store = SessionStore()
        s = store.spawn("追问")
        s.messages.append({"role": "user", "content": "什么是 Docker"})
        s.messages.append({"role": "assistant", "content": "Docker 是容器化平台"})

        again = store.resolve(s.id)
        again.messages.append({"role": "user", "content": "它比虚拟机好在哪"})

        asked = [m["content"] for m in again.messages if m["role"] == "user"]
        assert "什么是 Docker" in asked
        assert "它比虚拟机好在哪" in asked


class TestBusyFlag:
    """占用标记与 API 层并发行为"""

    def test_claim_free_cycle(self):
        """claim/free 的状态流转"""
        s = Session(id="t", title="t")
        assert s.claim() is True
        assert s.state == "busy"
        assert s.claim() is False  # 已占用，二次 claim 失败
        assert s.state == "busy"
        s.free()
        assert s.state == "idle"
        assert s.claim() is True  # 释放后可再次占用

    def test_multiple_cycles(self):
        s = Session(id="t", title="t")
        for _ in range(5):
            assert s.claim() is True
            s.free()
            assert s.state == "idle"

    @patch("src.api.chat.run_react_agent")
    def test_busy_request_rejected(self, mock_agent):
        """API 层：busy 窗口的新请求应被直接拒绝"""
        from src.api.chat import _dispatch

        s = SessionStore().spawn("占用")
        s.state = "busy"  # 手动置为 busy，模拟上一条消息还在处理

        resp = _dispatch("第二条消息", s)
        assert "稍后再试" in resp.reply
        assert resp.trace == ""
        mock_agent.assert_not_called()

    @patch("src.api.chat.run_react_agent")
    def test_success_frees_session(self, mock_agent):
        """API 层：正常处理完自动释放"""
        from src.api.chat import _dispatch

        mock_agent.return_value = "搞定"
        s = SessionStore().spawn("正常")

        resp = _dispatch("消息", s)
        mock_agent.assert_called_once()
        assert s.state == "idle"
        assert resp.reply == "搞定"

    @patch("src.api.chat.run_react_agent")
    def test_crash_still_frees_session(self, mock_agent):
        """API 层：Agent 抛异常时 finally 也要释放"""
        from src.api.chat import _dispatch

        mock_agent.side_effect = RuntimeError("模拟崩溃")
        s = SessionStore().spawn("崩溃")

        resp = _dispatch("消息", s)
        assert s.state == "idle"
        assert "异常" in resp.reply
