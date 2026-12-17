"""
会话存储模块。
每个窗口一个独立 Session：自己的消息历史、自己的待办列表，互不可见。
纯内存 dict 存储，进程重启即失（演示项目，刻意不做持久化）。
"""

import time
import uuid
from dataclasses import dataclass, field

from ..agent.system_prompt import system_text


@dataclass
class Session:
    """
    一个独立窗口的完整上下文。

    id: 唯一标识（UUID4 前 12 位）
    title: 窗口标题（取首条用户输入前 50 字符）
    messages: OpenAI 格式消息历史（含 system 提示）
    todo_list: 本窗口私有的待办列表
    state: 占用状态（idle 空闲 / busy 正在处理请求）
    created_at / last_active: 创建与最后活跃时间戳
    """
    id: str
    title: str
    messages: list[dict] = field(default_factory=list)
    todo_list: list[dict] = field(default_factory=list)
    state: str = "idle"
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)

    def ping(self) -> None:
        """刷新最后活跃时间。"""
        self.last_active = time.time()

    def claim(self) -> bool:
        """
        尝试占用会话：idle → busy 成功返回 True；已 busy 返回 False。

        这是协作式的占用标记，不是线程锁——靠状态检查阻止同一窗口
        被两个请求同时写 messages/todo_list。
        """
        if self.state == "busy":
            return False
        self.state = "busy"
        return True

    def free(self) -> None:
        """释放占用，恢复 idle。"""
        self.state = "idle"


class SessionStore:
    """
    会话仓库：dict[str, Session]。
    窗口 1 与窗口 2 的历史、待办分别挂在各自 Session 上，天然隔离。
    """

    def __init__(self) -> None:
        self._pool: dict[str, Session] = {}

    def spawn(self, title: str = "") -> Session:
        """新建窗口，消息历史以 system 提示开头。"""
        sid = uuid.uuid4().hex[:12]
        session = Session(
            id=sid,
            title=title[:50],
            messages=[{"role": "system", "content": system_text()}],
        )
        self._pool[sid] = session
        return session

    def fetch(self, sid: str) -> Session | None:
        """按 ID 取窗口，不存在返回 None。"""
        return self._pool.get(sid)

    def resolve(self, sid: str | None) -> Session:
        """拿到已有窗口；ID 为空或未知则新建（/chat 的语义）。"""
        if sid and sid in self._pool:
            return self._pool[sid]
        return self.spawn()

    def drop(self, sid: str) -> bool:
        """删除窗口，返回是否真的删了。"""
        if sid in self._pool:
            del self._pool[sid]
            return True
        return False

    def all_sessions(self) -> list[Session]:
        """全部窗口，按最后活跃时间倒序。"""
        return sorted(
            self._pool.values(),
            key=lambda s: s.last_active,
            reverse=True,
        )

    def sweep(self, max_age_seconds: int = 3600) -> int:
        """清理超时未活跃的窗口，返回清理数量。"""
        now = time.time()
        stale = [
            sid
            for sid, s in self._pool.items()
            if now - s.last_active > max_age_seconds
        ]
        for sid in stale:
            del self._pool[sid]
        return len(stale)
