"""
共享 Pydantic 请求/响应模型。
JSON 字段名即对外契约（/chat、/sessions 的调用方依赖它们），改名前先确认影响面。
"""

from pydantic import BaseModel


class ChatIn(BaseModel):
    """
    对话请求体。

    message: 用户输入文本
    session_id: 会话 ID，留空则新开一个窗口
    """

    message: str
    session_id: str = ""


class ChatOut(BaseModel):
    """
    对话响应体。

    reply: Agent 的最终回复
    session_id: 会话 ID（继续对话时回传）
    trace: 本轮工具调用轨迹，纯聊天时不含工具步骤
    """

    reply: str
    session_id: str
    trace: str


class SessionSummary(BaseModel):
    """GET /sessions 的列表项摘要。"""

    id: str
    title: str
    created_at: float
    last_active: float


class SessionSnapshot(BaseModel):
    """GET /sessions/{id} 的详情：完整消息历史 + 待办列表。"""

    id: str
    title: str
    messages: list[dict]
    todo_list: list[dict]
    created_at: float
    last_active: float
