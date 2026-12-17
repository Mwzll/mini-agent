"""
聊天路由。
Agent 对话的两个入口：
  - POST /chat：发消息，session_id 为空则自动开新窗口
  - POST /sessions/{sid}：在既有窗口中继续对话
"""

import logging

from fastapi import APIRouter, Depends

from ..agent.loop import run_react_agent
from ..agent.tracer import TraceRecorder
from ..models import ChatIn, ChatOut
from .deps import make_toolbox, session_store

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatOut)
def post_chat(
    req: ChatIn,
    store=Depends(session_store),
) -> ChatOut:
    """
    发送消息给 Agent。

    参数:
        req.message: 用户输入
        req.session_id: 可选；为空则新开窗口

    返回:
        ChatOut: 回复 + session ID + 工具轨迹
    """
    if not req.message.strip():
        return ChatOut(reply="消息不能为空", session_id=req.session_id, trace="")

    session = store.resolve(req.session_id or None)
    session.ping()

    if not session.title:
        session.title = req.message[:50]

    return _dispatch(req.message, session)


@router.post("/sessions/{sid}", response_model=ChatOut)
def post_session_message(
    sid: str,
    req: ChatIn,
    store=Depends(session_store),
) -> ChatOut:
    """
    在指定窗口中继续对话，窗口必须已存在。

    参数:
        sid: session ID
        req.message: 用户输入

    返回:
        ChatOut: 回复 + 轨迹
    """
    session = store.fetch(sid)
    if session is None:
        return ChatOut(
            reply=f"session '{sid}' 不存在，请先通过 POST /chat 创建",
            session_id=sid,
            trace="",
        )

    if not req.message.strip():
        return ChatOut(reply="消息不能为空", session_id=sid, trace="")

    session.ping()
    return _dispatch(req.message, session)


def _dispatch(message: str, session) -> ChatOut:
    """
    占用窗口 → 跑 Agent 循环 → 封装响应。

    并发约束: 同一窗口同一时刻只处理一条消息；
    claim 失败直接返回"稍后再试"，无论成功失败都在 finally 里 free。

    参数:
        message: 用户输入
        session: Session 对象（messages / todo_list 的持有者）

    返回:
        ChatOut
    """
    if not session.claim():
        return ChatOut(
            reply="当前会话仍有请求在处理中，请稍后再试。",
            session_id=session.id,
            trace="",
        )

    try:
        recorder = TraceRecorder(session_id=session.id)
        try:
            answer = run_react_agent(
                user_text=message,
                toolbox=make_toolbox(),
                history=session.messages,
                todo_store=session.todo_list,
                tracer=recorder,
            )
        except Exception as exc:
            # 模型/网络层的最后一道兜底：把异常转成回复，不让 500 直接抛给用户
            answer = f"Agent 执行异常: {type(exc).__name__}: {exc}"
            recorder.close(answer)

        trace_log = recorder.render()
        logger.info("agent trace:\n%s", trace_log)

        return ChatOut(reply=answer, session_id=session.id, trace=trace_log)
    finally:
        session.free()
