"""
会话管理路由。
  - GET /sessions：列出全部窗口
  - GET /sessions/{sid}：查看窗口详情（消息历史 + 待办）
  - DELETE /sessions/{sid}：删除窗口
"""

from fastapi import APIRouter, Depends

from ..models import SessionSnapshot, SessionSummary
from .deps import session_store

router = APIRouter(prefix="/sessions", tags=["sessions"])


@router.get("", response_model=list[SessionSummary])
def browse_sessions(store=Depends(session_store)) -> list[SessionSummary]:
    """列出全部窗口，按最后活跃时间倒序。"""
    return [
        SessionSummary(
            id=s.id,
            title=s.title or "(空)",
            created_at=s.created_at,
            last_active=s.last_active,
        )
        for s in store.all_sessions()
    ]


@router.get("/{sid}", response_model=SessionSnapshot | dict)
def show_session(sid: str, store=Depends(session_store)) -> SessionSnapshot | dict:
    """查看窗口详情；不存在时返回错误信息 dict。"""
    session = store.fetch(sid)
    if session is None:
        return {"error": f"session '{sid}' 不存在"}

    return SessionSnapshot(
        id=session.id,
        title=session.title,
        messages=session.messages,
        todo_list=session.todo_list,
        created_at=session.created_at,
        last_active=session.last_active,
    )


@router.delete("/{sid}")
def remove_session(sid: str, store=Depends(session_store)) -> dict:
    """删除指定窗口。"""
    if store.drop(sid):
        return {"status": "deleted", "session_id": sid}
    return {"error": f"session '{sid}' 不存在"}
