"""
依赖注入模块。
提供两类共享依赖：会话仓库单例、工具箱工厂。
路由通过 Depends() 获取；后续要换 Redis 存储时只需替换 session_store 的实现。
"""

from ..session.manager import SessionStore
from ..tools.calculator import CalculatorTool
from ..tools.registry import ToolBox
from ..tools.search import SearchTool
from ..tools.todo import TodoTool

# 会话仓库：进程级单例
_store: SessionStore | None = None


def session_store() -> SessionStore:
    """获取全局 SessionStore（懒加载，首次调用时创建）。"""
    global _store
    if _store is None:
        _store = SessionStore()
    return _store


def make_toolbox() -> ToolBox:
    """
    组装一个装好全部内置工具的 ToolBox。

    每次请求新建实例：todo 的数据本体通过参数注入，
    registry 本身不携带任何 session 状态，避免跨请求污染。
    """
    box = ToolBox()
    box.mount(CalculatorTool())
    box.mount(SearchTool())
    box.mount(TodoTool())
    return box
