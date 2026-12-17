"""
待办事项工具：待办的添加、查看、完成。
工具本身无状态——列表本体挂在 session 上，由 Agent 循环在调用前注入 todo_list 参数。
"""

from collections.abc import Callable

from .base import Tool


class TodoTool(Tool):
    """无状态待办 CRUD：所有写操作都落在注入进来的 todo_list 引用上。"""

    @property
    def name(self) -> str:
        return "todo"

    @property
    def description(self) -> str:
        return (
            "管理待办事项。action 取值: "
            "add —— 添加一条待办，需提供 task（待办内容）；"
            "list —— 列出全部待办（含已完成）；"
            "done —— 将待办标记完成，task 填序号或内容关键词。"
        )

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["add", "list", "done"],
                    "description": "操作类型: add=添加, list=查看, done=完成",
                },
                "task": {
                    "type": "string",
                    "description": "待办内容（add 必填；done 填序号或关键词；list 可省略）",
                },
            },
            "required": ["action"],
        }

    def execute(  # type: ignore[override]
        self, action: str, task: str = "", todo_list: list[dict] | None = None
    ) -> str:
        """操作分发：未知 action 返回可读错误，不会抛异常。"""
        items = todo_list if todo_list is not None else []

        handlers: dict[str, Callable[[str, list[dict]], str]] = {
            "add": self._add,
            "list": self._list,
            "done": self._done,
        }
        handler = handlers.get(action)
        if handler is None:
            return f"错误: 不支持的操作 '{action}'，支持: add / list / done"
        return handler(task, items)

    @staticmethod
    def _add(task: str, items: list[dict]) -> str:
        """追加一条待办；直接修改传入的列表引用。"""
        if not task.strip():
            return "错误: 待办内容不能为空"
        entry = {"id": len(items) + 1, "task": task.strip(), "done": False}
        items.append(entry)
        return f"已添加待办 #{entry['id']}: {entry['task']}"

    @staticmethod
    def _list(task: str, items: list[dict]) -> str:
        """格式化输出全部待办（task 在 list 操作下不使用，仅为统一处理器签名）。"""
        if not items:
            return "待办列表为空"

        lines = ["待办列表:"]
        for entry in items:
            mark = "✓" if entry["done"] else "○"
            lines.append(f"  [{mark}] #{entry['id']} {entry['task']}")
        return "\n".join(lines)

    @staticmethod
    def _done(task: str, items: list[dict]) -> str:
        """按序号精确完成；非数字时退化为关键词匹配，命中多条则要求指明序号。"""
        if not task.strip():
            return "错误: 请指定要完成的待办序号或关键词"

        # 1) 按序号
        if task.strip().isdigit():
            idx = int(task.strip()) - 1
            if 0 <= idx < len(items):
                items[idx]["done"] = True
                return f"已标记完成 #{idx + 1}: {items[idx]['task']}"
            return f"错误: 序号 {task} 不存在，共 {len(items)} 条待办"

        # 2) 按关键词
        matched = [entry for entry in items if task.strip() in entry["task"]]
        if not matched:
            return f"错误: 未找到包含 '{task}' 的待办"
        if len(matched) > 1:
            lines = [f"找到多条匹配 '{task}' 的待办，请指定序号:"]
            for entry in matched:
                lines.append(f"  #{entry['id']} {entry['task']}")
            return "\n".join(lines)

        matched[0]["done"] = True
        return f"已标记完成 #{matched[0]['id']}: {matched[0]['task']}"
