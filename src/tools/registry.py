"""
工具箱：集中管理工具的登记、查询与调度。
所有工具挂到同一个实例上，Agent 循环只面向 ToolBox 编程。
"""

from .base import Tool


class ToolBox:
    """工具的登记处与调度台。"""

    def __init__(self) -> None:
        self._items: dict[str, Tool] = {}

    def mount(self, tool: Tool) -> None:
        """登记工具。同名重复登记直接报错，防止静默覆盖。"""
        if tool.name in self._items:
            raise ValueError(f"工具 '{tool.name}' 重复登记")
        self._items[tool.name] = tool

    def find(self, name: str) -> Tool | None:
        """按名取工具，不存在返回 None。"""
        return self._items.get(name)

    def names(self) -> list[str]:
        """列出全部已登记的工具名。"""
        return list(self._items)

    def specs(self) -> list[dict]:
        """导出全部工具的 function calling 定义，供模型侧使用。"""
        return [tool.function_spec() for tool in self._items.values()]

    def run(self, name: str, **kwargs: object) -> str:
        """
        按名执行工具。本方法永不抛异常：
        未登记、参数不对、内部崩溃，一律转成"错误"开头的文本返回，
        让模型把失败当作观察结果自行调整，循环不会被打断。
        """
        tool = self.find(name)
        if tool is None:
            return f"错误: 未找到名为 '{name}' 的工具"
        try:
            return str(tool.execute(**kwargs))
        except Exception as exc:
            return f"错误: 工具 '{name}' 运行异常 —— {type(exc).__name__}: {exc}"
