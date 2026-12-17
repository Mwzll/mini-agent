"""
工具抽象基类。
一个工具 = 名称 + 描述 + 参数 Schema + 执行体，四要素缺一不可；
模型依据前三项决定"调不调、怎么调"，执行体由 ToolBox 调度。
"""

from abc import ABC, abstractmethod


class Tool(ABC):
    """所有工具的统一契约。"""

    @property
    @abstractmethod
    def name(self) -> str:
        """工具名，模型在 tool_calls 里引用这个名字。"""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """能力说明，模型据此判断适用场景。"""
        ...

    @property
    @abstractmethod
    def parameters(self) -> dict:
        """
        参数 JSON Schema，声明各参数的类型与必填性。
        例如: {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
        }
        """
        ...

    @abstractmethod
    def execute(self, **kwargs) -> str:
        """执行体：入参即 Schema 声明的字段，返回值必须是字符串。"""
        ...

    def function_spec(self) -> dict:
        """拼装成 OpenAI function calling 的单个工具定义，子类无需关心。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }
