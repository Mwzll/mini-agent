"""
计算器工具：对带括号的四则运算表达式求值。
基于 ast.parse 做白名单求值，任何白名单之外的语法一律拒绝，杜绝 eval 注入。
"""

import ast
import operator
from collections.abc import Callable
from typing import Any

from .base import Tool

# --- 二元 / 一元运算符白名单 ---
# 只有加减乘除与一元取负；乘方、函数调用、属性访问等一律不放行
_BINARY_OPS: dict[type[ast.AST], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_UNARY_OPS: dict[type[ast.AST], Callable[[Any], Any]] = {
    ast.USub: operator.neg,
}


class CalculatorTool(Tool):
    """安全表达式计算器：解析成 AST 后逐节点白名单求值。"""

    @property
    def name(self) -> str:
        return "calculator"

    @property
    def description(self) -> str:
        return (
            "对数学表达式求值。"
            "支持加减乘除与括号，例如 '1+2*3'、'(10-3)/2'。"
            "不支持乘方、三角函数等扩展语法。"
        )

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "待求值的数学表达式，例如 '1+2*3' 或 '(10+5)/3'",
                },
            },
            "required": ["expression"],
        }

    def execute(self, expression: str) -> str:  # type: ignore[override]
        """求值入口：空表达式、语法错误、除零、非法语法分别给出可读错误。"""
        if not expression.strip():
            return "错误: 表达式为空"

        try:
            tree = ast.parse(expression.strip(), mode="eval")
            value = _walk(tree.body)
            # 整数值的浮点结果去掉小数尾巴（3.0 → 3）
            if isinstance(value, float) and value == int(value):
                value = int(value)
            return str(value)
        except SyntaxError:
            return f"错误: 表达式语法错误 —— '{expression}'"
        except ZeroDivisionError:
            return "错误: 除数不能为零"
        except ValueError as exc:
            return f"错误: {exc}"


def _walk(node: ast.AST) -> int | float:
    """
    递归求值单个 AST 节点，只放行 Expression / BinOp / UnaryOp / 数值常量。
    其他任何节点（调用、名称、属性……）都抛 ValueError。
    """
    if isinstance(node, ast.Expression):
        return _walk(node.body)

    if isinstance(node, ast.BinOp):
        handler = _BINARY_OPS.get(type(node.op))
        if handler is None:
            raise ValueError(f"不支持的运算符: {type(node.op).__name__}")
        return handler(_walk(node.left), _walk(node.right))

    if isinstance(node, ast.UnaryOp):
        negate = _UNARY_OPS.get(type(node.op))
        if negate is None:
            raise ValueError(f"不支持的运算符: {type(node.op).__name__}")
        return negate(_walk(node.operand))

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"不支持的值类型: {type(node.value).__name__}")

    raise ValueError(f"不支持的语法: {type(node).__name__}")
