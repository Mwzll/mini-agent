"""
工具层单元测试：登记机制 + 三个内置工具的行为。
不涉及模型，纯离线。
"""

import pytest

from src.tools.calculator import CalculatorTool
from src.tools.registry import ToolBox


class TestToolBox:
    """工具登记与调度"""

    def test_mount_new_tool(self):
        """登记新工具应成功"""
        box = ToolBox()
        box.mount(CalculatorTool())
        assert box.find("calculator") is not None

    def test_mount_duplicate_rejected(self):
        """同名工具重复登记应报错（防静默覆盖）"""
        box = ToolBox()
        box.mount(CalculatorTool())
        with pytest.raises(ValueError, match="重复登记"):
            box.mount(CalculatorTool())

    def test_find_missing_returns_none(self):
        """查询未登记工具应返回 None"""
        assert ToolBox().find("nope") is None

    def test_run_unregistered_is_error_text(self):
        """调度未登记工具返回错误文本，不抛异常"""
        result = ToolBox().run("nope")
        assert result.startswith("错误")
        assert "未找到" in result

    def test_run_returns_string(self, toolbox):
        """工具执行结果必须是字符串"""
        result = toolbox.run("calculator", expression="2+2")
        assert isinstance(result, str)
        assert "4" in result

    def test_specs_shape(self, toolbox):
        """导出的 function calling 定义结构正确"""
        specs = toolbox.specs()
        assert len(specs) == 3
        for spec in specs:
            assert spec["type"] == "function"
            assert {"name", "description", "parameters"} <= set(spec["function"])

    def test_names(self, toolbox):
        """names 应包含全部已登记工具"""
        assert {"calculator", "search", "todo"} <= set(toolbox.names())


class TestCalculator:
    """计算器"""

    def test_add(self, toolbox):
        assert toolbox.run("calculator", expression="1+2") == "3"

    def test_precedence(self, toolbox):
        """验证运算符优先级"""
        assert toolbox.run("calculator", expression="1+2*3") == "7"

    def test_parentheses(self, toolbox):
        assert toolbox.run("calculator", expression="(1+2)*3") == "9"

    def test_division(self, toolbox):
        assert toolbox.run("calculator", expression="10/4") == "2.5"

    def test_division_by_zero(self, toolbox):
        assert "除数" in toolbox.run("calculator", expression="1/0")

    def test_blank_expression(self, toolbox):
        assert "空" in toolbox.run("calculator", expression="")

    def test_bad_syntax(self, toolbox):
        out = toolbox.run("calculator", expression="1++2")
        assert "解析" in out or "错误" in out

    def test_negative_number(self, toolbox):
        assert toolbox.run("calculator", expression="-5+3") == "-2"


class TestSearch:
    """mock 检索"""

    def test_exact_hit(self, toolbox):
        """词条精确命中"""
        out = toolbox.run("search", query="python")
        assert "Python" in out
        assert "Guido" in out

    def test_fuzzy_hit_by_value(self, toolbox):
        """关键词出现在正文里也能命中"""
        out = toolbox.run("search", query="容器")
        assert "搜索结果" in out

    def test_no_match(self, toolbox):
        """无命中时给出可检索关键词提示"""
        out = toolbox.run("search", query="zzznotexist")
        assert "未找到" in out


class TestTodo:
    """待办 CRUD"""

    def test_add(self, toolbox):
        items: list = []
        out = toolbox.run("todo", action="add", task="写周报", todo_list=items)
        assert "已添加" in out
        assert items[0]["task"] == "写周报"
        assert items[0]["done"] is False

    def test_list_empty(self, toolbox):
        assert "空" in toolbox.run("todo", action="list", todo_list=[])

    def test_list_items(self, toolbox):
        items = [
            {"id": 1, "task": "写周报", "done": False},
            {"id": 2, "task": "查天气", "done": True},
        ]
        out = toolbox.run("todo", action="list", todo_list=items)
        assert "写周报" in out
        assert "查天气" in out
        assert "✓" in out and "○" in out

    def test_done_by_index(self, toolbox):
        items = [{"id": 1, "task": "写周报", "done": False}]
        out = toolbox.run("todo", action="done", task="1", todo_list=items)
        assert "完成" in out
        assert items[0]["done"] is True

    def test_done_bad_index(self, toolbox):
        out = toolbox.run("todo", action="done", task="99", todo_list=[])
        assert "不存在" in out

    def test_done_by_keyword(self, toolbox):
        items = [{"id": 1, "task": "写周报", "done": False}]
        out = toolbox.run("todo", action="done", task="周报", todo_list=items)
        assert "完成" in out
        assert items[0]["done"] is True

    def test_bad_action(self, toolbox):
        out = toolbox.run("todo", action="boom", todo_list=[])
        assert "不支持" in out
