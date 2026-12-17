"""
pytest 共享夹具。
pyproject 里 pythonpath = ["."]，测试统一从项目根以 src.xxx 导入。
"""

import pytest


@pytest.fixture
def toolbox():
    """预装 calculator / search / todo 三个工具的 ToolBox。"""
    from src.tools.calculator import CalculatorTool
    from src.tools.registry import ToolBox
    from src.tools.search import SearchTool
    from src.tools.todo import TodoTool

    box = ToolBox()
    box.mount(CalculatorTool())
    box.mount(SearchTool())
    box.mount(TodoTool())
    return box
