"""
搜索工具：内置 mock 语料的检索实现。
匹配规则：先精确命中词条，再做子串模糊匹配，最后提示可检索的关键词。
"""

from .base import Tool

# --- Mock 语料（模拟一个技术知识库） ---
_CORPUS: dict[str, str] = {
    "python": (
        "Python 是一种解释型、面向对象的高级编程语言，由 Guido van Rossum 于 1991 年发布。"
        "广泛用于 Web 开发、数据科学、AI 等领域。"
    ),
    "agent": (
        "AI Agent 是一种能够感知环境、自主决策、执行行动的智能体。"
        "核心组件包括：LLM（大脑）、工具（手脚）、记忆（经验）、规划（思考链）。"
    ),
    "fastapi": (
        "FastAPI 是一个现代、高性能的 Python Web 框架，基于 Starlette 和 Pydantic。"
        "支持自动生成 OpenAPI 文档、异步处理、类型校验。"
    ),
    "docker": (
        "Docker 是一个容器化平台，可以将应用及其依赖打包成镜像，在任意环境中一致运行。"
        "核心概念：镜像（Image）、容器（Container）、Dockerfile。"
    ),
    "git": (
        "Git 是一个分布式版本控制系统，由 Linus Torvalds 创建。"
        "核心操作：clone、add、commit、push、pull、branch、merge。"
    ),
}


class SearchTool(Tool):
    """mock 检索：在固定语料里做精确 + 模糊匹配。"""

    @property
    def name(self) -> str:
        return "search"

    @property
    def description(self) -> str:
        return (
            "在知识库中检索技术概念/工具/框架的说明。"
            "当前语料覆盖的关键词：python、agent、fastapi、docker、git 等。"
        )

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "检索关键词，例如 'python' 或 'docker'",
                },
            },
            "required": ["query"],
        }

    def execute(self, query: str) -> str:  # type: ignore[override]
        """三段式返回：精确命中 → 模糊命中列表 → 未命中提示。"""
        needle = query.strip().lower()

        hit = _CORPUS.get(needle)
        if hit:
            return f"[搜索结果] {query}: {hit}"

        related = [
            f"- {key}: {value}"
            for key, value in _CORPUS.items()
            if needle in key or needle in value
        ]
        if related:
            header = f"[搜索结果] 找到 {len(related)} 条与 '{query}' 相关的内容:\n"
            return header + "\n".join(related)

        return (
            f"[搜索结果] 未找到与 '{query}' 相关的内容。"
            f"可搜索的关键词: {', '.join(_CORPUS)}"
        )
