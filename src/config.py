"""
全局配置模块。
用 pydantic-settings 从环境变量 / .env 文件读取，全项目共享同一份单例。
密钥只从环境注入，任何地方都不允许硬编码。
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class AppConfig(BaseSettings):
    """
    运行配置项。

    模型接入:
        llm_api_key: 模型服务密钥
        llm_base_url: OpenAI 兼容接口地址
        llm_model: 模型名
    运行上限:
        tool_round_cap: 单次请求允许的最大"执行工具"轮数
        repeat_guard: 连续多少轮完全相同的工具调用判定为原地打转
        history_round_cap: 上下文保留的最大对话轮数
        history_token_cap: 上下文 token 预算
    """

    # --- 模型接入 ---
    llm_api_key: str = "sk-xxx"
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"

    # --- 循环与上下文上限 ---
    tool_round_cap: int = 10  # 单次请求最多执行 10 轮工具
    repeat_guard: int = 5  # 相同调用连续 5 轮判定为原地打转
    history_round_cap: int = 20  # 上下文最多保留 20 轮对话
    history_token_cap: int = 8000  # 上下文 token 预算

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


# 进程级单例，整个项目共用
app_config = AppConfig()
