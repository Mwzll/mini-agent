"""
FastAPI 应用入口。
只做编排：创建 app、注册路由、健康检查；业务逻辑都在 api/、agent/ 等子包里。
"""

from fastapi import FastAPI

from .api.chat import router as chat_router
from .api.sessions import router as sessions_router


def build_app() -> FastAPI:
    """
    组装 FastAPI 应用。

    新增业务模块时，在 api/ 下定义 router，然后在这里 include。
    """
    app = FastAPI(title="mini-agent", version="0.1.0")

    # --- 注册路由 ---
    app.include_router(chat_router)
    app.include_router(sessions_router)

    # --- 健康检查 ---
    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    return app


# uvicorn src.main:app 直接使用该实例
app = build_app()
