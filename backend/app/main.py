from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .core.logging import setup_logging
from .core.config import load_settings
from .api.chat import router as chat_router
from .api.documents import router as documents_router
from .api.admin import router as admin_router


def create_app() -> FastAPI:
    setup_logging()
    s = load_settings()
    app = FastAPI(title="RAG Backend", version="0.1.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(chat_router)
    app.include_router(documents_router)
    app.include_router(admin_router)

    @app.get("/")
    def root():
        return {"name": "RAG Backend", "status": "ok"}

    return app


app = create_app()



