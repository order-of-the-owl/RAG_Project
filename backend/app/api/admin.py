from fastapi import APIRouter

from ..core.config import load_settings

router = APIRouter(prefix="/api", tags=["admin"])


@router.get("/health")
def health():
    s = load_settings()
    return {
        "status": "ok",
        "hasGoogleKey": bool(s.google_api_key),
        "geminiModel": s.gemini_model,
        "embeddingsModel": s.embeddings_model,
        "vectorDb": s.vector_db,
    }


