import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _get_env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name, default)
    return value


@dataclass(frozen=True)
class Settings:
    google_api_key: str | None
    gemini_model: str
    embeddings_model: str
    vector_db: str
    data_dir: str
    documents_dir: str
    metadata_dir: str
    vectorstore_dir: str
    chunk_size: int
    chunk_overlap: int
    retrieval_k: int
    score_threshold: float
    window_size: int
    max_context_chunks: int
    host: str
    port: int


# Load .env files ONCE at import time to avoid repeated parse warnings
_BACKEND_ENV = Path(__file__).resolve().parents[2] / ".env"
_ROOT_ENV = Path(__file__).resolve().parents[3] / ".env"
try:
    load_dotenv(dotenv_path=_BACKEND_ENV, override=False)
    load_dotenv(dotenv_path=_ROOT_ENV, override=False)
except Exception:
    # Ignore dotenv parsing errors; valid keys already in environment will still be used
    pass


def load_settings() -> Settings:
    data_dir = _get_env("DATA_DIR", "./data") or "./data"
    return Settings(
        google_api_key=_get_env("GOOGLE_API_KEY"),
        gemini_model=_get_env("GEMINI_MODEL", "gemini-flash-2.5") or "gemini-flash-2.5",
        embeddings_model=_get_env("EMBEDDINGS_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        or "sentence-transformers/all-MiniLM-L6-v2",
        vector_db=_get_env("VECTOR_DB", "chroma") or "chroma",
        data_dir=data_dir,
        documents_dir=os.path.join(data_dir, "documents"),
        metadata_dir=os.path.join(data_dir, "metadata"),
        vectorstore_dir=os.path.join(data_dir, "vectorstore"),
        chunk_size=int(_get_env("CHUNK_SIZE", "800") or 800),
        chunk_overlap=int(_get_env("CHUNK_OVERLAP", "120") or 120),
        retrieval_k=int(_get_env("RETRIEVAL_K", "5") or 5),
        score_threshold=float(_get_env("SCORE_THRESHOLD", "0.35") or 0.35),
        window_size=int(_get_env("WINDOW_SIZE", "1") or 1),
        max_context_chunks=int(_get_env("MAX_CONTEXT_CHUNKS", "6") or 6),
        host=_get_env("HOST", "0.0.0.0") or "0.0.0.0",
        port=int(_get_env("PORT", "8000") or 8000),
    )


