from typing import List

from sentence_transformers import SentenceTransformer

from ..core.config import load_settings


_model_cache: SentenceTransformer | None = None


def get_embeddings_model() -> SentenceTransformer:
    global _model_cache
    if _model_cache is None:
        s = load_settings()
        _model_cache = SentenceTransformer(s.embeddings_model)
    return _model_cache


def embed_texts(texts: List[str]) -> List[List[float]]:
    model = get_embeddings_model()
    vectors = model.encode(texts, normalize_embeddings=True, convert_to_numpy=False)
    return [list(map(float, v)) for v in vectors]



