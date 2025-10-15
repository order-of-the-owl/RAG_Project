from __future__ import annotations
from typing import List, Dict, Any, Tuple

import chromadb
from chromadb.utils import embedding_functions

from ..core.config import load_settings


_client_cache = None  # chromadb.PersistentClient


def get_client():  # -> chromadb.PersistentClient
    global _client_cache
    if _client_cache is None:
        s = load_settings()
        _client_cache = chromadb.PersistentClient(path=s.vectorstore_dir)
    return _client_cache


def get_collection() -> chromadb.Collection:
    client = get_client()
    return client.get_or_create_collection(name="documents")


def upsert_chunks(
    document_id: str,
    chunks: List[str],
    embeddings: List[List[float]],
    metadatas: List[Dict[str, Any]],
) -> None:
    col = get_collection()
    ids = [f"{document_id}:{i}" for i in range(len(chunks))]
    col.upsert(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=chunks)


def similarity_search(query_vector: List[float], k: int) -> Tuple[List[str], List[Dict[str, Any]], List[float]]:
    col = get_collection()
    res = col.query(query_embeddings=[query_vector], n_results=k)
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]
    return docs, metas, dists


def get_neighbors(document_id: str, center_index: int, window: int) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Fetch neighboring chunks around center_index within the same document.
    Returns (docs, metas) ordered by chunkIndex ascending.
    """
    if window <= 0:
        return [], []
    col = get_collection()
    start_idx = max(0, center_index - window)
    end_idx = center_index + window
    # Query by metadata range
    res = col.get(
        where={
            "$and": [
                {"documentId": document_id},
                {"chunkIndex": {"$gte": start_idx}},
                {"chunkIndex": {"$lte": end_idx}},
            ]
        },
        include=["documents", "metadatas"],
    )
    docs = res.get("documents", []) or []
    metas = res.get("metadatas", []) or []
    # Chroma returns flat lists for get(); sort them together by chunkIndex
    items = []
    for d, m in zip(docs, metas):
        if not isinstance(m, dict):
            continue
        try:
            idx = int(m.get("chunkIndex", -1))
        except Exception:
            idx = -1
        items.append((idx, d, m))
    items.sort(key=lambda x: x[0])
    ordered_docs = [d for _, d, _ in items]
    ordered_metas = [m for _, _, m in items]
    return ordered_docs, ordered_metas


