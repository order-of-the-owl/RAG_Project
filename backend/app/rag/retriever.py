from typing import List, Dict, Any, Tuple, Set

from .embeddings import embed_texts
from .vectorstore import similarity_search
from ..core.config import load_settings


def retrieve(query: str) -> Tuple[List[str], List[Dict[str, Any]], List[float]]:
    s = load_settings()
    query_vec = embed_texts([query])[0]
    docs, metas, dists = similarity_search(query_vec, s.retrieval_k)
    return docs, metas, dists


def expand_context(
    docs: List[str],
    metas: List[Dict[str, Any]],
    dists: List[float],
) -> Tuple[List[str], List[Dict[str, Any]], List[float]]:
    s = load_settings()
    if not docs:
        return docs, metas, dists

    # Build index: documentId -> available (chunkIndex -> (doc, meta))
    by_doc: Dict[str, Dict[int, Tuple[str, Dict[str, Any]]]] = {}
    for doc, meta in zip(docs, metas):
        doc_id = meta.get("documentId")
        idx = int(meta.get("chunkIndex", 0))
        if not doc_id:
            continue
        by_doc.setdefault(doc_id, {})[idx] = (doc, meta)

    selected_docs: List[str] = []
    selected_meta: List[Dict[str, Any]] = []
    selected_dists: List[float] = []
    seen_keys: Set[Tuple[str, int]] = set()

    # Seed with originals (ordered by best distance first)
    best = list(zip(docs, metas, dists))
    # distances are lower-better; sort ascending
    best.sort(key=lambda x: float(x[2]) if x[2] is not None else 1.0)

    for base_doc, base_meta, base_dist in best:
        doc_id = base_meta.get("documentId")
        base_idx = int(base_meta.get("chunkIndex", 0))
        window = s.window_size
        # include base
        key = (doc_id, base_idx)
        if key not in seen_keys:
            selected_docs.append(base_doc)
            selected_meta.append(base_meta)
            selected_dists.append(base_dist)
            seen_keys.add(key)

        # include neighbors within window
        if doc_id in by_doc and window > 0:
            for offset in range(1, window + 1):
                for neighbor_idx in (base_idx - offset, base_idx + offset):
                    pair = by_doc[doc_id].get(neighbor_idx)
                    if pair is None:
                        continue
                    n_doc, n_meta = pair
                    n_key = (doc_id, neighbor_idx)
                    if n_key in seen_keys:
                        continue
                    selected_docs.append(n_doc)
                    selected_meta.append(n_meta)
                    selected_dists.append(base_dist)
                    seen_keys.add(n_key)

        if len(selected_docs) >= s.max_context_chunks:
            break

    return selected_docs, selected_meta, selected_dists



