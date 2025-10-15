from typing import List, Dict, Any

from fastapi import APIRouter

from ..rag.retriever import retrieve, expand_context
from ..rag.vectorstore import get_neighbors
from ..rag.embeddings import embed_texts
from ..rag.llm import synthesize_answer
from ..core.config import load_settings


router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat")
def chat(body: Dict[str, Any]):
    message: str = body.get("message", "")
    history: List[Dict[str, str]] = body.get("history", [])
    if not message:
        return {"answer": "", "sources": [], "usedContext": False}

    s = load_settings()
    docs, metas, dists = retrieve(message)

    # Convert distance to score-like similarity; select top-N by score to prioritize best matches
    candidates = []
    for doc, meta, dist in zip(docs, metas, dists):
        score = 1.0 - float(dist) if dist is not None else 0.0
        if score >= s.score_threshold:
            candidates.append((score, doc, meta))

    # Sort by descending score and take top 3 to keep context focused
    candidates.sort(key=lambda x: x[0], reverse=True)
    top = candidates[:3]

    # Fallback: if nothing meets threshold, still use the best 1-2 chunks so we don't miss obvious matches
    if not top and docs:
        fallback_pairs = []
        for doc, meta, dist in zip(docs, metas, dists):
            score = 1.0 - float(dist) if dist is not None else 0.0
            fallback_pairs.append((score, doc, meta))
        fallback_pairs.sort(key=lambda x: x[0], reverse=True)
        top = fallback_pairs[:2]

    sources = []  # include documentName, chunkIndex, score
    context_chunks: List[str] = []
    contexts_payload: List[Dict[str, Any]] = []
    used_context = len(top) > 0
    for score, doc, meta in top:
        context_chunks.append(doc)
        src_name = meta.get("documentName") or meta.get("sourcePath")
        try:
            chunk_index = int(meta.get("chunkIndex", 0))
        except Exception:
            chunk_index = 0
        sources.append({
            "documentName": src_name,
            "chunkIndex": chunk_index,
            "score": round(float(score), 4),
        })
        contexts_payload.append({
            "text": doc,
            "documentName": src_name,
            "chunkIndex": chunk_index,
            "score": round(float(score), 4),
        })

    # Expand context with neighboring chunks (explicit metadata window fetch)
    if context_chunks:
        s = load_settings()
        seen_docs = set(context_chunks)
        for score, _, meta in top:
            doc_id = meta.get("documentId")
            base_idx = int(meta.get("chunkIndex", 0))
            neighbor_docs, neighbor_metas = get_neighbors(doc_id, base_idx, s.window_size)
            for nd, nm in zip(neighbor_docs, neighbor_metas):
                if nd in seen_docs:
                    continue
                context_chunks.append(nd)
                seen_docs.add(nd)
                # neighbor items are ancillary; include without score
                try:
                    n_chunk_index = int(nm.get("chunkIndex", 0)) if isinstance(nm, dict) else 0
                except Exception:
                    n_chunk_index = 0
                contexts_payload.append({
                    "text": nd,
                    "documentName": (nm.get("documentName") if isinstance(nm, dict) else None) or (nm.get("sourcePath") if isinstance(nm, dict) else None),
                    "chunkIndex": n_chunk_index,
                    "score": None,
                })
                if len(context_chunks) >= s.max_context_chunks:
                    break
            if len(context_chunks) >= s.max_context_chunks:
                break

    # provenance payload for client clarity
    if used_context:
        unique_docs = sorted({s.get("documentName", "Unknown document") for s in sources})
        provenance = {"type": "documents", "documents": unique_docs}
    else:
        provenance = {"type": "general"}

    try:
        answer = synthesize_answer(message, history, context_chunks)
        if not answer.strip():
            raise RuntimeError("Model returned empty response")
        return {
            "answer": answer,
            "sources": sources,
            "contexts": contexts_payload,
            "usedContext": used_context,
            "provenance": provenance,
        }
    except Exception as e:
        # Graceful fallback when LLM is not configured or fails; include error details
        err = str(e) or e.__class__.__name__
        fallback = (
            "LLM is not configured or failed to respond. "
            "Please set GOOGLE_API_KEY on the server and restart. "
            f"Details: {err}"
        )
        return {"answer": fallback, "sources": [], "usedContext": False, "provenance": {"type": "general"}, "error": err}


