from typing import Dict, Any, List

from ..ingestion.parser import load_text_from_path
from .chunking import chunk_text
from .embeddings import embed_texts
from .vectorstore import upsert_chunks


def ingest_document(
    document_id: str,
    path: str,
    mime_type: str | None = None,
    original_filename: str | None = None,
) -> Dict[str, Any]:
    text, detected_mime = load_text_from_path(path, mime_type)
    chunks = chunk_text(text)
    vectors = embed_texts(chunks)
    metadatas: List[Dict[str, Any]] = [
        {
            "documentId": document_id,
            "chunkIndex": i,
            "sourcePath": path,
            "documentName": original_filename,
        }
        for i in range(len(chunks))
    ]
    upsert_chunks(document_id, chunks, vectors, metadatas)
    return {"documentId": document_id, "chunks": len(chunks), "documentName": original_filename}


