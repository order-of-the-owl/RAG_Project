from fastapi import APIRouter, UploadFile, File, HTTPException

from ..services.storage import save_upload
from ..rag.pipeline import ingest_document


router = APIRouter(prefix="/api", tags=["documents"])


@router.post("/upload")
async def upload(file: UploadFile = File(...)):
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")
    doc_id, path = save_upload(file.filename, content)
    ingest_info = ingest_document(doc_id, path, file.content_type, original_filename=file.filename)
    return {
        "documentId": doc_id,
        "filename": file.filename,
        "size": len(content),
        "mimeType": file.content_type,
        "status": "ingested",
        "chunks": ingest_info.get("chunks", 0),
    }


