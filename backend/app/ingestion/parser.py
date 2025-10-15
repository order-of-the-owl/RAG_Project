from typing import Tuple

from pypdf import PdfReader
from docx import Document as DocxDocument


def load_text_from_path(path: str, mime_type: str | None = None) -> Tuple[str, str | None]:
    if path.lower().endswith(".pdf"):
        return _load_pdf(path), "application/pdf"
    if path.lower().endswith(".docx"):
        return _load_docx(path), "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    # default: txt/md
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read(), "text/plain"


def _load_pdf(path: str) -> str:
    reader = PdfReader(path)
    texts = []
    for page in reader.pages:
        texts.append(page.extract_text() or "")
    return "\n".join(texts)


def _load_docx(path: str) -> str:
    doc = DocxDocument(path)
    paras = [p.text for p in doc.paragraphs]
    return "\n".join(paras)



