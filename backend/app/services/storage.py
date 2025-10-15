import os
import hashlib
from datetime import datetime
from typing import Tuple

from ..core.config import load_settings


def ensure_dirs() -> None:
    s = load_settings()
    os.makedirs(s.documents_dir, exist_ok=True)
    os.makedirs(s.metadata_dir, exist_ok=True)
    os.makedirs(s.vectorstore_dir, exist_ok=True)


def sha256_bytes(content: bytes) -> str:
    h = hashlib.sha256()
    h.update(content)
    return h.hexdigest()


def save_upload(filename: str, content: bytes) -> Tuple[str, str]:
    ensure_dirs()
    s = load_settings()
    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%S%fZ")
    safe_name = filename.replace("/", "_").replace("\\", "_")
    doc_id = sha256_bytes(content)[:16] + "-" + timestamp
    stored_name = f"{doc_id}__{safe_name}"
    dest_path = os.path.join(s.documents_dir, stored_name)
    with open(dest_path, "wb") as f:
        f.write(content)
    return doc_id, dest_path



