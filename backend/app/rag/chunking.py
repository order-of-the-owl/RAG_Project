from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from ..core.config import load_settings


def chunk_text(text: str) -> List[str]:
    s = load_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=s.chunk_size,
        chunk_overlap=s.chunk_overlap,
        separators=["\n\n", "\n", ". ", " "]
    )
    return splitter.split_text(text)



