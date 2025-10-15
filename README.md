## Mini RAG Application

A minimal Retrieval-Augmented Generation (RAG) system:
- Upload documents (PDF, DOCX, TXT) via UI
- Ingest with chunking and embeddings
- Retrieve top passages (embeddings with Chroma)
- Ask questions; answers cite sources with confidence scores

### Tech Stack
- Backend: FastAPI, ChromaDB, sentence-transformers
- Parsing: pypdf, python-docx
- Frontend: Streamlit
- LLM: Google Gemini (via `google-generativeai`)

### Setup

1) Python 3.12 recommended. Create/activate venv and install:

```bash
pip install requirements.txt
```

2) Environment variables (create `.env` in repo root or `backend/.env`):

```
GOOGLE_API_KEY=your_key_here
EMBEDDINGS_MODEL=sentence-transformers/all-MiniLM-L6-v2
VECTOR_DB=chroma
DATA_DIR=./data
CHUNK_SIZE=800
CHUNK_OVERLAP=120
RETRIEVAL_K=5
SCORE_THRESHOLD=0.35
WINDOW_SIZE=1
MAX_CONTEXT_CHUNKS=6
HOST=0.0.0.0
PORT=8000
```

### Run

Backend (FastAPI):

```bash
cd backend
python -m uvicorn app.main:app
```

Frontend (Streamlit):

```bash
cd frontend
python -m streamlit run streamlit_app.py
```

### Usage
1. In Streamlit sidebar, upload one or more PDF/DOCX/TXT files; they are ingested and embedded.
2. Ask a question in the chat box.
3. The assistant responds with an answer. Expand “Sources and scores” to see cited chunks and scores; expand “Retrieved context” to inspect the exact passages.

Example: After uploading a PDF on ML basics, ask: "What is supervised learning, according to the document?"

### Notes
- Only embeddings-based retrieval is enabled (no keyword TF‑IDF baseline).
- If `GOOGLE_API_KEY` is not set, the backend returns a friendly error message.

