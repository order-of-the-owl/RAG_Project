import os
import json
import time
from typing import List, Dict, Any

import requests
import streamlit as st


def get_api_base_url() -> str:
    return os.getenv("API_BASE_URL", "http://localhost:8000")


def init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []  # list[dict(role, content, sources?, usedContext?)]
    # no per-session override; read from env only


def render_sidebar() -> None:
    with st.sidebar:
        st.subheader("Add documents")
        uploaded_files = st.file_uploader(
            "Upload files",
            type=["pdf", "txt", "md", "docx"],
            accept_multiple_files=True,
            help="Supported: PDF, TXT, MD, DOCX"
        )

        if uploaded_files:
            if st.button("Upload & Ingest", use_container_width=True):
                for f in uploaded_files:
                    upload_one_file(f, get_api_base_url())

        st.caption("Uploads will be ingested and embedded automatically.")


def upload_one_file(file, api_base: str) -> None:
    try:
        with st.spinner(f"Uploading {file.name}..."):
            files = {"file": (file.name, file.getvalue())}
            resp = requests.post(f"{api_base}/api/upload", files=files, timeout=120)
            if resp.status_code == 200:
                data = resp.json()
                st.success(f"Uploaded: {file.name} (status: {data.get('status','queued')})")
            else:
                st.error(f"Upload failed: {file.name} (status {resp.status_code})")
    except Exception as e:
        st.error(f"Error uploading {file.name}: {e}")


def render_header() -> None:
    st.set_page_config(page_title="RAG Chatbot", page_icon="💬", layout="wide")
    st.title("RAG Chatbot")
    st.caption("Ask questions, upload documents, and get grounded answers with citations.")


def render_chat() -> None:
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.messages:
            if msg.get("role") == "user":
                with st.chat_message("user"):
                    st.write(msg.get("content", ""))
            else:
                with st.chat_message("assistant"):
                    st.write(msg.get("content", ""))
                    provenance = msg.get("provenance") or {}
                    if provenance.get("type") == "documents":
                        docs = provenance.get("documents") or []
                        with st.expander("Sources"):
                            for name in docs:
                                st.write(f"- {name}")
                    elif provenance.get("type") == "general":
                        st.caption("Answered from general knowledge (no relevant documents).")

    user_input = st.chat_input("Type your message and press Enter...")
    if user_input:
        # Append user message
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.write(user_input)

        # Call backend
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = call_chat_api(get_api_base_url(), st.session_state.messages)
                if answer is not None:
                    content = answer.get("answer", "")
                    provenance = answer.get("provenance", {})
                    sources = answer.get("sources", [])
                    contexts = answer.get("contexts", [])
                    st.write(content)
                    if sources:
                        with st.expander("Sources and scores"):
                            for s in sources:
                                name = s.get("documentName", "Unknown")
                                idx = s.get("chunkIndex")
                                sc = s.get("score")
                                st.write(f"- {name} (chunk {idx}, score {sc})")
                    elif provenance.get("type") == "documents":
                        # Fallback to legacy provenance list
                        docs = provenance.get("documents") or []
                        with st.expander("Sources"):
                            for name in docs:
                                st.write(f"- {name}")
                    elif provenance.get("type") == "general":
                        st.caption("Answered from general knowledge (no relevant documents).")

                    if contexts:
                        with st.expander("Retrieved context"):
                            for c in contexts:
                                name = c.get("documentName", "Unknown")
                                idx = c.get("chunkIndex")
                                sc = c.get("score")
                                st.markdown(f"**{name}** (chunk {idx}{', score '+str(sc) if sc is not None else ''})")
                                st.code(c.get("text", ""))
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": content,
                        "provenance": provenance,
                    })
                else:
                    st.error("No response from server.")


def call_chat_api(api_base: str, history: List[Dict[str, Any]]) -> Dict[str, Any] | None:
    try:
        payload = {
            "message": history[-1]["content"] if history else "",
            "history": [
                {"role": m["role"], "content": m["content"]}
                for m in history[:-1]
                if m.get("role") in ("user", "assistant")
            ],
        }
        resp = requests.post(f"{api_base}/api/chat", json=payload, timeout=120)
        if resp.status_code == 200:
            return resp.json()
        return None
    except Exception:
        return None


def main() -> None:
    init_session_state()
    render_header()
    render_sidebar()
    render_chat()


if __name__ == "__main__":
    main()


