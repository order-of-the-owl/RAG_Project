from typing import List, Dict
import logging

import google.generativeai as genai

from ..core.config import load_settings


def synthesize_answer(message: str, history: List[Dict[str, str]], context_chunks: List[str]) -> str:
    s = load_settings()
    if not s.google_api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set (backend .env or env var)")

    # Configure client each call to pick up env changes
    genai.configure(api_key=s.google_api_key)
    logging.getLogger(__name__).info(
        "Using Gemini model %s with API key length %s",
        s.gemini_model,
        len(s.google_api_key) if s.google_api_key else 0,
    )

    # Build a simple text prompt to avoid content format issues
    parts: List[str] = []
    parts.append(
        "You are a helpful assistant. Prefer the provided context over prior knowledge. "
        "If the context answers the question, follow it strictly and avoid contradicting it. "
        "If no relevant context exists, answer generally and note that no document context was used."
    )
    if context_chunks:
        joined = "\n\n".join([f"[Chunk {i}]\n{c}" for i, c in enumerate(context_chunks)])
        parts.append("Context:\n" + joined)
    parts.append("Question: " + message)
    prompt = "\n\n".join(parts)

    model_name = s.gemini_model or "gemini-2.5-flash"
    try:
        model = genai.GenerativeModel(model_name)
        resp = model.generate_content(prompt)
        return (resp.text or "").strip()
    except Exception as e:
        # If model not found/unsupported, fallback to a widely supported default
        fallback_model = "gemini-2.5-flash"
        if model_name != fallback_model:
            logging.getLogger(__name__).warning(
                "Model '%s' failed (%s). Falling back to '%s'.",
                model_name,
                str(e),
                fallback_model,
            )
            model = genai.GenerativeModel(fallback_model)
            resp = model.generate_content(prompt)
            return (resp.text or "").strip()
        raise


