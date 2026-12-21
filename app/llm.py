"""Optional LLM answer generation (Gemini / OpenAI) grounded in retrieved chunks.

Only used when GEMINI_API_KEY or OPENAI_API_KEY is set. Any failure falls back
to the extractive answer — the app never depends on a paid API.
"""
import httpx

from . import config

SYSTEM = (
    "Answer ONLY from the numbered sources below. Cite sources like [1], [2]. "
    "If the sources do not contain the answer, reply exactly: "
    f'"{config.REFUSAL}" Never invent facts, prices, dates or policies.'
)


def generate(question, sources):
    """sources: list[str] chunk texts. Returns (text, mode) or (None, reason)."""
    context = "\n\n".join(f"[{i + 1}] {s}" for i, s in enumerate(sources))
    prompt = f"{SYSTEM}\n\nSources:\n{context}\n\nQuestion: {question}"
    try:
        if config.GEMINI_API_KEY:
            url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
                   f"{config.GEMINI_MODEL}:generateContent")
            r = httpx.post(url, params={"key": config.GEMINI_API_KEY}, timeout=30,
                           json={"contents": [{"parts": [{"text": prompt}]}]})
            r.raise_for_status()
            return r.json()["candidates"][0]["content"]["parts"][0]["text"].strip(), "gemini"
        if config.OPENAI_API_KEY:
            r = httpx.post("https://api.openai.com/v1/chat/completions", timeout=30,
                           headers={"Authorization": f"Bearer {config.OPENAI_API_KEY}"},
                           json={"model": config.OPENAI_MODEL, "temperature": 0,
                                 "messages": [{"role": "user", "content": prompt}]})
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip(), "openai"
    except Exception:
        return None, "llm_error_fallback"
    return None, "extractive"
