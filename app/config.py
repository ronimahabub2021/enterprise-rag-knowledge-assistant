import os

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./rag_assistant.db")
# DEV DEFAULT ONLY — set a real ADMIN_API_KEY in production.
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "dev-admin-key-change-me")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "10"))
# Semantic embeddings: auto | on | off (off = TF-IDF-only fallback).
EMBEDDINGS = os.getenv("EMBEDDINGS", "auto")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "minishlab/potion-base-8M")
# Hybrid fusion weight for the embedding score (TF-IDF gets the rest).
HYBRID_EMBEDDING_WEIGHT = float(os.getenv("HYBRID_EMBEDDING_WEIGHT", "0.7"))
# Relevance threshold depends on the score scale of the active mode, so it
# defaults per mode (calibrated on eval/questions.json — see
# docs/evaluation.md; near-miss scores overlap answerable ones, so this is a
# trade-off, not a separator). RETRIEVAL_THRESHOLD overrides both.
TFIDF_THRESHOLD = 0.08
HYBRID_THRESHOLD = 0.22
_threshold_override = os.getenv("RETRIEVAL_THRESHOLD")
RETRIEVAL_THRESHOLD = float(_threshold_override) if _threshold_override else None
TOP_K = int(os.getenv("TOP_K", "4"))
CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "180"))
CHUNK_OVERLAP_WORDS = int(os.getenv("CHUNK_OVERLAP_WORDS", "40"))
REFUSAL = "I don't have that information in the uploaded documents."


def demo_seed_enabled() -> bool:
    """Auto-seed the labelled DEMO corpus on startup when the DB is empty.

    Default ON (auto) so the public demo works out of the box with no env
    setup; set DEMO_SEED=off to disable. Read dynamically so tests and
    deployments can toggle it without code changes. Seeding only ever
    happens into an empty documents table — never over a real corpus.
    """
    return os.getenv("DEMO_SEED", "auto").strip().lower() not in {
        "off", "false", "0", "no", "none"}
