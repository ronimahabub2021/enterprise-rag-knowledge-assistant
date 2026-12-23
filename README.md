# Enterprise RAG Knowledge Assistant

Document Q&A that answers **only from retrieved evidence** — every answer carries
source citations (document, page, chunk, score), and below the relevance
threshold it refuses instead of inventing an answer (near-miss questions that
share vocabulary with a document are a measured weak spot — see Evaluation).

> Demo documents are fictional **DEMO / SAMPLE data**, labelled in the UI and API.

## Problem → Solution → Result

**Problem:** Teams bury answers in policy PDFs and handbooks; staff waste time
searching, and generic chatbots hallucinate confident wrong answers.

**Solution:** Upload PDF/TXT/MD → text extraction → overlapping chunks →
TF-IDF vector index (local, no API key needed) → cosine retrieval → grounded
answer with citations, or an honest refusal below the relevance threshold.
Optional Gemini/OpenAI generation when a key is provided; extractive answers
otherwise, so it runs free and offline.

**Result (measured 2026-12-24):** 9/9 pytest tests pass; 40-question evaluation
on the seeded demo corpus: direct citation-hit **22/24**, paraphrase
citation-hit **2/8**, correct refusal **2/8** — the paraphrase and near-miss
refusal numbers are the honest TF-IDF limits, analysed in
[docs/evaluation.md](docs/evaluation.md).

## Architecture

```mermaid
flowchart LR
    U[User / Admin UI] -->|upload PDF TXT MD| API[FastAPI]
    U -->|question| API
    API --> EXTRACT[Text extraction pypdf]
    EXTRACT --> CHUNK[Chunking 180 words, 40 overlap]
    CHUNK --> STORE[(SQLite / PostgreSQL)]
    CHUNK --> VEC[TF-IDF vector store, numpy cosine]
    API -->|retrieve top-k| VEC
    VEC -->|score >= threshold| ANS[Extractive or optional Gemini/OpenAI answer]
    VEC -->|score < threshold| REF[Refusal, no citations]
    ANS --> CITE[Answer + citations]
```

Source: [docs/architecture/architecture.mmd](docs/architecture/architecture.mmd)

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
# open http://localhost:8000  → Seed demo documents → ask a question
```

Docker: `docker compose up --build` → http://localhost:8000

Tests + evaluation: `python -m pytest tests/ -q && python eval/run_eval.py`

## API

| Method | Endpoint | Auth | Purpose |
|---|---|---|---|
| GET | `/` | – | Web UI (upload, seed, ask, citations) |
| GET | `/health` | – | Status, counts, LLM mode |
| POST | `/api/v1/documents/upload` | X-API-Key | Upload PDF/TXT/MD (size-limited) |
| POST | `/api/v1/documents/text` | X-API-Key | Add a pasted-text document |
| GET | `/api/v1/documents` | – | List documents with chunk counts |
| DELETE | `/api/v1/documents/{id}` | X-API-Key | Delete document + chunks, reindex |
| POST | `/api/v1/demo/seed` | X-API-Key | Seed 3 DEMO/SAMPLE documents |
| POST | `/api/v1/chat` | – | `{question, session_id?}` → answer + citations |
| GET | `/api/v1/chat/history/{session_id}` | – | Conversation history |
| GET | `/api/v1/stats` | – | Document/chunk/message counts |

Chat response: `{answer, citations: [{document, chunk_id, page, snippet, score}],
session_id, answer_mode: extractive|gemini|openai|refusal, grounded}`

## Environment variables

See [.env.example](.env.example). Key ones: `ADMIN_API_KEY` (dev default
`dev-admin-key-change-me` — **change in production**), `DATABASE_URL`
(SQLite default, PostgreSQL-ready via SQLAlchemy), optional
`GEMINI_API_KEY` / `OPENAI_API_KEY`, `MAX_UPLOAD_MB`, `RETRIEVAL_THRESHOLD`.

## Tech stack & why

FastAPI + SQLAlchemy (SQLite default, Postgres-ready) · scikit-learn TF-IDF +
numpy cosine vector search (zero-cost, offline, no key) · pypdf extraction ·
static HTML/JS UI · Docker + GitHub Actions CI (pytest + eval).

## Evaluation (measured 2026-12-24)

`python eval/run_eval.py` — 40 questions over the 3 seeded DEMO/SAMPLE
documents, extractive mode, no LLM key. Full method and failure analysis:
[docs/evaluation.md](docs/evaluation.md).

| Category | Result |
|---|---|
| Direct citation-hit | 22/24 = 91.7% |
| Paraphrase citation-hit | 2/8 = 25.0% |
| Correct refusal (unanswerable, incl. near-miss) | 2/8 = 25.0% |
| Retrieval hit top-1 / top-k (answerable) | 27/32 = 84.4% |
| Answer grounding (answerable) | 24/32 = 75.0% |
| False refusals | 1/32 |

## Limitations (honest)

- **TF-IDF is lexical, not semantic** (measured: paraphrase citation-hit
  2/8, near-miss refusal 2/8 — retrieval scores of answerable paraphrases
  and unanswerable near-misses overlap, so threshold tuning cannot separate
  them). The `TfidfVectorStore` interface (`rebuild/search/size`) is the swap
  point for ChromaDB/Qdrant + sentence embeddings — not claimed as implemented.
- Index refits on each upload/delete: fine for hundreds of documents, not millions.
- Extractive answers quote source sentences; fluent synthesis needs an LLM key.
- No user accounts/RBAC beyond the admin API key; add real auth before exposing
  private documents publicly.
- Free-tier deploy (Render/HF Spaces): SQLite resets on redeploy unless a
  persistent disk / Neon Postgres is attached; cold starts apply.

## Roadmap

Semantic embeddings (Chroma/Qdrant) · reranking / answer verification for
near-miss refusal · per-user collections · streaming answers · evaluation on
a larger, messier corpus.

Demo video: script ready, recording **PENDING** ([docs/demo-script.md](docs/demo-script.md)).

## Author

Md. Roni Mahabub — AI Engineer | AI Automation Engineer, Bangladesh ·
[GitHub](https://github.com/ronimahabub2021) ·
[LinkedIn](https://www.linkedin.com/in/ronimahabub) · ronimahabub2021@gmail.com
