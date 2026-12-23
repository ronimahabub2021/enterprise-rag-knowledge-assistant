# Enterprise RAG Knowledge Assistant

Document Q&A that answers **only from retrieved evidence** — every answer carries
source citations (document, page, chunk, score), and below the relevance
threshold it refuses instead of inventing an answer (near-miss questions about
a document whose fact it does not contain are a measured weak spot — see
Evaluation).

> Demo documents are fictional **DEMO / SAMPLE data**, labelled in the UI and API.
> On startup, an empty database is auto-seeded with those 3 DEMO documents
> (so the public live demo answers immediately and hybrid embeddings activate);
> a non-empty corpus is never touched. Disable with `DEMO_SEED=off`.

## Problem → Solution → Result

**Problem:** Teams bury answers in policy PDFs and handbooks; staff waste time
searching, and generic chatbots hallucinate confident wrong answers.

**Solution:** Upload PDF/TXT/MD → text extraction → overlapping chunks →
hybrid index (TF-IDF + local static semantic embeddings, no API key needed)
→ fused cosine retrieval → grounded answer with citations, or an honest
refusal below the relevance threshold. `EMBEDDINGS=off` (or a failed model
load) falls back to TF-IDF-only. Optional Gemini/OpenAI generation when a key
is provided; extractive answers otherwise, so it runs free and offline after
a one-time ~30 MB embedding-model download.

**Result (measured 2026-12-24):** 17/17 pytest tests pass; 40-question
evaluation on the seeded demo corpus, hybrid vs TF-IDF-only: direct
citation-hit **24/24** (was 22/24), paraphrase citation-hit **7/8** (was
2/8), correct refusal **3/8** (was 2/8 — near-miss refusal remains the honest
weak spot). A held-out 15-question set (not tuned against): paraphrase 9/10
hybrid vs 6/10 TF-IDF, refusal 1/5 both. Full analysis:
[docs/evaluation.md](docs/evaluation.md).

## Architecture

```mermaid
flowchart LR
    U[User / Admin UI] -->|upload PDF TXT MD| API[FastAPI]
    U -->|question| API
    API --> EXTRACT[Text extraction pypdf]
    EXTRACT --> CHUNK[Chunking 180 words, 40 overlap]
    CHUNK --> STORE[(SQLite / PostgreSQL)]
    CHUNK --> VEC[Hybrid TF-IDF + static embeddings, numpy cosine]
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
# open http://localhost:8000  → DEMO docs auto-seed on first start → ask a question
```

Docker: `docker compose up --build` → http://localhost:8000

Tests + evaluation: `python -m pytest tests/ -q && python eval/run_eval.py`
(hybrid; first run downloads the ~30 MB embedding model).
TF-IDF baseline: `EMBEDDINGS=off python eval/run_eval.py`.
Held-out set: `python eval/run_eval.py eval/questions_heldout.json`.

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
(SQLite default, PostgreSQL-ready via SQLAlchemy), `EMBEDDINGS`
(`auto`|`on`|`off`), `EMBEDDING_MODEL` (default `minishlab/potion-base-8M`),
`DEMO_SEED` (`auto` default = seed DEMO docs when the DB is empty; `off`
disables), optional `GEMINI_API_KEY` / `OPENAI_API_KEY`, `MAX_UPLOAD_MB`,
`RETRIEVAL_THRESHOLD` (unset = per-mode default: hybrid 0.22, TF-IDF 0.08).

## Tech stack & why

FastAPI + SQLAlchemy (SQLite default, Postgres-ready) · hybrid retrieval:
scikit-learn TF-IDF + model2vec static embeddings (`potion-base-8M`, MIT,
~30 MB, numpy-only — no torch) fused 0.3/0.7, numpy cosine in memory (not a
vector database) · pypdf extraction · static HTML/JS UI · Docker + GitHub
Actions CI (pytest + eval in TF-IDF mode; embedding path unit-tested with a
fake embedder so CI never downloads the model).

## Evaluation (measured 2026-12-24)

`python eval/run_eval.py` — 40 questions over the 3 seeded DEMO/SAMPLE
documents, extractive mode, no LLM key; plus a held-out 15-question set.
Full method, score distributions and failure analysis:
[docs/evaluation.md](docs/evaluation.md).

| Category | TF-IDF only | Hybrid (default) |
|---|---|---|
| Direct citation-hit | 22/24 = 91.7% | **24/24 = 100%** |
| Paraphrase citation-hit | 2/8 = 25.0% | **7/8 = 87.5%** |
| Correct refusal (unanswerable, incl. near-miss) | 2/8 = 25.0% | 3/8 = 37.5% |
| Retrieval hit top-1 (answerable) | 27/32 = 84.4% | **32/32 = 100%** |
| Answer grounding (answerable) | 24/32 = 75.0% | **31/32 = 96.9%** |
| False refusals | 1/32 | **0/32** |
| Held-out paraphrase citation-hit | 6/10 = 60.0% | **9/10 = 90.0%** |
| Held-out correct refusal | 1/5 = 20.0% | 1/5 = 20.0% |

## Limitations (honest)

- **Near-miss refusal is weak in both modes** (hybrid 3/8 original, 1/5
  held-out): questions about a document whose fact it does not contain score
  as high as answerable ones — embeddings pull them closer, not further — so
  no threshold separates them. Fix needs a reranker / answer-verification
  step (roadmap, not claimed as implemented).
- Static embeddings are weaker than a transformer encoder (chosen for size:
  ~30 MB, no torch, free-tier RAM). Vectors live in memory with numpy cosine
  — not ChromaDB/Qdrant/a vector database; the store interface
  (`rebuild/search/size`) is the swap point if the corpus outgrows that.
- First hybrid run downloads the embedding model (~30 MB) from Hugging Face;
  offline first run falls back to TF-IDF-only (`/health` reports the mode).
- Index refits on each upload/delete: fine for hundreds of documents, not millions.
- Extractive answers quote source sentences; fluent synthesis needs an LLM key.
- No user accounts/RBAC beyond the admin API key; add real auth before exposing
  private documents publicly.
- Free-tier deploy (Render/HF Spaces): SQLite resets on redeploy unless a
  persistent disk / Neon Postgres is attached; cold starts apply.

## Roadmap

Reranking / answer verification for near-miss refusal · transformer
embeddings + a real vector store (Chroma/Qdrant) if corpus size demands it ·
per-user collections · streaming answers · evaluation on a larger, messier
corpus.

Demo video: script ready, recording **PENDING** ([docs/demo-script.md](docs/demo-script.md)).

## Author

Md. Roni Mahabub — AI Engineer | AI Automation Engineer, Bangladesh ·
[GitHub](https://github.com/ronimahabub2021) ·
[LinkedIn](https://www.linkedin.com/in/ronimahabub) · ronimahabub2021@gmail.com
