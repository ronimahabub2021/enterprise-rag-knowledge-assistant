# Enterprise RAG Knowledge Assistant

Document Q&A that answers **only from retrieved evidence** — with citations, or an honest refusal.

**[▶ Live demo](https://enterprise-rag-knowledge-assistant-qxzh.onrender.com)** (Render free tier — first load may take ~50s) · [Demo video](docs/demo-video.mp4) · [Evaluation analysis](docs/evaluation.md)

> **Headline result (measured 2026-12-24):** paraphrase citation-hit **7/8** after a hybrid-embeddings upgrade (was 2/8 with TF-IDF only); direct questions **24/24**. Near-miss refusal is still weak at **3/8** — measured and documented below, not hidden.
>
> Demo documents are fictional **DEMO / SAMPLE data**, labelled in the UI and API. An empty database auto-seeds those 3 DEMO documents on startup, so the live demo answers immediately. Stack: FastAPI · hybrid TF-IDF + static embeddings (numpy) · SQLite/PostgreSQL · Docker.

## The problem

Teams bury answers in policy PDFs, handbooks and FAQs. Staff waste time searching, and a generic chatbot makes it worse: it answers confidently even when the document does not contain the fact. For a small business or training institute in Bangladesh, the fix also has to be cheap — no paid vector database, no per-query API bill just to search your own documents.

## What I built

- Upload **PDF / TXT / MD** (or paste text) → extraction → overlapping chunks (180 words, 40 overlap) → hybrid index.
- Ask a question → fused retrieval → answer built from retrieved chunks, with **citations** (document, page, chunk, score, snippet).
- Below the relevance threshold, the system **refuses** instead of inventing an answer.
- Extractive answers by default (quotes source sentences, zero API key); optional Gemini/OpenAI grounded generation when a key is provided.
- Conversation history per session, admin API key for uploads, `/health` that honestly reports the active retrieval mode.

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

Diagram source: [docs/architecture/architecture.mmd](docs/architecture/architecture.mmd). Data flow: documents are chunked and indexed in memory; a question is embedded and TF-IDF-scored against every chunk, the fused score decides answer-vs-refusal, and citations travel with the answer so a human can verify it in one click.

## Key decisions & tradeoffs

- **Hybrid retrieval (0.7 embeddings + 0.3 TF-IDF), not embeddings alone.** Exact terms — names, codes, numbers — are where TF-IDF is strongest; paraphrases are where it fails. Fusion keeps both, and if the embedding model cannot load, the system falls back to TF-IDF-only instead of breaking.
- **Static embeddings (`potion-base-8M`, model2vec, ~30 MB, MIT, numpy-only) instead of a transformer encoder.** I tested bge-small and MiniLM: more RAM, no gain on this eval, real risk on a 512 MB free tier. The chosen model loads in ~1.5s cached; server RSS measured 243 MB.
- **Numpy cosine in memory, not ChromaDB/Qdrant.** For hundreds of documents a vector database is operational weight with no measured benefit. The store interface (`rebuild / search / size`) is the documented swap point if the corpus outgrows this.
- **Refusal by threshold, calibrated per mode** (hybrid 0.22, TF-IDF 0.08), with score distributions published in [docs/evaluation.md](docs/evaluation.md) — including where no threshold works.
- **Auto-seed DEMO corpus on empty DB** (`DEMO_SEED=off` disables; a non-empty corpus is never touched), because a live demo that answers nothing proves nothing. Demo data stays labelled everywhere.

## Measured results (2026-12-24)

40 questions over the 3 seeded DEMO documents, extractive mode, no LLM key — plus a held-out 15-question set written before tuning and never tuned against. Reproduce: `python eval/run_eval.py` · TF-IDF baseline: `EMBEDDINGS=off python eval/run_eval.py` · held-out: `python eval/run_eval.py eval/questions_heldout.json`.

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

Pytest: **17/17 pass** in both hybrid and TF-IDF (CI) modes. CI runs TF-IDF mode plus fake-embedder unit tests, so CI never downloads the model.

## What broke, and what I learned

The first eval exposed the real weakness: paraphrase questions scored **2/8** — ask with synonyms ("holiday time" instead of "annual leave") and TF-IDF simply does not see the match. That measurement, not a hunch, drove the embeddings upgrade that took paraphrase to **7/8** (held-out 6/10 → 9/10).

The harder lesson: **near-miss refusal barely moved (2/8 → 3/8; held-out 1/5 both modes).** A question about a document whose fact it does not contain ("what is the course fee?" when no fee is documented) scores as high as an answerable one — embeddings pull it closer, not further. The score distributions overlap in every mode, so threshold tuning would be overfitting. The honest fix is a reranker / answer-verification step, which is roadmap, not a claim.

## Honest limitations

- Near-miss refusal is weak (above). Extractive mode quotes source sentences, so it cannot invent a fact — but it can quote the wrong passage.
- Static embeddings are weaker than a transformer encoder; chosen for size and free-tier RAM.
- First hybrid run downloads the ~30 MB model from Hugging Face; an offline first run falls back to TF-IDF-only (`/health` reports the mode).
- Index refits on each upload/delete: fine for hundreds of documents, not millions. Vectors live in memory — this is not a vector database.
- No user accounts/RBAC beyond the admin API key. Free-tier SQLite resets on redeploy unless persistent storage is attached.

## Roadmap

Reranking / answer verification for near-miss refusal · transformer embeddings + a real vector store if corpus size demands it · per-user collections · streaming answers · evaluation on a larger, messier corpus.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
# open http://localhost:8000 → DEMO docs auto-seed → ask a question
```

Docker: `docker compose up --build` → http://localhost:8000
Tests + eval: `python -m pytest tests/ -q && python eval/run_eval.py`

## API

| Method | Endpoint | Auth | Purpose |
|---|---|---|---|
| GET | `/` | – | Web UI (upload, seed, ask, citations) |
| GET | `/health` | – | Status, counts, retrieval/LLM mode |
| POST | `/api/v1/documents/upload` | X-API-Key | Upload PDF/TXT/MD (size-limited) |
| POST | `/api/v1/documents/text` | X-API-Key | Add a pasted-text document |
| GET | `/api/v1/documents` | – | List documents with chunk counts |
| DELETE | `/api/v1/documents/{id}` | X-API-Key | Delete document + chunks, reindex |
| POST | `/api/v1/demo/seed` | X-API-Key | Seed 3 DEMO/SAMPLE documents |
| POST | `/api/v1/chat` | – | `{question, session_id?}` → answer + citations |
| GET | `/api/v1/chat/history/{session_id}` | – | Conversation history |
| GET | `/api/v1/stats` | – | Document/chunk/message counts |

Chat response: `{answer, citations: [{document, chunk_id, page, snippet, score}], session_id, answer_mode: extractive|gemini|openai|refusal, grounded}`

## Environment variables

See [.env.example](.env.example): `ADMIN_API_KEY` (dev default — **change in production**), `DATABASE_URL` (SQLite default, PostgreSQL-ready), `EMBEDDINGS` (`auto`|`on`|`off`), `EMBEDDING_MODEL` (default `minishlab/potion-base-8M`), `DEMO_SEED` (`auto` default, `off` disables), optional `GEMINI_API_KEY` / `OPENAI_API_KEY`, `MAX_UPLOAD_MB`, `RETRIEVAL_THRESHOLD` (unset = per-mode default).

## Author

Md. Roni Mahabub — AI Engineer | AI Automation Engineer, Bangladesh ·
[GitHub](https://github.com/ronimahabub2021) ·
[LinkedIn](https://www.linkedin.com/in/ronimahabub) ·
[Portfolio](https://ronimahabub2021.github.io/Roni-Mahabub/) ·
ronimahabub2021@gmail.com
