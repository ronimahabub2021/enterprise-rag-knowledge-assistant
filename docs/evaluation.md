# Evaluation (measured 2026-12-24)

Method: `python eval/run_eval.py` seeds the 3 DEMO/SAMPLE documents and asks
the 40 questions in `eval/questions.json` through the real API (extractive
mode, no LLM key): 24 direct, 8 paraphrased (synonyms / different wording),
8 unanswerable — including near-miss questions whose fact is *not* in the
documents (course fee, salary, sick-leave day count, office address, delivery
to India, CEO name). A second, held-out set (`eval/questions_heldout.json`:
10 fresh paraphrases + 5 unanswerable, written before the embeddings upgrade
was tuned and not tuned against) is reported separately below.

Metrics: retrieval hit top-1/top-k (expected document in citations), answer
grounding (expected fact string present in the answer), citation-hit
(top-1 + grounding), correct refusal (unanswerable refused with zero
citations), false refusals (answerable wrongly refused).

## Retrieval modes compared

- **TF-IDF only** (`EMBEDDINGS=off`): lexical, threshold 0.08. The original
  published baseline.
- **Hybrid** (`EMBEDDINGS=auto`, default): score =
  0.7 × static-embedding cosine + 0.3 × TF-IDF cosine, threshold 0.22, plus
  a relative citation filter (drop hits below 0.6 × top score) and semantic
  sentence picking for extractive answers. Embeddings:
  `minishlab/potion-base-8M` via model2vec — distilled static embeddings,
  MIT licence, ~30 MB download on first use, 256-dim, numpy-only inference
  (no torch, no API key). Vectors are held in memory and compared with numpy
  cosine; this is **not** ChromaDB/Qdrant or any vector database. If the
  model cannot load (e.g. offline first run), the app falls back to TF-IDF
  only and `/health` reports the active mode.

## Measured results — original 40 questions

| Category | TF-IDF only | Hybrid |
|---|---|---|
| Direct citation-hit | 22/24 = 91.7% | **24/24 = 100%** |
| Paraphrase citation-hit | 2/8 = 25.0% | **7/8 = 87.5%** |
| Correct refusal (unanswerable) | 2/8 = 25.0% | 3/8 = 37.5% |
| Retrieval hit top-1 (answerable) | 27/32 = 84.4% | **32/32 = 100%** |
| Retrieval hit top-k (answerable) | 27/32 = 84.4% | **32/32 = 100%** |
| Answer grounding (answerable) | 24/32 = 75.0% | **31/32 = 96.9%** |
| False refusals | 1/32 | **0/32** |

## Measured results — held-out 15 questions (not tuned against)

| Category | TF-IDF only | Hybrid |
|---|---|---|
| Paraphrase citation-hit | 6/10 = 60.0% | **9/10 = 90.0%** |
| Correct refusal (unanswerable) | 1/5 = 20.0% | 1/5 = 20.0% |
| Retrieval hit top-1 (answerable) | 7/10 = 70.0% | **10/10 = 100%** |
| Answer grounding (answerable) | 6/10 = 60.0% | **9/10 = 90.0%** |
| False refusals | 2/10 | **0/10** |

## Score distributions (top retrieval score, original 40)

| Category | TF-IDF | Embedding only | Hybrid (0.7/0.3) |
|---|---|---|---|
| Direct (answerable) | 0.114–0.440 | 0.349–0.726 | 0.291–0.640 |
| Paraphrase (answerable) | 0.076–0.205 | 0.312–0.578 | 0.249–0.448 |
| Unanswerable | 0.000–0.264 | 0.111–0.601 | 0.100–0.500 |

## What this honestly shows

- **Embeddings fix the paraphrase problem** (2/8 → 7/8 original, 6/10 → 9/10
  held-out; retrieval top-1 100% on both sets). "Shipping to my home in the
  capital" now finds the Dhaka delivery-charge chunk. The remaining
  paraphrase misses retrieve the right document but the extractive sentence
  picker quotes neighbouring sentences instead of the exact fact.
- **Near-miss refusal is still weak** (3/8 original, 1/5 held-out). Clearly
  off-topic questions (Bitcoin, World Cup, CEO) are refused, but questions
  that are *about* a document yet ask for a fact it does not contain (course
  fee, salary, sick-leave day count, office address, student discount) score
  as high as answerable questions in every mode — embeddings pull them
  *closer*, not further. The distributions above overlap heavily, so no
  threshold separates them; the hybrid threshold (0.22) was calibrated on
  the original 40 to refuse off-topic questions without false-refusing
  paraphrases, and the held-out refusal result (1/5) shows that calibration
  does not generalise to near-misses. The real fix is a reranker /
  answer-verification step (roadmap, not claimed as implemented).
- Top-1 equals top-k because the 3 short demo documents produce 4 chunks
  total; this set does not test ranking inside a large corpus.
- Cost of hybrid mode, measured locally: ~30 MB one-time model download,
  ~1.5 s cached model load, server RSS ~243 MB vs ~159 MB TF-IDF-only.
  CI runs TF-IDF mode (model download per run would be slow/flaky) with the
  embedding path covered by fake-embedder unit tests.

Honest scope: 55 questions over 3 short fictional DEMO/SAMPLE documents.
This proves the pipeline (chunk → hybrid index → retrieve → cite → refuse)
works end to end and measures where each retrieval mode breaks; it is not a
benchmark against large or messy real-world corpora, and no accuracy claim
beyond these sets is made.
