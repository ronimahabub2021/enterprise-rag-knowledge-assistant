# Evaluation (measured 2026-12-24)

Method: `python eval/run_eval.py` seeds the 3 DEMO/SAMPLE documents and asks
the 40 questions in `eval/questions.json` through the real API (extractive
mode, no LLM key): 24 direct questions, 8 paraphrased questions (synonyms /
different wording), and 8 unanswerable questions — including near-miss
questions whose fact is *not* in the documents (course fee, salary, sick-leave
day count, office address, delivery to India, CEO name).

Metrics: retrieval hit top-1/top-k (expected document in citations), answer
grounding (expected fact string present in the answer), citation-hit
(top-1 + grounding), correct refusal (unanswerable refused with zero
citations), and false refusals (answerable wrongly refused).

## Measured results

| Category | Result |
|---|---|
| Direct citation-hit | **22/24 = 91.7%** |
| Paraphrase citation-hit | **2/8 = 25.0%** |
| Correct refusal (unanswerable) | **2/8 = 25.0%** |
| Retrieval hit top-1 (answerable) | 27/32 = 84.4% |
| Retrieval hit top-k (answerable) | 27/32 = 84.4% |
| Answer grounding (answerable) | 24/32 = 75.0% |
| Citation-hit overall (answerable) | 24/32 = 75.0% |
| False refusals | 1/32 |

## What this honestly shows

- **Direct questions work well** (22/24). The 2 misses retrieved the right
  document but the extractive sentence picker quoted neighbouring sentences
  instead of the exact fact.
- **Paraphrases are the weak spot** (2/8). TF-IDF is lexical, not semantic:
  "shipping to my home in the capital" shares almost no terms with "delivery
  charge inside Dhaka", so retrieval misses or returns the wrong document.
- **Near-miss refusal is weak** (2/8). Clearly off-topic questions (Bitcoin
  price, World Cup) are refused, but questions that share vocabulary with a
  document yet ask for a fact it does not contain (e.g. "How much is the
  course fee?") pass the 0.08 relevance threshold and get a cited answer that
  does not contain the asked fact. Measured top retrieval scores overlap
  heavily — unanswerable questions scored up to 0.264 while answerable
  paraphrases scored as low as 0.076 — so no threshold value separates them;
  tuning the threshold on this set would be overfitting, not a fix. The real
  fix is semantic embeddings + a reranker / answer-verification step
  (roadmap, not claimed as implemented).
- Top-1 equals top-k here because the 3 short demo documents produce one
  chunk each; this set does not test ranking inside a large corpus.

Honest scope: 40 questions over 3 short fictional DEMO/SAMPLE documents. This
proves the pipeline (chunk → TF-IDF index → retrieve → cite → refuse) works
end to end and measures exactly where lexical retrieval breaks; it is not a
benchmark against large or messy real-world corpora, and no accuracy claim
beyond this set is made.
