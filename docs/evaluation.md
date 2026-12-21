# Evaluation (measured 2026-12-21)

Method: `python eval/run_eval.py` seeds the 3 DEMO/SAMPLE documents, asks the
10 questions in `eval/questions.json` (8 answerable, 2 unanswerable) through
the real API, and checks: (a) top citation comes from the expected document
and the answer contains the expected fact; (b) unanswerable questions are
refused with zero citations.

Measured results on this machine (extractive mode, no LLM key):

- Citation-hit rate: **8/8 = 100%**
- Refusal correctness: **2/2 = 100%**

Honest scope: this is a small demo set over 3 short sample documents. It proves
the pipeline (chunk → index → retrieve → cite → refuse) works end to end; it is
not a benchmark against large or messy real-world corpora. TF-IDF retrieval is
lexical — paraphrases with no shared terms can miss; see README limitations.
