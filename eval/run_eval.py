"""Evaluation against seeded DEMO documents via FastAPI TestClient.

40 questions (eval/questions.json): 24 direct, 8 paraphrased, 8 unanswerable
(including near-miss questions whose fact is not in the documents, e.g. the
course fee). Metrics (measured, never estimated):

- retrieval hit (top-1 / top-k): expected document is the first citation /
  appears anywhere in the citations, for answerable questions.
- answer grounding: answer contains the expected fact string.
- citation-hit rate: top-1 retrieval AND grounding (the original metric).
- correct-refusal rate: unanswerable questions refused with zero citations.
- false refusals: answerable questions wrongly refused.

Retrieval is TF-IDF (lexical, not semantic embeddings), so paraphrases that
share few terms with the documents are expected to be the weak spot — they
are reported separately, not hidden in the average.

Run: python eval/run_eval.py   (extractive mode; no LLM API key needed)
"""
import json
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("DATABASE_URL", f"sqlite:///{tempfile.mkdtemp()}/eval.db")
os.environ.setdefault("ADMIN_API_KEY", "eval-key")
# Eval must measure the local extractive pipeline, never a paid LLM.
os.environ.pop("GEMINI_API_KEY", None)
os.environ.pop("OPENAI_API_KEY", None)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

client = TestClient(app)
client.post("/api/v1/demo/seed", headers={"X-API-Key": "eval-key"})
questions = json.loads((Path(__file__).parent / "questions.json").read_text())

cat = defaultdict(lambda: [0, 0])  # category -> [passed, total]
top1 = topk = grounded = hits = answerable = 0
refusals = unanswerable = false_refusals = 0

for q in questions:
    body = client.post("/api/v1/chat", json={"question": q["question"]}).json()
    refused = body["citations"] == [] and "don't have that information" in body["answer"]
    if q["answerable"]:
        answerable += 1
        docs = [c["document"] for c in body["citations"]]
        is_top1 = bool(docs) and q["expect_doc"] in docs[0]
        is_topk = any(q["expect_doc"] in d for d in docs)
        is_grounded = q["expect_in_answer"].lower() in body["answer"].lower()
        top1 += is_top1
        topk += is_topk
        grounded += is_grounded
        ok = is_top1 and is_grounded
        hits += ok
        false_refusals += refused
        cat[q["category"]][0] += ok
        cat[q["category"]][1] += 1
        print(f"[{'HIT ' if ok else 'MISS'}] ({q['category']}) {q['question']}"
              f" -> top1={is_top1} grounded={is_grounded} refused={refused}")
        if not ok:
            print(f"       answer: {body['answer'][:140]}")
    else:
        unanswerable += 1
        refusals += refused
        cat[q["category"]][0] += refused
        cat[q["category"]][1] += 1
        print(f"[{'REFUSED-OK' if refused else 'FAIL'}] ({q['category']}) {q['question']}")
        if not refused:
            print(f"       answer: {body['answer'][:140]}")


def pct(a, b):
    return f"{a}/{b} = {a / b:.1%}" if b else "n/a"


print(f"\nQuestions: {len(questions)} ({answerable} answerable, {unanswerable} unanswerable)")
for name in ("direct", "paraphrase", "unanswerable"):
    passed, total = cat[name]
    label = "correct refusal" if name == "unanswerable" else "citation-hit"
    print(f"  {name:13s} {label}: {pct(passed, total)}")
print(f"Retrieval hit top-1: {pct(top1, answerable)}")
print(f"Retrieval hit top-k: {pct(topk, answerable)}")
print(f"Answer grounding (expected fact in answer): {pct(grounded, answerable)}")
print(f"Citation-hit rate: {pct(hits, answerable)}")
print(f"Refusal correctness: {pct(refusals, unanswerable)}")
print(f"False refusals (answerable wrongly refused): {false_refusals}/{answerable}")
