"""Evaluation against seeded DEMO documents via FastAPI TestClient.

Metrics (measured, never estimated):
- citation-hit rate: answerable questions whose top citation is from the
  expected document AND whose answer contains the expected fact.
- refusal correctness: unanswerable questions refused with zero citations.
Run: python eval/run_eval.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("DATABASE_URL", f"sqlite:///{tempfile.mkdtemp()}/eval.db")
os.environ.setdefault("ADMIN_API_KEY", "eval-key")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

client = TestClient(app)
client.post("/api/v1/demo/seed", headers={"X-API-Key": "eval-key"})
questions = json.loads((Path(__file__).parent / "questions.json").read_text())

hits = answerable = refusals = unanswerable = 0
for q in questions:
    body = client.post("/api/v1/chat", json={"question": q["question"]}).json()
    if q["answerable"]:
        answerable += 1
        ok = (bool(body["citations"])
              and q["expect_doc"] in body["citations"][0]["document"]
              and q["expect_in_answer"].lower() in body["answer"].lower())
        hits += ok
        print(f"[{'HIT ' if ok else 'MISS'}] {q['question']} -> {body['answer'][:110]}")
    else:
        unanswerable += 1
        ok = body["citations"] == [] and "don't have that information" in body["answer"]
        refusals += ok
        print(f"[{'REFUSED-OK' if ok else 'FAIL'}] {q['question']}")

print(f"\nCitation-hit rate: {hits}/{answerable} = {hits / answerable:.0%}")
print(f"Refusal correctness: {refusals}/{unanswerable} = {refusals / unanswerable:.0%}")
