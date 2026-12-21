import os
import sys
import tempfile

os.environ["DATABASE_URL"] = f"sqlite:///{tempfile.mkdtemp()}/test.db"
os.environ["ADMIN_API_KEY"] = "test-key"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fastapi.testclient import TestClient  # noqa: E402

from app.chunking import chunk_pages  # noqa: E402
from app.main import app  # noqa: E402

client = TestClient(app)
ADMIN = {"X-API-Key": "test-key"}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_chunking_overlap():
    text = " ".join(f"word{i}" for i in range(400))
    chunks = chunk_pages([(1, text)], chunk_words=180, overlap=40)
    assert len(chunks) >= 3
    assert chunks[0]["text"].split()[-1] in chunks[1]["text"]  # overlap present


def test_auth_required():
    assert client.post("/api/v1/demo/seed").status_code == 401
    assert client.post("/api/v1/documents/text",
                       json={"filename": "x.txt", "text": "hello world " * 5}).status_code == 401


def test_seed_and_chat_with_citation():
    r = client.post("/api/v1/demo/seed", headers=ADMIN)
    assert r.status_code == 200
    docs = client.get("/api/v1/documents").json()
    assert len(docs) >= 3 and all(d["is_demo"] for d in docs)
    r = client.post("/api/v1/chat", json={
        "question": "What is the delivery charge inside Dhaka?", "session_id": "s1"})
    body = r.json()
    assert body["grounded"] is True and body["citations"]
    assert "60" in body["answer"]
    assert body["citations"][0]["document"].endswith("DEMO.txt")


def test_unanswerable_refusal():
    r = client.post("/api/v1/chat", json={
        "question": "What is the stock price of Tesla and the weather on Mars?",
        "session_id": "s1"})
    body = r.json()
    assert body["answer"] == "I don't have that information in the uploaded documents."
    assert body["citations"] == [] and body["grounded"] is False


def test_history():
    rows = client.get("/api/v1/chat/history/s1").json()
    assert len(rows) >= 4 and rows[0]["role"] == "user"


def test_upload_txt_and_delete():
    r = client.post("/api/v1/documents/upload", headers=ADMIN,
                    files={"file": ("note.txt",
                                    b"The office parking permit costs 500 taka per month. "
                                    b"Apply at the front desk with your employee ID card.",
                                    "text/plain")})
    assert r.status_code == 200
    doc_id = r.json()["id"]
    r = client.post("/api/v1/chat", json={"question": "How much is the parking permit?"})
    assert "500" in r.json()["answer"]
    assert client.delete(f"/api/v1/documents/{doc_id}", headers=ADMIN).status_code == 200
    assert client.delete(f"/api/v1/documents/{doc_id}", headers=ADMIN).status_code == 404


def test_upload_rejects_bad_type():
    r = client.post("/api/v1/documents/upload", headers=ADMIN,
                    files={"file": ("evil.exe", b"MZ123", "application/octet-stream")})
    assert r.status_code == 415


def test_stats():
    body = client.get("/api/v1/stats").json()
    assert body["chunks_indexed"] == body["chunks"] > 0
