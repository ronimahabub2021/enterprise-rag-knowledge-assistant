import io
import json
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from . import config, llm
from .chunking import chunk_pages
from .database import Base, SessionLocal, engine, get_db
from .models import Chunk, Document, Message
from .retrieval import HybridVectorStore
from .seed_data import DEMO_DOCS

Base.metadata.create_all(bind=engine)
store = HybridVectorStore()
log = logging.getLogger("rag.startup")
STATIC = Path(__file__).resolve().parent.parent / "static"


@asynccontextmanager
async def lifespan(_app):
    db = SessionLocal()
    try:
        # Seed the labelled DEMO corpus into an empty DB so the public demo
        # is usable (and hybrid embeddings activate) with no admin action.
        # Failure here must never crash-loop the service: log and continue
        # with whatever index rebuild manages (TF-IDF fallback included).
        try:
            seeded = auto_seed_if_empty(db)
            if seeded:
                log.info("Auto-seeded DEMO documents: %s", ", ".join(seeded))
        except Exception:
            log.exception("DEMO auto-seed failed; starting without it")
            db.rollback()
        store.rebuild(db)
    finally:
        db.close()
    yield


app = FastAPI(title="Enterprise RAG Knowledge Assistant", version="1.0.0",
              description="Answers only from retrieved document evidence, with citations.",
              lifespan=lifespan)


def require_admin(x_api_key: str = Header(default="")):
    if x_api_key != config.ADMIN_API_KEY:
        raise HTTPException(401, "Invalid or missing X-API-Key header")


# ---------- helpers ----------
def _ingest(db, filename, content_type, pages, is_demo=0, rebuild=True):
    chunks = chunk_pages(pages)
    if not chunks:
        raise HTTPException(422, "No extractable text found in document")
    doc = Document(filename=filename, content_type=content_type,
                   pages=len(pages), is_demo=is_demo)
    db.add(doc)
    db.flush()
    for c in chunks:
        db.add(Chunk(document_id=doc.id, page=c["page"],
                     position=c["position"], text=c["text"]))
    db.commit()
    if rebuild:
        store.rebuild(db)
    return doc, len(chunks)


def seed_demo_docs(db):
    """Seed any missing DEMO documents (idempotent by filename)."""
    created = []
    for filename, text in DEMO_DOCS:
        if db.query(Document).filter_by(filename=filename).first():
            continue
        _ingest(db, filename, "text/plain", [(1, text)], is_demo=1,
                rebuild=False)
        created.append(filename)
    if created:
        store.rebuild(db)
    return created


def auto_seed_if_empty(db, enabled=None):
    """Startup auto-seed: only into a completely empty documents table.

    Never seeds over/into an existing corpus and never deletes anything,
    so restarts are idempotent. Returns the filenames seeded ([] if the
    DB was non-empty or DEMO_SEED=off).
    """
    if enabled is None:
        enabled = config.demo_seed_enabled()
    if not enabled or db.query(Document).count() > 0:
        return []
    return seed_demo_docs(db)


def _doc_out(db, doc):
    return {"id": doc.id, "filename": doc.filename, "pages": doc.pages,
            "chunks": db.query(Chunk).filter_by(document_id=doc.id).count(),
            "is_demo": bool(doc.is_demo),
            "created_at": doc.created_at.isoformat() if doc.created_at else None}


# ---------- schemas ----------
class TextDocIn(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    text: str = Field(min_length=20)


class ChatIn(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    session_id: str | None = None
    top_k: int = Field(default=config.TOP_K, ge=1, le=10)


# ---------- routes ----------
@app.get("/health")
def health(db: Session = Depends(get_db)):
    return {"status": "ok", "documents": db.query(Document).count(),
            "chunks_indexed": store.size,
            "retrieval_mode": store.mode,
            "embeddings": store.embedder.status(),
            "demo_seed": "auto (seed DEMO docs when DB empty)"
                         if config.demo_seed_enabled() else "off",
            "demo_documents": db.query(Document).filter_by(is_demo=1).count(),
            "llm_mode": "gemini" if config.GEMINI_API_KEY else
                        "openai" if config.OPENAI_API_KEY else "extractive"}


@app.get("/")
def ui():
    return FileResponse(STATIC / "index.html")


@app.post("/api/v1/documents/upload", dependencies=[Depends(require_admin)])
async def upload(file: UploadFile = File(...), db: Session = Depends(get_db)):
    name = file.filename or "upload"
    ext = Path(name).suffix.lower()
    if ext not in {".pdf", ".txt", ".md"}:
        raise HTTPException(415, "Only PDF, TXT and MD files are supported")
    raw = await file.read()
    if len(raw) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File exceeds {config.MAX_UPLOAD_MB} MB limit")
    if ext == ".pdf":
        from pypdf import PdfReader
        try:
            reader = PdfReader(io.BytesIO(raw))
            pages = [(i + 1, p.extract_text() or "") for i, p in enumerate(reader.pages)]
        except Exception:
            raise HTTPException(422, "Could not read PDF file")
    else:
        pages = [(1, raw.decode("utf-8", errors="replace"))]
    doc, n = _ingest(db, name, file.content_type or "text/plain", pages)
    return {**_doc_out(db, doc), "chunks_created": n}


@app.post("/api/v1/documents/text", dependencies=[Depends(require_admin)])
def add_text(payload: TextDocIn, db: Session = Depends(get_db)):
    doc, n = _ingest(db, payload.filename, "text/plain", [(1, payload.text)])
    return {**_doc_out(db, doc), "chunks_created": n}


@app.get("/api/v1/documents")
def list_documents(db: Session = Depends(get_db)):
    return [_doc_out(db, d) for d in db.query(Document).order_by(Document.id).all()]


@app.delete("/api/v1/documents/{doc_id}", dependencies=[Depends(require_admin)])
def delete_document(doc_id: int, db: Session = Depends(get_db)):
    doc = db.get(Document, doc_id)
    if not doc:
        raise HTTPException(404, "Document not found")
    db.delete(doc)
    db.commit()
    store.rebuild(db)
    return {"deleted": doc_id}


@app.post("/api/v1/demo/seed", dependencies=[Depends(require_admin)])
def seed_demo(db: Session = Depends(get_db)):
    created = seed_demo_docs(db)
    return {"seeded": created, "note": "DEMO/SAMPLE data — fictional, for demonstration only"}


@app.post("/api/v1/chat")
def chat(payload: ChatIn, db: Session = Depends(get_db)):
    session_id = payload.session_id or uuid.uuid4().hex[:16]
    hits = store.search(payload.question, top_k=payload.top_k)
    hits = [(cid, s) for cid, s in hits if s >= store.threshold]
    if hits and store.hybrid_active:
        # Hybrid scores compress upward; also drop citations far below the
        # best hit so answers are not padded with weakly related chunks.
        hits = [(cid, s) for cid, s in hits if s >= 0.6 * hits[0][1]]
    citations, sources = [], []
    for cid, score in hits:
        chunk = db.get(Chunk, cid)
        if not chunk:
            continue
        citations.append({"document": chunk.document.filename, "chunk_id": chunk.id,
                          "page": chunk.page, "score": round(score, 4),
                          "snippet": chunk.text[:280]})
        sources.append(chunk.text)
    if not citations:
        answer, mode = config.REFUSAL, "refusal"
    else:
        generated, mode = llm.generate(payload.question, sources)
        if generated:
            answer = generated
            if config.REFUSAL in answer:
                citations = []
        else:
            parts = []
            for i, src in enumerate(sources[:3]):
                for sentence in store.pick_sentences(src, payload.question,
                                         3 if store.hybrid_active else 2):
                    parts.append(f"{sentence} [{i + 1}]")
            answer = " ".join(parts) if parts else config.REFUSAL
            if answer == config.REFUSAL:
                citations = []
    db.add(Message(session_id=session_id, role="user", content=payload.question))
    db.add(Message(session_id=session_id, role="assistant", content=answer,
                   citations_json=json.dumps(citations)))
    db.commit()
    return {"answer": answer, "citations": citations, "session_id": session_id,
            "answer_mode": mode, "grounded": bool(citations)}


@app.get("/api/v1/chat/history/{session_id}")
def history(session_id: str, db: Session = Depends(get_db)):
    rows = (db.query(Message).filter_by(session_id=session_id)
            .order_by(Message.id).all())
    return [{"role": r.role, "content": r.content,
             "citations": json.loads(r.citations_json or "[]")} for r in rows]


@app.get("/api/v1/stats")
def stats(db: Session = Depends(get_db)):
    return {"documents": db.query(Document).count(),
            "demo_documents": db.query(Document).filter_by(is_demo=1).count(),
            "chunks": db.query(Chunk).count(), "chunks_indexed": store.size,
            "messages": db.query(Message).count(),
            "retrieval": store.mode + " (local, no API key required)",
            "embeddings": store.embedder.status(),
            "threshold": store.threshold}
