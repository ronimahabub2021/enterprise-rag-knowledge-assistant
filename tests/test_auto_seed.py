"""Startup auto-seed: DEMO corpus only into an empty DB, idempotent,
DEMO_SEED=off disables, never seeds over an existing corpus."""
import os
import sys

os.environ.setdefault("DATABASE_URL", "sqlite:///./test_rag.db")
os.environ.setdefault("ADMIN_API_KEY", "test-key")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402

from app import config  # noqa: E402
from app.database import Base, SessionLocal  # noqa: E402
from app.main import auto_seed_if_empty, store  # noqa: E402
from app.models import Document  # noqa: E402
from app.seed_data import DEMO_DOCS  # noqa: E402


def _fresh_db(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path}/fresh.db")
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine)()


def _restore_store():
    db = SessionLocal()
    try:
        store.rebuild(db)
    finally:
        db.close()


def test_auto_seed_empty_db_and_idempotent(tmp_path):
    db = _fresh_db(tmp_path)
    try:
        seeded = auto_seed_if_empty(db, enabled=True)
        assert seeded == [name for name, _ in DEMO_DOCS]
        docs = db.query(Document).all()
        assert len(docs) == len(DEMO_DOCS)
        assert all(d.is_demo and d.filename.endswith("DEMO.txt") for d in docs)
        # Restart: non-empty DB -> no duplicates, nothing deleted.
        assert auto_seed_if_empty(db, enabled=True) == []
        assert db.query(Document).count() == len(DEMO_DOCS)
    finally:
        db.close()
        _restore_store()


def test_auto_seed_off_leaves_empty_db_empty(tmp_path):
    db = _fresh_db(tmp_path)
    try:
        assert auto_seed_if_empty(db, enabled=False) == []
        assert db.query(Document).count() == 0
    finally:
        db.close()


def test_auto_seed_skips_non_empty_corpus(tmp_path):
    db = _fresh_db(tmp_path)
    try:
        db.add(Document(filename="real-policy.txt",
                        content_type="text/plain", pages=1, is_demo=0))
        db.commit()
        assert auto_seed_if_empty(db, enabled=True) == []
        docs = db.query(Document).all()
        assert [d.filename for d in docs] == ["real-policy.txt"]
    finally:
        db.close()


def test_demo_seed_env_parsing(monkeypatch):
    monkeypatch.delenv("DEMO_SEED", raising=False)
    assert config.demo_seed_enabled() is True  # default: seed when empty
    for value in ("off", "OFF", "false", "0", "no"):
        monkeypatch.setenv("DEMO_SEED", value)
        assert config.demo_seed_enabled() is False
    monkeypatch.setenv("DEMO_SEED", "auto")
    assert config.demo_seed_enabled() is True
