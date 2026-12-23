"""Embedding-path unit tests with a fake embedder (no model download in CI).

The fake maps synonym groups to shared axes, mimicking what a real static
embedding model does for paraphrases, so fusion/picker logic is exercised
deterministically.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import config  # noqa: E402
from app.embeddings import Embedder  # noqa: E402
from app.retrieval import HybridVectorStore, semantic_sentences  # noqa: E402

CONCEPTS = [
    {"delivery", "shipping", "parcel", "courier"},
    {"leave", "holiday", "vacation"},
    {"course", "training", "lessons", "class"},
]


class FakeEmbedder:
    model_name = "fake-test-embedder"
    error = None

    @property
    def active(self):
        return True

    def encode(self, texts):
        vecs = []
        for t in texts:
            words = set(t.lower().replace("?", " ").split())
            v = np.array([len(words & c) for c in CONCEPTS] + [0.1], dtype=float)
            vecs.append(v / np.linalg.norm(v))
        return np.array(vecs)

    def status(self):
        return {"requested": "auto", "active": True,
                "model": self.model_name, "error": None}


class _Chunk:
    def __init__(self, cid, text):
        self.id, self.text, self.vector_json = cid, text, None


class _Query:
    def __init__(self, chunks):
        self._chunks = chunks

    def order_by(self, *_):
        return self

    def all(self):
        return self._chunks


class _Db:
    def __init__(self, chunks):
        self._chunks = chunks

    def query(self, *_):
        return _Query(self._chunks)

    def get(self, *_):
        return None

    def add(self, *_):
        pass

    def commit(self):
        pass


CHUNKS = [
    _Chunk(1, "Delivery charge is 60 taka inside Dhaka. Orders arrive in 2 days."),
    _Chunk(2, "Annual leave is 20 working days per year for all employees."),
    _Chunk(3, "The training course runs in the evening for beginners."),
]


def _store(embedder):
    store = HybridVectorStore(embedder=embedder)
    store.rebuild(_Db(CHUNKS))
    return store


def test_hybrid_paraphrase_retrieval():
    store = _store(FakeEmbedder())
    assert store.hybrid_active and "hybrid" in store.mode
    hits = store.search("How much is shipping for a parcel?")
    assert hits and hits[0][0] == 1
    hits = store.search("How much holiday do staff get?")
    assert hits and hits[0][0] == 2


def test_hybrid_threshold_default():
    store = _store(FakeEmbedder())
    if config.RETRIEVAL_THRESHOLD is None:
        assert store.threshold == config.HYBRID_THRESHOLD


def test_tfidf_fallback_when_embeddings_off():
    store = _store(Embedder(mode="off"))
    assert not store.hybrid_active and "tfidf-only" in store.mode
    if config.RETRIEVAL_THRESHOLD is None:
        assert store.threshold == config.TFIDF_THRESHOLD
    hits = store.search("delivery charge Dhaka")
    assert hits and hits[0][0] == 1


def test_semantic_sentence_picker():
    text = ("The office opens at nine in the morning. "
            "Annual leave is 20 working days per year. "
            "Passwords go in the password manager.")
    picked = semantic_sentences(text, "How much holiday time is there?",
                                FakeEmbedder(), max_sentences=1)
    assert picked and "Annual leave" in picked[0]
