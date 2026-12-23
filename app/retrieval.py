"""Hybrid retrieval: TF-IDF (lexical) + static semantic embeddings.

Score = HYBRID_EMBEDDING_WEIGHT * embedding_cosine
      + (1 - HYBRID_EMBEDDING_WEIGHT) * tfidf_cosine      (numpy, in-memory)

Why hybrid, measured on eval/questions.json (docs/evaluation.md): TF-IDF
alone misses paraphrases (citation-hit 2/8) because synonyms share no terms;
embeddings alone rank paraphrases correctly but also pull near-miss
unanswerable questions closer. Keeping TF-IDF in the fusion preserves exact
term matching (codes, names, numbers) and gives a working fallback: with
EMBEDDINGS=off, or if the model cannot load (offline first run), the store
behaves exactly as the original TF-IDF-only version, threshold included.

This is numpy cosine over embedding vectors held in memory — not ChromaDB,
Qdrant, or any vector database. Fine for hundreds/thousands of chunks; the
rebuild/search/size interface is the swap point if that ever changes.
"""
import json
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config
from .embeddings import Embedder
from .models import Chunk, Setting

STOP = set("the a an and or of to in is are for on with as at by from this that it be".split())


class HybridVectorStore:
    def __init__(self, embedder=None):
        self.embedder = embedder if embedder is not None else Embedder()
        self.vectorizer = None
        self.matrix = None        # (n_chunks, vocab) L2-normalised TF-IDF
        self.emb_matrix = None    # (n_chunks, dim) L2-normalised embeddings
        self.chunk_ids = []

    @property
    def size(self):
        return len(self.chunk_ids)

    @property
    def hybrid_active(self):
        return self.emb_matrix is not None

    @property
    def mode(self):
        if self.hybrid_active or (not self.chunk_ids and self.embedder.status()["active"]):
            return (f"hybrid tfidf+embeddings ({self.embedder.model_name}, "
                    f"weight {config.HYBRID_EMBEDDING_WEIGHT})")
        return "tfidf-only (lexical)"

    @property
    def threshold(self):
        if config.RETRIEVAL_THRESHOLD is not None:
            return config.RETRIEVAL_THRESHOLD
        return config.HYBRID_THRESHOLD if self.hybrid_active else config.TFIDF_THRESHOLD

    def rebuild(self, db):
        """Refit TF-IDF + embeddings over all chunks; persist TF-IDF vectors."""
        chunks = db.query(Chunk).order_by(Chunk.id).all()
        self.chunk_ids = [c.id for c in chunks]
        if not chunks:
            self.vectorizer, self.matrix, self.emb_matrix = None, None, None
            return
        texts = [c.text for c in chunks]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                          sublinear_tf=True, min_df=1)
        self.matrix = self.vectorizer.fit_transform(texts).toarray()
        norms = np.linalg.norm(self.matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.matrix = self.matrix / norms
        self.emb_matrix = self.embedder.encode(texts)  # None => TF-IDF fallback
        for i, c in enumerate(chunks):
            idx = np.nonzero(self.matrix[i])[0]
            c.vector_json = json.dumps({int(j): round(float(self.matrix[i][j]), 6) for j in idx})
        vocab = {t: int(i) for t, i in self.vectorizer.vocabulary_.items()}
        row = db.get(Setting, "tfidf_vocabulary")
        if row is None:
            db.add(Setting(key="tfidf_vocabulary", value=json.dumps(vocab)))
        else:
            row.value = json.dumps(vocab)
        db.commit()

    def search(self, query, top_k=4):
        """Return [(chunk_id, fused_score)] sorted desc; [] if store empty."""
        if self.matrix is None or not query.strip():
            return []
        q = self.vectorizer.transform([query]).toarray()[0]
        norm = np.linalg.norm(q)
        tfidf_scores = self.matrix @ (q / norm) if norm else np.zeros(len(self.chunk_ids))
        if self.hybrid_active:
            q_emb = self.embedder.encode([query])
            if q_emb is not None:
                w = config.HYBRID_EMBEDDING_WEIGHT
                scores = w * (self.emb_matrix @ q_emb[0]) + (1 - w) * tfidf_scores
            else:
                scores = tfidf_scores
        else:
            if norm == 0:
                return []
            scores = tfidf_scores
        order = np.argsort(-scores)[:top_k]
        return [(self.chunk_ids[i], float(scores[i])) for i in order if scores[i] > 0]

    def pick_sentences(self, text, query, max_sentences=2):
        """Extractive answer sentences: semantic if embeddings active, else lexical."""
        if self.hybrid_active:
            picked = semantic_sentences(text, query, self.embedder, max_sentences)
            if picked:
                return picked
        return relevant_sentences(text, query, max_sentences)


# Backwards-compatible alias (original class name).
TfidfVectorStore = HybridVectorStore


def _sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip())
            if len(s.split()) >= 3]


def semantic_sentences(text, query, embedder, max_sentences=2):
    """Sentences closest in embedding space to the question (paraphrase-safe)."""
    sentences = _sentences(text)
    if not sentences:
        return []
    vecs = embedder.encode(sentences + [query])
    if vecs is None:
        return []
    sims = vecs[:-1] @ vecs[-1]
    order = np.argsort(-sims)[:max_sentences]
    return [sentences[i] for i in sorted(order)]


def relevant_sentences(text, query, max_sentences=3):
    """Extractive answer helper: sentences sharing terms with the question."""
    terms = {t for t in re.findall(r"[a-z0-9]+", query.lower()) if t not in STOP and len(t) > 2}
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    scored = []
    for s in sentences:
        words = set(re.findall(r"[a-z0-9]+", s.lower()))
        scored.append((len(terms & words), s.strip()))
    scored.sort(key=lambda x: -x[0])
    picked = [s for score, s in scored[:max_sentences] if score > 0 and s]
    return picked or ([sentences[0].strip()] if sentences and sentences[0].strip() else [])
