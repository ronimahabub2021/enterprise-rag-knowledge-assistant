"""Vector store abstraction.

Default implementation: local TF-IDF embeddings (scikit-learn) + numpy cosine
similarity. Works with NO API key and no external service — ideal for free-tier
demos and offline use. Trade-off (documented honestly): TF-IDF is lexical, not
semantic; synonyms that never appear in the documents will not match.

Swap path: implement the same three methods (rebuild / search / size) with
ChromaDB or Qdrant + a sentence-embedding model; the rest of the app only
depends on this interface.
"""
import json
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .models import Chunk, Setting

STOP = set("the a an and or of to in is are for on with as at by from this that it be".split())


class TfidfVectorStore:
    def __init__(self):
        self.vectorizer = None
        self.matrix = None  # (n_chunks, vocab) L2-normalised TF-IDF
        self.chunk_ids = []

    @property
    def size(self):
        return len(self.chunk_ids)

    def rebuild(self, db):
        """Refit TF-IDF over all chunks; persist sparse vectors + vocabulary."""
        chunks = db.query(Chunk).order_by(Chunk.id).all()
        self.chunk_ids = [c.id for c in chunks]
        if not chunks:
            self.vectorizer, self.matrix = None, None
            return
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                          sublinear_tf=True, min_df=1)
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks]).toarray()
        norms = np.linalg.norm(self.matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.matrix = self.matrix / norms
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
        """Return [(chunk_id, cosine_score)] sorted desc; [] if store empty."""
        if self.vectorizer is None or self.matrix is None or not query.strip():
            return []
        q = self.vectorizer.transform([query]).toarray()[0]
        norm = np.linalg.norm(q)
        if norm == 0:
            return []
        scores = self.matrix @ (q / norm)
        order = np.argsort(-scores)[:top_k]
        return [(self.chunk_ids[i], float(scores[i])) for i in order if scores[i] > 0]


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
