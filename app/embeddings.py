"""Local static-embedding model (model2vec), loaded lazily.

Default model: minishlab/potion-base-8M — a distilled static embedding model
(MIT licence, ~30 MB download on first use, 256-dim, numpy-only inference, no
torch / sentence-transformers, no API key). Static embeddings are weaker than
a transformer encoder but far lighter: measured on this project, paraphrase
retrieval top-1 went from TF-IDF's weak spot to 8/8 on the 40-question eval
(see docs/evaluation.md for the full measured comparison, including where
embeddings do *not* help: near-miss refusal).

EMBEDDINGS env: auto (default; use if loadable) | on (same, but status
reports the load error loudly) | off (TF-IDF only). Any load failure falls
back to TF-IDF-only instead of crashing the app; /health reports which mode
is actually active.
"""
import numpy as np

from . import config


class Embedder:
    """Lazy singleton wrapper; inject a fake with the same interface in tests."""

    def __init__(self, mode=None, model_name=None):
        self.mode = (mode or config.EMBEDDINGS).lower()
        self.model_name = model_name or config.EMBEDDING_MODEL
        self._model = None
        self._tried = False
        self.error = None

    def _load(self):
        if self._tried:
            return self._model
        self._tried = True
        if self.mode == "off":
            self.error = "disabled via EMBEDDINGS=off"
            return None
        try:
            from model2vec import StaticModel

            self._model = StaticModel.from_pretrained(self.model_name)
        except Exception as exc:  # offline, missing package, bad model name...
            self.error = f"{type(exc).__name__}: {exc}"[:200]
            self._model = None
        return self._model

    @property
    def active(self):
        return self._load() is not None

    def encode(self, texts):
        """Return L2-normalised embedding matrix, or None if unavailable."""
        model = self._load()
        if model is None or not texts:
            return None
        vecs = np.asarray(model.encode(list(texts)), dtype=np.float64)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms

    def status(self):
        # Never triggers a model download: /health must stay fast on cold
        # start. "active" means the model is loaded and in use; before the
        # first index rebuild it reports False with error=None (not tried).
        loaded = self._model is not None
        return {
            "requested": self.mode,
            "active": loaded,
            "model": self.model_name if loaded else None,
            "error": self.error,
        }
