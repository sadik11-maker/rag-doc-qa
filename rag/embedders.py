"""Turn text into vectors.

Two embedders with the same interface:
- TfidfEmbedder: keyword baseline, no download, instant.
- SentenceTransformerEmbedder: semantic embeddings (all-MiniLM-L6-v2 by default).
Both return L2-normalized float32 vectors, so a dot product equals cosine similarity.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np


def _normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype("float32")


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self._fitted = False

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        self._vec.fit(texts)
        self._fitted = True
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call fit() on the document chunks first")
        return _normalize(self._vec.transform(texts).toarray())


@lru_cache(maxsize=2)
def _load_model(model_name: str):
    """Load each model once per process, so several pipelines share the memory."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.name = model_name.split("/")[-1]
        self._model = _load_model(model_name)

    def fit(self, texts: list[str]) -> "SentenceTransformerEmbedder":
        return self  # pretrained: nothing to fit

    def encode(self, texts: list[str]) -> np.ndarray:
        return _normalize(self._model.encode(texts, convert_to_numpy=True, show_progress_bar=False))


def get_embedder(kind: str):
    if kind == "tfidf":
        return TfidfEmbedder()
    if kind in ("minilm", "semantic"):
        return SentenceTransformerEmbedder()
    return SentenceTransformerEmbedder(kind)  # any sentence-transformers model name
