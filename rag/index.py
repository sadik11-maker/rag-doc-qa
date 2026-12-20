"""A small vector index: FAISS when installed, plain NumPy otherwise."""
from __future__ import annotations

import numpy as np

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover
    faiss = None


class VectorIndex:
    def __init__(self, vectors: np.ndarray, use_faiss: bool = True) -> None:
        if vectors.ndim != 2 or len(vectors) == 0:
            raise ValueError("vectors must be a non-empty 2-D array")
        self.vectors = np.ascontiguousarray(vectors, dtype="float32")
        self._faiss = None
        if use_faiss and faiss is not None:
            # Inner product on normalized vectors = cosine similarity.
            self._faiss = faiss.IndexFlatIP(self.vectors.shape[1])
            self._faiss.add(self.vectors)

    @property
    def backend(self) -> str:
        return "faiss" if self._faiss is not None else "numpy"

    def search(self, query: np.ndarray, k: int = 3) -> list[tuple[int, float]]:
        """Return [(row, cosine similarity)] for the k nearest vectors, best first."""
        q = np.ascontiguousarray(query.reshape(1, -1), dtype="float32")
        k = min(k, len(self.vectors))
        if self._faiss is not None:
            scores, ids = self._faiss.search(q, k)
            return [(int(i), float(s)) for i, s in zip(ids[0], scores[0])]
        sims = self.vectors @ q[0]
        top = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in top]
