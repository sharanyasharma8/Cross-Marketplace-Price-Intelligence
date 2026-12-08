"""Dense nearest-neighbour retrieval with optional Faiss acceleration."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from product_resolution.retrieval.common import make_result, offer_id, unique_records


class DenseIndex:
    def __init__(self, use_faiss: bool = True, approximate: bool = False, nlist: int = 64) -> None:
        self.use_faiss = use_faiss
        self.approximate = approximate
        if nlist < 1:
            raise ValueError("nlist must be positive.")
        self.nlist = nlist
        self.faiss: Any | None = None
        self.index: Any | None = None
        self.records: list[Any] = []
        self.ids: list[str] = []
        self.vectors: np.ndarray | None = None
        self.fit_seconds = 0.0
        self.memory_bytes = 0
        self.backend = "numpy_exact"

    @staticmethod
    def _normalise(vectors: np.ndarray) -> np.ndarray:
        values = np.asarray(vectors, dtype=np.float32)
        if values.ndim != 2:
            raise ValueError("Embeddings must be a two-dimensional array.")
        if not np.isfinite(values).all():
            raise ValueError("Embeddings must contain only finite values.")
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("Embeddings must not contain zero vectors.")
        return np.asarray(values / norms, dtype=np.float32)

    def fit(self, records: Sequence[Any], embeddings: np.ndarray) -> DenseIndex:
        start = time.perf_counter()
        self.records, self.ids = unique_records(records)
        if not self.records:
            raise ValueError("Cannot build a dense index from an empty catalogue.")
        vectors = np.asarray(embeddings, dtype=np.float32)
        if len(vectors) != len(records):
            raise ValueError("The number of embeddings must match the number of offers.")
        keep = []
        seen = set()
        for i, record in enumerate(records):
            record_id = offer_id(record)
            if record_id not in seen:
                keep.append(i)
                seen.add(record_id)
        vectors = vectors[keep]
        self.vectors = self._normalise(vectors)
        self.index = None
        self.faiss = None
        if self.use_faiss:
            try:
                import faiss

                self.faiss = faiss
                dim = self.vectors.shape[1]
                if self.approximate and len(self.vectors) >= max(self.nlist * 10, 1000):
                    quantizer = faiss.IndexFlatIP(dim)
                    index: Any = faiss.IndexIVFFlat(
                        quantizer, dim, self.nlist, faiss.METRIC_INNER_PRODUCT
                    )
                    index.train(self.vectors)
                    index.nprobe = min(8, self.nlist)
                    self.backend = "faiss_ivf"
                else:
                    index = faiss.IndexFlatIP(dim)
                    self.backend = "faiss_exact"
                index.add(self.vectors)
                self.index = index
            except ImportError:
                self.backend = "numpy_exact"
        self.fit_seconds = time.perf_counter() - start
        self.memory_bytes = int(self.vectors.nbytes)
        return self

    def search(
        self,
        query_embedding: np.ndarray,
        k: int = 10,
        exclude_ids: set[str] | None = None,
        query_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if self.vectors is None:
            raise RuntimeError("Call fit() before search().")
        if k < 1:
            raise ValueError("k must be at least 1.")
        blocked = set(exclude_ids or ())
        if query_id is not None:
            blocked.add(str(query_id))
        query = self._normalise(np.asarray(query_embedding, dtype=np.float32).reshape(1, -1))
        if query.shape[1] != self.vectors.shape[1]:
            raise ValueError("Query embedding dimension does not match the index.")
        allowed = [i for i, value in enumerate(self.ids) if value not in blocked]
        if not allowed:
            return []
        count = min(len(self.ids), k + len(blocked) + 5)
        if self.index is not None:
            scores, indices = self.index.search(query, count)
            ranked = [
                (int(i), float(score))
                for i, score in zip(indices[0], scores[0], strict=True)
                if i >= 0
            ]
            ranked = [(i, score) for i, score in ranked if self.ids[i] not in blocked]
        else:
            scores = self.vectors @ query[0]
            allowed_scores = [(i, float(scores[i])) for i in allowed]
            ranked = sorted(allowed_scores, key=lambda item: (-item[1], self.ids[item[0]]))
        ranked.sort(key=lambda item: (-item[1], self.ids[item[0]]))
        return [make_result(self.records[i], score) for i, score in ranked[:k]]

    def search_many(
        self, query_embeddings: np.ndarray, query_ids: Sequence[str] | None = None, k: int = 10
    ) -> dict[str, list[dict[str, Any]]]:
        if query_ids is None:
            query_ids = [str(i) for i in range(len(query_embeddings))]
        if len(query_ids) != len(query_embeddings):
            raise ValueError("query_ids and query_embeddings must have equal lengths.")
        return {
            str(query_id): self.search(vector, k=k, query_id=str(query_id))
            for query_id, vector in zip(query_ids, query_embeddings, strict=True)
        }
