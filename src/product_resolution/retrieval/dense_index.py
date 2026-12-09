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
        if values.ndim != 2 or values.shape[1] == 0:
            raise ValueError(
                "Embeddings must be a two-dimensional array with a positive dimension."
            )
        if not np.isfinite(values).all():
            raise ValueError("Embeddings must contain only finite values.")
        norms = np.linalg.norm(values.astype(np.float64), axis=1, keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError("Embeddings must have finite, non-zero norms.")
        return np.asarray(values / norms, dtype=np.float32)

    def fit(self, records: Sequence[Any], embeddings: np.ndarray) -> DenseIndex:
        start = time.perf_counter()
        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2:
            raise ValueError("Embeddings must be a two-dimensional array.")
        if len(vectors) != len(records):
            raise ValueError("The number of embeddings must match the number of offers.")

        unique, unique_ids = unique_records(records)
        keep: list[int] = []
        first_position: dict[str, int] = {}
        for index, record in enumerate(records):
            record_id = offer_id(record)
            previous = first_position.get(record_id)
            if previous is None:
                first_position[record_id] = index
                keep.append(index)
            elif not np.array_equal(vectors[previous], vectors[index]):
                raise ValueError(
                    f"Duplicate offer ID {record_id!r} has conflicting dense embeddings."
                )
        if not unique:
            raise ValueError("Cannot build a dense index from an empty catalogue.")
        self.records = unique
        self.ids = unique_ids
        self.vectors = self._normalise(vectors[keep])
        self.index = None
        self.faiss = None
        self.backend = "numpy_exact"

        if self.use_faiss:
            try:
                import faiss

                self.faiss = faiss
                dimension = self.vectors.shape[1]
                if self.approximate and len(self.vectors) >= max(self.nlist * 10, 1000):
                    quantizer = faiss.IndexFlatIP(dimension)
                    faiss_index: Any = faiss.IndexIVFFlat(
                        quantizer, dimension, self.nlist, faiss.METRIC_INNER_PRODUCT
                    )
                    faiss_index.train(self.vectors)
                    faiss_index.nprobe = min(8, self.nlist)
                    self.backend = "faiss_ivf"
                else:
                    faiss_index = faiss.IndexFlatIP(dimension)
                    self.backend = "faiss_exact"
                faiss_index.add(self.vectors)
                self.index = faiss_index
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

        blocked = {str(value) for value in (exclude_ids or set())}
        if query_id is not None:
            blocked.add(str(query_id))

        raw_query = np.asarray(query_embedding, dtype=np.float32)
        if raw_query.ndim == 1:
            raw_query = raw_query.reshape(1, -1)
        elif raw_query.ndim != 2 or raw_query.shape[0] != 1:
            raise ValueError("Query embedding must have shape (dimension,) or (1, dimension).")
        query = self._normalise(raw_query)
        if query.shape[1] != self.vectors.shape[1]:
            raise ValueError("Query embedding dimension does not match the index.")

        allowed = [position for position, value in enumerate(self.ids) if value not in blocked]
        if not allowed:
            return []

        if self.backend == "faiss_exact":
            if self.index is None:
                raise RuntimeError("The exact Faiss backend is unavailable.")
            # Retrieve the full catalogue once so ties at the K boundary can be
            # resolved deterministically by offer ID rather than Faiss row order.
            scores, indices = self.index.search(query, len(self.ids))
            ranked = [
                (int(row_index), float(score))
                for row_index, score in zip(indices[0], scores[0], strict=True)
                if 0 <= int(row_index) < len(self.ids) and self.ids[int(row_index)] not in blocked
            ]
        elif self.backend == "numpy_exact":
            scores = self.vectors @ query[0]
            ranked = [(position, float(scores[position])) for position in allowed]
        else:
            if self.index is None:
                raise RuntimeError("The Faiss IVF backend is unavailable.")
            count = min(len(self.ids), k + len(blocked) + 5)
            scores, indices = self.index.search(query, count)
            ranked = [
                (int(row_index), float(score))
                for row_index, score in zip(indices[0], scores[0], strict=True)
                if 0 <= int(row_index) < len(self.ids) and self.ids[int(row_index)] not in blocked
            ]

        ranked.sort(key=lambda item: (-item[1], self.ids[item[0]]))
        return [make_result(self.records[index], score) for index, score in ranked[:k]]

    def search_many(
        self, query_embeddings: np.ndarray, query_ids: Sequence[str] | None = None, k: int = 10
    ) -> dict[str, list[dict[str, Any]]]:
        vectors = np.asarray(query_embeddings, dtype=np.float32)
        if vectors.ndim != 2:
            raise ValueError("query_embeddings must be a two-dimensional array.")
        if query_ids is None:
            query_ids = [str(index) for index in range(len(vectors))]
        if len(query_ids) != len(vectors):
            raise ValueError("query_ids and query_embeddings must have equal lengths.")
        ids = [str(query_id).strip() for query_id in query_ids]
        if any(not query_id or query_id.lower() in {"nan", "none", "null"} for query_id in ids):
            raise ValueError("query_ids must be non-empty.")
        if len(ids) != len(set(ids)):
            raise ValueError("query_ids must be unique.")
        return {
            query_id: self.search(vector, k=k, query_id=query_id)
            for query_id, vector in zip(ids, vectors, strict=True)
        }
