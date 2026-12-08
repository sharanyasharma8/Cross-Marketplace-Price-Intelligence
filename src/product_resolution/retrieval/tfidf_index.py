"""Word and character TF-IDF candidate retrieval."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer

from product_resolution.retrieval.common import make_result, offer_id, offer_text, unique_records


class TfidfIndex:
    def __init__(
        self,
        word_weight: float = 0.6,
        char_weight: float = 0.4,
        max_features: int = 100_000,
    ) -> None:
        if (
            not math.isfinite(word_weight)
            or not math.isfinite(char_weight)
            or word_weight < 0
            or char_weight < 0
            or word_weight + char_weight <= 0
        ):
            raise ValueError("TF-IDF weights must be finite, non-negative and have a positive sum.")
        if max_features < 1:
            raise ValueError("max_features must be positive.")
        self.word_weight = word_weight
        self.char_weight = char_weight
        self.max_features = max_features
        self.word_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), max_features=max_features, strip_accents="unicode"
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            max_features=max_features,
            min_df=1,
            strip_accents="unicode",
        )
        self.records: list[Any] = []
        self.ids: list[str] = []
        self.matrix: csr_matrix | None = None
        self.fit_seconds = 0.0
        self.memory_bytes = 0

    def fit(self, records: Sequence[Any]) -> TfidfIndex:
        start = time.perf_counter()
        self.records, self.ids = unique_records(records)
        if not self.records:
            raise ValueError("Cannot build a TF-IDF index from an empty catalogue.")
        texts = [offer_text(record) for record in self.records]
        word = self.word_vectorizer.fit_transform(texts)
        char = self.char_vectorizer.fit_transform(texts)
        word = word.multiply(self.word_weight)
        char = char.multiply(self.char_weight)
        matrix = hstack([word, char], format="csr", dtype=np.float32).tocsr()
        row_sums = np.sqrt(matrix.multiply(matrix).sum(axis=1)).A1
        row_sums[row_sums == 0] = 1.0
        matrix = matrix.multiply((1.0 / row_sums)[:, None]).tocsr()
        self.matrix = matrix
        self.fit_seconds = time.perf_counter() - start
        self.memory_bytes = int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)
        return self

    def search(
        self,
        query: Any,
        k: int = 10,
        exclude_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        if self.matrix is None:
            raise RuntimeError("Call fit() before search().")
        matrix = self.matrix
        if k < 1:
            raise ValueError("k must be at least 1.")
        blocked = set(exclude_ids or ())
        query_id = None
        try:
            query_id = offer_id(query)
        except ValueError:
            pass
        if query_id is not None:
            blocked.add(query_id)
        text = offer_text(query)
        word = self.word_vectorizer.transform([text]).multiply(self.word_weight)
        char = self.char_vectorizer.transform([text]).multiply(self.char_weight)
        vector = hstack([word, char], format="csr", dtype=np.float32)
        norm = float(np.sqrt(vector.multiply(vector).sum()))
        if norm == 0:
            return []
        vector = vector / norm
        scores = (matrix @ vector.T).toarray().ravel()
        allowed = [i for i, record_id in enumerate(self.ids) if record_id not in blocked]
        if not allowed:
            return []
        count = min(k, len(allowed))
        candidates = np.asarray(allowed, dtype=np.int64)
        # Fully sort so ties at the k-th cutoff are deterministic too.
        ranked = sorted(candidates.tolist(), key=lambda i: (-float(scores[i]), self.ids[i]))[
            :count
        ]
        return [make_result(self.records[i], scores[i]) for i in ranked]

    def search_many(self, queries: Sequence[Any], k: int = 10) -> dict[str, list[dict[str, Any]]]:
        query_ids = [offer_id(query) for query in queries]
        if len(query_ids) != len(set(query_ids)):
            raise ValueError("Query offers must have unique IDs.")
        return {
            query_id: self.search(query, k=k)
            for query_id, query in zip(query_ids, queries, strict=True)
        }
