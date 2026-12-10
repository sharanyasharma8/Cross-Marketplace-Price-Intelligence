"""Field-aware hybrid candidate retrieval with deterministic reciprocal-rank fusion.

Only brand, title, and description are used. Model codes and specifications are
parsed from title/description text, never read from separate metadata fields.
"""

from __future__ import annotations

import math
import re
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from product_resolution.retrieval.bm25_index import BM25Index
from product_resolution.retrieval.common import (
    get_value,
    make_result,
    offer_id,
    offer_text,
    unique_records,
)
from product_resolution.retrieval.dense_index import DenseIndex
from product_resolution.retrieval.tfidf_index import TfidfIndex

MODEL_RE = re.compile(
    r"(?<![a-z0-9])(?=[a-z0-9._/-]*[a-z])(?=[a-z0-9._/-]*\d)"
    r"[a-z0-9]+(?:[._/-][a-z0-9]+)*(?![a-z0-9])",
    re.IGNORECASE,
)
SPEC_RE = re.compile(
    r"(?<![a-z0-9])(\d+(?:[.,]\d+)?)\s*"
    r"(tb|gb|mb|kb|kg|mg|g|ml|l|mm|cm|inch|inches|in|w|v|mah|hz|khz|mhz)"
    r"(?![a-z])",
    re.IGNORECASE,
)

_COMPONENTS = (
    "title",
    "brand",
    "description",
    "identity_fallback",
    "rare_token",
    "model_code",
    "specification",
    "dense_fallback",
)

WEIGHT_PROFILES: dict[str, dict[str, float]] = {
    "balanced": {
        "title": 1.0,
        "brand": 1.0,
        "description": 1.0,
        "identity_fallback": 1.0,
        "rare_token": 1.0,
        "model_code": 2.0,
        "specification": 1.5,
        "dense_fallback": 1.0,
    },
    "title_emphasis": {
        "title": 1.5,
        "brand": 1.0,
        "description": 0.75,
        "identity_fallback": 1.0,
        "rare_token": 1.0,
        "model_code": 2.0,
        "specification": 1.5,
        "dense_fallback": 1.0,
    },
    "brand_resilient": {
        "title": 1.0,
        "brand": 1.5,
        "description": 0.75,
        "identity_fallback": 1.0,
        "rare_token": 1.0,
        "model_code": 2.0,
        "specification": 1.5,
        "dense_fallback": 1.0,
    },
    "description_resilient": {
        "title": 1.0,
        "brand": 1.0,
        "description": 1.5,
        "identity_fallback": 1.0,
        "rare_token": 1.0,
        "model_code": 2.0,
        "specification": 1.5,
        "dense_fallback": 1.0,
    },
}


def _text(record: Any, field: str) -> str:
    value = get_value(record, field)
    if value is None or isinstance(value, (Mapping, list, tuple, set)):
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"", "nan", "none", "null", "<na>", "nat"} else text


def model_codes(record: Any) -> dict[str, set[str]]:
    """Return raw and punctuation-insensitive model-like tokens from title/description."""
    raw: set[str] = set()
    for field in ("title", "description"):
        raw.update(MODEL_RE.findall(_text(record, field)))
    canonical = {re.sub(r"[^a-z0-9]", "", token.lower()) for token in raw}
    return {"raw": raw, "canonical": {token for token in canonical if len(token) >= 3}}


def specifications(record: Any) -> set[str]:
    """Extract normalized numeric/unit tokens from title and description only."""
    found: set[str] = set()
    aliases = {"inches": "in", "inch": "in"}
    for field in ("title", "description"):
        value = _text(record, field)
        for number, unit in SPEC_RE.findall(value):
            normalized_number = number.replace(",", ".")
            if "." in normalized_number:
                normalized_number = normalized_number.rstrip("0").rstrip(".")
            if not normalized_number:
                normalized_number = "0"
            normalized_unit = aliases.get(unit.lower(), unit.lower())
            found.add(f"{normalized_number}{normalized_unit}")
    return found


def _field_view(record: Any, field: str) -> dict[str, Any]:
    """Project an offer to exactly one permitted identity field."""
    return {
        "offer_id": offer_id(record),
        "brand": _text(record, "brand") if field == "brand" else None,
        "title": _text(record, "title") if field == "title" else None,
        "description": _text(record, "description") if field == "description" else None,
    }


class FieldAwareHybridIndex:
    """Separate field indexes, structured text signals, fallback and RRF."""

    def __init__(self, rrf_constant: int = 60) -> None:
        if not isinstance(rrf_constant, int) or rrf_constant < 1:
            raise ValueError("rrf_constant must be a positive integer.")
        self.rrf_constant = rrf_constant
        self.records: list[Any] = []
        self.ids: list[str] = []
        self.by_id: dict[str, Any] = {}
        self.indexes: dict[str, Any] = {}
        self.postings: dict[str, dict[str, list[int]]] = {}
        self.document_frequency: dict[str, dict[str, int]] = {}
        self.memory_bytes = 0
        self.fit_seconds = 0.0
        self.dense_build_seconds = 0.0
        self.component_query_seconds: dict[str, float] = {}
        self.dense_hasher: HashingVectorizer | None = None
        self.dense_index: DenseIndex | None = None

    def fit(self, records: Sequence[Any]) -> FieldAwareHybridIndex:
        import time

        started = time.perf_counter()
        self.records, self.ids = unique_records(records)
        if not self.records:
            raise ValueError("Cannot build a field-aware index from an empty catalogue.")
        self.by_id = dict(zip(self.ids, self.records, strict=True))

        self.indexes = {
            name: self._fit_field_index(name) for name in ("title", "brand", "description")
        }
        self.indexes["identity_fallback"] = TfidfIndex().fit(self.records)
        self.indexes["rare_token"] = BM25Index(with_trigrams=True).fit(self.records)
        self.postings = {"model_code": defaultdict(list), "specification": defaultdict(list)}
        for position, record in enumerate(self.records):
            for code in model_codes(record)["canonical"]:
                self.postings["model_code"][code].append(position)
            for spec in specifications(record):
                self.postings["specification"][spec].append(position)

        self.document_frequency = {
            name: {token: len(indices) for token, indices in blocks.items()}
            for name, blocks in self.postings.items()
        }

        # Deterministic high-recall fallback over permitted identity text only.
        # The same hashing/index implementation powers the standalone dense baseline.
        self.dense_hasher = HashingVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            n_features=2048,
            alternate_sign=True,
            norm="l2",
            lowercase=True,
            strip_accents="unicode",
            dtype=np.float32,
        )
        dense_started = time.perf_counter()
        dense_sparse = self.dense_hasher.transform([offer_text(record) for record in self.records])
        dense_vectors = np.asarray(dense_sparse.toarray(), dtype=np.float32)
        self.dense_index = DenseIndex(use_faiss=True, approximate=False).fit(
            self.records, dense_vectors
        )
        self.dense_build_seconds = time.perf_counter() - dense_started

        posting_bytes = 0
        for blocks in self.postings.values():
            posting_bytes += sys.getsizeof(blocks)
            for token, positions in blocks.items():
                posting_bytes += (
                    sys.getsizeof(token) + sys.getsizeof(positions) + 8 * len(positions)
                )
        self.memory_bytes = (
            posting_bytes
            + sum(int(getattr(index, "memory_bytes", 0)) for index in self.indexes.values())
            + int(self.dense_index.memory_bytes if self.dense_index is not None else 0)
        )
        self.fit_seconds = time.perf_counter() - started
        return self

    def _fit_field_index(self, field: str) -> Any | None:
        """Fit a field view, or mark it unavailable when every field is empty."""
        views = [_field_view(record, field) for record in self.records]
        field_text = [_text(view, field) for view in views]
        if not any(field_text):
            return None
        return TfidfIndex().fit(views)

    def _structured_rank(self, query: Any, name: str) -> list[str]:
        tokens = model_codes(query)["canonical"] if name == "model_code" else specifications(query)
        if not tokens:
            return []
        frequencies = self.document_frequency[name]
        postings = self.postings[name]
        scores: dict[int, float] = defaultdict(float)
        total = len(self.records)
        for token in tokens:
            df = frequencies.get(token, 0)
            if not df:
                continue
            idf = math.log((total + 1.0) / (df + 1.0)) + 1.0
            for position in postings.get(token, ()):
                scores[position] += idf
        ordered = sorted(scores, key=lambda position: (-scores[position], self.ids[position]))
        return [self.ids[position] for position in ordered]

    def rank_components(self, query: Any, depth: int) -> dict[str, list[str]]:
        """Retrieve one deterministic ranked list per component for a single query."""
        if not self.records:
            raise RuntimeError("Call fit() before search().")
        if depth < 1:
            raise ValueError("depth must be positive.")
        output: dict[str, list[str]] = {}
        for name, index in self.indexes.items():
            started = time.perf_counter()
            if index is None:
                output[name] = []
                self.component_query_seconds[name] = self.component_query_seconds.get(name, 0.0)
                continue
            view = (
                query if name in {"identity_fallback", "rare_token"} else _field_view(query, name)
            )
            rows = index.search(view, k=min(depth, len(self.records)))
            output[name] = [str(row["offer_id"]) for row in rows]
            self.component_query_seconds[name] = (
                self.component_query_seconds.get(name, 0.0) + time.perf_counter() - started
            )

        dense_started = time.perf_counter()
        if self.dense_hasher is None or self.dense_index is None:
            raise RuntimeError("Dense fallback index is not fitted.")
        dense_sparse = self.dense_hasher.transform([offer_text(query)])
        if dense_sparse.nnz:
            dense_vector = np.asarray(dense_sparse.toarray()[0], dtype=np.float32)
            dense_rows = self.dense_index.search(
                dense_vector,
                k=min(depth, len(self.records)),
                query_id=offer_id(query),
            )
            output["dense_fallback"] = [str(row["offer_id"]) for row in dense_rows]
        else:
            output["dense_fallback"] = []
        self.component_query_seconds["dense_fallback"] = (
            self.component_query_seconds.get("dense_fallback", 0.0)
            + time.perf_counter()
            - dense_started
        )

        for name in ("model_code", "specification"):
            started = time.perf_counter()
            output[name] = self._structured_rank(query, name)[:depth]
            self.component_query_seconds[name] = (
                self.component_query_seconds.get(name, 0.0) + time.perf_counter() - started
            )
        return output

    def rank_components_many(
        self, queries: Sequence[Any], depth: int
    ) -> dict[str, dict[str, list[str]]]:
        query_ids = [offer_id(query) for query in queries]
        if len(query_ids) != len(set(query_ids)):
            raise ValueError("Query offers must have unique IDs.")
        self.component_query_seconds = {name: 0.0 for name in _COMPONENTS}
        return {
            query_id: self.rank_components(query, depth)
            for query_id, query in zip(query_ids, queries, strict=True)
        }

    def fuse(
        self,
        component_ranks: Mapping[str, Sequence[str]],
        k: int,
        weights: Mapping[str, float],
    ) -> list[dict[str, Any]]:
        if k < 1:
            raise ValueError("k must be at least 1.")
        if set(weights) != set(_COMPONENTS):
            raise ValueError("weights must specify every retrieval component exactly once.")
        if any(not math.isfinite(float(value)) or float(value) < 0 for value in weights.values()):
            raise ValueError("RRF weights must be finite and non-negative.")
        scores: dict[str, float] = defaultdict(float)
        for component in _COMPONENTS:
            weight = float(weights[component])
            if weight == 0:
                continue
            seen: set[str] = set()
            for rank, candidate_id in enumerate(component_ranks.get(component, ()), start=1):
                if candidate_id in seen or candidate_id not in self.by_id:
                    continue
                seen.add(candidate_id)
                scores[candidate_id] += weight / (self.rrf_constant + rank)
        ordered = sorted(scores, key=lambda candidate_id: (-scores[candidate_id], candidate_id))
        return [
            make_result(self.by_id[candidate_id], scores[candidate_id])
            for candidate_id in ordered[:k]
        ]

    def search(
        self,
        query: Any,
        k: int = 10,
        weights: Mapping[str, float] | None = None,
    ) -> list[dict[str, Any]]:
        """Adapt component depth to requested K and return a deduplicated RRF list."""
        if not self.records:
            raise RuntimeError("Call fit() before search().")
        depth = min(len(self.records), max(2000, 2 * k))
        component_ranks = self.rank_components(query, depth)
        selected_weights = weights if weights is not None else WEIGHT_PROFILES["title_emphasis"]
        return self.fuse(component_ranks, k, selected_weights)
