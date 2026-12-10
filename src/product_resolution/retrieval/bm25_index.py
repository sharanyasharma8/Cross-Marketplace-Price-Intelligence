"""BM25 retrieval with optional character-trigram tokens."""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

from product_resolution.retrieval.common import make_result, offer_id, offer_text, unique_records


def _tokens(text: str, with_trigrams: bool) -> list[str]:
    words = text.lower().split()
    if not with_trigrams:
        return words
    grams: list[str] = []
    for word in words:
        padded = f"^{word}$"
        grams.extend(f"c:{padded[i : i + 3]}" for i in range(max(0, len(padded) - 2)))
    return words + grams


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75, with_trigrams: bool = False) -> None:
        if not math.isfinite(k1) or k1 <= 0:
            raise ValueError("BM25 k1 must be finite and positive.")
        if not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("BM25 b must be finite and between 0 and 1.")
        self.k1 = k1
        self.b = b
        self.with_trigrams = with_trigrams
        self.records: list[Any] = []
        self.ids: list[str] = []
        self.term_freqs: list[Counter[str]] = []
        self.postings: dict[str, list[int]] = defaultdict(list)
        self.doc_freq: Counter[str] = Counter()
        self.doc_len: list[int] = []
        self.avg_len = 0.0
        self.fit_seconds = 0.0
        self.memory_bytes = 0

    def fit(self, records: Sequence[Any]) -> BM25Index:
        start = time.perf_counter()
        self.records, self.ids = unique_records(records)
        if not self.records:
            raise ValueError("Cannot build a BM25 index from an empty catalogue.")
        self.term_freqs = []
        self.doc_len = []
        self.postings = defaultdict(list)
        self.doc_freq = Counter()
        for index, record in enumerate(self.records):
            terms = _tokens(offer_text(record), self.with_trigrams)
            counts = Counter(terms)
            self.term_freqs.append(counts)
            self.doc_len.append(len(terms))
            for term in counts:
                self.postings[term].append(index)
                self.doc_freq[term] += 1
        self.avg_len = float(np.mean(self.doc_len)) if self.doc_len else 0.0
        self.fit_seconds = time.perf_counter() - start
        self.memory_bytes = sum(len(x) * 72 for x in self.term_freqs) + sum(
            len(v) * 8 for v in self.postings.values()
        )
        return self

    def search(
        self,
        query: Any,
        k: int = 10,
        exclude_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        if not self.records:
            raise RuntimeError("Call fit() before search().")
        if k < 1:
            raise ValueError("k must be at least 1.")
        blocked = set(exclude_ids or ())
        try:
            blocked.add(offer_id(query))
        except ValueError:
            pass
        terms = _tokens(offer_text(query), self.with_trigrams)
        if not terms:
            return []
        query_counts = Counter(terms)
        candidate_ids: set[int] = set()
        for term in query_counts:
            candidate_ids.update(self.postings.get(term, ()))
        scored = []
        total_docs = len(self.records)
        for doc_id in candidate_ids:
            record_id = self.ids[doc_id]
            if record_id in blocked:
                continue
            counts = self.term_freqs[doc_id]
            length = self.doc_len[doc_id]
            score = 0.0
            for term, query_count in query_counts.items():
                freq = counts.get(term, 0)
                if not freq:
                    continue
                df = self.doc_freq[term]
                idf = math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
                denom = freq + self.k1 * (1.0 - self.b + self.b * length / max(self.avg_len, 1.0))
                score += idf * (freq * (self.k1 + 1.0) / denom) * min(query_count, 1)
            if score > 0:
                scored.append((doc_id, score))
        scored.sort(key=lambda item: (-item[1], self.ids[item[0]]))
        return [make_result(self.records[i], score) for i, score in scored[:k]]
