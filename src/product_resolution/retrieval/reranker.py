"""Cross-encoder candidate reranking through a feature-safe scoring interface."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from typing import Any

from product_resolution.retrieval.common import identity_features, offer_id


def _score_pairs(scorer: Any, pairs: list[tuple[Any, Any]]) -> list[float]:
    if hasattr(scorer, "score_pairs"):
        scores = scorer.score_pairs(pairs)
    elif callable(scorer):
        scores = scorer(pairs)
    else:
        raise TypeError("scorer must be callable or expose score_pairs(pairs).")
    values = [float(value) for value in scores]
    if len(values) != len(pairs):
        raise ValueError("The scorer must return one score for every pair.")
    if any(not math.isfinite(value) for value in values):
        raise ValueError("Scorer outputs must be finite.")
    return values


def rerank_candidates(
    query: Any,
    candidates: Sequence[Any],
    scorer: Any,
) -> list[dict[str, Any]]:
    """Score deduplicated candidates using identity-only features.

    Original offers are retained in the returned rows for clustering and price
    aggregation. The scorer receives only OfferFeatures, never identifiers,
    source fields, labels, entity IDs, prices or currency.
    """
    query_id = offer_id(query)
    unique = []
    seen = {query_id}
    for candidate in candidates:
        candidate_id = offer_id(candidate)
        if candidate_id not in seen:
            unique.append(candidate)
            seen.add(candidate_id)
    if not unique:
        return []
    safe_query = identity_features(query)
    pairs = [(safe_query, identity_features(candidate)) for candidate in unique]
    scores = _score_pairs(scorer, pairs)
    rows = [
        {"offer_id": offer_id(candidate), "score": score, "offer": candidate}
        for candidate, score in zip(unique, scores)
    ]
    rows.sort(key=lambda row: (-row["score"], row["offer_id"]))
    return rows


def rerank_many(
    queries: Sequence[Any],
    candidate_map: Mapping[str, Sequence[Any]],
    scorer: Any,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, float]]:
    start = time.perf_counter()
    output = {}
    for query in queries:
        query_id = offer_id(query)
        output[query_id] = rerank_candidates(query, candidate_map.get(query_id, ()), scorer)
    elapsed = time.perf_counter() - start
    pair_count = sum(len(rows) for rows in output.values())
    return output, {
        "pairs_scored": float(pair_count),
        "rerank_seconds": elapsed,
        "mean_pair_seconds": elapsed / pair_count if pair_count else 0.0,
    }


def evaluate_reranking(
    queries: Sequence[Any],
    candidates: Sequence[Any],
    retrieved: Mapping[str, Sequence[Mapping[str, Any]]],
    reranked: Mapping[str, Sequence[Mapping[str, Any]]],
    k_values: Sequence[int] = (1, 5, 10, 20, 50),
    match_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compare candidate recall before/after reranking on the same query population."""
    from sklearn.metrics import precision_recall_fscore_support

    from product_resolution.retrieval.common import get_value
    from product_resolution.retrieval.metrics import evaluate_retrieval

    before = evaluate_retrieval(queries, candidates, retrieved, k_values=k_values)
    after = evaluate_retrieval(queries, candidates, reranked, k_values=k_values)
    candidate_by_id = {offer_id(item): item for item in candidates}
    y_true = []
    y_pred = []
    for query in queries:
        query_id = offer_id(query)
        true_cluster = get_value(query, "product_entity_id")
        if true_cluster is None:
            continue
        for row in reranked.get(query_id, ()):
            candidate_id = str(row.get("offer_id", ""))
            candidate = candidate_by_id.get(candidate_id)
            if candidate is None:
                continue
            candidate_cluster = get_value(candidate, "product_entity_id")
            if candidate_cluster is None:
                continue
            y_true.append(int(str(candidate_cluster) == str(true_cluster)))
            score = float(row.get("match_probability", row.get("score", 0.0)))
            y_pred.append(int(score >= match_threshold))
    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0
        )
        if y_true
        else (0.0, 0.0, 0.0, None)
    )
    total_possible = len(queries) * len(candidates)
    scored_pairs = len(y_true)
    return {
        "candidate_generation": before,
        "reranked_retrieval": after,
        "reranked_pairwise": {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "pairs_scored": scored_pairs,
        },
        "comparisons_avoided": max(0, total_possible - scored_pairs),
        "comparison_reduction_ratio": (
            1.0 - scored_pairs / total_possible if total_possible else 0.0
        ),
    }
