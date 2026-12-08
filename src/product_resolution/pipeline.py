"""Connect retrieval, pair scoring, selective decisions and price aggregation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.special import expit

from product_resolution.calibration.decisions import apply_decision_policy
from product_resolution.price_intelligence.aggregation import aggregate_prices
from product_resolution.resolution.clustering import (
    complete_linkage,
    connected_components,
    constrained_union_find,
)
from product_resolution.retrieval.common import offer_id
from product_resolution.retrieval.dense_index import DenseIndex
from product_resolution.resolution.graph_builder import build_match_graph
from product_resolution.retrieval.reranker import rerank_candidates


def run_resolution_pipeline(
    queries: Sequence[Any],
    retriever: Any,
    scorer: Any,
    *,
    match_threshold: float,
    reject_threshold: float,
    k: int = 20,
    calibrator: Any | None = None,
    scores_are_logits: bool = True,
    clustering_method: str = "constrained_union_find",
    query_encoder: Any | None = None,
) -> dict[str, Any]:
    """Run an existing blocker and cross-encoder scorer without owning either model."""
    if not queries:
        raise ValueError("At least one query offer is required.")
    if clustering_method not in {"connected_components", "constrained_union_find", "complete_linkage"}:
        raise ValueError("Unknown clustering method.")

    query_ids = [offer_id(query) for query in queries]
    if len(query_ids) != len(set(query_ids)):
        raise ValueError("Query offers must have unique IDs.")
    offer_map = {offer_id(query): query for query in queries}
    retrieval_rows = {}
    reranked_rows = {}
    decisions = {}
    edges = []

    for query in queries:
        query_id = offer_id(query)
        if isinstance(retriever, DenseIndex):
            if query_encoder is None:
                raise ValueError("Dense retrieval requires a query_encoder that returns one embedding per offer.")
            query_vector = np.asarray(query_encoder([query]), dtype=np.float32)
            if query_vector.ndim != 2 or query_vector.shape[0] != 1:
                raise ValueError("query_encoder must return an array with shape (1, embedding_dimension).")
            candidate_rows = retriever.search(query_vector[0], k=k, query_id=query_id)
        else:
            candidate_rows = retriever.search(query, k=k)
        candidate_offers = []
        for row in candidate_rows:
            candidate = row.get("offer") if isinstance(row, Mapping) and "offer" in row else row
            candidate_id = offer_id(candidate)
            if candidate_id == query_id:
                continue
            offer_map[candidate_id] = candidate
            candidate_offers.append(candidate)
        retrieval_rows[query_id] = candidate_rows
        ranked = rerank_candidates(query, candidate_offers, scorer)
        raw_scores = np.asarray([row["score"] for row in ranked], dtype=float)
        if calibrator is not None and len(raw_scores):
            probabilities = np.asarray(calibrator.predict_proba(raw_scores), dtype=float)
        elif scores_are_logits:
            probabilities = expit(raw_scores)
        else:
            probabilities = raw_scores
        labels = apply_decision_policy(probabilities, match_threshold, reject_threshold)
        output_rows = []
        for row, probability, decision in zip(ranked, probabilities, labels):
            output = {
                "offer_id": row["offer_id"],
                "raw_score": row["score"],
                "match_probability": float(probability),
                "decision": decision,
                "offer": row["offer"],
            }
            output_rows.append(output)
            if decision == "automatic_match":
                edges.append({"left_id": query_id, "right_id": row["offer_id"], "score": float(probability)})
        reranked_rows[query_id] = output_rows
        decisions[query_id] = output_rows

    graph = build_match_graph(list(offer_map.values()), edges, threshold=match_threshold)
    cluster_functions = {
        "connected_components": connected_components,
        "constrained_union_find": constrained_union_find,
        "complete_linkage": complete_linkage,
    }
    entity_ids = cluster_functions[clustering_method](
        list(offer_map.values()), graph["edges"], threshold=match_threshold
    )
    prices = aggregate_prices(list(offer_map.values()), entity_ids=entity_ids)
    return {
        "retrieval": retrieval_rows,
        "reranked": reranked_rows,
        "decisions": decisions,
        "match_edges": graph["edges"],
        "entity_ids": entity_ids,
        "price_comparisons": prices,
        "configuration": {
            "candidate_count": k,
            "match_threshold": match_threshold,
            "reject_threshold": reject_threshold,
            "scores_are_logits": scores_are_logits,
            "clustering_method": clustering_method,
        },
    }
