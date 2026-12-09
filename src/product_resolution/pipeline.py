"""Connect retrieval, pair scoring, selective decisions and product intelligence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.special import expit

from product_resolution.calibration.decisions import apply_decision_policy
from product_resolution.price_intelligence.aggregation import aggregate_prices, parse_price
from product_resolution.resolution.cluster_metrics import clustering_metrics
from product_resolution.resolution.clustering import complete_linkage, constrained_union_find
from product_resolution.resolution.graph_builder import build_match_graph
from product_resolution.retrieval.common import get_value, offer_id, offer_text
from product_resolution.retrieval.dense_index import DenseIndex
from product_resolution.retrieval.reranker import rerank_candidates


def _offer_snapshot_signature(offer: Any) -> tuple[str, float | None, str | None, str | None]:
    """Describe identity and observed-price fields for duplicate-ID consistency checks."""
    raw_currency = get_value(offer, "price_currency")
    currency = None
    if raw_currency is not None:
        text = str(raw_currency).strip()
        if text and text.lower() not in {"nan", "none", "null", "<na>", "nat"}:
            currency = text.upper()
    seller = None
    for field in ("seller", "merchant", "store"):
        value = get_value(offer, field)
        if value is not None and str(value).strip():
            seller = str(value).strip()
            break
    return (
        offer_text(offer),
        parse_price(get_value(offer, "price")),
        currency,
        seller,
    )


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
    """Run retrieval, safe pair scoring, decisions, clustering and price aggregation."""
    if not queries:
        raise ValueError("At least one query offer is required.")
    if clustering_method == "connected_components":
        raise ValueError(
            "connected_components ignores cross-cluster identity contradictions and is not "
            "permitted in the price-bearing resolution pipeline."
        )
    if clustering_method not in {"constrained_union_find", "complete_linkage"}:
        raise ValueError("Unknown or non-conservative clustering method for price aggregation.")

    query_ids = [offer_id(query) for query in queries]
    if len(query_ids) != len(set(query_ids)):
        raise ValueError("Query offers must have unique IDs.")
    offer_map = {offer_id(query): query for query in queries}
    retrieval_rows: dict[str, list[dict[str, Any]]] = {}
    reranked_rows: dict[str, list[dict[str, Any]]] = {}
    decisions: dict[str, list[dict[str, Any]]] = {}
    edges = []

    for query in queries:
        query_id = offer_id(query)
        if isinstance(retriever, DenseIndex):
            if query_encoder is None:
                raise ValueError(
                    "Dense retrieval requires a query_encoder that returns one embedding per offer."
                )
            query_vector = np.asarray(query_encoder([query]), dtype=np.float32)
            if query_vector.ndim != 2 or query_vector.shape[0] != 1:
                raise ValueError(
                    "query_encoder must return an array with shape (1, embedding_dimension)."
                )
            candidate_rows = retriever.search(query_vector[0], k=k, query_id=query_id)
        else:
            candidate_rows = retriever.search(query, k=k)

        candidate_offers = []
        for row in candidate_rows:
            candidate = row.get("offer") if isinstance(row, Mapping) and "offer" in row else row
            candidate_id = offer_id(candidate)
            existing = offer_map.get(candidate_id)
            if existing is not None:
                if _offer_snapshot_signature(existing) != _offer_snapshot_signature(candidate):
                    raise ValueError(
                        f"Offer ID {candidate_id!r} has conflicting snapshots "
                        "across retrieval results."
                    )
            if candidate_id == query_id:
                continue
            if existing is None:
                offer_map[candidate_id] = candidate
            candidate_offers.append(candidate)

        retrieval_rows[query_id] = list(candidate_rows)
        ranked = rerank_candidates(query, candidate_offers, scorer)
        raw_scores = np.asarray([row["score"] for row in ranked], dtype=float)
        if calibrator is not None and len(raw_scores):
            probabilities = np.asarray(calibrator.predict_proba(raw_scores), dtype=float)
        elif scores_are_logits:
            probabilities = expit(raw_scores)
        else:
            probabilities = raw_scores
        labels = apply_decision_policy(probabilities.tolist(), match_threshold, reject_threshold)
        output_rows = []
        for row, probability, decision in zip(ranked, probabilities, labels, strict=True):
            output = {
                "offer_id": row["offer_id"],
                "raw_score": row["score"],
                "match_probability": float(probability),
                "decision": decision,
                "offer": row["offer"],
            }
            output_rows.append(output)
            if decision == "automatic_match":
                edges.append(
                    {
                        "left_id": query_id,
                        "right_id": row["offer_id"],
                        "score": float(probability),
                    }
                )
        reranked_rows[query_id] = output_rows
        decisions[query_id] = output_rows

    all_offers = list(offer_map.values())
    graph = build_match_graph(all_offers, edges, threshold=match_threshold)
    cluster_functions = {
        "constrained_union_find": constrained_union_find,
        "complete_linkage": complete_linkage,
    }
    entity_ids = cluster_functions[clustering_method](
        all_offers, graph["edges"], threshold=match_threshold
    )
    prices = aggregate_prices(all_offers, entity_ids=entity_ids)

    truth_ids = [get_value(offer, "product_entity_id") for offer in all_offers]
    cluster_quality = None
    if truth_ids and all(value is not None for value in truth_ids):
        cluster_quality = clustering_metrics(
            [str(value) for value in truth_ids],
            [entity_ids[offer_id(offer)] for offer in all_offers],
            offer_ids=[offer_id(offer) for offer in all_offers],
        )

    return {
        "retrieval": retrieval_rows,
        "reranked": reranked_rows,
        "decisions": decisions,
        "match_edges": graph["edges"],
        "entity_ids": entity_ids,
        "clustering_metrics": cluster_quality,
        "price_comparisons": prices,
        "configuration": {
            "candidate_count": k,
            "match_threshold": match_threshold,
            "reject_threshold": reject_threshold,
            "scores_are_logits": scores_are_logits,
            "clustering_method": clustering_method,
        },
    }
