"""Metrics for evaluating candidate-generation methods."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from product_resolution.retrieval.common import get_value, offer_id


def evaluate_retrieval(
    queries: Sequence[Any],
    candidates: Sequence[Any],
    retrieved: Mapping[str, Sequence[Mapping[str, Any]]],
    k_values: Sequence[int] = (1, 5, 10, 20, 50),
) -> dict[str, Any]:
    """Evaluate candidates against entity IDs reserved for evaluation only."""
    candidate_by_id = {offer_id(item): item for item in candidates}
    query_rows = []
    all_relevant = 0
    for query in queries:
        query_id = offer_id(query)
        cluster = get_value(query, "cluster_id")
        if cluster is None:
            raise ValueError("cluster_id is required for retrieval evaluation, not model input.")
        relevant = {
            candidate_id
            for candidate_id, candidate in candidate_by_id.items()
            if candidate_id != query_id and str(get_value(candidate, "cluster_id")) == str(cluster)
        }
        if relevant:
            query_rows.append((query_id, relevant))
            all_relevant += len(relevant)
    if not query_rows:
        raise ValueError("No query offers have a matching offer in the candidate catalogue.")

    output: dict[str, Any] = {
        "queries_scored": len(query_rows),
        "relevant_pairs": all_relevant,
        "candidate_catalogue_size": len(candidate_by_id),
        "by_k": {},
    }
    max_k = max(k_values)
    for k in k_values:
        total_hits = 0
        total_returned = 0
        total_relevant = 0
        reciprocal_ranks = []
        recalls = []
        for query_id, relevant in query_rows:
            rows = retrieved.get(query_id, ())[:max_k]
            ranked_ids = []
            seen = set()
            for row in rows:
                candidate_id = str(row.get("offer_id", row.get("id", "")))
                if candidate_id and candidate_id not in seen and candidate_id != query_id:
                    ranked_ids.append(candidate_id)
                    seen.add(candidate_id)
                if len(ranked_ids) >= k:
                    break
            hits = [candidate_id for candidate_id in ranked_ids if candidate_id in relevant]
            total_hits += len(hits)
            total_returned += len(ranked_ids)
            total_relevant += len(relevant)
            recalls.append(len(hits) / len(relevant))
            reciprocal_ranks.append(1.0 / (ranked_ids.index(hits[0]) + 1) if hits else 0.0)
        output["by_k"][str(k)] = {
            "recall_at_k": total_hits / total_relevant if total_relevant else 0.0,
            "mean_query_recall_at_k": sum(recalls) / len(recalls),
            "mrr_at_k": sum(reciprocal_ranks) / len(reciprocal_ranks),
            "candidate_precision_at_k": total_hits / total_returned if total_returned else 0.0,
            "pair_completeness_at_k": total_hits / total_relevant if total_relevant else 0.0,
            "candidates_returned": total_returned,
            "mean_candidates_per_query": total_returned / len(query_rows),
            "reduction_ratio_at_k": 1.0 - total_returned / (len(query_rows) * len(candidate_by_id)),
        }
    return output


def benchmark_search(
    index: Any, queries: Sequence[Any], k: int = 50
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, float]]:
    import time

    start = time.perf_counter()
    results = {offer_id(query): index.search(query, k=k) for query in queries}
    elapsed = time.perf_counter() - start
    try:
        import psutil

        process_memory = int(psutil.Process().memory_info().rss)
    except ImportError:
        try:
            import resource

            process_memory = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
        except ImportError:
            process_memory = 0
    stats = {
        "index_build_seconds": float(getattr(index, "fit_seconds", 0.0)),
        "query_seconds": elapsed,
        "mean_query_seconds": elapsed / len(queries) if queries else 0.0,
        "index_memory_bytes": int(getattr(index, "memory_bytes", 0)),
        "process_rss_bytes_after_search": process_memory,
        "candidate_count": int(sum(len(rows) for rows in results.values())),
    }
    return results, stats
