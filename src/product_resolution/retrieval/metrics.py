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
    """Evaluate ranked candidates with explicit micro/macro populations.

    Recall@K and pair completeness use all known relevant query-catalogue pairs.
    Mean query recall uses queries with at least one relevant catalogue record.
    MRR and candidate precision include every query; unmatched queries contribute
    zero reciprocal rank, and any returned result counts as a false positive.
    Reduction ratio uses all possible non-self query-catalogue comparisons.
    """
    from product_resolution.retrieval.common import unique_records

    if not queries:
        raise ValueError("At least one query is required.")
    cutoffs = [int(value) for value in k_values]
    if not cutoffs or any(value < 1 for value in cutoffs):
        raise ValueError("k_values must contain positive integers.")
    if len(cutoffs) != len(set(cutoffs)):
        raise ValueError("k_values must not contain duplicates.")

    query_ids = [offer_id(query) for query in queries]
    if len(query_ids) != len(set(query_ids)):
        raise ValueError("Query offers must have unique IDs.")
    unique_candidates, candidate_ids = unique_records(candidates)
    candidate_by_id = dict(zip(candidate_ids, unique_candidates, strict=True))

    relevant_by_query: dict[str, set[str]] = {}
    total_relevant = 0
    queries_with_relevant = 0
    for query, query_id in zip(queries, query_ids, strict=True):
        cluster = get_value(query, "cluster_id")
        if cluster is None:
            raise ValueError("cluster_id is required for retrieval evaluation, not model input.")
        relevant = set()
        for candidate_id, candidate in candidate_by_id.items():
            candidate_cluster = get_value(candidate, "cluster_id")
            if (
                candidate_id != query_id
                and candidate_cluster is not None
                and str(candidate_cluster) == str(cluster)
            ):
                relevant.add(candidate_id)
        relevant_by_query[query_id] = relevant
        total_relevant += len(relevant)
        queries_with_relevant += int(bool(relevant))

    if total_relevant == 0:
        raise ValueError("No query offers have a matching offer in the candidate catalogue.")

    possible_pairs = sum(
        len(candidate_by_id) - int(query_id in candidate_by_id) for query_id in query_ids
    )
    output: dict[str, Any] = {
        "query_count": len(queries),
        "queries_scored": queries_with_relevant,
        "queries_with_relevant_candidates": queries_with_relevant,
        "queries_without_relevant_candidates": len(queries) - queries_with_relevant,
        "relevant_pairs": total_relevant,
        "total_relevant_query_catalogue_pairs": total_relevant,
        "possible_non_self_pairs": possible_pairs,
        "candidate_catalogue_size": len(candidate_by_id),
        "by_k": {},
    }

    for k in cutoffs:
        total_hits = 0
        total_returned = 0
        query_recalls: list[float] = []
        reciprocal_ranks: list[float] = []
        for query_id in query_ids:
            relevant = relevant_by_query[query_id]
            ranked_ids: list[str] = []
            seen: set[str] = set()
            for row in retrieved.get(query_id, ()):
                value = row.get("offer_id", row.get("id"))
                if value is None:
                    continue
                candidate_id = str(value).strip()
                if not candidate_id or candidate_id == query_id or candidate_id in seen:
                    continue
                if candidate_id not in candidate_by_id:
                    raise ValueError(
                        f"Retrieved offer {candidate_id!r} is absent from the candidate catalogue."
                    )
                seen.add(candidate_id)
                ranked_ids.append(candidate_id)
                if len(ranked_ids) == k:
                    break
            hits = [candidate_id for candidate_id in ranked_ids if candidate_id in relevant]
            total_hits += len(hits)
            total_returned += len(ranked_ids)
            if relevant:
                query_recalls.append(len(hits) / len(relevant))
            reciprocal_ranks.append(1.0 / (ranked_ids.index(hits[0]) + 1) if hits else 0.0)

        pair_completeness = total_hits / total_relevant
        output["by_k"][str(k)] = {
            "recall_at_k": pair_completeness,
            "pair_completeness_at_k": pair_completeness,
            "mean_query_recall_at_k": (
                sum(query_recalls) / len(query_recalls) if query_recalls else 0.0
            ),
            "mrr_at_k": sum(reciprocal_ranks) / len(reciprocal_ranks),
            "candidate_precision_at_k": total_hits / total_returned if total_returned else 0.0,
            "candidates_returned": total_returned,
            "mean_candidates_per_query": total_returned / len(queries),
            "reduction_ratio_at_k": (
                1.0 - total_returned / possible_pairs if possible_pairs else 0.0
            ),
            "relevant_pairs_retrieved": total_hits,
            "relevant_pairs_denominator": total_relevant,
            "queries_in_mrr_denominator": len(queries),
            "queries_in_mean_recall_denominator": len(query_recalls),
            "candidate_comparisons_denominator": possible_pairs,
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

def evaluate_labeled_retrieval(
    queries: Sequence[Any],
    candidates: Sequence[Any],
    retrieved: Mapping[str, Sequence[Mapping[str, Any]]],
    labelled_pairs: Sequence[tuple[str, str, int]],
    k_values: Sequence[int] = (1, 5, 10, 20, 50),
) -> dict[str, Any]:
    """Evaluate ranked candidates using explicit WDC Block pair annotations.

    Only labelled query-candidate pairs contribute to candidate precision; the
    returned-candidate label coverage is reported separately because unlabelled
    candidates are unknown, not negatives. Pair completeness uses all positive
    labelled pairs for the selected query population. MRR includes every query
    ID in the labelled split, assigning zero where no positive pair is labelled.
    """
    from product_resolution.retrieval.common import unique_records

    if not queries:
        raise ValueError("At least one query is required.")
    cutoffs = [int(value) for value in k_values]
    if not cutoffs or any(value < 1 for value in cutoffs):
        raise ValueError("k_values must contain positive integers.")
    if len(cutoffs) != len(set(cutoffs)):
        raise ValueError("k_values must not contain duplicates.")

    query_ids = [offer_id(query) for query in queries]
    if len(query_ids) != len(set(query_ids)):
        raise ValueError("Query offers must have unique IDs.")
    unique_candidates, candidate_ids = unique_records(candidates)
    candidate_by_id = dict(zip(candidate_ids, unique_candidates, strict=True))
    query_id_set = set(query_ids)
    candidate_id_set = set(candidate_ids)

    labelled_by_query: dict[str, dict[str, int]] = {query_id: {} for query_id in query_ids}
    for query_id, candidate_id, label in labelled_pairs:
        if query_id not in query_id_set:
            raise ValueError(f"Labelled pair query {query_id!r} is outside the query population.")
        if candidate_id not in candidate_id_set:
            raise ValueError(
                f"Labelled pair candidate {candidate_id!r} is outside the candidate catalogue."
            )
        if label not in {0, 1}:
            raise ValueError("Pair labels must be binary integers.")
        previous = labelled_by_query[query_id].get(candidate_id)
        if previous is not None and previous != label:
            raise ValueError(f"Conflicting labels for pair ({query_id!r}, {candidate_id!r}).")
        labelled_by_query[query_id][candidate_id] = label

    positive_by_query = {
        query_id: {candidate_id for candidate_id, label in labels.items() if label == 1}
        for query_id, labels in labelled_by_query.items()
    }
    total_positive = sum(len(values) for values in positive_by_query.values())
    if total_positive == 0:
        raise ValueError("No positive labelled pairs exist in this query population.")
    possible_pairs = len(query_ids) * len(candidate_by_id)

    output: dict[str, Any] = {
        "query_count": len(query_ids),
        "queries_scored": len(query_ids),
        "queries_with_positive_labelled_candidates": sum(
            bool(values) for values in positive_by_query.values()
        ),
        "queries_without_positive_labelled_candidates": sum(
            not values for values in positive_by_query.values()
        ),
        "labelled_pairs": sum(len(values) for values in labelled_by_query.values()),
        "positive_labelled_pairs": total_positive,
        "negative_labelled_pairs": sum(
            label == 0
            for values in labelled_by_query.values()
            for label in values.values()
        ),
        "possible_cross_table_pairs": possible_pairs,
        "candidate_catalogue_size": len(candidate_by_id),
        "candidate_precision_basis": "retrieved candidates with an explicit pair label only",
        "unlabelled_candidate_policy": "unknown; excluded from labelled candidate precision",
        "by_k": {},
    }

    for k in cutoffs:
        total_hits = 0
        total_returned = 0
        labelled_returned = 0
        query_recalls: list[float] = []
        reciprocal_ranks: list[float] = []
        negative_retrieved = 0

        for query_id in query_ids:
            labels = labelled_by_query[query_id]
            relevant = positive_by_query[query_id]
            ranked_ids: list[str] = []
            seen: set[str] = set()
            for row in retrieved.get(query_id, ()):
                value = row.get("offer_id", row.get("id"))
                if value is None:
                    continue
                candidate_id = str(value).strip()
                if not candidate_id or candidate_id in seen:
                    continue
                if candidate_id not in candidate_by_id:
                    raise ValueError(
                        f"Retrieved offer {candidate_id!r} is absent from the candidate catalogue."
                    )
                seen.add(candidate_id)
                ranked_ids.append(candidate_id)
                if len(ranked_ids) == k:
                    break

            hits = [candidate_id for candidate_id in ranked_ids if labels.get(candidate_id) == 1]
            known = [candidate_id for candidate_id in ranked_ids if candidate_id in labels]
            negative_retrieved += sum(labels[candidate_id] == 0 for candidate_id in known)
            total_hits += len(hits)
            total_returned += len(ranked_ids)
            labelled_returned += len(known)

            if relevant:
                query_recalls.append(len(hits) / len(relevant))
            reciprocal_ranks.append(
                1.0 / (ranked_ids.index(hits[0]) + 1) if hits else 0.0
            )

        output["by_k"][str(k)] = {
            "recall_at_k": total_hits / total_positive,
            "pair_completeness_at_k": total_hits / total_positive,
            "mean_query_recall_at_k": (
                sum(query_recalls) / len(query_recalls) if query_recalls else 0.0
            ),
            "mrr_at_k": sum(reciprocal_ranks) / len(reciprocal_ranks),
            "candidate_precision_at_k": (
                total_hits / labelled_returned if labelled_returned else 0.0
            ),
            "candidate_precision_labelled_at_k": (
                total_hits / labelled_returned if labelled_returned else 0.0
            ),
            "labelled_candidate_coverage_at_k": (
                labelled_returned / total_returned if total_returned else 0.0
            ),
            "labelled_candidates_returned": labelled_returned,
            "positive_labelled_candidates_retrieved": total_hits,
            "negative_labelled_candidates_retrieved": negative_retrieved,
            "candidates_returned": total_returned,
            "mean_candidates_per_query": total_returned / len(query_ids),
            "reduction_ratio_at_k": 1.0 - total_returned / possible_pairs,
            "positive_labelled_pairs_denominator": total_positive,
            "queries_in_mrr_denominator": len(query_ids),
            "queries_in_mean_recall_denominator": len(query_recalls),
            "labelled_candidate_precision_denominator": labelled_returned,
            "all_candidate_count_denominator": total_returned,
            "possible_cross_table_pair_denominator": possible_pairs,
        }
    return output
