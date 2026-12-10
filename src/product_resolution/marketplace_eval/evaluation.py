"""Locked test scoring, conservative entity clusters, and observed-price quality."""

from __future__ import annotations

import itertools
import math
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from statistics import median
from typing import Any

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

from product_resolution.calibration.decisions import apply_decision_policy
from product_resolution.price_intelligence.aggregation import aggregate_prices, parse_price
from product_resolution.resolution.cluster_metrics import clustering_metrics
from product_resolution.resolution.clustering import constrained_union_find
from product_resolution.retrieval.common import offer_id

from product_resolution.marketplace_eval.contracts import MarketplaceOffer
from product_resolution.marketplace_eval.metrics import decision_counts, pairwise_metrics
from product_resolution.marketplace_eval.splits import (
    CandidateRecord,
    PairRecord,
    _pair_id,
)


def candidate_pairs(
    offers: list[MarketplaceOffer],
    candidates: list[CandidateRecord],
    *,
    hard_similarity_min: float = 0.12,
) -> list[PairRecord]:
    """Attach evaluation labels after retrieval has fixed the candidate population."""
    by_id = {offer.canonical_offer_id: offer for offer in offers}
    rows: list[PairRecord] = []
    seen: set[str] = set()
    for candidate in candidates:
        left = by_id[candidate.query_id]
        right = by_id[candidate.candidate_id]
        if left.source_domain == right.source_domain:
            raise ValueError("Candidate pairs must come from distinct source domains.")
        key = _pair_id(left, right)
        if key in seen:
            continue
        seen.add(key)
        if left.product_entity_id is None or right.product_entity_id is None:
            raise ValueError("Evaluation candidate offers must have gold product labels.")
        rows.append(
            PairRecord(
                pair_id=key,
                left=left.to_model_offer(),
                right=right.to_model_offer(),
                label=int(left.product_entity_id == right.product_entity_id),
                negative_stratum=(
                    "hard"
                    if candidate.retrieval_score >= hard_similarity_min
                    and left.product_entity_id != right.product_entity_id
                    else "random"
                    if left.product_entity_id != right.product_entity_id
                    else None
                ),
                query_group=left.product_entity_id,
                query_domain=candidate.query_domain,
                candidate_domain=candidate.candidate_domain,
                retrieval_score=candidate.retrieval_score,
            )
        )
    if not rows:
        raise ValueError("Frozen retrieval produced no cross-domain candidate pairs.")
    if len({row.label for row in rows}) < 2:
        raise ValueError("The retrieved pair population must include positives and negatives.")
    return rows


def gold_cross_domain_positive_pairs(offers: list[MarketplaceOffer]) -> set[str]:
    by_entity: dict[str, list[MarketplaceOffer]] = defaultdict(list)
    for offer in offers:
        if offer.product_entity_id:
            by_entity[offer.product_entity_id].append(offer)
    pairs = set()
    for members in by_entity.values():
        for left, right in itertools.combinations(members, 2):
            if left.source_domain != right.source_domain:
                pairs.add(_pair_id(left, right))
    return pairs


def candidate_recall(offers: list[MarketplaceOffer], candidates: list[CandidateRecord]) -> dict[str, Any]:
    gold = gold_cross_domain_positive_pairs(offers)
    retrieved = {
        _pair_id(
            next(offer for offer in offers if offer.canonical_offer_id == row.query_id),
            next(offer for offer in offers if offer.canonical_offer_id == row.candidate_id),
        )
        for row in candidates
    }
    hits = gold & retrieved
    return {
        "gold_cross_domain_positive_pairs": len(gold),
        "retrieved_positive_pairs": len(hits),
        "candidate_recall": len(hits) / len(gold) if gold else None,
        "candidate_pair_count": len(candidates),
    }


def _currency(value: str | None) -> str | None:
    if value is None:
        return None
    code = value.strip().upper()
    return code if len(code) == 3 and code.isalpha() and code not in {"NAN", "NUL", "XXX"} else None


def _summary(values: Sequence[float]) -> tuple[float, float, float]:
    return float(min(values)), float(median(values)), float(max(values))


def _price_metrics(
    offers: list[MarketplaceOffer],
    predicted_entities: dict[str, str],
) -> dict[str, Any]:
    """Score predicted same-currency cross-domain pairings and pure-cluster summaries."""
    by_id = {offer.canonical_offer_id: offer for offer in offers}
    gold_pairs: set[tuple[str, str]] = set()
    predicted_pairs: set[tuple[str, str]] = set()
    all_by_entity_currency: dict[tuple[str, str], list[float]] = defaultdict(list)
    predicted_by_cluster_currency: dict[tuple[str, str], list[MarketplaceOffer]] = defaultdict(list)
    for offer in offers:
        currency = _currency(offer.currency)
        price = parse_price(offer.price)
        if currency and price is not None and offer.product_entity_id:
            all_by_entity_currency[(offer.product_entity_id, currency)].append(price)
        predicted_by_cluster_currency[(predicted_entities[offer.canonical_offer_id], currency or "")].append(offer)

    for left, right in itertools.combinations(offers, 2):
        if left.source_domain == right.source_domain:
            continue
        left_currency = _currency(left.currency)
        right_currency = _currency(right.currency)
        if left_currency is None or left_currency != right_currency:
            continue
        if parse_price(left.price) is None or parse_price(right.price) is None:
            continue
        key = tuple(sorted((left.canonical_offer_id, right.canonical_offer_id)))
        if left.product_entity_id == right.product_entity_id:
            gold_pairs.add(key)
        if predicted_entities[left.canonical_offer_id] == predicted_entities[right.canonical_offer_id]:
            predicted_pairs.add(key)

    tp = len(gold_pairs & predicted_pairs)
    fp = len(predicted_pairs - gold_pairs)
    fn = len(gold_pairs - predicted_pairs)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    eligible_offer_ids = {item for pair in gold_pairs for item in pair}
    covered_offer_ids = {item for pair in (gold_pairs & predicted_pairs) for item in pair}
    by_currency: dict[str, dict[str, int | float]] = {}
    currencies = sorted({_currency(offer.currency) for offer in offers if _currency(offer.currency)})
    for currency in currencies:
        actual = {
            pair for pair in gold_pairs
            if _currency(by_id[pair[0]].currency) == currency
        }
        predicted = {
            pair for pair in predicted_pairs
            if _currency(by_id[pair[0]].currency) == currency
        }
        c_tp = len(actual & predicted)
        c_fp = len(predicted - actual)
        c_fn = len(actual - predicted)
        c_precision = c_tp / (c_tp + c_fp) if c_tp + c_fp else 0.0
        c_recall = c_tp / (c_tp + c_fn) if c_tp + c_fn else 0.0
        by_currency[str(currency)] = {
            "gold_pairs": len(actual),
            "predicted_pairs": len(predicted),
            "correct_comparisons": c_tp,
            "incorrect_comparisons": c_fp,
            "missed_comparisons": c_fn,
            "precision": c_precision,
            "recall": c_recall,
            "f1": 2 * c_precision * c_recall / (c_precision + c_recall)
            if c_precision + c_recall else 0.0,
        }

    domain_counts: list[int] = []
    multi_domain_clusters = 0
    for values in predicted_by_cluster_currency.values():
        domains = {offer.source_domain for offer in values}
        domain_counts.append(len(domains))
        multi_domain_clusters += int(len(domains) > 1)

    summary_errors: list[dict[str, float | str]] = []
    for (cluster_id, currency), members in predicted_by_cluster_currency.items():
        if not currency or len(members) < 2:
            continue
        entity_labels = {offer.product_entity_id for offer in members}
        if len(entity_labels) != 1 or None in entity_labels:
            continue
        entity = next(iter(entity_labels))
        prices = [parse_price(offer.price) for offer in members]
        valid = [value for value in prices if value is not None]
        gold_values = all_by_entity_currency.get((str(entity), currency), [])
        if not valid or not gold_values:
            continue
        predicted_stats = _summary(valid)
        gold_stats = _summary(gold_values)
        summary_errors.append(
            {
                "cluster_id": cluster_id,
                "product_entity_id": str(entity),
                "currency": currency,
                "minimum_absolute_error": abs(predicted_stats[0] - gold_stats[0]),
                "median_absolute_error": abs(predicted_stats[1] - gold_stats[1]),
                "maximum_absolute_error": abs(predicted_stats[2] - gold_stats[2]),
                "n_predicted_offers": len(valid),
                "n_gold_offers": len(gold_values),
            }
        )
    summary_mae = {}
    for key in ("minimum_absolute_error", "median_absolute_error", "maximum_absolute_error"):
        vals = [float(row[key]) for row in summary_errors]
        summary_mae[key] = float(np.mean(vals)) if vals else None

    return {
        "definition": "only predicted same-cluster pairs with explicit equal ISO currency, positive parseable prices, and different source domains",
        "gold_comparable_pairs": len(gold_pairs),
        "predicted_comparable_pairs": len(predicted_pairs),
        "correct_comparisons": tp,
        "incorrect_comparisons": fp,
        "missed_comparisons": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "eligible_priced_offer_count": len(eligible_offer_ids),
        "eligible_priced_offers_covered_by_correct_comparison": len(covered_offer_ids),
        "eligible_priced_offer_coverage": (
            len(covered_offer_ids) / len(eligible_offer_ids) if eligible_offer_ids else None
        ),
        "currency_breakdown": by_currency,
        "predicted_cluster_domain_diversity": {
            "clusters_with_multiple_domains": multi_domain_clusters,
            "mean_domains_per_cluster_currency": float(np.mean(domain_counts))
            if domain_counts else 0.0,
        },
        "gold_price_summary_accuracy": {
            "pure_cluster_currency_groups_evaluated": len(summary_errors),
            "mean_absolute_errors": summary_mae,
            "comparisons": summary_errors[:100],
            "note": "Only pure predicted clusters with at least two valid same-currency offers are compared to their gold entity summary.",
        },
        "fx_conversion_applied": False,
        "price_forecasting_claimed": False,
    }


def evaluate_locked_test(
    offers: list[MarketplaceOffer],
    candidates: list[CandidateRecord],
    *,
    model_name: str,
    score_pairs: Callable[[list[PairRecord]], Sequence[float]],
    calibrator: Any,
    decision_policy: dict[str, Any],
    artifact_info: dict[str, Any] | None = None,
    bootstrap_replicates: int = 500,
) -> dict[str, Any]:
    """Evaluate one frozen model and policy on one externally locked test population."""
    started = time.perf_counter()
    rows = candidate_pairs(offers, candidates)
    labels = np.asarray([row.label for row in rows], dtype=np.int64)
    raw_scores = np.asarray(score_pairs(rows), dtype=np.float64).reshape(-1)
    if len(raw_scores) != len(rows) or not np.isfinite(raw_scores).all():
        raise ValueError("Model scorer must return one finite raw score per frozen candidate pair.")
    probabilities = calibrator.predict_proba(raw_scores)
    match_threshold = float(decision_policy["match_threshold"])
    reject_threshold = float(decision_policy["reject_threshold"])
    decisions = apply_decision_policy(
        probabilities.tolist(),
        match_threshold=match_threshold,
        reject_threshold=reject_threshold,
    )
    counts = decision_counts(probabilities, match_threshold, reject_threshold)
    metrics = pairwise_metrics(
        labels,
        probabilities,
        match_threshold,
        groups=[row.query_group for row in rows],
        bootstrap_replicates=bootstrap_replicates,
    )
    domain_breakdown: dict[str, Any] = {}
    for domain in sorted({row.query_domain or "" for row in rows}):
        indexes = [index for index, row in enumerate(rows) if (row.query_domain or "") == domain]
        if not indexes or len(set(labels[indexes].tolist())) < 2:
            continue
        domain_breakdown[domain] = pairwise_metrics(
            labels[indexes],
            probabilities[indexes],
            match_threshold,
            bootstrap_replicates=bootstrap_replicates,
            seed=20261210,
        )

    model_offers = [offer.to_model_offer() for offer in offers]
    accepted_edges: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for row, probability, decision in zip(rows, probabilities, decisions, strict=True):
        if decision == "automatic_match":
            accepted_edges.append(
                {
                    "left_id": offer_id(row.left),
                    "right_id": offer_id(row.right),
                    "score": float(probability),
                }
            )
        prediction = int(decision == "automatic_match")
        if prediction != row.label and len(errors) < 100:
            errors.append(
                {
                    "pair_id": row.pair_id,
                    "left_offer_id": offer_id(row.left),
                    "right_offer_id": offer_id(row.right),
                    "left_domain": row.query_domain,
                    "right_domain": row.candidate_domain,
                    "gold_match": row.label,
                    "probability": float(probability),
                    "decision": decision,
                    "error": "false_positive" if prediction else "false_negative",
                }
            )
    predicted_entities = constrained_union_find(
        model_offers,
        accepted_edges,
        threshold=match_threshold,
    )
    true_entities = [offer.product_entity_id for offer in offers]
    if any(entity is None for entity in true_entities):
        raise ValueError("Locked test offers need evaluation-only product_entity_id labels.")
    cluster = clustering_metrics(
        [str(value) for value in true_entities],
        [predicted_entities[offer.canonical_offer_id] for offer in offers],
        offer_ids=[offer.canonical_offer_id for offer in offers],
    )
    prices = _price_metrics(offers, predicted_entities)
    elapsed = time.perf_counter() - started
    return {
        "model": model_name,
        "test_pairwise": metrics,
        "candidate_recall": candidate_recall(offers, candidates),
        "decision_counts": counts,
        "decision_policy": {
            "match_threshold": match_threshold,
            "reject_threshold": reject_threshold,
            "selected_on": "validation_only",
        },
        "cluster_quality": cluster,
        "same_currency_price_quality": prices,
        "per_query_domain": domain_breakdown,
        "errors": errors,
        "runtime": {
            "test_evaluation_seconds": elapsed,
            "candidate_pairs_scored": len(rows),
            "mean_seconds_per_pair": elapsed / len(rows) if rows else 0.0,
        },
        "model_artifact": artifact_info or {},
    }
