"""Locked test scoring, conservative entity clusters, and observed-price quality."""

from __future__ import annotations

import itertools
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from statistics import median
from typing import Any

import numpy as np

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
    require_both_classes: bool = True,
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
                    else "low_similarity"
                    if left.product_entity_id != right.product_entity_id
                    else None
                ),
                query_group=left.product_entity_id,
                query_domain=candidate.query_domain,
                candidate_domain=candidate.candidate_domain,
                retrieval_score=candidate.retrieval_score,
            )
        )
    if not rows and require_both_classes:
        raise ValueError("Frozen retrieval produced no cross-domain candidate pairs.")
    if require_both_classes and len({row.label for row in rows}) < 2:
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


def candidate_recall(
    offers: list[MarketplaceOffer], candidates: list[CandidateRecord]
) -> dict[str, Any]:
    gold = gold_cross_domain_positive_pairs(offers)
    offer_by_id = {offer.canonical_offer_id: offer for offer in offers}
    retrieved = {
        _pair_id(offer_by_id[row.query_id], offer_by_id[row.candidate_id])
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



def _merchant_id(offer: Any) -> str | None:
    """Return only an explicitly supplied merchant identifier; never infer from domain."""
    direct = getattr(offer, "merchant_id", None)
    if direct is None:
        source_fields = getattr(offer, "source_fields", {})
        direct = source_fields.get("merchant_id") if isinstance(source_fields, Mapping) else None
    if direct is None:
        return None
    value = str(direct).strip()
    return value or None


def _cross_merchant_pair_count(members: list[MarketplaceOffer]) -> int:
    """Count pairs with different verified merchants and different source domains."""
    by_domain: dict[str, list[MarketplaceOffer]] = defaultdict(list)
    for member in members:
        if _merchant_id(member) is not None:
            by_domain[member.source_domain].append(member)

    def cross_domain_count(rows: list[MarketplaceOffer]) -> int:
        domain_counts: dict[str, int] = defaultdict(int)
        for row in rows:
            domain_counts[row.source_domain] += 1
        total = len(rows)
        return total * (total - 1) // 2 - sum(
            count * (count - 1) // 2 for count in domain_counts.values()
        )

    all_cross_domain = cross_domain_count(
        [member for domain_rows in by_domain.values() for member in domain_rows]
    )
    by_merchant: dict[str, list[MarketplaceOffer]] = defaultdict(list)
    for domain_rows in by_domain.values():
        for member in domain_rows:
            merchant = _merchant_id(member)
            if merchant is not None:
                by_merchant[merchant].append(member)
    same_merchant_cross_domain = sum(
        cross_domain_count(merchant_rows) for merchant_rows in by_merchant.values()
    )
    return max(0, all_cross_domain - same_merchant_cross_domain)


def gold_cross_merchant_positive_pairs(offers: list[MarketplaceOffer]) -> set[str]:
    by_entity: dict[str, list[MarketplaceOffer]] = defaultdict(list)
    for offer in offers:
        if offer.product_entity_id:
            by_entity[offer.product_entity_id].append(offer)
    pairs: set[str] = set()
    for members in by_entity.values():
        for left, right in itertools.combinations(members, 2):
            left_merchant = _merchant_id(left)
            right_merchant = _merchant_id(right)
            if (
                left.source_domain != right.source_domain
                and left_merchant is not None
                and right_merchant is not None
                and left_merchant != right_merchant
            ):
                pairs.add(_pair_id(left, right))
    return pairs


def cross_merchant_candidate_recall(
    offers: list[MarketplaceOffer],
    candidates: list[CandidateRecord],
) -> dict[str, Any]:
    """Measure candidate recall only on pairs with distinct verified merchants."""
    gold = gold_cross_merchant_positive_pairs(offers)
    offer_by_id = {offer.canonical_offer_id: offer for offer in offers}
    retrieved = {
        _pair_id(offer_by_id[row.query_id], offer_by_id[row.candidate_id])
        for row in candidates
    }
    hits = gold & retrieved
    return {
        "gold_cross_merchant_positive_pairs": len(gold),
        "retrieved_positive_pairs": len(hits),
        "candidate_recall": len(hits) / len(gold) if gold else None,
        "candidate_pair_count": len(retrieved),
        "status": "estimable" if gold else "not_estimable_verified_merchant_ids_missing",
    }


def _cross_merchant_cluster_metrics(
    offers: list[MarketplaceOffer],
    predicted_entities: dict[str, str],
) -> dict[str, Any]:
    gold_groups: dict[str, list[MarketplaceOffer]] = defaultdict(list)
    predicted_groups: dict[str, list[MarketplaceOffer]] = defaultdict(list)
    for offer in offers:
        if _merchant_id(offer) is None:
            continue
        if offer.product_entity_id:
            gold_groups[offer.product_entity_id].append(offer)
        predicted_groups[predicted_entities[offer.canonical_offer_id]].append(offer)

    total_gold = sum(_cross_merchant_pair_count(members) for members in gold_groups.values())
    total_predicted = sum(
        _cross_merchant_pair_count(members) for members in predicted_groups.values()
    )
    tp = 0
    eligible_offer_ids: set[str] = set()
    correctly_covered_ids: set[str] = set()
    predicted_covered_ids: set[str] = set()
    for members in gold_groups.values():
        if _cross_merchant_pair_count(members):
            eligible_offer_ids.update(offer.canonical_offer_id for offer in members)
    for members in predicted_groups.values():
        if _cross_merchant_pair_count(members):
            predicted_covered_ids.update(offer.canonical_offer_id for offer in members)
        by_entity: dict[str, list[MarketplaceOffer]] = defaultdict(list)
        for member in members:
            if member.product_entity_id:
                by_entity[member.product_entity_id].append(member)
        for entity_members in by_entity.values():
            count = _cross_merchant_pair_count(entity_members)
            tp += count
            if count:
                correctly_covered_ids.update(
                    offer.canonical_offer_id for offer in entity_members
                )
    fp = max(0, total_predicted - tp)
    fn = max(0, total_gold - tp)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "gold_cross_merchant_pairs": total_gold,
        "predicted_cross_merchant_pairs": total_predicted,
        "correct_comparisons": tp,
        "incorrect_comparisons": fp,
        "missed_comparisons": fn,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "eligible_priced_offers": len(eligible_offer_ids),
        "offers_covered_by_any_prediction": len(predicted_covered_ids & eligible_offer_ids),
        "offers_covered_by_correct_prediction": len(correctly_covered_ids & eligible_offer_ids),
        "eligible_offer_coverage": (
            len(predicted_covered_ids & eligible_offer_ids) / len(eligible_offer_ids)
            if eligible_offer_ids else None
        ),
        "status": (
            "estimable"
            if total_gold > 0
            else "not_estimable_verified_cross_merchant_product_pairs_unavailable"
        ),
    }


def _cross_merchant_price_metrics(
    offers: list[MarketplaceOffer],
    predicted_entities: dict[str, str],
) -> dict[str, Any]:
    gold_groups: dict[tuple[str, str], list[MarketplaceOffer]] = defaultdict(list)
    predicted_groups: dict[tuple[str, str], list[MarketplaceOffer]] = defaultdict(list)
    for offer in offers:
        merchant = _merchant_id(offer)
        currency = _currency(offer.currency)
        if merchant is None or currency is None or parse_price(offer.price) is None:
            continue
        if offer.product_entity_id:
            gold_groups[(offer.product_entity_id, currency)].append(offer)
        predicted_groups[(predicted_entities[offer.canonical_offer_id], currency)].append(offer)

    gold_counts: dict[str, int] = defaultdict(int)
    predicted_counts: dict[str, int] = defaultdict(int)
    true_positive_counts: dict[str, int] = defaultdict(int)
    false_positive_counts: dict[str, int] = defaultdict(int)
    total_gold = 0
    total_predicted = 0
    tp = 0
    eligible_offers: set[str] = set()
    predicted_covered: set[str] = set()
    correctly_covered: set[str] = set()
    for (_, currency), members in gold_groups.items():
        count = _cross_merchant_pair_count(members)
        total_gold += count
        gold_counts[currency] += count
        if count:
            eligible_offers.update(offer.canonical_offer_id for offer in members)
    for (_, currency), members in predicted_groups.items():
        count = _cross_merchant_pair_count(members)
        total_predicted += count
        predicted_counts[currency] += count
        if count:
            predicted_covered.update(offer.canonical_offer_id for offer in members)
        by_entity: dict[str, list[MarketplaceOffer]] = defaultdict(list)
        for member in members:
            if member.product_entity_id:
                by_entity[member.product_entity_id].append(member)
        for entity_members in by_entity.values():
            entity_count = _cross_merchant_pair_count(entity_members)
            tp += entity_count
            if entity_count:
                correctly_covered.update(
                    offer.canonical_offer_id for offer in entity_members
                )
        true_positive_counts[currency] += sum(
            _cross_merchant_pair_count(entity_members)
            for entity_members in by_entity.values()
        )
        false_positive_counts[currency] += (
            count
            - sum(
                _cross_merchant_pair_count(entity_members)
                for entity_members in by_entity.values()
            )
        )

    fp = max(0, total_predicted - tp)
    fn = max(0, total_gold - tp)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    by_currency: dict[str, Any] = {}
    for currency in sorted(set(gold_counts) | set(predicted_counts)):
        c_tp = true_positive_counts[currency]
        c_fp = false_positive_counts[currency]
        c_fn = max(0, gold_counts[currency] - c_tp)
        c_precision = c_tp / (c_tp + c_fp) if c_tp + c_fp else 0.0
        c_recall = c_tp / (c_tp + c_fn) if c_tp + c_fn else 0.0
        by_currency[currency] = {
            "gold_pairs": gold_counts[currency],
            "predicted_pairs": predicted_counts[currency],
            "correct_pairs": c_tp,
            "incorrect_pairs": c_fp,
            "missed_pairs": c_fn,
            "precision": c_precision,
            "recall": c_recall,
            "f1": (
                2 * c_precision * c_recall / (c_precision + c_recall)
                if c_precision + c_recall else 0.0
            ),
        }
    merchant_ids = {_merchant_id(offer) for offer in offers if _merchant_id(offer)}
    known_offer_count = sum(_merchant_id(offer) is not None for offer in offers)
    return {
        "definition": (
            "distinct verified merchant_id values, distinct source domains, explicit same currency, "
            "and positive parseable observed prices; merchant identity is never inferred from hostname"
        ),
        "verified_merchant_id_offer_coverage": known_offer_count / len(offers) if offers else 0.0,
        "distinct_verified_merchants": len(merchant_ids),
        "gold_cross_merchant_pairs": total_gold,
        "predicted_cross_merchant_pairs": total_predicted,
        "correct_comparisons": tp,
        "incorrect_comparisons": fp,
        "missed_comparisons": fn,
        "precision": precision if total_gold or total_predicted else None,
        "recall": recall if total_gold or total_predicted else None,
        "f1": (
            2 * precision * recall / (precision + recall)
            if precision + recall else None
        ),
        "eligible_priced_offers": len(eligible_offers),
        "offers_covered_by_any_prediction": len(predicted_covered & eligible_offers),
        "offers_covered_by_correct_prediction": len(correctly_covered & eligible_offers),
        "eligible_priced_offer_coverage": (
            len(predicted_covered & eligible_offers) / len(eligible_offers)
            if eligible_offers else None
        ),
        "currency_breakdown": by_currency,
        "fx_conversion_applied": False,
        "status": (
            "estimable"
            if total_gold > 0
            else "not_estimable_verified_merchant_ids_or_cross_merchant_prices_missing"
        ),
    }

def _price_metrics(
    offers: list[MarketplaceOffer],
    predicted_entities: dict[str, str],
) -> dict[str, Any]:
    """Score predicted same-currency cross-domain pairings and pure-cluster summaries."""
    gold_groups: dict[tuple[str, str], list[MarketplaceOffer]] = defaultdict(list)
    predicted_groups: dict[tuple[str, str], list[MarketplaceOffer]] = defaultdict(list)
    all_by_entity_currency: dict[tuple[str, str], list[float]] = defaultdict(list)
    for offer in offers:
        currency = _currency(offer.currency)
        price = parse_price(offer.price)
        if currency is None or price is None:
            continue
        if offer.product_entity_id:
            gold_groups[(offer.product_entity_id, currency)].append(offer)
        predicted_groups[(predicted_entities[offer.canonical_offer_id], currency)].append(offer)
        if offer.product_entity_id:
            all_by_entity_currency[(offer.product_entity_id, currency)].append(price)

    gold_counts: dict[str, int] = defaultdict(int)
    predicted_counts: dict[str, int] = defaultdict(int)
    true_positive_counts: dict[str, int] = defaultdict(int)
    false_positive_counts: dict[str, int] = defaultdict(int)
    predicted_covered_offer_ids: set[str] = set()
    correctly_covered_offer_ids: set[str] = set()
    eligible_offer_ids: set[str] = set()
    total_gold = 0
    total_predicted = 0
    tp = 0
    fp = 0

    def cross_domain_pair_count(members: list[MarketplaceOffer]) -> int:
        domain_counts: dict[str, int] = defaultdict(int)
        for member in members:
            domain_counts[member.source_domain] += 1
        total = len(members)
        return (total * (total - 1) // 2) - sum(
            count * (count - 1) // 2 for count in domain_counts.values()
        )

    for (entity, currency), members in gold_groups.items():
        count = cross_domain_pair_count(members)
        total_gold += count
        gold_counts[currency] += count
        if count:
            eligible_offer_ids.update(member.canonical_offer_id for member in members)

    for (cluster, currency), members in predicted_groups.items():
        count = cross_domain_pair_count(members)
        total_predicted += count
        predicted_counts[currency] += count
        if count == 0:
            continue
        # A predicted comparison is correct only when both offers share the gold
        # entity. Count cross-domain pairs without enumerating unrelated pairs.
        by_entity: dict[str, list[MarketplaceOffer]] = defaultdict(list)
        by_domain: dict[str, list[MarketplaceOffer]] = defaultdict(list)
        for member in members:
            by_domain[member.source_domain].append(member)
            if member.product_entity_id:
                by_entity[member.product_entity_id].append(member)
        for domain_members in by_domain.values():
            if len(by_domain) > 1:
                predicted_covered_offer_ids.update(
                    member.canonical_offer_id for member in domain_members
                )
        correct = sum(cross_domain_pair_count(entity_members) for entity_members in by_entity.values())
        incorrect = count - correct
        tp += correct
        fp += incorrect
        true_positive_counts[currency] += correct
        false_positive_counts[currency] += incorrect
        for entity_members in by_entity.values():
            if cross_domain_pair_count(entity_members):
                correctly_covered_offer_ids.update(
                    member.canonical_offer_id for member in entity_members
                )

    fn = max(0, total_gold - tp)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    by_currency: dict[str, dict[str, int | float]] = {}
    for currency in sorted(set(gold_counts) | set(predicted_counts)):
        c_tp = true_positive_counts[currency]
        c_fp = false_positive_counts[currency]
        c_fn = max(0, gold_counts[currency] - c_tp)
        c_precision = c_tp / (c_tp + c_fp) if c_tp + c_fp else 0.0
        c_recall = c_tp / (c_tp + c_fn) if c_tp + c_fn else 0.0
        by_currency[currency] = {
            "gold_pairs": gold_counts[currency],
            "predicted_pairs": predicted_counts[currency],
            "correct_comparisons": c_tp,
            "incorrect_comparisons": c_fp,
            "missed_comparisons": c_fn,
            "precision": c_precision,
            "recall": c_recall,
            "f1": 2 * c_precision * c_recall / (c_precision + c_recall)
            if c_precision + c_recall else 0.0,
        }

    source_pair_counts: dict[tuple[str, str], dict[str, int]] = defaultdict(
        lambda: {"gold": 0, "predicted": 0, "correct": 0}
    )

    def add_domain_pairs(
        members: list[MarketplaceOffer],
        bucket: str,
    ) -> None:
        counts: dict[str, int] = defaultdict(int)
        for member in members:
            counts[member.source_domain] += 1
        domains = sorted(counts)
        for index, left_domain in enumerate(domains):
            for right_domain in domains[index + 1 :]:
                source_pair_counts[(left_domain, right_domain)][bucket] += (
                    counts[left_domain] * counts[right_domain]
                )

    for members in gold_groups.values():
        add_domain_pairs(members, "gold")
    for members in predicted_groups.values():
        add_domain_pairs(members, "predicted")
    for members in predicted_groups.values():
        by_entity: dict[str, list[MarketplaceOffer]] = defaultdict(list)
        for member in members:
            if member.product_entity_id:
                by_entity[member.product_entity_id].append(member)
        for entity_members in by_entity.values():
            add_domain_pairs(entity_members, "correct")

    source_domain_breakdown: dict[str, dict[str, int | float]] = {}
    for (left_domain, right_domain), counts in sorted(source_pair_counts.items()):
        source_precision = (
            counts["correct"] / counts["predicted"] if counts["predicted"] else 0.0
        )
        source_recall = (
            counts["correct"] / counts["gold"] if counts["gold"] else 0.0
        )
        source_domain_breakdown[f"{left_domain} <> {right_domain}"] = {
            "gold_pairs": counts["gold"],
            "predicted_pairs": counts["predicted"],
            "correct_pairs": counts["correct"],
            "incorrect_pairs": counts["predicted"] - counts["correct"],
            "missed_pairs": counts["gold"] - counts["correct"],
            "precision": source_precision,
            "recall": source_recall,
            "f1": (
                2 * source_precision * source_recall / (source_precision + source_recall)
                if source_precision + source_recall
                else 0.0
            ),
        }

    domain_counts: list[int] = []
    multi_domain_clusters = 0
    for members in predicted_groups.values():
        distinct_domains = {offer.source_domain for offer in members}
        domain_counts.append(len(distinct_domains))
        multi_domain_clusters += int(len(distinct_domains) > 1)

    summary_errors: list[dict[str, float | str]] = []
    cluster_members: dict[tuple[str, str], list[MarketplaceOffer]] = defaultdict(list)
    for offer in offers:
        currency = _currency(offer.currency)
        if currency:
            cluster_members[(predicted_entities[offer.canonical_offer_id], currency)].append(offer)
    for (cluster_id, currency), members in cluster_members.items():
        valid_members = [
            offer for offer in members
            if parse_price(offer.price) is not None and offer.product_entity_id is not None
        ]
        entity_labels = {offer.product_entity_id for offer in valid_members}
        if len(entity_labels) != 1 or not valid_members:
            continue
        entity = str(next(iter(entity_labels)))
        predicted_values = [
            value
            for offer in valid_members
            if (value := parse_price(offer.price)) is not None
        ]
        gold_values = all_by_entity_currency.get((entity, currency), [])
        if len(predicted_values) < 2 or not gold_values:
            continue
        predicted_stats = _summary(predicted_values)
        gold_stats = _summary(gold_values)
        summary_errors.append(
            {
                "cluster_id": cluster_id,
                "product_entity_id": entity,
                "currency": currency,
                "minimum_absolute_error": abs(predicted_stats[0] - gold_stats[0]),
                "median_absolute_error": abs(predicted_stats[1] - gold_stats[1]),
                "maximum_absolute_error": abs(predicted_stats[2] - gold_stats[2]),
                "n_predicted_offers": len(predicted_values),
                "n_gold_offers": len(gold_values),
            }
        )
    summary_mae = {}
    for key in ("minimum_absolute_error", "median_absolute_error", "maximum_absolute_error"):
        vals = [float(row[key]) for row in summary_errors]
        summary_mae[key] = float(np.mean(vals)) if vals else None

    return {
        "definition": "only predicted same-cluster pairs with explicit equal ISO currency, positive parseable prices, and different source domains",
        "gold_comparable_pairs": total_gold,
        "predicted_comparable_pairs": total_predicted,
        "correct_comparisons": tp,
        "incorrect_comparisons": fp,
        "missed_comparisons": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "eligible_priced_offer_count": len(eligible_offer_ids),
        "eligible_priced_offers_covered_by_any_predicted_comparison": len(
            predicted_covered_offer_ids & eligible_offer_ids
        ),
        "eligible_priced_offers_covered_by_correct_comparison": len(
            correctly_covered_offer_ids & eligible_offer_ids
        ),
        "eligible_priced_offer_coverage": (
            len(predicted_covered_offer_ids & eligible_offer_ids) / len(eligible_offer_ids)
            if eligible_offer_ids else None
        ),
        "currency_breakdown": by_currency,
        "source_domain_pair_breakdown": source_domain_breakdown,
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
    rows = candidate_pairs(offers, candidates, require_both_classes=False)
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
    metrics = (
        pairwise_metrics(
            labels,
            probabilities,
            match_threshold,
            groups=[row.query_group for row in rows],
            bootstrap_replicates=bootstrap_replicates,
        )
        if rows
        else {
            "pair_count": 0,
            "positive_count": 0,
            "negative_count": 0,
            "precision": None,
            "recall": None,
            "f1": None,
            "pr_auc": None,
            "warning": "No candidates were retrieved; pairwise metrics are not estimable.",
        }
    )
    negative_strata_breakdown: dict[str, Any] = {}
    for stratum in ("hard", "low_similarity"):
        indexes = [
            index
            for index, row in enumerate(rows)
            if row.label == 0 and row.negative_stratum == stratum
        ]
        if not indexes:
            negative_strata_breakdown[stratum] = {
                "negative_count": 0,
                "automatic_match_count": 0,
                "automatic_match_rate": None,
                "mean_predicted_match_probability": None,
            }
            continue
        stratum_decisions = [decisions[index] for index in indexes]
        stratum_probabilities = probabilities[indexes]
        negative_strata_breakdown[stratum] = {
            "negative_count": len(indexes),
            "automatic_match_count": sum(
                decision == "automatic_match" for decision in stratum_decisions
            ),
            "automatic_match_rate": float(
                np.mean([decision == "automatic_match" for decision in stratum_decisions])
            ),
            "manual_review_count": sum(
                decision == "manual_review" for decision in stratum_decisions
            ),
            "reject_count": sum(decision == "reject" for decision in stratum_decisions),
            "mean_predicted_match_probability": float(np.mean(stratum_probabilities)),
        }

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

    cross_merchant_indexes = [
        index
        for index, row in enumerate(rows)
        if _merchant_id(row.left) is not None
        and _merchant_id(row.right) is not None
        and _merchant_id(row.left) != _merchant_id(row.right)
    ]
    if cross_merchant_indexes:
        merchant_labels = labels[cross_merchant_indexes]
        merchant_probabilities = probabilities[cross_merchant_indexes]
        cross_merchant_pairwise = pairwise_metrics(
            merchant_labels,
            merchant_probabilities,
            match_threshold,
            groups=[rows[index].query_group for index in cross_merchant_indexes],
            bootstrap_replicates=bootstrap_replicates,
        )
        cross_merchant_pairwise["status"] = "estimable"
        cross_merchant_pairwise["hard_negative_count"] = sum(
            rows[index].label == 0
            and rows[index].negative_stratum == "hard"
            for index in cross_merchant_indexes
        )
        cross_merchant_pairwise["low_similarity_negative_count"] = sum(
            rows[index].label == 0
            and rows[index].negative_stratum == "low_similarity"
            for index in cross_merchant_indexes
        )
    else:
        cross_merchant_pairwise = {
            "status": "not_estimable_verified_merchant_ids_missing",
            "pair_count": 0,
            "positive_count": 0,
            "negative_count": 0,
            "hard_negative_count": 0,
            "low_similarity_negative_count": 0,
            "precision": None,
            "recall": None,
            "f1": None,
            "pr_auc": None,
            "automatic_match_precision": None,
            "automatic_match_coverage": None,
        }

    cross_merchant_recall = cross_merchant_candidate_recall(offers, candidates)

    model_offers = [offer.to_model_offer() for offer in offers]
    accepted_edges: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    pair_predictions: list[dict[str, Any]] = []
    for row, probability, decision in zip(rows, probabilities, decisions, strict=True):
        pair_predictions.append(
            {
                "pair_id": row.pair_id,
                "left_offer_id": offer_id(row.left),
                "right_offer_id": offer_id(row.right),
                "left_source_domain": row.query_domain,
                "right_source_domain": row.candidate_domain,
                "retrieval_score": row.retrieval_score,
                "gold_match": row.label,
                "negative_stratum": row.negative_stratum,
                "calibrated_match_probability": float(probability),
                "decision": decision,
            }
        )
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
    observed_aggregates = aggregate_prices(
        model_offers,
        entity_ids=predicted_entities,
    )
    elapsed = time.perf_counter() - started
    return {
        "model": model_name,
        "test_pairwise": metrics,
        "candidate_recall": candidate_recall(offers, candidates),
        "cross_merchant_candidate_recall": cross_merchant_recall,
        "cross_merchant_pairwise": cross_merchant_pairwise,
        "decision_counts": counts,
        "negative_strata_breakdown": negative_strata_breakdown,
        "decision_policy": {
            "match_threshold": match_threshold,
            "reject_threshold": reject_threshold,
            "selected_on": "validation_only",
        },
        "cluster_quality": cluster,
        "same_currency_price_quality": prices,
        "cross_source_domain_price_quality": prices,
        "cross_merchant_price_quality": _cross_merchant_price_metrics(
            offers,
            predicted_entities,
        ),
        "cross_merchant_cluster_quality": _cross_merchant_cluster_metrics(
            offers,
            predicted_entities,
        ),
        "observed_price_aggregates": observed_aggregates,
        "pair_predictions": pair_predictions,
        "per_query_domain": domain_breakdown,
        "errors": errors,
        "runtime": {
            "test_evaluation_seconds": elapsed,
            "candidate_pairs_scored": len(rows),
            "mean_seconds_per_pair": elapsed / len(rows) if rows else 0.0,
        },
        "model_artifact": artifact_info or {},
    }
