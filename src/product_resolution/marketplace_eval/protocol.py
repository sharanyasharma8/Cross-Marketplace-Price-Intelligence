"""Pre-registration, validation policy selection, and locked test manifests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import logit

from product_resolution.calibration.decisions import select_thresholds
from product_resolution.calibration.scalers import TemperatureScaler

from product_resolution.marketplace_eval.evaluation import candidate_recall
from product_resolution.marketplace_eval.metrics import pairwise_metrics
from product_resolution.marketplace_eval.splits import (
    DomainSplit,
    retrieve_cross_domain_candidates_with_stats,
)

PRE_REGISTERED_PROTOCOL: dict[str, Any] = {
    "protocol_id": "cross-source-domain-generalisation-v1",
    "registration_date": "2026-12-10",
    "task": "identify same-product offers on source domains unseen during model development",
    "split": {
        "grouping_key": "normalized source_domain hostname",
        "train_ratio": 0.60,
        "validation_ratio": 0.20,
        "test_ratio": 0.20,
        "seed": 20261210,
        "minimum_distinct_domains": 14,
        "minimum_held_out_test_domains": 3,
        "product_entities_may_cross_splits": True,
        "offer_ids_must_be_disjoint": True,
        "source_domains_must_be_disjoint": True,
    },
    "predictive_features": ["brand", "title", "description"],
    "metadata_excluded_from_features": [
        "offer_id",
        "product_entity_id",
        "source_domain",
        "merchant_id",
        "merchant_name",
        "marketplace_id",
        "price",
        "currency",
        "observed_at",
        "source_fields",
        "split",
    ],
    "pair_design": {
        "positive": "same product_entity_id across different source domains",
        "hard_negative": "different gold entities among TF-IDF candidate pairs",
        "random_negative": "independently sampled different-entity pairs from distinct domains",
        "negative_strata_reported_separately": True,
        "test_candidate_negative_strata": {
            "hard": "retrieved different-entity pairs with TF-IDF similarity >= 0.12",
            "low_similarity": "retrieved different-entity pairs with TF-IDF similarity < 0.12",
        },
        "default_negatives_per_positive": 2,
        "maximum_positive_pairs_per_entity": 100,
        "training_pair_seed": 20261210,
    },
    "retrieval": {
        "implementation": "existing product_resolution.retrieval.tfidf_index.TfidfIndex",
        "candidate_depths_considered_on_validation": [20, 50, 100],
        "candidate_recall_target": 0.95,
        "depth_selection": "smallest validation depth meeting target; otherwise maximum tested depth",
        "same_source_domain_candidates_excluded": True,
    },
    "policy": {
        "calibrator": "temperature_scaling",
        "selection_data": "validation candidate pairs only",
        "false_positive_cost": 5.0,
        "false_negative_cost": 1.0,
        "manual_review_cost": 0.25,
        "threshold_objective": "minimum validation expected decision cost",
        "cluster_method": "constrained_union_find",
        "cluster_edges": "automatic_match only",
    },
    "uncertainty": {
        "method": "product/query-group cluster bootstrap",
        "default_replicates": 500,
        "confidence_interval": "percentile 95%",
    },
    "price_intelligence": {
        "eligible_pair": "same predicted cluster, distinct source domains, explicit same 3-letter currency, positive parseable observed prices",
        "fx_conversion": False,
        "price_forecasting": False,
        "summary_accuracy_requires_pure_cluster_and_currency": True,
    },
    "scientific_acceptance_criteria": {
        "minimum_locked_test_product_groups": 30,
        "minimum_locked_test_source_domains": 3,
        "minimum_verified_merchant_id_offer_coverage": 0.95,
        "required_test_source_record_hash_coverage": 1.0,
        "minimum_distinct_verified_merchants": 3,
        "minimum_cross_merchant_product_groups": 30,
        "minimum_cross_merchant_gold_candidate_pairs": 30,
        "minimum_cross_merchant_hard_negatives": 30,
        "cross_merchant_candidate_recall": 0.95,
        "cross_merchant_automatic_match_precision": 0.99,
        "cross_merchant_automatic_precision_product_group_bootstrap_lower_95": 0.95,
        "minimum_cross_merchant_automatic_match_coverage": 0.01,
        "cross_merchant_cluster_pairwise_precision": 0.99,
        "cross_merchant_cluster_pairwise_recall": 0.50,
        "cross_merchant_same_currency_price_precision": 0.99,
        "cross_merchant_same_currency_price_recall": 0.50,
        "minimum_cross_merchant_eligible_priced_offer_coverage": 0.05,
        "rule": "All verified cross-merchant criteria must be met on the locked test population. Missing merchant IDs, insufficient denominators, or non-estimable confidence bounds are no-go, not implicit passes.",
    },
    "models": [
        "existing word+character TF-IDF retrieval score",
        "existing structured Random Forest",
        "existing structured XGBoost",
        "Account 2 typed identity RF/XGBoost when its API is on main",
        "existing DistilBERT cross-encoder",
        "existing RoBERTa cross-encoder",
    ],
    "independent_test_rule": (
        "The test source file, domain assignment, and test offer-ID population are hashed before "
        "training and validation policy selection. The final test command records a start marker "
        "before reading test labels, permits one attempt only, and refuses overwrite or rerun."
    ),
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _json_write(path: str | Path, value: Any, *, exclusive: bool = False) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = "x" if exclusive else "w"
    with target.open(mode, encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def select_candidate_depth(
    validation_offers: list[Any],
    *,
    depths: list[int] | None = None,
    target_recall: float = 0.95,
) -> tuple[int, dict[str, Any]]:
    """Select retrieval depth using validation only, before model scoring."""
    candidates = sorted(set(depths or [20, 50, 100]))
    if not candidates or candidates[0] < 1:
        raise ValueError("Candidate depth choices must be positive.")
    if not 0 < target_recall <= 1:
        raise ValueError("target_recall must lie in (0, 1].")
    maximum_candidates, retrieval_stats = retrieve_cross_domain_candidates_with_stats(
        validation_offers,
        depth=candidates[-1],
    )
    rows = []
    for depth in candidates:
        retrieved = [
            candidate
            for candidate in maximum_candidates
            if candidate.retrieval_rank <= depth
        ]
        recall = candidate_recall(validation_offers, retrieved)
        rows.append({"depth": depth, **recall})
    eligible = [
        row
        for row in rows
        if row["candidate_recall"] is not None
        and row["candidate_recall"] >= target_recall
    ]
    selected = int(eligible[0]["depth"] if eligible else candidates[-1])
    return selected, {
        "selected_depth": selected,
        "target_validation_candidate_recall": target_recall,
        "selection_rule": PRE_REGISTERED_PROTOCOL["retrieval"]["depth_selection"],
        "validation_depth_results": rows,
        "shared_index_retrieval_stats": retrieval_stats,
        "selection_note": (
            "One max-depth validation index was fit once; smaller depth populations are "
            "the union of directed query top-k lists selected by minimum pair rank."
        ),
    }


def create_test_lock(
    *,
    input_path: str | Path,
    offers: list[Any],
    split: DomainSplit,
    candidate_depth: int,
    split_seed: int,
) -> dict[str, Any]:
    """Fix the test domain and offer population without reading product labels."""
    test_offers = split.offers_for(offers, "test")
    test_ids = sorted(offer.canonical_offer_id for offer in test_offers)
    input_digest = sha256_file(input_path)
    source_record_hashes = {
        offer.canonical_offer_id: offer.record_sha256
        for offer in test_offers
    }
    payload = {
        "protocol": PRE_REGISTERED_PROTOCOL,
        "protocol_sha256": sha256_text(json.dumps(PRE_REGISTERED_PROTOCOL, sort_keys=True)),
        "input_path": str(Path(input_path)),
        "input_sha256": input_digest,
        "domain_assignments": dict(sorted(split.assignments.items())),
        "split_seed": split_seed,
        "split_domain_ratios": split.ratios,
        "test_domains": sorted(
            domain for domain, name in split.assignments.items() if name == "test"
        ),
        "test_offer_ids": test_ids,
        "test_offer_population_sha256": sha256_text("\n".join(test_ids)),
        "test_offer_count": len(test_ids),
        "test_source_record_sha256": source_record_hashes,
        "test_source_record_hash_coverage": (
            sum(value is not None for value in source_record_hashes.values()) / len(test_ids)
        ),
        "candidate_depth": candidate_depth,
        "candidate_depth_selected_on": "validation_only",
        "test_labels_loaded": False,
        "test_scoring_status": "not_started",
    }
    return payload


def verify_test_lock(
    lock: dict[str, Any],
    *,
    input_path: str | Path,
    offers: list[Any],
    split: DomainSplit,
) -> None:
    if lock.get("input_sha256") != sha256_file(input_path):
        raise ValueError("Input data SHA-256 differs from the pre-registered test population.")
    if lock.get("domain_assignments") != dict(sorted(split.assignments.items())):
        raise ValueError("Source-domain assignments differ from the locked evaluation.")
    test_ids = sorted(
        offer.canonical_offer_id for offer in split.offers_for(offers, "test")
    )
    if lock.get("test_offer_ids") != test_ids:
        raise ValueError("Held-out offer population differs from the locked test manifest.")
    if lock.get("test_offer_population_sha256") != sha256_text("\n".join(test_ids)):
        raise ValueError("Held-out offer population hash does not match the lock.")


def freeze_validation_policy(
    *,
    raw_validation_scores: np.ndarray,
    validation_pairs: list[Any],
    score_transform: str,
    output_dir: str | Path,
    model_name: str,
) -> dict[str, Any]:
    """Fit calibration and match/review/reject policy using validation only."""
    from product_resolution.calibration.decisions import save_decision_policy

    labels = np.asarray([row.label for row in validation_pairs], dtype=np.int64)
    scores = np.asarray(raw_validation_scores, dtype=np.float64).reshape(-1)
    if len(scores) != len(labels) or not np.isfinite(scores).all():
        raise ValueError("Validation model scores must align with labelled validation pairs.")
    if len(np.unique(labels)) != 2:
        raise ValueError("Validation pairs must contain positive and negative examples.")
    if score_transform == "probability_to_logit":
        clipped = np.clip(scores, 1e-6, 1.0 - 1e-6)
        calibration_input = np.asarray(logit(clipped), dtype=np.float64)
    elif score_transform == "identity":
        calibration_input = scores
    else:
        raise ValueError(f"Unknown score transform: {score_transform}")
    calibrator = TemperatureScaler().fit(calibration_input, labels)
    probabilities = calibrator.predict_proba(calibration_input)
    policy = select_thresholds(
        probabilities,
        labels,
        false_positive_cost=5.0,
        false_negative_cost=1.0,
        review_cost=0.25,
        max_review_rate=None,
    )
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    calibrator_path = directory / f"{model_name}.calibrator.json"
    policy_path = directory / f"{model_name}.decision-policy.json"
    calibrator.save(
        calibrator_path,
        provenance={
            "model": model_name,
            "fit_split": "validation",
            "validation_pair_count": len(validation_pairs),
            "score_transform": score_transform,
        },
    )
    save_decision_policy(policy, policy_path)
    metrics = pairwise_metrics(
        labels,
        probabilities,
        float(policy["match_threshold"]),
        groups=[row.query_group for row in validation_pairs],
        bootstrap_replicates=100,
    )
    return {
        "model": model_name,
        "score_transform": score_transform,
        "calibrator_path": str(calibrator_path),
        "calibrator_sha256": sha256_file(calibrator_path),
        "policy_path": str(policy_path),
        "policy_sha256": sha256_file(policy_path),
        "calibration": {
            "method": "temperature_scaling",
            "temperature": calibrator.temperature,
            "sample_count": calibrator.sample_count,
        },
        "decision_policy": policy,
        "validation_metrics": metrics,
        "selected_only_on_validation": True,
        "test_labels_loaded": False,
    }


def save_json(path: str | Path, value: Any) -> None:
    _json_write(path, value)
