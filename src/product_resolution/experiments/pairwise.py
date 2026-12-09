"""Validation-calibrated WDC Products pairwise resolution experiment."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

from product_resolution.calibration.decisions import (
    apply_decision_policy,
    risk_coverage_curve,
    select_thresholds,
)
from product_resolution.calibration.metrics import calibration_metrics
from product_resolution.calibration.scalers import IsotonicCalibrator, TemperatureScaler
from product_resolution.price_intelligence.aggregation import aggregate_prices
from product_resolution.resolution.cluster_metrics import clustering_metrics
from product_resolution.resolution.clustering import (
    complete_linkage,
    connected_components,
    constrained_union_find,
)
from product_resolution.retrieval.common import get_value, identity_features, offer_id
from product_resolution.schema import OfferFeatures, PairwiseExample
from product_resolution.validation import raise_for_errors, validate_splits

FeaturePair = tuple[OfferFeatures, OfferFeatures]


def _feature_pair(example: PairwiseExample) -> FeaturePair:
    return identity_features(example.left), identity_features(example.right)


def _score_pairs(scorer: Any, pairs: list[FeaturePair]) -> np.ndarray:
    if hasattr(scorer, "score_pairs"):
        values = scorer.score_pairs(pairs)
    elif callable(scorer):
        values = scorer(pairs)
    else:
        raise TypeError("The trained scorer must expose score_pairs(pairs) or be callable.")
    scores = np.asarray(values, dtype=float).reshape(-1)
    if len(scores) != len(pairs):
        raise ValueError("The scorer must return one logit per input pair.")
    if not np.isfinite(scores).all():
        raise ValueError("The scorer returned a non-finite logit.")
    return scores


def _unique_test_offers(examples: Sequence[PairwiseExample]) -> list[Any]:
    offers: dict[str, Any] = {}
    signatures: dict[str, tuple[Any, ...]] = {}
    for example in examples:
        for offer in (example.left, example.right):
            identifier = offer_id(offer)
            signature = (
                identity_features(offer),
                get_value(offer, "product_entity_id"),
            )
            if identifier in signatures and signatures[identifier] != signature:
                raise ValueError(f"Offer {identifier} has inconsistent test-split attributes.")
            signatures[identifier] = signature
            offers.setdefault(identifier, offer)
    return list(offers.values())


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def run_pairwise_experiment(
    train: Sequence[PairwiseExample],
    validation: Sequence[PairwiseExample],
    test: Sequence[PairwiseExample],
    scorer: Any,
    *,
    artifact_dir: str | Path,
    output_path: str | Path,
    seed: int = 42,
    calibration_method: str = "temperature",
    false_positive_cost: float = 5.0,
    false_negative_cost: float = 1.0,
    review_cost: float = 0.25,
    max_review_rate: float | None = None,
    clustering_method: str = "constrained_union_find",
) -> dict[str, Any]:
    """Calibrate a trained scorer on validation and evaluate the held-out test split.

    Model fitting is performed separately with train and validation partitions.
    Scoring receives identity-profile OfferFeatures only; identifiers, labels,
    source metadata, prices and currencies never enter the inference interface.
    """
    if not train or not validation or not test:
        raise ValueError("Train, validation and test partitions must all be non-empty.")
    all_rows = [*train, *validation, *test]
    if any(row.metadata.config.task != "pairwise" for row in all_rows):
        raise ValueError("Pairwise resolution accepts only pairwise WDC records.")
    if any(row.metadata.config.evaluation != "unseen" for row in all_rows):
        raise ValueError(
            "WDC Products pairwise resolution requires evaluation='unseen'; "
            "seen and half-seen are not permitted."
        )
    config = train[0].metadata.config
    if any(row.metadata.config != config for row in all_rows):
        raise ValueError(
            "Train, validation and test must use one identical benchmark configuration."
        )
    if any(
        row.metadata.split != split
        for split, rows in (("train", train), ("validation", validation), ("test", test))
        for row in rows
    ):
        raise ValueError("Pairwise records carry incorrect split metadata.")
    raise_for_errors(validate_splits(train, validation, test, "unseen"))
    if calibration_method not in {"temperature", "isotonic"}:
        raise ValueError("calibration_method must be 'temperature' or 'isotonic'.")
    if clustering_method not in {
        "connected_components",
        "constrained_union_find",
        "complete_linkage",
    }:
        raise ValueError("Unknown clustering method.")

    train_labels = {row.label for row in train}
    validation_labels = np.asarray([row.label for row in validation], dtype=int)
    test_labels = np.asarray([row.label for row in test], dtype=int)
    if train_labels != {0, 1}:
        raise ValueError("The training partition must contain both binary classes.")
    if set(np.unique(validation_labels)) != {0, 1}:
        raise ValueError("The validation partition must contain both binary classes.")
    if set(np.unique(test_labels)) - {0, 1}:
        raise ValueError("The test partition contains a non-binary label.")

    artifact_path = Path(artifact_dir)
    artifact_path.mkdir(parents=True, exist_ok=True)
    if not hasattr(scorer, "score_pairs") and not callable(scorer):
        raise TypeError("The trained scorer must expose score_pairs(pairs) or be callable.")

    validation_pairs = [_feature_pair(row) for row in validation]
    validation_logits = _score_pairs(scorer, validation_pairs)
    calibrator: TemperatureScaler | IsotonicCalibrator
    if calibration_method == "temperature":
        calibrator = TemperatureScaler().fit(validation_logits, validation_labels)
    else:
        calibrator = IsotonicCalibrator().fit(validation_logits, validation_labels)
    validation_probabilities = calibrator.predict_proba(validation_logits)
    decision_policy = select_thresholds(
        validation_probabilities.tolist(),
        validation_labels.tolist(),
        false_positive_cost=false_positive_cost,
        false_negative_cost=false_negative_cost,
        review_cost=review_cost,
        max_review_rate=max_review_rate,
    )

    test_pairs = [_feature_pair(row) for row in test]
    test_logits = _score_pairs(scorer, test_pairs)
    test_probabilities = calibrator.predict_proba(test_logits)
    decisions = apply_decision_policy(
        test_probabilities.tolist(),
        match_threshold=float(decision_policy["match_threshold"]),
        reject_threshold=float(decision_policy["reject_threshold"]),
    )
    decided_mask = np.asarray([decision != "manual_review" for decision in decisions])
    decided_predictions = np.asarray(
        [int(decision == "automatic_match") for decision in decisions],
        dtype=int,
    )
    if decided_mask.any():
        precision, recall, f1, _ = precision_recall_fscore_support(
            test_labels[decided_mask],
            decided_predictions[decided_mask],
            average="binary",
            zero_division=0,
        )
        selective_metrics: dict[str, float | int | None] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "decided_pairs": int(decided_mask.sum()),
            "decision_coverage": float(decided_mask.mean()),
        }
    else:
        selective_metrics = {
            "precision": None,
            "recall": None,
            "f1": None,
            "decided_pairs": 0,
            "decision_coverage": 0.0,
        }

    test_offers = _unique_test_offers(test)
    edges = []
    for example, probability, decision in zip(test, test_probabilities, decisions, strict=True):
        if decision == "automatic_match":
            edges.append(
                {
                    "left_id": offer_id(example.left),
                    "right_id": offer_id(example.right),
                    "score": float(probability),
                }
            )
    cluster_functions = {
        "connected_components": connected_components,
        "constrained_union_find": constrained_union_find,
        "complete_linkage": complete_linkage,
    }
    predicted_entities = cluster_functions[clustering_method](
        test_offers,
        edges,
        threshold=float(decision_policy["match_threshold"]),
    )
    true_entities = [get_value(offer, "product_entity_id") for offer in test_offers]
    if any(value is None for value in true_entities):
        raise ValueError("Test offers must contain product_entity_id for clustering evaluation.")
    clustering = clustering_metrics(
        [str(value) for value in true_entities],
        [predicted_entities[offer_id(offer)] for offer in test_offers],
        offer_ids=[offer_id(offer) for offer in test_offers],
    )
    offer_lookup = {offer_id(offer): offer for offer in test_offers}
    for error_type in ("incorrect_merges", "fragmented_entities"):
        for example in clustering["error_examples"][error_type]:
            for side in ("left", "right"):
                item_id = example[f"{side}_offer_id"]
                offer = offer_lookup[item_id]
                example[f"{side}_offer"] = {
                    field: get_value(offer, field)
                    for field in ("brand", "title", "description", "product_type")
                }
    prices = aggregate_prices(test_offers, entity_ids=predicted_entities)

    result = {
        "benchmark": {
            "task": "pairwise",
            "configuration": (
                train[0].metadata.config.archive_name,
                train[0].metadata.config.development_size,
                train[0].metadata.config.evaluation,
            ),
            "train_pairs": len(train),
            "validation_pairs": len(validation),
            "test_pairs": len(test),
        },
        "model": {
            "scorer_class": type(scorer).__name__,
            "seed": seed,
            "training_pairs": len(train),
            "feature_profile": "identity",
            "scoring_interface": "OfferFeatures pair",
        },
        "calibration": {
            "method": calibration_method,
            "validation": calibration_metrics(validation_probabilities, validation_labels),
            "test": calibration_metrics(test_probabilities, test_labels),
        },
        "decision_policy": decision_policy,
        "test_pairwise": {
            "selective_metrics": selective_metrics,
            "decision_counts": {
                name: decisions.count(name)
                for name in ("automatic_match", "manual_review", "reject")
            },
            "risk_coverage": risk_coverage_curve(test_probabilities.tolist(), test_labels.tolist()),
        },
        "clustering": clustering,
        "resolved_entity_ids": predicted_entities,
        "observed_offer_price_summaries": prices,
        "provenance": {
            "train_source_files": sorted({row.metadata.source_file for row in train}),
            "validation_source_files": sorted({row.metadata.source_file for row in validation}),
            "test_source_files": sorted({row.metadata.source_file for row in test}),
            "train_sha256": sorted(
                {row.metadata.source_sha256 for row in train if row.metadata.source_sha256}
            ),
            "validation_sha256": sorted(
                {row.metadata.source_sha256 for row in validation if row.metadata.source_sha256}
            ),
            "test_sha256": sorted(
                {row.metadata.source_sha256 for row in test if row.metadata.source_sha256}
            ),
        },
    }
    serializable = _json_safe(result)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(serializable, indent=2, allow_nan=False), encoding="utf-8")
    return cast(dict[str, Any], serializable)
