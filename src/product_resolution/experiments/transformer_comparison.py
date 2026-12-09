"""Matched, validation-calibrated evaluation for Transformer cross-encoders."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from product_resolution.calibration.decisions import (
    apply_decision_policy,
    risk_coverage_curve,
    select_thresholds,
)
from product_resolution.calibration.metrics import calibration_metrics
from product_resolution.calibration.scalers import TemperatureScaler
from product_resolution.models.pairwise_scorer import OfferPair, TransformerPairwiseScorer
from product_resolution.retrieval.common import identity_features
from product_resolution.schema import PairwiseExample


def _feature_pairs(examples: Sequence[PairwiseExample]) -> list[OfferPair]:
    return [(identity_features(row.left), identity_features(row.right)) for row in examples]


def score_examples(
    scorer: TransformerPairwiseScorer,
    examples: Sequence[PairwiseExample],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Score examples in fixed batches and report warmed-up throughput."""
    rows = list(examples)
    if not rows:
        raise ValueError("Cannot score an empty pairwise partition.")
    pairs = _feature_pairs(rows)
    batch_size = scorer.model_config.batch_size
    scorer.score_pairs(pairs[: min(batch_size, len(pairs))])
    scores: list[float] = []
    batch_seconds: list[float] = []
    started = time.perf_counter()
    for start in range(0, len(pairs), batch_size):
        batch = pairs[start : start + batch_size]
        batch_started = time.perf_counter()
        scores.extend(scorer.score_pairs(batch))
        batch_seconds.append(time.perf_counter() - batch_started)
    elapsed = time.perf_counter() - started
    values = np.asarray(scores, dtype=np.float64)
    if len(values) != len(rows) or not np.isfinite(values).all():
        raise ValueError("Cross-encoder returned missing or non-finite logits.")
    batch_values = np.asarray(batch_seconds, dtype=np.float64)
    return values, {
        "pair_count": len(rows),
        "batch_size": batch_size,
        "batch_count": len(batch_seconds),
        "warmup_batches": 1,
        "elapsed_seconds": float(elapsed),
        "latency_ms_per_pair": float(elapsed * 1000.0 / len(rows)),
        "throughput_pairs_per_second": float(len(rows) / elapsed) if elapsed > 0 else None,
        "mean_batch_latency_ms": float(batch_values.mean() * 1000.0),
        "p50_batch_latency_ms": float(np.quantile(batch_values, 0.50) * 1000.0),
        "p95_batch_latency_ms": float(np.quantile(batch_values, 0.95) * 1000.0),
    }


def fit_validation_policy(
    scorer: TransformerPairwiseScorer,
    validation: Sequence[PairwiseExample],
    *,
    false_positive_cost: float = 5.0,
    false_negative_cost: float = 1.0,
    review_cost: float = 0.25,
) -> tuple[TemperatureScaler, dict[str, Any], dict[str, Any]]:
    """Fit temperature scaling and selective thresholds using validation only."""
    rows = list(validation)
    labels = np.asarray([row.label for row in rows], dtype=np.int64)
    logits, inference = score_examples(scorer, rows)
    calibrator = TemperatureScaler().fit(logits, labels)
    probabilities = calibrator.predict_proba(logits)
    probability_values = [float(value) for value in probabilities]
    label_values = [int(value) for value in labels]
    policy = select_thresholds(
        probability_values,
        label_values,
        false_positive_cost=false_positive_cost,
        false_negative_cost=false_negative_cost,
        review_cost=review_cost,
    )
    report: dict[str, Any] = {
        "sample_count": len(rows),
        "fit_split": "validation",
        "calibration_method": "temperature_scaling",
        "temperature": float(calibrator.temperature),
        "calibration_metrics": calibration_metrics(probabilities, labels),
        "decision_policy": policy,
        "inference": inference,
    }
    return calibrator, policy, report


def _identity_payload(offer: Any) -> dict[str, str | None]:
    return {
        "brand": getattr(offer, "brand", None),
        "title": getattr(offer, "title", None),
        "description": getattr(offer, "description", None),
    }


def evaluate_frozen_policy(
    scorer: TransformerPairwiseScorer,
    test: Sequence[PairwiseExample],
    calibrator: TemperatureScaler,
    decision_policy: dict[str, Any],
    *,
    max_error_examples: int = 100,
) -> dict[str, Any]:
    """Evaluate the frozen validation-fitted model and thresholds on test once."""
    rows = list(test)
    if not rows:
        raise ValueError("Cannot evaluate an empty test partition.")
    labels = np.asarray([row.label for row in rows], dtype=np.int64)
    logits, inference = score_examples(scorer, rows)
    probabilities = calibrator.predict_proba(logits)
    match_threshold = float(decision_policy["match_threshold"])
    reject_threshold = float(decision_policy["reject_threshold"])
    predictions = (probabilities >= match_threshold).astype(np.int64)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    decisions = apply_decision_policy(
        probabilities.tolist(),
        match_threshold=match_threshold,
        reject_threshold=reject_threshold,
    )
    decision_counts = {
        key: int(decisions.count(key)) for key in ("automatic_match", "manual_review", "reject")
    }

    strata: dict[str, Any] = {}
    for name, mask in (
        (
            "hard_negative",
            np.asarray([row.label == 0 and row.is_hard_negative for row in rows], dtype=bool),
        ),
        (
            "random_negative",
            np.asarray([row.label == 0 and not row.is_hard_negative for row in rows], dtype=bool),
        ),
    ):
        count = int(mask.sum())
        false_positives = int(predictions[mask].sum()) if count else 0
        strata[name] = {
            "negative_count": count,
            "false_positive_count": false_positives,
            "false_positive_rate": false_positives / count if count else None,
        }

    errors: list[dict[str, Any]] = []
    for row, logit, probability, prediction in zip(
        rows, logits, probabilities, predictions, strict=True
    ):
        if int(prediction) == int(row.label):
            continue
        errors.append(
            {
                "pair_id": row.pair_id,
                "true_label": int(row.label),
                "predicted_label": int(prediction),
                "error_type": "false_positive" if prediction else "false_negative",
                "raw_logit": float(logit),
                "match_probability": float(probability),
                "distance_from_match_threshold": float(abs(probability - match_threshold)),
                "is_hard_negative": bool(row.is_hard_negative),
                "left": _identity_payload(row.left),
                "right": _identity_payload(row.right),
            }
        )
    errors.sort(key=lambda item: item["distance_from_match_threshold"])
    calibration = calibration_metrics(probabilities, labels)
    metrics: dict[str, Any] = {
        "sample_count": len(rows),
        "positive_count": int(labels.sum()),
        "negative_count": int((labels == 0).sum()),
        "match_threshold": match_threshold,
        "reject_threshold": reject_threshold,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "calibration_metrics": calibration,
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "decision_distribution": {
            key: {"count": count, "rate": count / len(rows)}
            for key, count in decision_counts.items()
        },
        "risk_coverage": risk_coverage_curve(
            [float(value) for value in probabilities],
            [int(value) for value in labels],
        ),
        "negative_strata": strata,
        "error_analysis": {
            "false_positive_count": int(fp),
            "false_negative_count": int(fn),
            "error_example_count_total": len(errors),
            "error_examples_limit": max_error_examples,
            "difficult_product_pairs": errors[:max_error_examples],
        },
        "inference": inference,
        "test_probabilities": probabilities.tolist(),
        "test_logits": logits.tolist(),
    }
    return metrics


def checkpoint_cost_profile(
    scorer: TransformerPairwiseScorer,
    checkpoint_dir: str | Path,
    training_seconds: float,
    inference_profile: dict[str, Any],
) -> dict[str, Any]:
    """Count model parameters and comparable model/tokenizer checkpoint bytes."""
    path = Path(checkpoint_dir)
    included_files = [path / "model_state.pt", path / "transformer_config.json"]
    included_dirs = [path / "tokenizer", path / "backbone_config"]
    files = [candidate for candidate in included_files if candidate.is_file()]
    for directory in included_dirs:
        if directory.is_dir():
            files.extend(candidate for candidate in directory.rglob("*") if candidate.is_file())
    checkpoint_bytes = sum(candidate.stat().st_size for candidate in files)
    return {
        "parameter_count": int(sum(parameter.numel() for parameter in scorer.parameters())),
        "checkpoint_size_bytes": int(checkpoint_bytes),
        "checkpoint_size_includes": [
            "model_state.pt",
            "transformer_config.json",
            "tokenizer/**",
            "backbone_config/**",
        ],
        "training_seconds": float(training_seconds),
        "inference": inference_profile,
    }


def _bootstrap_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    predictions = (probabilities >= threshold).astype(np.int64)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0
    )
    clipped = np.clip(probabilities, 1e-12, 1.0 - 1e-12)
    log_loss = -np.mean(labels * np.log(clipped) + (1 - labels) * np.log(1.0 - clipped))
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "brier_score": float(np.mean((probabilities - labels) ** 2)),
        "log_loss": float(log_loss),
    }


def paired_bootstrap_comparison(
    labels: Sequence[int],
    distilbert_probabilities: Sequence[float],
    roberta_probabilities: Sequence[float],
    distilbert_match_threshold: float,
    roberta_match_threshold: float,
    *,
    repetitions: int = 1000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Paired test-row bootstrap for metric differences (RoBERTa minus DistilBERT)."""
    truth = np.asarray(labels, dtype=np.int64)
    distilbert = np.asarray(distilbert_probabilities, dtype=np.float64)
    roberta = np.asarray(roberta_probabilities, dtype=np.float64)
    if len(truth) == 0 or len(truth) != len(distilbert) or len(truth) != len(roberta):
        raise ValueError("Bootstrap inputs must have equal non-zero lengths.")
    if repetitions < 100:
        raise ValueError("At least 100 bootstrap repetitions are required.")
    if set(np.unique(truth)) != {0, 1}:
        raise ValueError("Paired bootstrap needs both test classes.")
    point_left = _bootstrap_metrics(truth, distilbert, distilbert_match_threshold)
    point_right = _bootstrap_metrics(truth, roberta, roberta_match_threshold)
    generator = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {key: [] for key in point_left}
    for _ in range(repetitions):
        indexes = generator.integers(0, len(truth), size=len(truth))
        sample_labels = truth[indexes]
        if set(np.unique(sample_labels)) != {0, 1}:
            continue
        left = _bootstrap_metrics(sample_labels, distilbert[indexes], distilbert_match_threshold)
        right = _bootstrap_metrics(sample_labels, roberta[indexes], roberta_match_threshold)
        for key in draws:
            draws[key].append(right[key] - left[key])
    if any(not values for values in draws.values()):
        raise RuntimeError("No valid paired bootstrap resamples were produced.")
    differences = {
        key: {
            "point_difference_roberta_minus_distilbert": float(point_right[key] - point_left[key]),
            "ci95_low": float(np.quantile(values, 0.025)),
            "ci95_high": float(np.quantile(values, 0.975)),
        }
        for key, values in draws.items()
    }
    return {
        "resampling_unit": "paired test pair row",
        "sample_count": len(truth),
        "requested_repetitions": repetitions,
        "valid_repetitions": min(len(values) for values in draws.values()),
        "seed": seed,
        "confidence_level": 0.95,
        "comparison_direction": "RoBERTa minus DistilBERT",
        "uncertainty_scope": (
            "Intervals quantify test-sample uncertainty only, not training-seed variability. "
            "Pairs share offer endpoints, so pair-row bootstrap intervals may be optimistic."
        ),
        "metrics": differences,
    }
