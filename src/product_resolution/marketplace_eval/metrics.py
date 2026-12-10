"""Pairwise, calibration, risk/coverage, and product-group bootstrap metrics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)

from product_resolution.calibration.decisions import risk_coverage_curve


def pairwise_metrics(
    labels: Sequence[int],
    probabilities: Sequence[float],
    match_threshold: float,
    *,
    groups: Sequence[str] | None = None,
    bootstrap_replicates: int = 500,
    seed: int = 20261210,
) -> dict[str, Any]:
    """Compute pairwise and calibration measures with product-group uncertainty."""
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    p = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if len(y) == 0 or len(y) != len(p):
        raise ValueError("labels and probabilities must have equal non-zero length")
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("labels must be binary")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("probabilities must be finite and in [0, 1]")
    predicted = (p >= match_threshold).astype(np.int64)
    metrics = {
        "pair_count": int(len(y)),
        "positive_count": int(np.sum(y == 1)),
        "negative_count": int(np.sum(y == 0)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "accuracy": float(accuracy_score(y, predicted)),
        "pr_auc": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else None,
        "brier_score": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "expected_calibration_error_10bin": expected_calibration_error(y, p, bins=10),
        "automatic_match_precision": float(precision_score(y, predicted, zero_division=0)),
        "automatic_match_count": int(np.sum(predicted == 1)),
        "automatic_match_coverage": float(np.mean(predicted == 1)),
    }
    curve = risk_coverage_curve(p, y.tolist())
    metrics["risk_coverage"] = curve
    if groups is not None:
        if len(groups) != len(y):
            raise ValueError("groups must have one value per pair")
        metrics["product_group_bootstrap"] = group_bootstrap(
            y,
            p,
            groups,
            match_threshold=match_threshold,
            replicates=bootstrap_replicates,
            seed=seed,
        )
    return metrics


def expected_calibration_error(
    labels: Sequence[int],
    probabilities: Sequence[float],
    *,
    bins: int = 10,
) -> float:
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    if bins < 2 or len(y) != len(p) or len(y) == 0:
        raise ValueError("ECE requires equal non-empty arrays and at least two bins")
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for index in range(bins):
        mask = (p >= edges[index]) & (
            p <= edges[index + 1] if index == bins - 1 else p < edges[index + 1]
        )
        if np.any(mask):
            error += float(np.mean(mask)) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(error)


def group_bootstrap(
    labels: Sequence[int],
    probabilities: Sequence[float],
    groups: Sequence[str],
    *,
    match_threshold: float,
    replicates: int = 500,
    seed: int = 20261210,
) -> dict[str, Any]:
    """Resample complete product/query groups, never dependent pair rows."""
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    group_values = np.asarray(groups, dtype=object)
    unique_groups = np.unique(group_values)
    if len(unique_groups) < 2:
        return {
            "method": "cluster_bootstrap_by_query_product_group",
            "groups": int(len(unique_groups)),
            "replicates": 0,
            "status": "insufficient_independent_groups",
        }
    if replicates < 50:
        raise ValueError("At least 50 bootstrap replicates are required")
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {name: [] for name in ("precision", "recall", "f1", "pr_auc")}
    for _ in range(replicates):
        selected = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        indexes = np.concatenate([np.flatnonzero(group_values == group) for group in selected])
        truth = y[indexes]
        score = p[indexes]
        prediction = score >= match_threshold
        samples["precision"].append(
            float(precision_score(truth, prediction, zero_division=0))
        )
        samples["recall"].append(float(recall_score(truth, prediction, zero_division=0)))
        samples["f1"].append(float(f1_score(truth, prediction, zero_division=0)))
        if len(np.unique(truth)) == 2:
            samples["pr_auc"].append(float(average_precision_score(truth, score)))
    intervals = {}
    for name, values in samples.items():
        if values:
            intervals[name] = {
                "lower_95": float(np.quantile(values, 0.025)),
                "median": float(np.quantile(values, 0.5)),
                "upper_95": float(np.quantile(values, 0.975)),
            }
        else:
            intervals[name] = None
    return {
        "method": "cluster_bootstrap_by_query_product_group",
        "groups": int(len(unique_groups)),
        "replicates": int(replicates),
        "intervals": intervals,
        "warning": "Intervals describe sampled product groups, not independent pair rows.",
    }


def decision_counts(probabilities: Sequence[float], match_threshold: float, reject_threshold: float) -> dict[str, int]:
    values = np.asarray(probabilities, dtype=float)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("probabilities must be finite and in [0, 1]")
    if not 0 <= reject_threshold < match_threshold <= 1:
        raise ValueError("Require 0 <= reject_threshold < match_threshold <= 1")
    automatic = int(np.sum(values >= match_threshold))
    rejected = int(np.sum(values <= reject_threshold))
    return {
        "automatic_match": automatic,
        "manual_review": int(len(values) - automatic - rejected),
        "reject": rejected,
        "total": int(len(values)),
    }
