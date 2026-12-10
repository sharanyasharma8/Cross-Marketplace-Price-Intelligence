"""Selective match, review and reject decisions."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np


def _binary_labels(labels: Sequence[int]) -> np.ndarray:
    values = np.asarray(labels).reshape(-1)
    if not set(np.unique(values)).issubset({0, 1}):
        raise ValueError("labels must be binary.")
    return values.astype(int)


def apply_decision_policy(
    probabilities: Sequence[float], match_threshold: float, reject_threshold: float
) -> list[str]:
    if not 0 <= reject_threshold < match_threshold <= 1:
        raise ValueError("Require 0 <= reject_threshold < match_threshold <= 1.")
    values = np.asarray(probabilities, dtype=float).reshape(-1)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("probabilities must be finite values between 0 and 1.")
    return [
        "automatic_match"
        if value >= match_threshold
        else "reject"
        if value <= reject_threshold
        else "manual_review"
        for value in values
    ]


def select_thresholds(
    probabilities: Sequence[float],
    labels: Sequence[int],
    false_positive_cost: float = 5.0,
    false_negative_cost: float = 1.0,
    review_cost: float = 0.25,
    max_review_rate: float | None = None,
    max_thresholds: int = 101,
) -> dict[str, Any]:
    """Select both cutoffs efficiently on validation/calibration data."""
    probs = np.asarray(probabilities, dtype=float).reshape(-1)
    truth = _binary_labels(labels)
    if len(probs) == 0 or len(probs) != len(truth):
        raise ValueError("probabilities and labels must have equal non-zero length.")
    if not np.isfinite(probs).all() or np.any((probs < 0) | (probs > 1)):
        raise ValueError("probabilities must be finite values between 0 and 1.")
    if min(false_positive_cost, false_negative_cost, review_cost) < 0:
        raise ValueError("Decision costs must be non-negative.")
    if max_review_rate is not None and not 0 <= max_review_rate <= 1:
        raise ValueError("max_review_rate must be between 0 and 1.")
    if max_thresholds < 3:
        raise ValueError("max_thresholds must be at least 3.")

    unique = np.unique(probs)
    if len(unique) + 2 <= max_thresholds:
        candidates = np.unique(np.concatenate(([0.0, 1.0], unique)))
    else:
        candidates = np.unique(
            np.concatenate(
                ([0.0, 1.0], np.quantile(probs, np.linspace(0.0, 1.0, max_thresholds - 2)))
            )
        )

    order = np.argsort(probs, kind="stable")
    sorted_probs = probs[order]
    sorted_truth = truth[order]
    positive_prefix = np.concatenate(([0], np.cumsum(sorted_truth == 1)))
    negative_prefix = np.concatenate(([0], np.cumsum(sorted_truth == 0)))
    total_negatives = int(negative_prefix[-1])
    total = len(probs)

    best = None
    for reject_threshold in candidates:
        reject_end = int(np.searchsorted(sorted_probs, reject_threshold, side="right"))
        false_negative = int(positive_prefix[reject_end])
        reject_count = reject_end
        for match_threshold in candidates:
            if reject_threshold >= match_threshold:
                continue
            match_start = int(np.searchsorted(sorted_probs, match_threshold, side="left"))
            auto_count = total - match_start
            false_positive = total_negatives - int(negative_prefix[match_start])
            review_count = total - reject_count - auto_count
            if review_count < 0:
                continue
            review_rate = review_count / total
            if max_review_rate is not None and review_rate > max_review_rate:
                continue
            cost = (
                false_positive_cost * false_positive
                + false_negative_cost * false_negative
                + review_cost * review_count
            ) / total
            row = (
                cost,
                -(auto_count / total),
                reject_threshold,
                match_threshold,
                false_positive,
                false_negative,
                review_count,
            )
            if best is None or row < best:
                best = row
    if best is None:
        raise ValueError("No threshold pair satisfies the supplied review-rate constraint.")
    cost, _, reject_threshold, match_threshold, fp, fn, review_count = best
    return {
        "reject_threshold": float(reject_threshold),
        "match_threshold": float(match_threshold),
        "validation_count": int(total),
        "validation_cost_per_pair": float(cost),
        "false_positive_count": int(fp),
        "false_negative_count": int(fn),
        "review_count": int(review_count),
        "review_rate": review_count / total,
        "threshold_candidates_tested": int(len(candidates)),
        "cost_assumptions": {
            "false_positive": false_positive_cost,
            "false_negative": false_negative_cost,
            "review": review_cost,
        },
    }


def risk_coverage_curve(
    probabilities: Sequence[float], labels: Sequence[int]
) -> list[dict[str, float | int]]:
    probs = np.asarray(probabilities, dtype=float).reshape(-1)
    truth = _binary_labels(labels)
    if len(probs) != len(truth) or len(probs) == 0:
        raise ValueError("probabilities and labels must have equal non-zero length.")
    if not np.isfinite(probs).all() or np.any((probs < 0) | (probs > 1)):
        raise ValueError("probabilities must be finite values between 0 and 1.")
    confidence = np.maximum(probs, 1.0 - probs)
    predicted = (probs >= 0.5).astype(int)
    order = np.argsort(-confidence, kind="stable")
    ranked_errors = (predicted != truth).astype(int)[order]
    ranked_pred = predicted[order]
    ranked_truth = truth[order]
    error_count = np.cumsum(ranked_errors)
    fp_count = np.cumsum((ranked_pred == 1) & (ranked_truth == 0))
    fn_count = np.cumsum((ranked_pred == 0) & (ranked_truth == 1))
    total = len(probs)
    return [
        {
            "coverage": count / total,
            "risk": float(error_count[count - 1] / count),
            "accepted": count,
            "false_positives": int(fp_count[count - 1]),
            "false_negatives": int(fn_count[count - 1]),
            "review_rate": 1.0 - count / total,
        }
        for count in range(1, total + 1)
    ]


def save_decision_policy(policy: dict[str, Any], path: str | Path) -> None:
    required = {"match_threshold", "reject_threshold"}
    if not required.issubset(policy):
        raise ValueError("Decision policy is missing its thresholds.")
    apply_decision_policy(
        [0.0], float(policy["match_threshold"]), float(policy["reject_threshold"])
    )
    Path(path).write_text(json.dumps(policy, indent=2), encoding="utf-8")


def load_decision_policy(path: str | Path) -> dict[str, Any]:
    loaded = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError("Decision policy must be a JSON object.")
    policy = cast(dict[str, Any], loaded)
    apply_decision_policy(
        [0.0], float(policy["match_threshold"]), float(policy["reject_threshold"])
    )
    return policy
