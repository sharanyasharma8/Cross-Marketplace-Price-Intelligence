"""Metrics, validation-only threshold selection, and auditable error diagnostics."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from product_resolution.classical.normalization import (
    model_numbers,
    normalize_text,
    numeric_specs,
    tokens,
)
from product_resolution.classical.structured import original_values
from product_resolution.schema import PairwiseExample

METRIC_NAMES = (
    "precision",
    "recall",
    "f1",
    "pr_auc",
    "roc_auc",
    "false_positive_rate",
    "false_negative_rate",
)


def _validated_arrays(
    labels: np.ndarray, scores: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    raw_labels = np.asarray(labels)
    y_score = np.asarray(scores, dtype=np.float64)
    if raw_labels.ndim != 1 or y_score.ndim != 1 or raw_labels.shape != y_score.shape:
        raise ValueError("labels and scores must be one-dimensional arrays with equal length")
    if len(raw_labels) == 0:
        raise ValueError("Cannot evaluate an empty split")
    if not np.isin(raw_labels, [0, 1]).all():
        raise ValueError("labels must contain only 0 or 1")
    if not np.isfinite(y_score).all():
        raise ValueError("scores must all be finite")
    return raw_labels.astype(np.int8), y_score


def binary_metrics(
    labels: np.ndarray, scores: np.ndarray, threshold: float
) -> dict[str, Any]:
    """Compute positive-match metrics with their supports and denominators."""
    y_true, y_score = _validated_arrays(labels, scores)
    if not math.isfinite(float(threshold)):
        raise ValueError("threshold must be finite")
    predicted = (y_score >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    precision = precision_score(y_true, predicted, zero_division=0)
    recall = recall_score(y_true, predicted, zero_division=0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    has_both_classes = len(np.unique(y_true)) == 2
    pr_auc = float(average_precision_score(y_true, y_score)) if has_both_classes else None
    roc_auc = float(roc_auc_score(y_true, y_score)) if has_both_classes else None
    return {
        "n_examples": int(len(y_true)),
        "positive_support": int(np.count_nonzero(y_true == 1)),
        "negative_support": int(np.count_nonzero(y_true == 0)),
        "predicted_positive": int(np.count_nonzero(predicted == 1)),
        "predicted_negative": int(np.count_nonzero(predicted == 0)),
        "precision": float(precision),
        "precision_denominator_tp_plus_fp": int(tp + fp),
        "recall": float(recall),
        "recall_denominator_tp_plus_fn": int(tp + fn),
        "f1": float(f1),
        "pr_auc": pr_auc,
        "pr_auc_definition": "average_precision_score",
        "roc_auc": roc_auc,
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
        "false_positive_rate_denominator_fp_plus_tn": int(fp + tn),
        "false_negative_rate": float(fn / (fn + tp)) if fn + tp else None,
        "false_negative_rate_denominator_fn_plus_tp": int(fn + tp),
        "threshold": float(threshold),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def select_threshold(
    labels: np.ndarray, scores: np.ndarray
) -> tuple[float, dict[str, Any]]:
    """Maximise match-class F1 on validation; exact ties choose the higher threshold."""
    y_true, y_score = _validated_arrays(labels, scores)
    if len(np.unique(y_true)) != 2:
        raise ValueError("Validation split must contain both classes for threshold selection")
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    if len(thresholds) == 0:
        threshold = 0.5
    else:
        f1_values = (
            2
            * precision[:-1]
            * recall[:-1]
            / np.maximum(precision[:-1] + recall[:-1], np.finfo(float).eps)
        )
        best = np.flatnonzero(f1_values == f1_values.max())
        threshold = float(thresholds[best[-1]])
    return threshold, binary_metrics(y_true, y_score, threshold)


def precision_recall_data(
    labels: np.ndarray, scores: np.ndarray
) -> dict[str, list[float]]:
    y_true, y_score = _validated_arrays(labels, scores)
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    return {
        "precision": precision.astype(float).tolist(),
        "recall": recall.astype(float).tolist(),
        "thresholds": thresholds.astype(float).tolist(),
    }


def _error_reason(pair: PairwiseExample, false_positive: bool) -> str:
    left, right = pair.left, pair.right
    left_model = model_numbers(" ".join(filter(None, [left.title, left.description])))
    right_model = model_numbers(" ".join(filter(None, [right.title, right.description])))
    if false_positive:
        if left_model and right_model and left_model != right_model:
            return "different_model_numbers"
        left_numbers = numeric_specs(" ".join(filter(None, [left.title, left.description])))
        right_numbers = numeric_specs(" ".join(filter(None, [right.title, right.description])))
        if left_numbers and right_numbers and left_numbers != right_numbers:
            return "different_capacities_or_quantities"
        if normalize_text(left.brand) != normalize_text(right.brand):
            return "different_brands_or_variants"
        if tokens(left.title) != tokens(right.title):
            return "different_product_variants_or_wording"
        if tokens(left.description) & tokens(right.description):
            return "similar_descriptions_different_products"
        return "other_false_positive"
    if not normalize_text(left.brand) or not normalize_text(right.brand):
        return "missing_brand"
    if normalize_text(left.title) != normalize_text(right.title) and tokens(left.title) == tokens(
        right.title
    ):
        return "different_word_ordering_or_formatting"
    if not normalize_text(left.description) or not normalize_text(right.description):
        return "incomplete_description"
    if normalize_text(left.title) and normalize_text(right.title):
        return "abbreviation_or_formatting_difference"
    return "other_false_negative"


def error_examples(
    examples: list[PairwiseExample],
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> list[dict[str, Any]]:
    """Return every error with identity text, pair metadata and an indicative diagnostic."""
    y_true, y_score = _validated_arrays(labels, scores)
    predicted = y_score >= threshold
    results = []
    for index, pair in enumerate(examples):
        if int(predicted[index]) == int(y_true[index]):
            continue
        is_fp = int(y_true[index]) == 0
        results.append(
            {
                "pair_id": pair.pair_id,
                "error_type": "false_positive" if is_fp else "false_negative",
                "diagnostic": _error_reason(pair, is_fp),
                "label": int(y_true[index]),
                "score": float(y_score[index]),
                "is_hard_negative": bool(pair.is_hard_negative),
                "original_values": original_values(pair),
            }
        )
    return results


def representative_errors(
    errors: list[dict[str, Any]], limit_per_type: int = 10
) -> dict[str, list[dict[str, Any]]]:
    """Select confident examples for manual review; labels are not a substitute for review."""
    false_positives = sorted(
        (item for item in errors if item["error_type"] == "false_positive"),
        key=lambda item: item["score"],
        reverse=True,
    )
    false_negatives = sorted(
        (item for item in errors if item["error_type"] == "false_negative"),
        key=lambda item: item["score"],
    )
    return {
        "highest_confidence_false_positives": false_positives[:limit_per_type],
        "lowest_score_false_negatives": false_negatives[:limit_per_type],
    }


def negative_diagnostics(
    examples: list[PairwiseExample],
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    y_true, y_score = _validated_arrays(labels, scores)
    predicted = y_score >= threshold
    output: dict[str, Any] = {}
    for name, hard in (("hard_negative", True), ("random_negative", False)):
        indexes = [
            index
            for index, pair in enumerate(examples)
            if int(y_true[index]) == 0 and pair.is_hard_negative is hard
        ]
        count = len(indexes)
        false_positives = int(sum(bool(predicted[index]) for index in indexes))
        output[name] = {
            "count": count,
            "false_positives": false_positives,
            "false_positive_rate": false_positives / count if count else None,
        }
    return output


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
