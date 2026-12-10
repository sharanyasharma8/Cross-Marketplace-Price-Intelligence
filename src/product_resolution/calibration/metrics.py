"""Calibration metrics and reliability-diagram data."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss


def calibration_metrics(
    probabilities: np.ndarray, labels: np.ndarray, n_bins: int = 10
) -> dict[str, float | list[dict[str, float]]]:
    probs = np.asarray(probabilities, dtype=float).reshape(-1)
    truth = np.asarray(labels, dtype=int).reshape(-1)
    if len(probs) != len(truth) or len(probs) == 0:
        raise ValueError("probabilities and labels must have the same non-zero length.")
    if not np.isfinite(probs).all() or np.any((probs < 0) | (probs > 1)):
        raise ValueError("probabilities must be finite values between 0 and 1.")
    if not set(np.unique(truth)).issubset({0, 1}):
        raise ValueError("labels must be binary.")
    if n_bins < 1:
        raise ValueError("n_bins must be positive.")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    ece = 0.0
    for i in range(n_bins):
        mask = (probs >= edges[i]) & (
            probs < edges[i + 1] if i < n_bins - 1 else probs <= edges[i + 1]
        )
        count = int(mask.sum())
        if not count:
            continue
        mean_confidence = float(probs[mask].mean())
        observed_rate = float(truth[mask].mean())
        weight = count / len(probs)
        ece += weight * abs(mean_confidence - observed_rate)
        rows.append(
            {
                "lower": float(edges[i]),
                "upper": float(edges[i + 1]),
                "count": float(count),
                "mean_confidence": mean_confidence,
                "observed_match_rate": observed_rate,
            }
        )
    return {
        "brier_score": float(brier_score_loss(truth, probs)),
        "log_loss": float(log_loss(truth, np.clip(probs, 1e-12, 1 - 1e-12), labels=[0, 1])),
        "expected_calibration_error": float(ece),
        "reliability_bins": rows,
    }


def save_reliability_data(metrics: dict[str, Any], path: str) -> None:
    import json
    from pathlib import Path

    Path(path).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
