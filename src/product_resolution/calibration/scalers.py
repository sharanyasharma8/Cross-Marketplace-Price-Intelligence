"""Probability calibration for pairwise matching scores."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression


def _check_inputs(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scores = np.asarray(scores, dtype=float).reshape(-1)
    raw_labels = np.asarray(labels).reshape(-1)
    if not set(np.unique(raw_labels)).issubset({0, 1}):
        raise ValueError("labels must be binary.")
    labels = raw_labels.astype(int)
    if len(scores) != len(labels) or len(scores) == 0:
        raise ValueError("scores and labels must have the same non-zero length.")
    if not np.isfinite(scores).all() or not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("Scores must be finite and labels must be binary.")
    return scores, labels


def _log_loss_from_logits(logits: np.ndarray, labels: np.ndarray) -> float:
    signed = (2 * labels - 1) * logits
    return float(np.mean(np.logaddexp(0.0, -signed)))


class TemperatureScaler:
    """Calibrate raw binary match logits using a single positive temperature."""

    def __init__(self) -> None:
        self.temperature = 1.0
        self.sample_count = 0

    def fit(self, logits: np.ndarray, labels: np.ndarray) -> TemperatureScaler:
        logits, labels = _check_inputs(logits, labels)
        result = minimize_scalar(
            lambda log_temp: _log_loss_from_logits(logits / np.exp(log_temp), labels),
            bounds=(-5.0, 5.0),
            method="bounded",
        )
        if not result.success:
            raise RuntimeError(f"Temperature fitting failed: {result.message}")
        self.temperature = float(np.exp(result.x))
        self.sample_count = len(labels)
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        if self.temperature <= 0:
            raise RuntimeError("Temperature scaler has not been fitted.")
        values = np.asarray(logits, dtype=float).reshape(-1)
        if not np.isfinite(values).all():
            raise ValueError("logits must be finite.")
        return np.asarray(expit(values / self.temperature), dtype=float)

    @classmethod
    def load(cls, path: str | Path) -> TemperatureScaler:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("method") != "temperature_scaling" or float(data["temperature"]) <= 0:
            raise ValueError("Invalid temperature-scaling file.")
        scaler = cls()
        scaler.temperature = float(data["temperature"])
        scaler.sample_count = int(data.get("sample_count", 0))
        return scaler

    def save(self, path: str | Path, provenance: dict[str, Any] | None = None) -> None:
        data = {
            "method": "temperature_scaling",
            "temperature": self.temperature,
            "sample_count": self.sample_count,
            "provenance": provenance or {},
        }
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


class IsotonicCalibrator:
    """Fit a monotonic mapping from raw model scores to match probabilities."""

    def __init__(self) -> None:
        self.model: IsotonicRegression | None = None
        self.sample_count = 0

    def fit(self, scores: np.ndarray, labels: np.ndarray) -> IsotonicCalibrator:
        scores, labels = _check_inputs(scores, labels)
        self.model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self.model.fit(scores, labels)
        self.sample_count = len(labels)
        return self

    def predict_proba(self, scores: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Isotonic calibrator has not been fitted.")
        values = np.asarray(scores, dtype=float).reshape(-1)
        if not np.isfinite(values).all():
            raise ValueError("scores must be finite.")
        return np.asarray(self.model.predict(values), dtype=float)

    @classmethod
    def load(cls, path: str | Path) -> IsotonicCalibrator:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("method") != "isotonic_regression":
            raise ValueError("Invalid isotonic-calibration file.")
        x_values = np.asarray(data["x_thresholds"], dtype=float)
        y_values = np.asarray(data["y_thresholds"], dtype=float)
        if len(x_values) < 2 or len(x_values) != len(y_values) or np.any(np.diff(x_values) <= 0):
            raise ValueError("Invalid isotonic thresholds.")
        calibrator = cls()
        calibrator.model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        calibrator.model.fit(x_values, y_values)
        calibrator.sample_count = int(data.get("sample_count", 0))
        return calibrator

    def save(self, path: str | Path, provenance: dict[str, Any] | None = None) -> None:
        if self.model is None:
            raise RuntimeError("Isotonic calibrator has not been fitted.")
        data = {
            "method": "isotonic_regression",
            "x_thresholds": self.model.X_thresholds_.tolist(),
            "y_thresholds": self.model.y_thresholds_.tolist(),
            "sample_count": self.sample_count,
            "provenance": provenance or {},
        }
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
