import numpy as np

from product_resolution.calibration.decisions import (
    apply_decision_policy,
    risk_coverage_curve,
    select_thresholds,
)
from product_resolution.calibration.metrics import calibration_metrics
from product_resolution.calibration.scalers import IsotonicCalibrator, TemperatureScaler


def test_temperature_scaler_fits_and_returns_probabilities():
    logits = np.array([-3.0, -1.0, 1.0, 3.0])
    labels = np.array([0, 0, 1, 1])
    scaler = TemperatureScaler().fit(logits, labels)
    probs = scaler.predict_proba(logits)
    assert np.all((probs >= 0) & (probs <= 1))
    assert probs[0] < probs[-1]


def test_isotonic_calibrator_is_monotonic():
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    labels = np.array([0, 0, 0, 1, 1])
    model = IsotonicCalibrator().fit(scores, labels)
    probs = model.predict_proba(scores)
    assert np.all(np.diff(probs) >= 0)


def test_calibration_metrics_are_finite():
    result = calibration_metrics([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
    assert result["brier_score"] < 0.1
    assert 0 <= result["expected_calibration_error"] <= 1


def test_threshold_policy_routes_all_three_decisions():
    output = apply_decision_policy([0.99, 0.5, 0.01], 0.95, 0.05)
    assert output == ["automatic_match", "manual_review", "reject"]


def test_threshold_selection_uses_supplied_validation_labels():
    output = select_thresholds(
        [0.99, 0.95, 0.5, 0.05, 0.01],
        [1, 1, 0, 0, 0],
        false_positive_cost=10,
        false_negative_cost=1,
        review_cost=0.2,
    )
    assert output["validation_count"] == 5
    assert output["match_threshold"] > output["reject_threshold"]
    assert "cost_assumptions" in output


def test_risk_coverage_has_monotonic_coverage():
    rows = risk_coverage_curve([0.9, 0.4, 0.1], [1, 1, 0])
    values = [row["coverage"] for row in rows]
    assert values == sorted(values)
    assert rows[-1]["coverage"] == 1.0


def test_calibrator_parameters_can_be_saved_and_loaded(tmp_path):
    logits = np.array([-3.0, -1.0, 1.0, 3.0])
    labels = np.array([0, 0, 1, 1])
    original = TemperatureScaler().fit(logits, labels)
    path = tmp_path / "temperature.json"
    original.save(path, {"dataset": "validation"})
    loaded = TemperatureScaler.load(path)
    assert np.allclose(original.predict_proba(logits), loaded.predict_proba(logits))

    isotonic = IsotonicCalibrator().fit(logits, labels)
    iso_path = tmp_path / "isotonic.json"
    isotonic.save(iso_path, {"dataset": "validation"})
    iso_loaded = IsotonicCalibrator.load(iso_path)
    assert np.allclose(isotonic.predict_proba(logits), iso_loaded.predict_proba(logits))
