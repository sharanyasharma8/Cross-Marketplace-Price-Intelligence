from __future__ import annotations

import json
import pathlib
import zipfile

import pytest

from scripts.audit_classical_cell_artifacts import (
    AuditError,
    check_threshold,
    metrics_from_predictions,
    read_json,
    unique_object,
    finite,
    binary,
    check_zip_names,
)


def test_rejects_duplicate_zip_member_names(tmp_path: pathlib.Path) -> None:
    archive_path = tmp_path / "duplicate.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("evidence.json", json.dumps({"x": 1}))
        archive.writestr("evidence.json", json.dumps({"x": 2}))
    with zipfile.ZipFile(archive_path) as archive:
        with pytest.raises(AuditError, match="duplicate ZIP member"):
            check_zip_names(archive.infolist(), 123)


@pytest.mark.parametrize("value", [True, False, -1, 2, "1", None])
def test_rejects_malformed_binary_values(value: object) -> None:
    with pytest.raises(AuditError):
        binary(value, "test label")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.01, 1.01, True, "bad"])
def test_rejects_invalid_scores_and_thresholds(value: object) -> None:
    with pytest.raises(AuditError):
        finite(value, "test score", 0.0, 1.0)


def test_rejects_threshold_prediction_mismatch() -> None:
    rows = [{"label": 1, "prediction": 0, "score": 0.7, "pair_id": "p1"}]
    with pytest.raises(AuditError, match="threshold/prediction mismatch"):
        check_threshold(rows, 0.5, "test model")


def test_rejects_nonfinite_prediction_score() -> None:
    rows = [{"label": 1, "prediction": 1, "score": float("nan"), "pair_id": "p1"}]
    with pytest.raises(AuditError, match="must be finite"):
        check_threshold(rows, 0.5, "test model")


def test_rejects_duplicate_pair_ids_and_nonbinary_labels() -> None:
    duplicate_ids = [
        {"label": 0, "prediction": 0, "score": 0.1, "pair_id": "same"},
        {"label": 1, "prediction": 1, "score": 0.9, "pair_id": "same"},
    ]
    with pytest.raises(AuditError, match="duplicate pair IDs"):
        metrics_from_predictions(duplicate_ids, "cell/model")

    invalid_labels = [
        {"label": 0, "prediction": 0, "score": 0.1, "pair_id": "p0"},
        {"label": 3, "prediction": 1, "score": 0.9, "pair_id": "p1"},
    ]
    with pytest.raises(AuditError, match="expected integer 0 or 1"):
        metrics_from_predictions(invalid_labels, "cell/model")


def test_rejects_duplicate_json_keys() -> None:
    with pytest.raises(AuditError, match="duplicate JSON object key"):
        read_json(b'{"score": 0.1, "score": 0.2}', "duplicate.json")


def test_accepts_finite_threshold_and_binary_predictions() -> None:
    rows = [
        {"label": 0, "prediction": 0, "score": 0.2, "pair_id": "p0"},
        {"label": 1, "prediction": 1, "score": 0.8, "pair_id": "p1"},
    ]
    assert check_threshold(rows, 0.5, "test model") == 0.5
    calculated, ids, labels = metrics_from_predictions(rows, "test model")
    assert calculated["confusion_matrix"] == {"tn": 1, "fp": 0, "fn": 0, "tp": 1}
    assert ids == ["p0", "p1"]
    assert labels == [0, 1]


def test_unique_object_explicitly_rejects_duplicate_keys() -> None:
    with pytest.raises(AuditError, match="duplicate JSON object key"):
        unique_object([("a", 1), ("a", 2)])
