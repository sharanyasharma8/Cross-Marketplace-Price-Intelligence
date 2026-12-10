from __future__ import annotations

import json
import pathlib
import zipfile

import pytest
from scripts.audit_classical_cell_artifacts import (
    AuditError,
    binary,
    check_threshold,
    check_zip_names,
    finite,
    metrics_from_predictions,
    read_json,
    unique_object,
    validate_expected_partition_reference,
    validate_github_artifact_metadata,
    verify_expected_partition_provenance,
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


def test_validation_selected_threshold_is_reused_for_test() -> None:
    from scripts.audit_classical_cell_artifacts import validation_selected_threshold

    assert validation_selected_threshold(0.47, 0.47, "cell/model/seed_42") == 0.47


def test_validation_selected_threshold_mismatch_fails_closed() -> None:
    from scripts.audit_classical_cell_artifacts import validation_selected_threshold

    with pytest.raises(AuditError, match="differs from test threshold"):
        validation_selected_threshold(0.47, 0.48, "cell/model/seed_42")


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


def test_matches_independent_expected_partition_hashes() -> None:
    archive_sha = "a" * 64
    partition_sha = {
        "train": "1" * 64,
        "validation": "2" * 64,
        "test": "3" * 64,
    }
    expected_cell = {
        "archive_name": "20pair",
        "integrity_checks_passed": True,
        "unseen_membership_passed": True,
        "test_n": 4500,
        "test_positive_support": 500,
        "test_negative_support": 4000,
        "partitions": {
            split: {"path": f"canonical/{split}.json.gz", "sha256": digest}
            for split, digest in partition_sha.items()
        },
    }
    expected_source = {
        "cells": {"20_small_unseen": expected_cell},
        "archive_pins": {"20pair": {"sha256": archive_sha, "size_bytes": 1234}},
    }
    actual_archive = {"name": "20pair", "sha256": archive_sha, "size_bytes": 1234}
    actual_partitions = {
        split: {"path": f"canonical/{split}.json.gz", "sha256": digest}
        for split, digest in partition_sha.items()
    }
    result = verify_expected_partition_provenance(
        "20_small_unseen", actual_archive, actual_partitions, expected_source
    )
    assert result == expected_cell


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("sha256", "f" * 64, "SHA-256 differs"),
        ("path", "unexpected.json.gz", "path differs"),
    ],
)
def test_rejects_partition_provenance_different_from_independent_reference(
    field: str, value: str, message: str
) -> None:
    archive_sha = "a" * 64
    expected_cell = {
        "archive_name": "20pair",
        "integrity_checks_passed": True,
        "unseen_membership_passed": True,
        "test_n": 4500,
        "test_positive_support": 500,
        "test_negative_support": 4000,
        "partitions": {
            split: {"path": f"canonical/{split}.json.gz", "sha256": f"{i}" * 64}
            for i, split in enumerate(("train", "validation", "test"), start=1)
        },
    }
    expected_source = {
        "cells": {"20_small_unseen": expected_cell},
        "archive_pins": {"20pair": {"sha256": archive_sha, "size_bytes": 1234}},
    }
    actual_archive = {"name": "20pair", "sha256": archive_sha, "size_bytes": 1234}
    actual_partitions = {split: dict(item) for split, item in expected_cell["partitions"].items()}
    actual_partitions["train"][field] = value
    with pytest.raises(AuditError, match=message):
        verify_expected_partition_provenance(
            "20_small_unseen", actual_archive, actual_partitions, expected_source
        )


def test_rejects_archive_provenance_different_from_independent_reference() -> None:
    expected_source = {
        "cells": {
            "20_small_unseen": {
                "archive_name": "20pair",
                "integrity_checks_passed": True,
                "unseen_membership_passed": True,
                "test_n": 4500,
                "test_positive_support": 500,
                "test_negative_support": 4000,
                "partitions": {
                    split: {"path": f"canonical/{split}.json.gz", "sha256": f"{i}" * 64}
                    for i, split in enumerate(("train", "validation", "test"), start=1)
                },
            }
        },
        "archive_pins": {"20pair": {"sha256": "a" * 64, "size_bytes": 1234}},
    }
    with pytest.raises(AuditError, match="archive SHA-256 differs"):
        verify_expected_partition_provenance(
            "20_small_unseen",
            {"name": "20pair", "sha256": "b" * 64, "size_bytes": 1234},
            {
                split: {"path": f"canonical/{split}.json.gz", "sha256": f"{i}" * 64}
                for i, split in enumerate(("train", "validation", "test"), start=1)
            },
            expected_source,
        )


def test_rejects_unexpected_source_investigation_reference() -> None:
    from scripts.audit_classical_cell_artifacts import ARCHIVES, CELLS

    reference = {
        "schema_version": 1,
        "source_investigation": {
            "workflow_run_id": 999999,
            "workflow_run_head_sha": "3538db4142fac2c71fcfabb170b5330c766ee375",
            "artifact_id": 16207807777,
            "artifact_name": "wdc-pairwise-investigation-40",
            "artifact_sha256": "ae7aa744894768a31c1123e071694f3ce756233bcd390ee60d203fb3070237bc",
            "artifact_size_bytes": 21342847,
            "zip_crc": "passed",
            "configuration_count": 27,
            "unseen_passed_count": 9,
            "blocked_seen_half_seen_count": 18,
            "incomplete_configuration_count": 0,
        },
        "cells": {cell: {} for cell in CELLS},
        "archive_pins": {
            name: {"sha256": digest, "size_bytes": 1} for name, digest in ARCHIVES.items()
        },
    }
    with pytest.raises(AuditError, match="unexpected source investigation run"):
        validate_expected_partition_reference(reference)


def test_github_artifact_metadata_accepts_matching_download(tmp_path: pathlib.Path) -> None:
    archive_path = tmp_path / "cell.zip"
    archive_path.write_bytes(b"verified zip bytes")
    expected_sha = "a" * 64
    entry = {
        "path": str(archive_path),
        "artifact_id": 123,
        "artifact_size_bytes": archive_path.stat().st_size,
        "github_artifact_digest": f"sha256:{expected_sha}",
        "expected_zip_sha256": expected_sha,
    }
    metadata = validate_github_artifact_metadata(entry)
    assert metadata["artifact_zip_size_bytes"] == len(b"verified zip bytes")
    assert metadata["github_artifact_size_matches"] is True


def test_github_artifact_metadata_rejects_digest_mismatch(tmp_path: pathlib.Path) -> None:
    archive_path = tmp_path / "cell.zip"
    archive_path.write_bytes(b"verified zip bytes")
    entry = {
        "path": str(archive_path),
        "artifact_id": 123,
        "artifact_size_bytes": archive_path.stat().st_size,
        "github_artifact_digest": f"sha256:{'b' * 64}",
        "expected_zip_sha256": "a" * 64,
    }
    with pytest.raises(AuditError, match="digest metadata mismatch"):
        validate_github_artifact_metadata(entry)


def test_github_artifact_metadata_rejects_size_mismatch(tmp_path: pathlib.Path) -> None:
    archive_path = tmp_path / "cell.zip"
    archive_path.write_bytes(b"verified zip bytes")
    expected_sha = "a" * 64
    entry = {
        "path": str(archive_path),
        "artifact_id": 123,
        "artifact_size_bytes": archive_path.stat().st_size + 1,
        "github_artifact_digest": f"sha256:{expected_sha}",
        "expected_zip_sha256": expected_sha,
    }
    with pytest.raises(AuditError, match="differs from GitHub metadata"):
        validate_github_artifact_metadata(entry)
