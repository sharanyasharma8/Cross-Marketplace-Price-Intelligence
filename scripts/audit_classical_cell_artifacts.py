#!/usr/bin/env python3
"""Fail-closed independent audit of WDC unseen cell evidence ZIPs.

The manifest field artifact_signature is a canonical SHA-256 self-digest, not a
cryptographic signature. ZIP hashes are recomputed from downloaded bytes and
matched to GitHub Actions artifact metadata. WDC archive hashes are checked
against the pinned provenance; upstream bytes are rehashed only when
--source-archive-dir supplies the downloaded ZIPs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import re
import zipfile
from collections import Counter, defaultdict
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

SEEDS = [42, 123, 2026]
MODELS = [
    "character_tfidf",
    "word_tfidf",
    "magellan_random_forest",
    "xgboost",
]
RULES = ["brand", "brand_and_title", "model_number", "title"]
IDENTITY_FIELDS = ["brand", "title", "description"]
STRUCTURED_FEATURES = {
    "brand_exact",
    "brand_token_similarity",
    "title_token_similarity",
    "title_edit_similarity",
    "description_token_similarity",
    "description_edit_similarity",
    "character_similarity",
    "numeric_spec_agreement",
    "numeric_spec_exact",
    "model_number_agreement",
    "model_number_missing_left",
    "model_number_missing_right",
    "brand_missing_left",
    "brand_missing_right",
    "title_missing_left",
    "title_missing_right",
    "description_missing_left",
    "description_missing_right",
}
ARCHIVES = {
    "20pair": "7d23e706ed56d5e4ae53088251240725492a3b1e7425e3cee379c0edb1044d25",
    "50pair": "57fca0c66bd1d7a09298dfb5df4ed6428251487517e9cfbce209aad99388359d",
    "80pair": "b2044939cee5ea6f12148a2f3551508de3cb77660dfc91767c44daaf9d8a9c4a",
}
ARCHIVE_SIZES = {
    "20pair": 20_500_888,
    "50pair": 22_112_083,
    "80pair": 21_985_075,
}
CELLS = {
    f"{corner}_{size}_unseen" for corner in (20, 50, 80) for size in ("small", "medium", "large")
}
RUN_ID = "48292182515"


class AuditError(ValueError):
    """Evidence is missing, malformed, inconsistent, or unverifiable."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AuditError(message)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()




def validate_github_artifact_metadata(entry: dict[str, Any]) -> dict[str, Any]:
    """Fail closed when the downloaded cell ZIP disagrees with GitHub artifact metadata."""
    artifact_id = entry.get("artifact_id")
    require(
        isinstance(artifact_id, int) and not isinstance(artifact_id, bool) and artifact_id > 0,
        "GitHub artifact ID must be a positive integer",
    )
    expected_sha256 = entry.get("expected_zip_sha256")
    require(
        isinstance(expected_sha256, str) and re.fullmatch(r"[0-9a-f]{64}", expected_sha256),
        f"artifact {artifact_id}: expected ZIP SHA-256 is malformed",
    )
    github_digest = entry.get("github_artifact_digest")
    require(
        github_digest == f"sha256:{expected_sha256}",
        f"artifact {artifact_id}: GitHub artifact digest metadata mismatch",
    )
    expected_size = entry.get("artifact_size_bytes")
    require(
        isinstance(expected_size, int)
        and not isinstance(expected_size, bool)
        and expected_size > 0,
        f"artifact {artifact_id}: GitHub artifact size metadata is invalid",
    )
    archive_path = pathlib.Path(str(entry.get("path", "")))
    require(archive_path.is_file(), f"artifact {artifact_id}: downloaded ZIP not found")
    actual_size = archive_path.stat().st_size
    require(
        actual_size == expected_size,
        f"artifact {artifact_id}: downloaded ZIP size {actual_size} "
        f"differs from GitHub metadata {expected_size}",
    )
    return {
        "artifact_zip_size_bytes": actual_size,
        "github_artifact_digest": github_digest,
        "github_artifact_size_matches": True,
    }


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return sha256(payload)


def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def reject_constant(value: str) -> None:
    raise AuditError(f"non-finite JSON constant: {value}")


def read_json(data: bytes, name: str) -> Any:
    try:
        return json.loads(
            data.decode("utf-8"),
            object_pairs_hook=unique_object,
            parse_constant=reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AuditError(f"{name}: invalid UTF-8 JSON: {exc}") from exc


def finite(value: Any, name: str, low: float | None = None, high: float | None = None) -> float:
    require(not isinstance(value, bool), f"{name}: boolean is not numeric")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AuditError(f"{name}: not numeric") from exc
    require(math.isfinite(number), f"{name}: must be finite")
    if low is not None:
        require(number >= low, f"{name}: below {low}")
    if high is not None:
        require(number <= high, f"{name}: above {high}")
    return number


def binary(value: Any, name: str) -> int:
    require(
        isinstance(value, int) and not isinstance(value, bool) and value in (0, 1),
        f"{name}: expected integer 0 or 1",
    )
    return value


def check_zip_names(infos: list[zipfile.ZipInfo], artifact_id: int) -> list[str]:
    names = [item.filename for item in infos]
    duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
    require(
        not duplicates,
        f"artifact {artifact_id}: duplicate ZIP member names {duplicates[:8]}",
    )
    require(
        all(not item.is_dir() for item in infos),
        f"artifact {artifact_id}: directory entries are not allowed",
    )
    require(
        all(
            not pathlib.PurePosixPath(name).is_absolute()
            and ".." not in pathlib.PurePosixPath(name).parts
            and "\\" not in name
            for name in names
        ),
        f"artifact {artifact_id}: unsafe ZIP member path",
    )
    return names


def load_predictions(zf: zipfile.ZipFile, path: str) -> list[dict[str, Any]]:
    require(path in zf.namelist(), f"missing prediction file: {path}")
    rows: list[dict[str, Any]] = []
    for index, line in enumerate(zf.read(path).decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = read_json(line.encode("utf-8"), f"{path}:{index}")
        require(isinstance(row, dict), f"{path}:{index}: row must be an object")
        rows.append(row)
    return rows


def metrics_from_predictions(
    rows: list[dict[str, Any]], label: str
) -> tuple[dict[str, Any], list[str], list[int]]:
    labels: list[int] = []
    predictions: list[int] = []
    scores: list[float] = []
    pair_ids: list[str] = []
    for index, row in enumerate(rows):
        labels.append(binary(row.get("label"), f"{label} row {index} label"))
        predictions.append(binary(row.get("prediction"), f"{label} row {index} prediction"))
        scores.append(finite(row.get("score"), f"{label} row {index} score", 0, 1))
        pair_id = row.get("pair_id")
        require(
            isinstance(pair_id, str) and bool(pair_id.strip()),
            f"{label} row {index}: pair_id missing",
        )
        pair_ids.append(pair_id)
    require(bool(rows), f"{label}: empty predictions")
    require(len(set(pair_ids)) == len(pair_ids), f"{label}: duplicate pair IDs")
    require(set(labels) == {0, 1}, f"{label}: both test classes are required")

    y = np.asarray(labels)
    pred = np.asarray(predictions)
    score = np.asarray(scores)
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    tp = int(np.sum((y == 1) & (pred == 1)))
    precision_den = tp + fp
    recall_den = tp + fn
    fpr_den = fp + tn
    fnr_den = fn + tp
    precision = tp / precision_den if precision_den else 0.0
    recall = tp / recall_den if recall_den else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    calculated = {
        "n_examples": len(labels),
        "positive_support": int(sum(labels)),
        "negative_support": len(labels) - int(sum(labels)),
        "predicted_positive": int(sum(predictions)),
        "predicted_negative": len(predictions) - int(sum(predictions)),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "false_positive_rate": fp / fpr_den if fpr_den else 0.0,
        "false_negative_rate": fn / fnr_den if fnr_den else 0.0,
        "precision_denominator_tp_plus_fp": precision_den,
        "recall_denominator_tp_plus_fn": recall_den,
        "false_positive_rate_denominator_fp_plus_tn": fpr_den,
        "false_negative_rate_denominator_fn_plus_tp": fnr_den,
    }
    return calculated, pair_ids, labels


def compare_metrics(actual: dict[str, Any], saved: dict[str, Any], name: str) -> None:
    require(isinstance(saved, dict), f"{name}: saved metrics must be an object")
    for key, value in actual.items():
        require(key in saved, f"{name}: saved metric {key} is missing")
        observed = saved[key]
        if key == "confusion_matrix":
            require(observed == value, f"{name}: confusion matrix mismatch")
        elif isinstance(value, (int, float)):
            require(
                math.isclose(float(observed), float(value), rel_tol=1e-10, abs_tol=1e-10),
                f"{name}: {key} differs from recomputed value",
            )
        else:
            require(observed == value, f"{name}: {key} mismatch")


def validation_selected_threshold(
    validation_threshold: Any, test_threshold: Any, name: str
) -> float:
    """Fail unless the validation-selected threshold is exactly reused for test scoring."""
    validation_value = finite(validation_threshold, f"{name} validation threshold", 0, 1)
    test_value = finite(test_threshold, f"{name} test threshold", 0, 1)
    require(
        math.isclose(validation_value, test_value, rel_tol=0, abs_tol=1e-12),
        f"{name}: validation-selected threshold differs from test threshold",
    )
    return test_value


def check_threshold(rows: list[dict[str, Any]], threshold: Any, name: str) -> float:
    value = finite(threshold, f"{name} threshold", 0, 1)
    for index, row in enumerate(rows):
        score = finite(row.get("score"), f"{name} row {index} score", 0, 1)
        prediction = binary(row.get("prediction"), f"{name} row {index} prediction")
        require(
            prediction == (1 if score >= value else 0),
            f"{name}: threshold/prediction mismatch at row {index}",
        )
    return value


def compare_json(zf: zipfile.ZipFile, path: str, expected: Any) -> None:
    require(path in zf.namelist(), f"missing required evidence file {path}")
    observed = read_json(zf.read(path), path)
    require(observed == expected, f"{path}: contents differ from result JSON")


def verify_expected_partition_provenance(
    variant: str,
    archive_provenance: dict[str, Any],
    partitions: dict[str, Any],
    expected_source: dict[str, Any],
) -> dict[str, Any]:
    """Compare artifact provenance to the independent PR #7 source audit pins."""
    expected_cells = expected_source.get("cells", {})
    expected_cell = expected_cells.get(variant)
    require(isinstance(expected_cell, dict), f"{variant}: independent partition reference missing")
    require(
        expected_cell.get("integrity_checks_passed") is True
        and expected_cell.get("unseen_membership_passed") is True,
        f"{variant}: independent source-integrity reference is not a passing unseen cell",
    )

    archive_name = archive_provenance.get("name")
    expected_archive_name = expected_cell.get("archive_name")
    require(
        archive_name == expected_archive_name,
        f"{variant}: archive name differs from independent source investigation",
    )
    archive_pins = expected_source.get("archive_pins", {})
    expected_archive = archive_pins.get(archive_name, {})
    require(
        archive_provenance.get("sha256") == expected_archive.get("sha256"),
        f"{variant}: archive SHA-256 differs from independent source investigation",
    )
    require(
        archive_provenance.get("size_bytes") == expected_archive.get("size_bytes"),
        f"{variant}: archive byte size differs from independent source investigation",
    )

    expected_partitions = expected_cell.get("partitions", {})
    for split in ("train", "validation", "test"):
        actual = partitions.get(split, {})
        expected = expected_partitions.get(split, {})
        require(
            actual.get("path") == expected.get("path"),
            f"{variant} {split}: partition path differs from independent source investigation",
        )
        require(
            actual.get("sha256") == expected.get("sha256"),
            f"{variant} {split}: partition SHA-256 differs from independent source investigation",
        )
    require(
        expected_cell.get("test_n") == 4500
        and expected_cell.get("test_positive_support") == 500
        and expected_cell.get("test_negative_support") == 4000,
        f"{variant}: independent source investigation has unexpected test support",
    )
    return expected_cell


def validate_expected_partition_reference(expected_source: dict[str, Any]) -> None:
    """Validate the independently retained PR #7 partition-reference artifact metadata."""
    require(
        expected_source.get("schema_version") == 1,
        "expected partition reference schema invalid",
    )
    source = expected_source.get("source_investigation", {})
    require(
        source.get("workflow_run_id") == 48144220917
        and source.get("workflow_run_head_sha") == "3538db4142fac2c71fcfabb170b5330c766ee375",
        "expected partition reference points to an unexpected source investigation run",
    )
    require(
        source.get("artifact_id") == 16207807777
        and source.get("artifact_name") == "wdc-pairwise-investigation-40"
        and source.get("artifact_sha256")
        == "ae7aa744894768a31c1123e071694f3ce756233bcd390ee60d203fb3070237bc"
        and source.get("artifact_size_bytes") == 21342847
        and source.get("zip_crc") == "passed",
        "expected partition reference source artifact identity or digest is invalid",
    )
    require(
        source.get("configuration_count") == 27
        and source.get("unseen_passed_count") == 9
        and source.get("blocked_seen_half_seen_count") == 18
        and source.get("incomplete_configuration_count") == 0,
        "source investigation scope/count disposition is inconsistent",
    )
    cells = expected_source.get("cells", {})
    require(
        set(cells) == CELLS, "expected partition reference must cover exactly nine unseen cells"
    )
    pins = expected_source.get("archive_pins", {})
    require(set(pins) == set(ARCHIVES), "expected partition reference archive family set mismatch")
    for archive_name, digest in ARCHIVES.items():
        require(
            pins[archive_name].get("sha256") == digest,
            f"{archive_name}: expected partition reference archive pin differs from auditor pin",
        )
        require(
            pins[archive_name].get("size_bytes") == ARCHIVE_SIZES[archive_name],
            f"{archive_name}: expected partition reference archive size differs from auditor pin",
        )


def audit_cell(
    path: str,
    artifact_id: int,
    artifact_name: str,
    expected_zip_sha256: str,
    expected_variant: str,
    expected_source: dict[str, Any],
    source_archive_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    zip_path = pathlib.Path(path)
    require(zip_path.is_file(), f"artifact ZIP not found: {zip_path}")
    zip_digest = sha256_file(zip_path)
    require(
        zip_digest == expected_zip_sha256,
        f"artifact {artifact_id}: ZIP SHA-256 differs from GitHub metadata",
    )
    require(expected_variant in CELLS, f"invalid cell identity {expected_variant}")
    expected_name = f"classical-unseen-cell-{RUN_ID}-{expected_variant}"
    require(
        artifact_name == expected_name,
        f"artifact {artifact_id}: name mismatch; expected {expected_name}",
    )

    try:
        archive = zipfile.ZipFile(zip_path)
    except (OSError, zipfile.BadZipFile) as exc:
        raise AuditError(f"artifact {artifact_id}: invalid ZIP: {exc}") from exc

    with archive as zf:
        names = check_zip_names(zf.infolist(), artifact_id)
        require(zf.testzip() is None, f"artifact {artifact_id}: ZIP CRC check failed")
        members = set(names)
        require(
            {"cell_manifest.json", "variant_results.json"} <= members,
            f"artifact {artifact_id}: root manifest/result missing",
        )
        manifest = read_json(zf.read("cell_manifest.json"), "cell_manifest.json")
        result = read_json(zf.read("variant_results.json"), "variant_results.json")
        require(
            isinstance(manifest, dict) and isinstance(result, dict),
            f"artifact {artifact_id}: manifest/result must be objects",
        )

        # This is a canonical SHA-256 self-digest, not a cryptographic signature.
        manifest_digest = manifest.get("artifact_signature")
        digest_payload = dict(manifest)
        digest_payload.pop("artifact_signature", None)
        require(
            isinstance(manifest_digest, str)
            and manifest_digest == canonical_sha256(digest_payload),
            f"artifact {artifact_id}: manifest self-digest mismatch",
        )
        require(
            manifest.get("schema_version") == 1 and manifest.get("status") == "complete",
            f"artifact {artifact_id}: manifest schema/status is invalid",
        )
        require(result.get("status") == "complete", "variant result is not complete")
        require(
            manifest.get("run_signature") == result.get("run_signature"),
            "manifest/result run signatures differ",
        )
        benchmark = result.get("benchmark", {})
        require(isinstance(benchmark, dict), "benchmark configuration is malformed")
        variant = (
            f"{benchmark.get('corner_case_percent')}_"
            f"{benchmark.get('development_size')}_{benchmark.get('evaluation')}"
        )
        require(
            variant == expected_variant == manifest.get("variant"),
            f"artifact {artifact_id}: incorrect cell identity ({variant})",
        )
        require(benchmark.get("evaluation") == "unseen", "non-unseen cell is ineligible")
        require(
            result.get("seeds") == SEEDS and manifest.get("seeds") == SEEDS,
            "seed contract must be exactly 42, 123, 2026",
        )
        require(sorted(result.get("models", {})) == sorted(MODELS), "model set mismatch")
        require(
            sorted(manifest.get("model_names", [])) == sorted(MODELS), "manifest model set mismatch"
        )
        require(
            sorted(result.get("exact_match", {})) == sorted(RULES), "exact-match rule set mismatch"
        )
        require(
            sorted(manifest.get("exact_rules", [])) == sorted(RULES),
            "manifest exact-match rule set mismatch",
        )

        implementation = result.get("implementation", {})
        source_hashes = implementation.get("source_file_sha256")
        require(
            isinstance(source_hashes, dict) and bool(source_hashes),
            "implementation source-file hashes missing",
        )
        require(
            all(re.fullmatch(r"[0-9a-f]{64}", str(value)) for value in source_hashes.values()),
            "implementation source-file SHA-256 malformed",
        )
        require(bool(implementation.get("package_versions")), "package versions missing")

        policy = result.get("model_config", {}).get("feature_policy", {})
        require(
            policy.get("allowed_identity_fields") == IDENTITY_FIELDS,
            "feature policy is not exactly brand/title/description",
        )
        forbidden = set(policy.get("forbidden_predictive_fields", []))
        require(
            {"offer_id", "pair_id", "label", "price", "price_currency", "split", "source_metadata"}
            <= forbidden,
            "feature policy does not forbid non-identity metadata",
        )

        provenance = result.get("dataset_provenance", {})
        archive_provenance = provenance.get("archive", {})
        archive_name = archive_provenance.get("name")
        require(archive_name in ARCHIVES, f"unknown WDC archive {archive_name!r}")
        require(
            archive_name == f"{benchmark.get('corner_case_percent')}pair",
            "archive does not match cell corner-case percentage",
        )
        archive_pin = ARCHIVES[archive_name]
        require(
            archive_provenance.get("sha256") == archive_pin,
            "recorded archive hash differs from approved local pin",
        )
        archive_bytes_checked = False
        if source_archive_dir is not None:
            archive_path = source_archive_dir / f"{archive_name}.zip"
            require(archive_path.is_file(), f"source archive bytes missing: {archive_path}")
            require(
                sha256_file(archive_path) == archive_pin,
                f"source archive byte hash mismatch: {archive_name}",
            )
            with zipfile.ZipFile(archive_path) as source_zip:
                require(
                    source_zip.testzip() is None, f"source archive ZIP CRC failed: {archive_name}"
                )
            archive_bytes_checked = True

        partitions = provenance.get("partitions", {})
        independent_partition_reference = verify_expected_partition_provenance(
            variant, archive_provenance, partitions, expected_source
        )
        split_sources = provenance.get("splits", {})
        for split in ("train", "validation", "test"):
            part = partitions.get(split, {})
            source = split_sources.get(split, {})
            require(
                re.fullmatch(r"[0-9a-f]{64}", str(part.get("sha256", ""))) is not None,
                f"{split} partition SHA-256 malformed",
            )
            require(
                part.get("sha256") in source.get("source_sha256", []),
                f"{split} partition SHA-256 disagrees with source metadata",
            )
            require(
                part.get("path") in source.get("source_files", []),
                f"{split} partition path disagrees with source metadata",
            )
            require(
                part.get("rows") == source.get("rows"),
                f"{split} partition row count disagrees with source metadata",
            )

        file_records = manifest.get("artifact_files")
        require(isinstance(file_records, dict), "artifact_files is not an object")
        require(
            manifest.get("artifact_count") == len(file_records), "manifest artifact_count mismatch"
        )
        require(
            members == set(file_records) | {"cell_manifest.json"},
            "ZIP members differ from manifest inventory; missing or unexpected files",
        )
        require(
            {"variant_results.json", "variant_progress.json"} <= set(file_records),
            "result/progress missing from file hash inventory",
        )
        for relative, record in file_records.items():
            require(isinstance(record, dict), f"malformed file record: {relative}")
            payload = zf.read(relative)
            require(len(payload) == record.get("size_bytes"), f"{relative}: file size mismatch")
            require(sha256(payload) == record.get("sha256"), f"{relative}: file SHA-256 mismatch")

        cell_ids: list[str] | None = None
        cell_labels: list[int] | None = None
        bundle_count = 0
        per_cell_metrics: dict[str, Any] = {}

        for rule in RULES:
            base = f"exact_match/{rule}"
            entry = result["exact_match"][rule]
            test_threshold = validation_selected_threshold(
                entry.get("validation", {}).get("threshold"),
                entry.get("test", {}).get("threshold"),
                f"{variant} exact:{rule}",
            )
            require(
                math.isclose(test_threshold, 0.5, abs_tol=1e-12),
                f"{variant} exact:{rule}: deterministic threshold must be 0.5",
            )
            rows = load_predictions(zf, f"{base}/predictions.jsonl")
            check_threshold(rows, test_threshold, f"{variant} exact:{rule}")
            computed, ids, labels = metrics_from_predictions(rows, f"{variant} exact:{rule}")
            if cell_ids is None:
                cell_ids, cell_labels = ids, labels
            require(
                ids == cell_ids and labels == cell_labels,
                f"{variant} exact:{rule}: pair IDs/order/labels differ",
            )
            compare_metrics(computed, entry.get("test", {}), f"{variant} exact:{rule}")
            compare_json(zf, f"{base}/metrics.json", entry.get("test"))
            compare_json(zf, f"{base}/validation_metrics.json", entry.get("validation"))
            per_cell_metrics[f"exact:{rule}"] = computed
            bundle_count += 1

        for model in MODELS:
            runs = result["models"][model].get("runs")
            require(
                isinstance(runs, list) and len(runs) == 3,
                f"{variant} {model}: expected exactly three seed runs",
            )
            by_seed: dict[int, dict[str, Any]] = {}
            for item in runs:
                seed = item.get("seed")
                require(
                    seed in SEEDS and seed not in by_seed,
                    f"{variant} {model}: invalid or duplicate seed {seed}",
                )
                by_seed[seed] = item
            require(set(by_seed) == set(SEEDS), f"{variant} {model}: missing seed")
            model_metrics: list[dict[str, Any]] = []

            for seed in SEEDS:
                run = by_seed[seed]
                base = f"{model}/seed_{seed}"
                checkpoint = f"{base}/model.joblib"
                artifact_ref = run.get("model_artifact")
                require(
                    isinstance(artifact_ref, str)
                    and artifact_ref.endswith(f"/{variant}/{model}/seed_{seed}/model.joblib"),
                    f"{variant} {model} seed {seed}: checkpoint reference identity mismatch",
                )
                require(checkpoint in members, f"{variant} {model} seed {seed}: checkpoint missing")
                config_path = f"{base}/model_config.json"
                config = read_json(zf.read(config_path), config_path)
                require(
                    config.get("model_artifact") == artifact_ref,
                    f"{variant} {model} seed {seed}: model_config checkpoint mismatch",
                )
                feature_path = f"{base}/feature_importance.json"
                features = read_json(zf.read(feature_path), feature_path)
                if model == "word_tfidf":
                    require(config.get("feature_mode") == "word", "word TF-IDF mode mismatch")
                    expected_features = {f"{field}_word_tfidf_cosine" for field in IDENTITY_FIELDS}
                elif model == "character_tfidf":
                    require(
                        config.get("feature_mode") == "character", "character TF-IDF mode mismatch"
                    )
                    expected_features = {
                        f"{field}_character_tfidf_cosine" for field in IDENTITY_FIELDS
                    }
                else:
                    expected_features = STRUCTURED_FEATURES
                require(
                    set(features) == expected_features,
                    f"{variant} {model} seed {seed}: predictive feature schema mismatch",
                )

                test_threshold = validation_selected_threshold(
                    run.get("validation", {}).get("threshold"),
                    run.get("test", {}).get("threshold"),
                    f"{variant} {model} seed {seed}",
                )
                rows = load_predictions(zf, f"{base}/predictions.jsonl")
                check_threshold(rows, test_threshold, f"{variant} {model} seed {seed}")
                computed, ids, labels = metrics_from_predictions(
                    rows, f"{variant} {model} seed {seed}"
                )
                require(
                    ids == cell_ids and labels == cell_labels,
                    f"{variant} {model} seed {seed}: pair IDs/order/labels differ",
                )
                compare_metrics(computed, run.get("test", {}), f"{variant} {model} seed {seed}")
                compare_json(zf, f"{base}/metrics.json", run.get("test"))
                compare_json(zf, f"{base}/validation_metrics.json", run.get("validation"))
                timing = {}
                for key in (
                    "fit_seconds",
                    "inference_seconds",
                    "test_milliseconds_per_pair",
                    "test_pairs_per_second",
                ):
                    timing[key] = finite(run.get(key), f"{variant} {model} seed {seed} {key}", 0)
                model_metrics.append(
                    computed | {"seed": seed, "threshold": test_threshold} | timing
                )
                bundle_count += 1

            summary = result["models"][model].get("summary", {})
            for metric in (
                "precision",
                "recall",
                "f1",
                "pr_auc",
                "roc_auc",
                "false_positive_rate",
                "false_negative_rate",
                "fit_seconds",
                "inference_seconds",
                "test_milliseconds_per_pair",
                "test_pairs_per_second",
            ):
                values = [float(item[metric]) for item in model_metrics]
                mean = float(np.mean(values))
                sd = float(np.std(values, ddof=1))
                require(
                    math.isclose(
                        summary.get(metric, {}).get("mean", math.nan),
                        mean,
                        rel_tol=1e-10,
                        abs_tol=1e-10,
                    )
                    and math.isclose(
                        summary.get(metric, {}).get("std", math.nan),
                        sd,
                        rel_tol=1e-10,
                        abs_tol=1e-10,
                    ),
                    f"{variant} {model}: stored seed summary {metric} mismatch",
                )
            per_cell_metrics[model] = model_metrics

        require(
            bundle_count == 16,
            f"{variant}: expected 16 prediction bundles, got {bundle_count}",
        )
        require(
            len(cell_ids or []) == independent_partition_reference["test_n"],
            f"{variant}: test population count differs from independent source investigation",
        )
        require(
            sum(cell_labels or []) == independent_partition_reference["test_positive_support"],
            f"{variant}: positive support differs from independent source investigation",
        )
        require(
            len(cell_labels or []) - sum(cell_labels or [])
            == independent_partition_reference["test_negative_support"],
            f"{variant}: negative support differs from independent source investigation",
        )
        progress = read_json(zf.read("variant_progress.json"), "variant_progress.json")
        require(
            progress.get("status") == "complete"
            and progress.get("run_signature") == result.get("run_signature"),
            f"{variant}: progress/result status or signature mismatch",
        )

        population_digest = canonical_sha256(
            list(zip(cell_ids or [], cell_labels or [], strict=True))
        )
        return {
            "artifact_id": artifact_id,
            "artifact_name": artifact_name,
            "artifact_zip_sha256": zip_digest,
            "artifact_zip_sha256_matches_github_metadata": True,
            "artifact_zip_crc": "PASS",
            "zip_member_count": len(names),
            "duplicate_zip_member_names": 0,
            "manifest_file_count": len(file_records),
            "manifest_self_digest_sha256": canonical_sha256(digest_payload),
            "manifest_digest_type": "canonical SHA-256 self-digest; not a cryptographic signature",
            "variant": variant,
            "run_signature": result["run_signature"],
            "archive": archive_name,
            "archive_hash_audit": {
                "recorded_sha256": archive_pin,
                "archive_bytes_independently_downloaded_and_rehashed": archive_bytes_checked,
                "qualification": (
                    "Archive ZIP bytes independently downloaded, CRC-checked and rehashed."
                    if archive_bytes_checked
                    else (
                        "Cell archive SHA matches pinned workflow provenance; "
                        "upstream bytes were not independently downloaded/rehashed."
                    )
                ),
            },
            "partitions": partitions,
            "independent_partition_reference": {
                "source_investigation_run_id": 48144220917,
                "source_investigation_artifact_id": 16207807777,
                "source_investigation_artifact_sha256": (
                    "ae7aa744894768a31c1123e071694f3ce756233bcd390ee60d203fb3070237bc"
                ),
                "cell_partition_hashes_matched": True,
                "expected_cell": independent_partition_reference,
            },
            "test_n": len(cell_ids or []),
            "test_positive_support": sum(cell_labels or []),
            "test_negative_support": 4500 - sum(cell_labels or []),
            "test_population_pair_id_label_ordered_sha256": population_digest,
            "prediction_bundles_recomputed": bundle_count,
            "metrics": per_cell_metrics,
            "seeds": SEEDS,
            "status": "PASS",
        }


def analyze_test_dependence(audits: list[dict[str, Any]]) -> dict[str, Any]:
    by_partition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_population: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for cell in audits:
        by_partition[cell["partitions"]["test"]["sha256"]].append(cell)
        by_population[cell["test_population_pair_id_label_ordered_sha256"]].append(cell)

    partition_groups = []
    for test_sha, cells in sorted(by_partition.items()):
        population_digests = {
            cell["test_population_pair_id_label_ordered_sha256"] for cell in cells
        }
        require(
            len(population_digests) == 1,
            f"same test partition hash {test_sha} has inconsistent pair/label populations",
        )
        partition_groups.append(
            {
                "test_partition_sha256": test_sha,
                "variants": sorted(cell["variant"] for cell in cells),
                "ordered_pair_ids_and_labels_match": True,
                "paired_test_population": len(cells) > 1,
            }
        )

    population_groups = []
    for population_sha, cells in sorted(by_population.items()):
        population_groups.append(
            {
                "ordered_pair_id_label_sha256": population_sha,
                "variants": sorted(cell["variant"] for cell in cells),
                "test_partition_sha256_values": sorted(
                    {cell["partitions"]["test"]["sha256"] for cell in cells}
                ),
                "paired_test_population": len(cells) > 1,
            }
        )
    return {
        "groups_by_test_partition_sha256": partition_groups,
        "groups_by_ordered_pair_ids_and_labels": population_groups,
        "interpretation": (
            "Cells with the same test partition hash and identical ordered pair IDs/labels "
            "are paired evaluations on the same held-out examples, not independent test "
            "samples. Their fitted models differ through the training/validation split, but "
            "test outcomes share underlying examples. Keep cell metrics separate; macro "
            "summaries are descriptive and must not pool test rows or imply nine independent "
            "test populations."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifacts-json",
        type=pathlib.Path,
        required=True,
        help=(
            "JSON array with local path, GitHub artifact ID/name/size/digest, "
            "expected ZIP SHA-256 and cell variant"
        ),
    )
    parser.add_argument(
        "--expected-partitions-json",
        type=pathlib.Path,
        default=pathlib.Path("config/classical_unseen_expected_partition_provenance.json"),
        help="Independent nine-cell partition reference from the source-integrity investigation.",
    )
    parser.add_argument("--source-archive-dir", type=pathlib.Path, default=None)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help=(
            "Write a partial disposition for completed cells without treating "
            "incompleteness as failure."
        ),
    )
    args = parser.parse_args()
    entries = read_json(args.artifacts_json.read_bytes(), str(args.artifacts_json))
    require(isinstance(entries, list), "--artifacts-json must contain a list")
    expected_source = read_json(
        args.expected_partitions_json.read_bytes(), str(args.expected_partitions_json)
    )
    require(isinstance(expected_source, dict), "expected partition reference must be an object")
    validate_expected_partition_reference(expected_source)
    expected_source_sha256 = sha256_file(args.expected_partitions_json)
    audits = []
    failures = []
    for entry in entries:
        try:
            github_metadata = validate_github_artifact_metadata(entry)
            cell_audit = audit_cell(
                entry["path"],
                int(entry["artifact_id"]),
                entry["artifact_name"],
                entry["expected_zip_sha256"],
                entry["expected_variant"],
                expected_source,
                args.source_archive_dir,
            )
            cell_audit.update(github_metadata)
            audits.append(cell_audit)
        except Exception as exc:  # preserve per-artifact failure evidence and continue auditing
            failures.append(
                {
                    "artifact_id": str(entry.get("artifact_id")),
                    "expected_variant": str(entry.get("expected_variant")),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    missing = sorted(CELLS - {cell["variant"] for cell in audits})
    full_pass = len(audits) == 9 and not failures and not missing
    if full_pass:
        status = "PASS"
    elif args.allow_partial and not failures:
        status = "PARTIAL"
    else:
        status = "INCOMPLETE_OR_FAILED"
    report: dict[str, Any] = {
        "schema_version": 1,
        "status": status,
        "expected_cell_count": 9,
        "verified_cell_count": len(audits),
        "missing_variants": missing,
        "failures": failures,
        "expected_partition_reference_sha256": expected_source_sha256,
        "expected_partition_reference_source_artifact": expected_source["source_investigation"],
        "audits": audits,
    }
    if audits:
        report["cross_cell_test_dependence"] = analyze_test_dependence(audits)
    if full_pass:
        require(
            {cell["variant"] for cell in audits} == CELLS,
            "verified cell set is not exactly the nine approved unseen cells",
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": status,
                "verified_cell_count": len(audits),
                "missing_variants": missing,
                "failures": failures,
                "cross_cell_test_dependence": report.get("cross_cell_test_dependence"),
            },
            indent=2,
        )
    )
    if status not in {"PASS", "PARTIAL"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
