# ruff: noqa: E501
# Long Markdown strings in this module are report text, not executable statement layout.
"""Audit an existing comparison artifact and recover its report without model scoring."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import zipfile
from pathlib import Path
from typing import Any

from product_resolution.experiments.comparison_report import render_comparison_report
from product_resolution.loader import load_pairwise
from product_resolution.schema import BenchmarkConfig
from product_resolution.validation import raise_for_errors, validate_splits


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_blob_id(revision: str, path: Path) -> str:
    """Return a repository blob ID for a committed path."""

    completed = subprocess.run(
        ["git", "rev-parse", f"{revision}:{path.as_posix()}"],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read JSON evidence at {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object at {path}.")
    return value


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _number(value: Any, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be numeric.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite.")
    return number


def _find_unique(root: Path, filename: str) -> Path:
    matches = list(root.rglob(filename))
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {filename!r} under {root}, found {len(matches)}.")
    return matches[0]


def _verify_archive_and_splits(
    config: dict[str, Any],
    archive_path: Path,
    data_dir: Path,
) -> tuple[dict[str, list[Any]], dict[str, Any]]:
    dataset = config["dataset"]
    archive_evidence = dataset["archive"]
    actual_archive_hash = _sha256(archive_path)
    _require(
        actual_archive_hash == archive_evidence["sha256"],
        "Official WDC archive SHA-256 differs from the approved configuration.",
    )
    _require(
        archive_path.stat().st_size == int(archive_evidence["size_bytes"]),
        "Official WDC archive byte size differs from the approved configuration.",
    )
    with zipfile.ZipFile(archive_path) as archive:
        bad_member = archive.testzip()
        _require(bad_member is None, f"WDC archive CRC verification failed at {bad_member!r}.")

    manifest_path = archive_path.parent / "download_manifest.json"
    download_manifest = _read_json(manifest_path)
    recorded = download_manifest.get("archives", {}).get("80pair", {})
    _require(
        recorded.get("sha256") == actual_archive_hash, "WDC download manifest SHA-256 mismatch."
    )
    _require(
        int(recorded.get("size_bytes", -1)) == archive_path.stat().st_size,
        "WDC download manifest byte size mismatch.",
    )

    benchmark = BenchmarkConfig(
        task="pairwise",
        corner_case_percent=80,
        development_size="small",
        evaluation="unseen",
    )
    rows: dict[str, list[Any]] = {}
    actual_hashes: dict[str, str] = {}
    for split in ("train", "validation", "test"):
        part = dataset["partitions"][split]
        path = data_dir / part["path"]
        actual_hash = _sha256(path)
        _require(
            actual_hash == part["sha256"],
            f"{split} compressed partition SHA-256 mismatch.",
        )
        actual_hashes[split] = actual_hash
        rows[split] = load_pairwise(path, benchmark, split=split)
        _require(
            len(rows[split]) == int(part["rows"]),
            f"{split} row count differs from the approved data contract.",
        )

    split_errors = validate_splits(rows["train"], rows["validation"], rows["test"], "unseen")
    raise_for_errors(split_errors)

    labels = [row.label for row in rows["test"]]
    observed_counts = {
        "train": len(rows["train"]),
        "validation": len(rows["validation"]),
        "test": len(rows["test"]),
        "test_positive": sum(label == 1 for label in labels),
        "test_negative": sum(label == 0 for label in labels),
    }
    _require(
        observed_counts["test"] == int(dataset["expected_test_pair_count"]),
        "Unseen test pair count differs from the approved contract.",
    )
    return rows, {
        "archive_sha256": actual_archive_hash,
        "archive_size_bytes": archive_path.stat().st_size,
        "archive_crc_verified": True,
        "partition_sha256": actual_hashes,
        "observed_counts": observed_counts,
        "split_validation_passed": True,
    }


def _verify_provenance(
    provenance: dict[str, Any],
    expected_benchmark: dict[str, Any],
    expected_hashes: dict[str, str],
    expected_rows: dict[str, list[Any]],
    model_name: str,
    allow_historical_seen: bool = False,
) -> None:
    recorded_benchmark = provenance.get("benchmark_config")
    if allow_historical_seen:
        _require(
            isinstance(recorded_benchmark, dict)
            and recorded_benchmark.get("task") == expected_benchmark["task"]
            and recorded_benchmark.get("corner_case_percent")
            == expected_benchmark["corner_case_percent"]
            and recorded_benchmark.get("development_size") == expected_benchmark["development_size"]
            and recorded_benchmark.get("evaluation") in {"seen", "unseen"},
            f"{model_name} historical benchmark metadata is incompatible with approved unseen development partitions.",
        )
    else:
        _require(
            recorded_benchmark == expected_benchmark,
            f"{model_name} training provenance benchmark configuration mismatch.",
        )
    _require(
        provenance.get("test_loaded") is False,
        f"{model_name} training provenance does not affirm test_split_loaded=false.",
    )
    for split in ("train", "validation"):
        details = provenance.get(split)
        _require(isinstance(details, dict), f"{model_name} provenance is missing {split}.")
        _require(
            details.get("split") == split,
            f"{model_name} provenance has the wrong {split} split label.",
        )
        _require(
            details.get("source_sha256") == [expected_hashes[split]],
            f"{model_name} {split} partition hash is not the approved unseen development hash.",
        )
        _require(
            int(details.get("pair_count", -1)) == len(expected_rows[split]),
            f"{model_name} {split} pair count is inconsistent.",
        )
        _require(
            int(details.get("positive_count", -1))
            == sum(row.label == 1 for row in expected_rows[split]),
            f"{model_name} {split} positive count is inconsistent.",
        )
        _require(
            int(details.get("negative_count", -1))
            == sum(row.label == 0 for row in expected_rows[split]),
            f"{model_name} {split} negative count is inconsistent.",
        )


def _verify_checkpoint(
    checkpoint_dir: Path,
    model_name: str,
    model_summary: dict[str, Any],
    configured_model: dict[str, Any],
    training_config: dict[str, Any],
    expected_benchmark: dict[str, Any],
    expected_hashes: dict[str, str],
    split_rows: dict[str, list[Any]],
) -> dict[str, Any]:
    manifest_path = checkpoint_dir / "checkpoint_manifest.json"
    manifest = _read_json(manifest_path)
    _require(
        manifest.get("model_class") == "TransformerPairwiseScorer",
        f"{model_name} checkpoint manifest has the wrong model class.",
    )
    files = manifest.get("files")
    _require(isinstance(files, dict) and bool(files), f"{model_name} checkpoint manifest is empty.")

    actual_files: dict[str, str] = {}
    for path in sorted(checkpoint_dir.rglob("*")):
        if path.is_file() and path != manifest_path:
            relative = path.relative_to(checkpoint_dir).as_posix()
            actual_files[relative] = _sha256(path)
    _require(
        files == actual_files,
        f"{model_name} checkpoint manifest does not match the complete checkpoint directory.",
    )
    _require(
        _sha256(manifest_path) == model_summary.get("checkpoint_manifest_sha256"),
        f"{model_name} checkpoint manifest SHA-256 does not match comparison_summary.json.",
    )
    _require(
        actual_files.get("model_state.pt") == model_summary.get("model_state_sha256"),
        f"{model_name} model_state.pt SHA-256 does not match comparison_summary.json.",
    )
    _require(
        model_summary.get("local_checkpoint_reload_passed") is True,
        f"{model_name} has no recorded strict local checkpoint reload success.",
    )

    metadata = _read_json(checkpoint_dir / "checkpoint_metadata.json")
    model_config = _read_json(checkpoint_dir / "transformer_config.json")
    backbone_config = _read_json(checkpoint_dir / "backbone_config" / "config.json")
    tokenizer_config = _read_json(checkpoint_dir / "tokenizer" / "tokenizer_config.json")
    _require(
        metadata.get("model_checkpoint") == configured_model["model_checkpoint"],
        f"{model_name} checkpoint model identifier mismatch.",
    )
    _require(
        metadata.get("resolved_revision") == configured_model["revision"],
        f"{model_name} resolved backbone revision mismatch.",
    )
    _require(
        model_config.get("model_checkpoint") == configured_model["model_checkpoint"],
        f"{model_name} saved model configuration identifier mismatch.",
    )
    _require(
        model_config.get("revision") == configured_model["revision"],
        f"{model_name} saved model configuration revision mismatch.",
    )
    expected_type = "distilbert" if model_name == "distilbert" else "roberta"
    _require(
        backbone_config.get("model_type") == expected_type,
        f"{model_name} checkpoint contains unexpected backbone type.",
    )
    recorded_tokenizer_class = metadata.get("tokenizer_class") or tokenizer_config.get(
        "tokenizer_class"
    )
    _require(
        recorded_tokenizer_class == model_summary.get("tokenizer_class"),
        f"{model_name} tokenizer class differs from checkpoint metadata.",
    )
    _require(
        int(model_config.get("max_length", -1)) == int(configured_model["max_length"]),
        f"{model_name} tokenizer maximum sequence length mismatch.",
    )
    _require(
        int(model_config.get("batch_size", -1)) == int(training_config["batch_size"]),
        f"{model_name} saved batch size mismatch.",
    )

    tokenizer_hashes = model_summary.get("tokenizer_files_sha256")
    _require(
        isinstance(tokenizer_hashes, dict) and bool(tokenizer_hashes),
        f"{model_name} tokenizer hash map is empty.",
    )
    actual_tokenizer_hashes = {
        relative.removeprefix("tokenizer/"): digest
        for relative, digest in actual_files.items()
        if relative.startswith("tokenizer/")
    }
    _require(
        actual_tokenizer_hashes == tokenizer_hashes,
        f"{model_name} tokenizer files or hashes do not match the recorded tokenizer evidence.",
    )
    for relative, digest in tokenizer_hashes.items():
        _require(
            manifest["files"].get(f"tokenizer/{relative}") == digest,
            f"{model_name} tokenizer hash is not bound into the checkpoint manifest: {relative}.",
        )

    saved_training_config = _read_json(checkpoint_dir / "training_config.json")
    _require(
        saved_training_config == training_config,
        f"{model_name} training settings differ from the controlled configuration.",
    )
    history = _read_json(checkpoint_dir / "training_history.json")
    summary_history = model_summary.get("training_history")
    _require(
        isinstance(summary_history, dict) and history == summary_history,
        f"{model_name} saved training history differs from the comparison summary.",
    )
    best_metrics = history.get("best_validation_metrics")
    _require(
        isinstance(best_metrics, dict) and "pr_auc" in best_metrics and "roc_auc" in best_metrics,
        f"{model_name} does not retain both validation PR-AUC and ROC-AUC.",
    )

    provenance = _read_json(checkpoint_dir / "dataset_provenance.json")
    _verify_provenance(
        provenance,
        expected_benchmark,
        expected_hashes,
        split_rows,
        model_name,
        allow_historical_seen=(model_name == "distilbert"),
    )

    validation = model_summary.get("validation")
    _require(isinstance(validation, dict), f"{model_name} validation metrics are missing.")
    _require(
        validation.get("fit_split") == "validation"
        and validation.get("calibration_method") == "temperature_scaling",
        f"{model_name} calibration was not fitted using validation-only temperature scaling.",
    )
    _require(
        int(validation.get("sample_count", -1)) == len(split_rows["validation"]),
        f"{model_name} calibration sample count does not match validation.",
    )
    calibration_path = checkpoint_dir / "calibrator.json"
    calibration = _read_json(calibration_path)
    calibration_provenance = calibration.get("provenance")
    _require(
        calibration.get("method") == "temperature_scaling"
        and isinstance(calibration_provenance, dict)
        and calibration_provenance.get("fit_split") == "validation"
        and calibration_provenance.get("method") == "temperature_scaling",
        f"{model_name} calibration sidecar is not validation-only temperature scaling.",
    )
    _require(
        math.isclose(
            _number(calibration.get("temperature"), f"{model_name} temperature"),
            _number(validation.get("temperature"), f"{model_name} validation temperature"),
            rel_tol=0.0,
            abs_tol=1e-12,
        ),
        f"{model_name} calibration sidecar temperature differs from the summary.",
    )
    _require(
        int(calibration.get("sample_count", -1)) == len(split_rows["validation"]),
        f"{model_name} calibration sidecar sample count is inconsistent.",
    )
    policy_path = checkpoint_dir / "decision_policy.json"
    policy = _read_json(policy_path)
    _require(
        policy == validation.get("decision_policy"),
        f"{model_name} saved decision policy differs from validation summary.",
    )
    _require(
        int(policy.get("validation_count", -1)) == len(split_rows["validation"]),
        f"{model_name} decision policy does not record the validation population.",
    )
    reject_threshold = _number(policy.get("reject_threshold"), f"{model_name} reject threshold")
    match_threshold = _number(policy.get("match_threshold"), f"{model_name} match threshold")
    _require(
        0.0 <= reject_threshold < match_threshold <= 1.0,
        f"{model_name} decision thresholds are not ordered probabilities.",
    )

    test = model_summary.get("test")
    metric_summary = model_summary.get("test_metrics_summary")
    _require(
        isinstance(test, dict) and isinstance(metric_summary, dict),
        f"{model_name} test metrics are missing.",
    )
    calibration_metrics = test.get("calibration_metrics")
    _require(
        isinstance(calibration_metrics, dict), f"{model_name} test calibration metrics are missing."
    )
    required_metrics = (
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "roc_auc",
        "brier_score",
        "log_loss",
        "expected_calibration_error",
    )
    for metric in required_metrics:
        _require(metric in metric_summary, f"{model_name} test metric {metric} is missing.")
        nested_value = (
            calibration_metrics.get(metric)
            if metric in ("brier_score", "log_loss", "expected_calibration_error")
            else test.get(metric)
        )
        _require(nested_value is not None, f"{model_name} nested test metric {metric} is missing.")
        _require(
            math.isclose(
                _number(metric_summary[metric], f"{model_name}.{metric}"),
                _number(nested_value, f"{model_name}.test.{metric}"),
                rel_tol=0.0,
                abs_tol=1e-12,
            ),
            f"{model_name} test metric {metric} disagrees with its nested evidence.",
        )

    matrix = test.get("confusion_matrix")
    _require(isinstance(matrix, dict), f"{model_name} confusion matrix is missing.")
    matrix_total = sum(
        int(matrix.get(key, -1))
        for key in ("true_negative", "false_positive", "false_negative", "true_positive")
    )
    _require(
        matrix_total == len(split_rows["test"]),
        f"{model_name} confusion matrix does not cover the full test population.",
    )
    distribution = test.get("decision_distribution")
    _require(isinstance(distribution, dict), f"{model_name} decision distribution is missing.")
    rate_total = sum(
        _number(distribution[key].get("rate"), f"{model_name} {key} rate")
        for key in ("automatic_match", "manual_review", "reject")
    )
    _require(
        math.isclose(rate_total, 1.0, abs_tol=1e-9),
        f"{model_name} decision rates do not sum to one.",
    )
    strata = test.get("negative_strata")
    _require(isinstance(strata, dict), f"{model_name} negative error analysis is missing.")
    negative_count = int(strata["hard_negative"]["negative_count"]) + int(
        strata["random_negative"]["negative_count"]
    )
    _require(
        negative_count == sum(row.label == 0 for row in split_rows["test"]),
        f"{model_name} hard/random negative strata do not cover all test negatives.",
    )
    risk_coverage = test.get("risk_coverage")
    _require(
        isinstance(risk_coverage, list) and len(risk_coverage) == len(split_rows["test"]),
        f"{model_name} risk-coverage curve does not cover every test row.",
    )
    engineering = model_summary.get("engineering")
    _require(isinstance(engineering, dict), f"{model_name} engineering metrics are missing.")
    _require(
        int(engineering.get("parameter_count", 0)) > 0, f"{model_name} parameter count is missing."
    )
    _require(
        int(engineering.get("checkpoint_size_bytes", 0)) > 0,
        f"{model_name} checkpoint size is missing.",
    )
    _require(
        _number(engineering.get("training_seconds"), f"{model_name} training seconds") > 0,
        f"{model_name} training duration is missing.",
    )
    inference = engineering.get("inference")
    _require(isinstance(inference, dict), f"{model_name} inference metrics are missing.")
    _require(
        _number(inference.get("latency_ms_per_pair"), f"{model_name} latency") > 0,
        f"{model_name} inference latency is missing.",
    )
    _require(
        _number(inference.get("throughput_pairs_per_second"), f"{model_name} throughput") > 0,
        f"{model_name} throughput is missing.",
    )

    if model_name == "distilbert":
        reuse = _read_json(checkpoint_dir / "reuse_verification.json")
        _require(
            reuse.get("train_validation_hashes_match_approved_unseen") is True,
            "DistilBERT unseen train/validation reuse attestation is missing.",
        )
        _require(
            reuse.get("test_data_used_during_training") is False,
            "DistilBERT reuse attestation does not affirm test was unopened.",
        )
        _require(
            reuse.get("original_checkpoint_manifest_present") is False,
            "Expected original DistilBERT manifest absence was not recorded.",
        )
        _require(
            int(reuse.get("original_artifact_id", -1)) == int(configured_model["artifact_id"]),
            "DistilBERT reuse record references the wrong original training artifact.",
        )
    else:
        run_summary = _read_json(checkpoint_dir.parent / "training_run_summary.json")
        _require(
            run_summary.get("test_split_loaded") is False,
            "RoBERTa training run summary does not affirm test was unopened.",
        )
        _require(
            run_summary.get("dataset_provenance") == provenance,
            "RoBERTa training-run provenance differs from its checkpoint provenance sidecar.",
        )
        _require(
            run_summary.get("training_config") == training_config,
            "RoBERTa training-run settings differ from the controlled training settings.",
        )

    return {
        "model_state_sha256": model_summary["model_state_sha256"],
        "checkpoint_manifest_sha256": _sha256(manifest_path),
        "tokenizer_class": model_summary["tokenizer_class"],
        "tokenizer_files_verified": len(tokenizer_hashes),
        "manifest_files_verified": len(actual_files),
        "validation_rows": len(split_rows["validation"]),
        "validation_calibration": "temperature_scaling; validation-only",
        "test_rows": len(split_rows["test"]),
        "strict_local_checkpoint_reload_recorded": True,
        "training_config_match": True,
    }


def _verify_predictions(
    output_dir: Path,
    summary: dict[str, Any],
    test_rows: list[Any],
) -> dict[str, Any]:
    prediction_path = output_dir / "test_pair_predictions.json"
    predictions_file = _read_json(prediction_path)
    rows = predictions_file.get("rows")
    _require(isinstance(rows, list), "test_pair_predictions.json has no rows array.")
    computed_prediction_hash = _sha256(prediction_path)
    original_summary_hash = summary.get("test_pair_predictions_sha256")
    if original_summary_hash is not None:
        _require(
            computed_prediction_hash == original_summary_hash,
            "test_pair_predictions.json SHA-256 differs from comparison_summary.json.",
        )
    _require(
        rows == summary.get("test_pair_predictions"),
        "Embedded and standalone test-pair predictions differ.",
    )
    expected_ids = [row.pair_id for row in test_rows]
    observed_ids = [item.get("pair_id") for item in rows]
    _require(
        len(rows) == len(test_rows),
        "Prediction row count does not equal the approved unseen test population.",
    )
    _require(
        observed_ids == expected_ids,
        "Prediction pair IDs/order do not exactly match the approved unseen test population.",
    )
    _require(len(set(observed_ids)) == len(observed_ids), "Prediction pair IDs contain duplicates.")
    for index, (item, example) in enumerate(zip(rows, test_rows, strict=True)):
        _require(
            item.get("label") == example.label, f"Prediction label mismatch at test row {index}."
        )
        _require(
            item.get("is_hard_negative") == example.is_hard_negative,
            f"Hard-negative flag mismatch at test row {index}.",
        )
        for key in ("distilbert_probability", "roberta_probability"):
            probability = _number(item.get(key), f"row {index} {key}")
            _require(0.0 <= probability <= 1.0, f"Invalid {key} at test row {index}.")
    return {
        "rows": len(rows),
        "unique_pair_ids": len(set(observed_ids)),
        "pair_ids_and_order_match_approved_unseen_test": True,
        "labels_and_hard_negative_flags_match_source": True,
        "both_model_probabilities_present_and_finite": True,
        "test_pair_predictions_sha256": computed_prediction_hash,
        "test_pair_predictions_sha256_recorded_in_original_summary": original_summary_hash
        is not None,
    }


def _build_inspection_report(
    experiment_run_id: str,
    artifact_id: int,
    artifact_size_bytes: int,
    source_commit: str,
    config_sha256: str,
    data_audit: dict[str, Any],
    prediction_audit: dict[str, Any],
    model_audits: dict[str, dict[str, Any]],
    summary_sha256: str,
) -> str:
    lines = [
        "# Transformer comparison artifact inspection",
        "",
        "**Disposition:** verified for report-only recovery; no model training or held-out test scoring was rerun.",
        "",
        "## Artifact and workflow",
        "",
        f"- Experiment workflow run: {experiment_run_id} (the run's final job conclusion was failure during report rendering).",
        f"- Uploaded artifact ID: {artifact_id}.",
        f"- GitHub-reported artifact size: {artifact_size_bytes:,} bytes.",
        f"- Experiment source commit recorded in comparison_summary.json: {source_commit}.",
        f"- Comparison summary SHA-256: {summary_sha256}.",
        f"- Comparison configuration SHA-256: {config_sha256}.",
        f"- Config SHA-256 present in original summary: {data_audit['comparison_config_sha256_recorded_in_original_summary']}.",
        f"- Config Git blob at experiment source commit: {data_audit['config_git_blob_sha1_at_source_commit']}.",
        f"- Config Git blob at recovery checkout: {data_audit['config_git_blob_sha1_at_recovery_checkout']}.",
        f"- Pair-prediction SHA-256 present in original summary: {prediction_audit['test_pair_predictions_sha256_recorded_in_original_summary']}.",
        "- The model-training and test-evaluation script wrote comparison_summary.json and test_pair_predictions.json before entering the report-rendering block. The original exception was caused by calling torch.__version as a function.",
        "",
        "## Dataset and population verification",
        "",
        f"- Official archive SHA-256: {data_audit['archive_sha256']}.",
        f"- Archive size: {data_audit['archive_size_bytes']:,} bytes; ZIP CRC: passed.",
        f"- Train/validation/test hashes: {data_audit['partition_sha256']['train']} / {data_audit['partition_sha256']['validation']} / {data_audit['partition_sha256']['test']}.",
        f"- Rows: {data_audit['observed_counts']['train']:,} train, {data_audit['observed_counts']['validation']:,} validation, {data_audit['observed_counts']['test']:,} unseen test.",
        f"- Test labels: {data_audit['observed_counts']['test_positive']:,} positive, {data_audit['observed_counts']['test_negative']:,} negative.",
        "- The canonical split validator passed for train, validation and unseen test.",
        "",
        "## Held-out prediction verification",
        "",
        f"- Prediction rows: {prediction_audit['rows']:,}; unique pair IDs: {prediction_audit['unique_pair_ids']:,}.",
        f"- Pair IDs and row order exactly match the approved unseen test file: {prediction_audit['pair_ids_and_order_match_approved_unseen_test']}.",
        f"- Labels and hard-negative flags match the source test file: {prediction_audit['labels_and_hard_negative_flags_match_source']}.",
        f"- Both model probabilities are present, finite and in [0, 1]: {prediction_audit['both_model_probabilities_present_and_finite']}.",
        f"- Prediction file SHA-256: {prediction_audit['test_pair_predictions_sha256']}.",
        "",
        "## Checkpoint and calibration verification",
        "",
    ]
    for name, audit in model_audits.items():
        lines.extend(
            [
                f"### {name}",
                "",
                f"- Model-state SHA-256: {audit['model_state_sha256']}.",
                f"- Checkpoint-manifest SHA-256: {audit['checkpoint_manifest_sha256']}.",
                f"- Tokenizer class: {audit['tokenizer_class']}; tokenizer files verified: {audit['tokenizer_files_verified']}.",
                f"- Manifest file hashes verified: {audit['manifest_files_verified']}.",
                f"- Calibration: {audit['validation_calibration']}; validation rows: {audit['validation_rows']:,}.",
                f"- Test rows covered by confusion matrix and risk-coverage evidence: {audit['test_rows']:,}.",
                f"- Strict local checkpoint reload recorded: {audit['strict_local_checkpoint_reload_recorded']}.",
                "",
            ]
        )
    lines.extend(
        [
            "## Failure classification and recovery boundary",
            "",
            "- The original comparison run is still recorded as a failed Actions run. This audit does not rewrite its workflow conclusion.",
            "- The failure occurred during Markdown report generation after summary and pair-prediction JSON writes; the artifact contents were then inspected rather than assumed valid.",
            "- The recovery path verifies data provenance, test-pair alignment, validation-only calibration and threshold sidecars, checkpoint manifests, model weights, tokenizer hashes and stored metric consistency. It renders Markdown from the verified summary.",
            "- No model training, model loading, calibration fitting, threshold selection or held-out test scoring is performed by the recovery script.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=Path("docs/TRANSFORMER_MODEL_COMPARISON.md"))
    parser.add_argument(
        "--inspection-report", type=Path, default=Path("docs/TRANSFORMER_ARTIFACT_INSPECTION.md")
    )
    parser.add_argument(
        "--reproducibility-doc", type=Path, default=Path("docs/TRANSFORMER_REPRODUCIBILITY.md")
    )
    parser.add_argument("--expected-run-id", type=int, default=48152872502)
    parser.add_argument(
        "--expected-source-commit", default="8d8a50f08329b6eee7532ba25ebd20f076ea34a1"
    )
    parser.add_argument("--artifact-id", type=int, default=16218372871)
    parser.add_argument("--artifact-size-bytes", type=int, default=774446202)
    args = parser.parse_args()

    config = _read_json(args.config)
    summary_path = _find_unique(args.artifact_root, "comparison_summary.json")
    output_dir = summary_path.parent
    summary = _read_json(summary_path)
    _require(
        summary.get("status") == "completed", "Stored comparison summary is not marked completed."
    )
    workflow = summary.get("workflow")
    _require(isinstance(workflow, dict), "Comparison summary is missing workflow provenance.")
    experiment_run_id = int(workflow.get("run_id", -1))
    _require(
        experiment_run_id == args.expected_run_id,
        "Artifact comparison run ID differs from the expected run.",
    )
    source_commit = str(workflow.get("source_commit", ""))
    _require(
        source_commit == args.expected_source_commit,
        "Artifact source commit differs from the expected experiment commit.",
    )
    _require(len(source_commit) == 40, "Artifact source commit is not a full Git SHA.")
    config_sha256 = _sha256(args.config)
    source_config_blob_sha = _git_blob_id(source_commit, args.config)
    current_config_blob_sha = _git_blob_id("HEAD", args.config)
    original_config_hash = summary.get("comparison_config_sha256")
    if original_config_hash is not None:
        _require(
            config_sha256 == original_config_hash,
            "Comparison configuration SHA-256 differs from the value recorded in the run summary.",
        )
    else:
        _require(
            source_config_blob_sha == current_config_blob_sha,
            "Original run did not record a config SHA-256 and its source-commit config blob differs from the recovery checkout.",
        )
    data_config_hash_recorded = original_config_hash is not None
    _require(
        config["dataset"]["evaluation"] == "unseen"
        and config["dataset"]["task"] == "pairwise"
        and int(config["dataset"]["corner_case_percent"]) == 80
        and config["dataset"]["development_size"] == "small",
        "Only the approved 80pair-small-unseen population is allowed.",
    )

    split_rows, data_audit = _verify_archive_and_splits(config, args.archive, args.data_dir)
    expected_hashes = {
        split: config["dataset"]["partitions"][split]["sha256"]
        for split in ("train", "validation", "test")
    }
    expected_benchmark = {
        "task": "pairwise",
        "corner_case_percent": 80,
        "development_size": "small",
        "evaluation": "unseen",
    }
    _require(
        summary.get("dataset", {}).get("configuration") == expected_benchmark,
        "Stored comparison summary benchmark configuration is not the approved unseen configuration.",
    )
    _require(
        summary.get("dataset", {}).get("partitions") == expected_hashes,
        "Stored comparison summary partition hashes differ from the approved config.",
    )
    _require(
        summary.get("dataset", {}).get("archive", {}).get("sha256") == data_audit["archive_sha256"],
        "Stored comparison summary archive hash differs from the verified official archive.",
    )
    _require(
        summary.get("dataset", {}).get("observed_counts") == data_audit["observed_counts"],
        "Stored comparison summary row/label counts differ from the verified source data.",
    )

    data_audit["comparison_config_sha256_recorded_in_original_summary"] = data_config_hash_recorded
    data_audit["config_git_blob_sha1_at_source_commit"] = source_config_blob_sha
    data_audit["config_git_blob_sha1_at_recovery_checkout"] = current_config_blob_sha
    prediction_audit = _verify_predictions(output_dir, summary, split_rows["test"])
    summary["comparison_config_sha256"] = config_sha256
    summary["test_pair_predictions_sha256"] = prediction_audit["test_pair_predictions_sha256"]
    summary["recovery_metadata"] = {
        "comparison_config_sha256_recorded_in_original_summary": data_config_hash_recorded,
        "comparison_config_sha256_reconstructed_from_identical_source_commit_blob": not data_config_hash_recorded,
        "test_pair_predictions_sha256_recorded_in_original_summary": prediction_audit[
            "test_pair_predictions_sha256_recorded_in_original_summary"
        ],
        "test_pair_predictions_sha256_reconstructed_from_artifact_bytes": not prediction_audit[
            "test_pair_predictions_sha256_recorded_in_original_summary"
        ],
        "config_git_blob_sha1_at_source_commit": source_config_blob_sha,
        "config_git_blob_sha1_at_recovery_checkout": current_config_blob_sha,
    }
    model_summaries = summary.get("models")
    _require(
        isinstance(model_summaries, dict) and set(model_summaries) == {"distilbert", "roberta"},
        "Comparison summary must contain exactly DistilBERT and RoBERTa.",
    )
    checkpoint_dirs = {
        "distilbert": output_dir / "distilbert_cross_encoder",
        "roberta": output_dir / "roberta_cross_encoder" / "pairwise_scorer",
    }
    model_audits: dict[str, dict[str, Any]] = {}
    for model_name in ("distilbert", "roberta"):
        checkpoint_dir = checkpoint_dirs[model_name]
        _require(
            checkpoint_dir.is_dir(), f"Artifact is missing the {model_name} checkpoint directory."
        )
        model_summary = model_summaries[model_name]
        model_audits[model_name] = _verify_checkpoint(
            checkpoint_dir,
            model_name,
            model_summary,
            config["models"][model_name],
            config["training"],
            expected_benchmark,
            expected_hashes,
            split_rows,
        )

    bootstrap = summary.get("paired_bootstrap")
    _require(isinstance(bootstrap, dict), "Paired bootstrap evidence is missing.")
    _require(
        int(bootstrap.get("valid_repetitions", 0)) == int(config["bootstrap"]["repetitions"]),
        "Paired bootstrap valid repetition count differs from the approved configuration.",
    )
    _require(
        int(bootstrap.get("seed", -1)) == int(config["bootstrap"]["seed"]),
        "Paired bootstrap seed differs from the approved configuration.",
    )
    environment = summary.get("environment")
    _require(isinstance(environment, dict), "Runtime versions are missing from comparison summary.")
    for key in ("python_version", "torch_version", "transformers_version", "numpy_version"):
        _require(
            isinstance(environment.get(key), str) and bool(environment[key]),
            f"Runtime field {key} is missing.",
        )

    report_text = render_comparison_report(summary, config)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report_text, encoding="utf-8")

    inspection_text = _build_inspection_report(
        str(experiment_run_id),
        args.artifact_id,
        args.artifact_size_bytes,
        source_commit,
        config_sha256,
        data_audit,
        prediction_audit,
        model_audits,
        _sha256(summary_path),
    )
    args.inspection_report.parent.mkdir(parents=True, exist_ok=True)
    args.inspection_report.write_text(inspection_text, encoding="utf-8")

    marker = "## Recovered comparison artifact audit"
    repro_text = args.reproducibility_doc.read_text(encoding="utf-8")
    status_line = (
        "**Status:** historical DistilBERT checkpoint reuse and the controlled 80pair-small-unseen "
        "DistilBERT-versus-RoBERTa comparison artifact have been verified. The original Actions run "
        "failed only during report rendering; the report was recovered from stored evidence without "
        "retraining or held-out test rescoring."
    )
    first_line_end = repro_text.find("\n")
    if repro_text.startswith("**Status:**"):
        repro_text = status_line + repro_text[first_line_end:]
    if marker not in repro_text:
        repro_text += (
            "\n\n"
            + marker
            + "\n\n"
            + f"- Experiment workflow run: {experiment_run_id}; original job conclusion: failure in report rendering.\n"
            + f"- Uploaded artifact: {args.artifact_id} ({args.artifact_size_bytes:,} bytes).\n"
            + f"- Exact experiment source commit: {source_commit}.\n"
            + f"- Config SHA-256: {config_sha256}.\n"
            + f"- Config SHA was present in original summary: {data_audit['comparison_config_sha256_recorded_in_original_summary']}.\n"
            + f"- Config Git blob at source/current commit: {source_config_blob_sha} / {current_config_blob_sha}.\n"
            + f"- Stored comparison summary SHA-256: {_sha256(summary_path)}.\n"
            + f"- Pair-prediction SHA-256: {prediction_audit['test_pair_predictions_sha256']} (original summary field present: {prediction_audit['test_pair_predictions_sha256_recorded_in_original_summary']}).\n"
            + "- Independent checks: official archive and partition hashes; unseen split validation; exact 4,500-row pair-ID/label/flag alignment; both model weight/tokenizer/checkpoint-manifest hashes; validation-only calibrators and decision policies; paired bootstrap configuration; complete test metrics and engineering measurements.\n"
            + "- Recovery action: report-only. No training, model loading, calibration, threshold fitting or test scoring was rerun.\n"
        )
    args.reproducibility_doc.write_text(repro_text, encoding="utf-8")

    audit = {
        "status": "verified",
        "recovery_mode": "report_only_no_training_no_test_scoring",
        "experiment_run_id": experiment_run_id,
        "artifact_id": args.artifact_id,
        "artifact_size_bytes": args.artifact_size_bytes,
        "source_commit": source_commit,
        "comparison_config_sha256": config_sha256,
        "comparison_config_sha256_recorded_in_original_summary": data_audit[
            "comparison_config_sha256_recorded_in_original_summary"
        ],
        "comparison_summary_sha256": _sha256(summary_path),
        "data": data_audit,
        "predictions": prediction_audit,
        "models": model_audits,
        "paired_bootstrap": {
            "valid_repetitions": bootstrap["valid_repetitions"],
            "seed": bootstrap["seed"],
            "scope": "paired test-row sampling uncertainty only",
        },
        "runtime": {
            key: environment[key]
            for key in ("python_version", "torch_version", "transformers_version", "numpy_version")
        },
        "report_sha256": _sha256(args.report),
        "inspection_report_sha256": _sha256(args.inspection_report),
    }
    evidence_path = Path("docs/TRANSFORMER_ARTIFACT_INSPECTION.json")
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
