"""Integrity checks and aggregation for independently executed unseen cells."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from product_resolution.classical.exact import RULE_NAMES
from product_resolution.classical.runner import (
    METRIC_DEFINITIONS,
    SEEDS,
    _render_comparison_report,
    _source_metadata,
    _variant_name,
    _validate_split,
    run_variant,
    select_benchmark_configs,
)
from product_resolution.schema import BenchmarkConfig
from product_resolution.validation import raise_for_errors, validate_splits

EXPECTED_MODELS = {
    "word_tfidf",
    "character_tfidf",
    "magellan_random_forest",
    "xgboost",
}
EXPECTED_ARCHIVES = {
    "20pair": "7d23e706ed56d5e4ae53088251240725492a3b1e7425e3cee379c0edb1044d25",
    "50pair": "57fca0c66bd1d7a09298dfb5df4ed6428251487517e9cfbce209aad99388359d",
    "80pair": "b2044939cee5ea6f12148a2f3551508de3cb77660dfc91767c44daaf9d8a9c4a",
}


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _json_file_matches(path: Path, expected: Any) -> bool:
    try:
        return json.loads(path.read_text(encoding="utf-8")) == expected
    except (OSError, json.JSONDecodeError):
        return False


def _prediction_file_count(path: Path) -> int | None:
    try:
        with path.open("r", encoding="utf-8") as stream:
            return sum(1 for line in stream if line.strip())
    except OSError:
        return None


def _metric_errors(metrics: Any, context: str) -> list[str]:
    errors: list[str] = []
    if not isinstance(metrics, dict):
        return [f"{context}: metrics are not an object"]
    required = {
        "n_examples",
        "positive_support",
        "negative_support",
        "predicted_positive",
        "predicted_negative",
        "precision_denominator_tp_plus_fp",
        "recall_denominator_tp_plus_fn",
        "false_positive_rate_denominator_fp_plus_tn",
        "false_negative_rate_denominator_fn_plus_tp",
        "confusion_matrix",
    }
    missing = sorted(required - set(metrics))
    if missing:
        return [f"{context}: missing metric fields {missing}"]
    matrix = metrics["confusion_matrix"]
    if not isinstance(matrix, dict) or not {"tn", "fp", "fn", "tp"}.issubset(matrix):
        return [f"{context}: invalid confusion matrix"]
    try:
        n = int(metrics["n_examples"])
        positive = int(metrics["positive_support"])
        negative = int(metrics["negative_support"])
        predicted_positive = int(metrics["predicted_positive"])
        predicted_negative = int(metrics["predicted_negative"])
        tn, fp, fn, tp = (int(matrix[key]) for key in ("tn", "fp", "fn", "tp"))
        denominators = {
            "precision_denominator_tp_plus_fp": tp + fp,
            "recall_denominator_tp_plus_fn": tp + fn,
            "false_positive_rate_denominator_fp_plus_tn": fp + tn,
            "false_negative_rate_denominator_fn_plus_tp": fn + tp,
        }
    except (TypeError, ValueError, KeyError):
        return [f"{context}: non-integer supports, counts, or denominators"]
    if n <= 0 or positive + negative != n:
        errors.append(f"{context}: test supports do not sum to n_examples")
    if predicted_positive + predicted_negative != n:
        errors.append(f"{context}: predicted supports do not sum to n_examples")
    if tn + fp + fn + tp != n:
        errors.append(f"{context}: confusion matrix does not sum to n_examples")
    for name, expected in denominators.items():
        try:
            observed = int(metrics[name])
        except (TypeError, ValueError):
            errors.append(f"{context}: {name} is not an integer")
            continue
        if observed != expected:
            errors.append(f"{context}: {name} does not match confusion counts")
    if positive != tp + fn:
        errors.append(f"{context}: positive support does not match TP + FN")
    if negative != tn + fp:
        errors.append(f"{context}: negative support does not match TN + FP")
    for key in (
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "roc_auc",
        "false_positive_rate",
        "false_negative_rate",
    ):
        value = metrics.get(key)
        if value is not None and (not isinstance(value, int | float) or not math.isfinite(value)):
            errors.append(f"{context}: {key} is not finite or null")
    if metrics.get("pr_auc_definition") != "average_precision_score":
        errors.append(f"{context}: PR-AUC is not identified as average precision")
    return errors


def validate_variant_result(
    result: dict[str, Any], expected_variant: str | None = None
) -> list[str]:
    """Validate a complete cell's scope, provenance, seeds, models and metric support."""
    errors: list[str] = []
    if result.get("status") != "complete":
        errors.append("variant result status is not complete")
    if not isinstance(result.get("run_signature"), str) or len(result["run_signature"]) != 64:
        errors.append("variant run signature is missing or malformed")
    benchmark = result.get("benchmark", {})
    if not isinstance(benchmark, dict):
        errors.append("benchmark configuration is missing")
        benchmark = {}
    try:
        variant = (
            f"{benchmark['corner_case_percent']}_{benchmark['development_size']}_"
            f"{benchmark['evaluation']}"
        )
    except KeyError:
        variant = ""
        errors.append("benchmark configuration is incomplete")
    if expected_variant is not None and variant != expected_variant:
        errors.append(f"benchmark configuration identifies {variant!r}, not {expected_variant!r}")
    if benchmark.get("evaluation") != "unseen":
        errors.append("only unseen evaluation cells are eligible")
    if result.get("seeds") != list(SEEDS):
        errors.append(f"cell seeds must be exactly {list(SEEDS)}")

    implementation = result.get("implementation", {})
    source_hashes = implementation.get("source_file_sha256", {})
    if not isinstance(source_hashes, dict) or not source_hashes:
        errors.append("implementation source-file provenance is missing")
    elif any(
        not isinstance(digest, str) or len(digest) != 64
        for digest in source_hashes.values()
    ):
        errors.append("implementation source-file provenance contains invalid SHA-256 values")
    if not implementation.get("package_versions"):
        errors.append("implementation dependency versions are missing")

    policy = result.get("model_config", {}).get("feature_policy", {})
    if policy.get("allowed_identity_fields") != ["brand", "title", "description"]:
        errors.append("primary feature policy is not limited to brand/title/description")

    provenance = result.get("dataset_provenance", {})
    archive = provenance.get("archive", {})
    archive_name = str(archive.get("name", ""))
    if archive_name not in EXPECTED_ARCHIVES:
        errors.append(f"unrecognised source archive {archive_name!r}")
    elif archive.get("sha256") != EXPECTED_ARCHIVES[archive_name]:
        errors.append(f"{archive_name} archive hash differs from the approved source hash")

    partitions = provenance.get("partitions", {})
    split_sources = provenance.get("splits", {})
    for split_name in ("train", "validation", "test"):
        partition = partitions.get(split_name, {})
        observed = split_sources.get(split_name, {})
        if not partition.get("sha256") or partition.get("sha256") not in observed.get(
            "source_sha256", []
        ):
            errors.append(f"{split_name} partition hash is missing or inconsistent")
        if not partition.get("path") or partition.get("path") not in observed.get(
            "source_files", []
        ):
            errors.append(f"{split_name} partition path is missing or inconsistent")
        try:
            partition_rows = int(partition.get("rows", -1))
            observed_rows = int(observed.get("rows", -2))
        except (TypeError, ValueError):
            errors.append(f"{split_name} partition row count is invalid")
        else:
            if partition_rows != observed_rows:
                errors.append(f"{split_name} partition row count is inconsistent")

    exact = result.get("exact_match", {})
    if set(exact) != set(RULE_NAMES):
        errors.append(f"exact-match rules differ from the required set {list(RULE_NAMES)}")
    for rule, entry in exact.items():
        errors.extend(_metric_errors(entry.get("test"), f"exact:{rule} test"))
        errors.extend(_metric_errors(entry.get("validation"), f"exact:{rule} validation"))
        if not isinstance(entry.get("error_examples"), list):
            errors.append(f"exact:{rule} is missing actual error examples")
        if not isinstance(entry.get("representative_errors_for_manual_review"), dict):
            errors.append(f"exact:{rule} is missing bounded representative errors")
        diagnostics = entry.get("negative_diagnostics", {})
        if not {"hard_negative", "random_negative"}.issubset(diagnostics):
            errors.append(f"exact:{rule} is missing hard/random-negative diagnostics")
        if not isinstance(entry.get("timing"), dict):
            errors.append(f"exact:{rule} inference timing is missing")

    models = result.get("models", {})
    if set(models) != EXPECTED_MODELS:
        errors.append(f"learned model set differs from {sorted(EXPECTED_MODELS)}")
    for model_name in sorted(EXPECTED_MODELS & set(models)):
        runs = models[model_name].get("runs", [])
        if [run.get("seed") for run in runs] != list(SEEDS):
            errors.append(f"{model_name} must have exactly one run per required seed")
        for run in runs:
            seed = run.get("seed", "unknown")
            context = f"{model_name} seed {seed}"
            errors.extend(_metric_errors(run.get("test"), f"{context} test"))
            errors.extend(_metric_errors(run.get("validation"), f"{context} validation"))
            if not isinstance(run.get("error_examples"), list):
                errors.append(f"{context}: actual held-out error examples are missing")
            if not isinstance(run.get("representative_errors_for_manual_review"), dict):
                errors.append(f"{context}: representative review examples are missing")
            feature_mode = run.get("feature_mode")
            if model_name == "word_tfidf" and feature_mode != "word":
                errors.append(f"{context}: word-only TF-IDF mode is not identified")
            if model_name == "character_tfidf" and feature_mode != "character":
                errors.append(f"{context}: character-only TF-IDF mode is not identified")
            diagnostics = run.get("negative_diagnostics", {})
            if not {"hard_negative", "random_negative"}.issubset(diagnostics):
                errors.append(f"{context}: hard/random-negative diagnostics are incomplete")
            timing = run.get("timing", {})
            for timing_key in (
                "fit_seconds_including_validation_selection",
                "test_inference_seconds",
                "test_milliseconds_per_pair",
                "test_pairs_per_second",
            ):
                value = timing.get(timing_key)
                if not isinstance(value, int | float) or not math.isfinite(value) or value < 0:
                    errors.append(f"{context}: invalid {timing_key}")
    return errors


def _required_cell_outputs(cell_dir: Path, result: dict[str, Any]) -> list[str]:
    """Require each model/rule's full prediction, metric and review evidence."""
    missing: list[str] = []
    exact_results = result.get("exact_match", {})
    for rule in RULE_NAMES:
        rule_dir = cell_dir / "exact_match" / rule
        exact_entry = exact_results.get(rule, {})
        for filename, expected in (
            ("metrics.json", exact_entry.get("test")),
            ("validation_metrics.json", exact_entry.get("validation")),
            ("error_examples.json", exact_entry.get("error_examples")),
            (
                "representative_errors_for_manual_review.json",
                exact_entry.get("representative_errors_for_manual_review"),
            ),
            ("negative_diagnostics.json", exact_entry.get("negative_diagnostics")),
            ("timing.json", exact_entry.get("timing")),
        ):
            if not _json_file_matches(rule_dir / filename, expected):
                missing.append(str(rule_dir / filename) + " (content mismatch)")
        required = (
            "predictions.jsonl",
            "metrics.json",
            "validation_metrics.json",
            "error_examples.json",
            "representative_errors_for_manual_review.json",
            "negative_diagnostics.json",
            "timing.json",
            "precision_recall_curve.json",
            "precision_recall_curve.png",
            "confusion_matrix.json",
            "confusion_matrix.png",
        )
        missing.extend(
            str(rule_dir / filename)
            for filename in required
            if not (rule_dir / filename).is_file()
        )

    for model_name in EXPECTED_MODELS:
        model_runs = result.get("models", {}).get(model_name, {}).get("runs", [])
        for run in model_runs:
            seed = run.get("seed", "unknown")
            model_dir = cell_dir / model_name / f"seed_{seed}"
            for filename, expected in (
                ("metrics.json", run.get("test")),
                ("validation_metrics.json", run.get("validation")),
                ("error_examples.json", run.get("error_examples")),
                (
                    "representative_errors_for_manual_review.json",
                    run.get("representative_errors_for_manual_review"),
                ),
                ("negative_diagnostics.json", run.get("negative_diagnostics")),
                ("timing.json", run.get("timing")),
            ):
                if not _json_file_matches(model_dir / filename, expected):
                    missing.append(str(model_dir / filename) + " (content mismatch)")
            expected_rows = run.get("test", {}).get("n_examples")
            prediction_rows = _prediction_file_count(model_dir / "predictions.jsonl")
            if prediction_rows != expected_rows:
                missing.append(
                    str(model_dir / "predictions.jsonl") + " (row count mismatch)"
                )
            required = (
                "model.joblib",
                "predictions.jsonl",
                "metrics.json",
                "validation_metrics.json",
                "error_examples.json",
                "representative_errors_for_manual_review.json",
                "negative_diagnostics.json",
                "timing.json",
                "model_config.json",
                "precision_recall_curve.json",
                "precision_recall_curve.png",
                "confusion_matrix.json",
                "confusion_matrix.png",
            )
            missing.extend(
                str(model_dir / filename)
                for filename in required
                if not (model_dir / filename).is_file()
            )
            if run.get("feature_importance") and not (
                model_dir / "feature_importance.json"
            ).is_file():
                missing.append(str(model_dir / "feature_importance.json"))
    return missing


def write_cell_manifest(cell_dir: Path) -> dict[str, Any]:
    """Hash every cell output after its completed result has been atomically written."""
    result_path = cell_dir / "variant_results.json"
    if not result_path.is_file():
        raise FileNotFoundError(f"Missing completed cell result: {result_path}")
    result = _read_json(result_path)
    errors = validate_variant_result(result)
    if errors:
        raise ValueError("Refusing to seal invalid cell output: " + "; ".join(errors[:8]))
    missing_outputs = _required_cell_outputs(cell_dir, result)
    if missing_outputs:
        raise ValueError(
            "Refusing to seal cell with missing or mismatched artifacts: "
            + "; ".join(missing_outputs[:8])
        )

    files: dict[str, dict[str, Any]] = {}
    for path in sorted(cell_dir.rglob("*")):
        if not path.is_file() or path.name == "cell_manifest.json" or path.name.endswith(".tmp"):
            continue
        relative = path.relative_to(cell_dir).as_posix()
        files[relative] = {"size_bytes": path.stat().st_size, "sha256": _file_sha256(path)}
    if "variant_results.json" not in files or "variant_progress.json" not in files:
        raise ValueError("Cell evidence is missing variant result or progress state")

    payload = {
        "schema_version": 1,
        "status": "complete",
        "variant": _variant_name_from_result(result),
        "run_signature": result["run_signature"],
        "seeds": result["seeds"],
        "model_names": sorted(result["models"]),
        "exact_rules": sorted(result["exact_match"]),
        "artifact_count": len(files),
        "artifact_files": files,
    }
    payload["artifact_signature"] = _canonical_sha256(payload)
    temporary = cell_dir / "cell_manifest.json.tmp"
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(cell_dir / "cell_manifest.json")
    return payload


def _variant_name_from_result(result: dict[str, Any]) -> str:
    benchmark = result.get("benchmark", {})
    if not isinstance(benchmark, dict):
        return ""
    try:
        return (
            f"{benchmark['corner_case_percent']}_{benchmark['development_size']}_"
            f"{benchmark['evaluation']}"
        )
    except KeyError:
        return ""


def verify_cell_directory(
    cell_dir: Path, expected_variant: str | None = None
) -> tuple[bool, list[str], dict[str, Any] | None]:
    """Verify a cell manifest, every retained file hash, and its model/test contract."""
    errors: list[str] = []
    manifest_path = cell_dir / "cell_manifest.json"
    result_path = cell_dir / "variant_results.json"
    if not manifest_path.is_file() or not result_path.is_file():
        return False, ["cell manifest or variant result is missing"], None
    try:
        manifest = _read_json(manifest_path)
        result = _read_json(result_path)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        return False, [f"cell JSON cannot be read: {error}"], None
    if manifest.get("schema_version") != 1 or manifest.get("status") != "complete":
        errors.append(
            "cell manifest schema/status is not complete"
        )
    expected_signature = manifest.get("artifact_signature")
    signature_payload = {
        key: value
        for key, value in manifest.items()
        if key != "artifact_signature"
    }
    if expected_signature != _canonical_sha256(signature_payload):
        errors.append(
            "cell manifest signature is invalid"
        )
    if result.get("run_signature") != manifest.get("run_signature"):
        errors.append("cell and variant run signatures differ")
    if manifest.get("variant") != _variant_name_from_result(result):
        errors.append("cell manifest variant differs from its result configuration")
    if expected_variant is not None and manifest.get("variant") != expected_variant:
        errors.append(f"unexpected cell variant {manifest.get('variant')!r}")

    file_records = manifest.get("artifact_files", {})
    if not isinstance(file_records, dict):
        errors.append("artifact_files is not a file manifest")
        file_records = {}
    for relative, record in file_records.items():
        path = cell_dir / relative
        if not path.is_file():
            errors.append(f"retained artifact is missing: {relative}")
            continue
        if path.stat().st_size != int(record.get("size_bytes", -1)):
            errors.append(f"retained artifact size changed: {relative}")
        elif _file_sha256(path) != record.get("sha256"):
            errors.append(f"retained artifact hash changed: {relative}")
    actual_files = {
        path.relative_to(cell_dir).as_posix()
        for path in cell_dir.rglob("*")
        if path.is_file()
        and path.name != "cell_manifest.json"
        and not path.name.endswith(".tmp")
    }
    recorded_files = set(file_records)
    if actual_files != recorded_files:
        errors.append(
            "retained file set differs from the signed cell manifest "
            f"(unrecorded={sorted(actual_files - recorded_files)[:5]}, "
            f"missing={sorted(recorded_files - actual_files)[:5]})"
        )
    if "variant_results.json" not in file_records:
        errors.append("variant result is not covered by artifact hash manifest")
    if "variant_progress.json" not in file_records:
        errors.append("variant progress is not covered by artifact hash manifest")
    if manifest.get("artifact_count") != len(file_records):
        errors.append("cell manifest artifact count is inconsistent")
    result_errors = validate_variant_result(result, expected_variant)
    errors.extend(result_errors)
    if not result_errors:
        errors.extend(_required_cell_outputs(cell_dir, result))
    return not errors, errors, result if not errors else None


def run_benchmark_cell(
    config: BenchmarkConfig,
    load_split: Any,
    output_root: Path,
    model_config: dict[str, Any],
    archive_evidence: dict[str, Any],
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run or reuse one independently verifiable unseen cell."""
    if config.evaluation != "unseen":
        raise ValueError("Only unseen configurations are eligible for cell execution")
    variant = _variant_name(config)
    if variant not in archive_evidence:
        raise ValueError(f"Missing verified archive/partition provenance for {variant}")

    train = load_split(config, "train")
    validation = load_split(config, "validation")
    test = load_split(config, "test")
    for split_name, rows in (
        ("train", train),
        ("validation", validation),
        ("test", test),
    ):
        _validate_split(rows, config, split_name)
    raise_for_errors(validate_splits(train, validation, test, "unseen"))

    observed = _source_metadata(train, validation, test)
    partitions = archive_evidence[variant].get("partitions", {})
    for split_name in ("train", "validation", "test"):
        expected = partitions.get(split_name, {})
        current = observed[split_name]
        if (
            expected.get("sha256") not in current["source_sha256"]
            or expected.get("path") not in current["source_files"]
            or expected.get("rows") != current["rows"]
        ):
            raise ValueError(
                f"Loaded {split_name} partition provenance disagrees with approved "
                f"archive/extraction evidence for {variant}"
            )

    cell_dir = output_root / variant
    force_overwrite = overwrite
    if cell_dir.exists() and not force_overwrite:
        valid_cell, _, _ = verify_cell_directory(cell_dir, variant)
        if (cell_dir / "cell_manifest.json").is_file() and not valid_cell:
            force_overwrite = True

    try:
        result = run_variant(
            config,
            train,
            validation,
            test,
            output_root,
            SEEDS,
            model_config,
            overwrite=force_overwrite,
            archive_provenance=archive_evidence[variant],
        )
    except FileExistsError:
        # A restored cache may be stale or incomplete. run_variant has already
        # rejected reuse; rebuilding this one cell is safer than weakening its
        # signature or artifact-presence checks. Other verified cells are untouched.
        result = run_variant(
            config,
            train,
            validation,
            test,
            output_root,
            SEEDS,
            model_config,
            overwrite=True,
            archive_provenance=archive_evidence[variant],
        )

    write_cell_manifest(cell_dir)
    return result


def aggregate_shards(
    shard_root: Path,
    output_root: Path,
    model_config: dict[str, Any],
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Aggregate only provenance-valid cells; always account for all nine expected cells."""
    configs = select_benchmark_configs(model_config, ("unseen",))
    expected_variants = [_variant_name(config) for config in configs]
    output_root.mkdir(parents=True, exist_ok=True)
    completed: dict[str, dict[str, Any]] = {}
    cell_signatures: dict[str, str] = {}
    invalid: dict[str, list[str]] = {}
    seen: set[str] = set()

    for manifest_path in sorted(shard_root.glob("*/cell_manifest.json")):
        cell_dir = manifest_path.parent
        try:
            manifest = _read_json(manifest_path)
            variant = str(manifest.get("variant", cell_dir.name))
        except (OSError, json.JSONDecodeError, ValueError):
            invalid[cell_dir.name] = ["cell manifest cannot be read"]
            continue
        if variant not in expected_variants:
            invalid[variant] = ["cell is outside the nine approved unseen configurations"]
            continue
        if variant in seen:
            invalid[variant] = ["duplicate cell artifact; aggregation refuses ambiguity"]
            completed.pop(variant, None)
            cell_signatures.pop(variant, None)
            continue
        seen.add(variant)
        valid, errors, result = verify_cell_directory(cell_dir, variant)
        if not valid or result is None:
            invalid[variant] = errors
            continue
        completed[variant] = result
        cell_signatures[variant] = str(result["run_signature"])

    missing = sorted(set(expected_variants) - set(completed))
    matrix_signature = _canonical_sha256(
        {
            "scope": "nine_unseen_only",
            "expected_variants": expected_variants,
            "seeds": list(SEEDS),
            "cell_run_signatures": cell_signatures,
            "model_config": model_config,
        }
    )
    is_complete = len(completed) == 9 and not missing and not invalid
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "status": "complete" if is_complete else "incomplete",
        "run_signature": matrix_signature,
        "run_scope": "evaluation_mode_subset",
        "evaluation_modes": ["unseen"],
        "expected_variant_count": 9,
        "completed_variant_count": len(completed),
        "completed_variants": sorted(completed),
        "missing_variants": missing,
        "invalid_variants": invalid,
        "full_matrix_expected_variant_count": 27,
        "full_matrix_complete": False,
        "blocked_variants": [
            f"{corner}_{size}_{mode}"
            for corner in (20, 50, 80)
            for size in ("small", "medium", "large")
            for mode in ("seen", "half-seen")
        ],
        "seeds": list(SEEDS),
        "model_names": sorted(EXPECTED_MODELS),
        "cell_run_signatures": cell_signatures,
        "metric_definitions": METRIC_DEFINITIONS,
        "test_used_for_model_selection": False,
    }
    matrix_path = output_root / "matrix_manifest.json"
    matrix_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if manifest["status"] != "complete":
        for stale_name in (
            "exact_match_results.json",
            "word_tfidf_results.json",
            "character_tfidf_results.json",
            "magellan_random_forest_results.json",
            "xgboost_results.json",
        ):
            (output_root / stale_name).unlink(missing_ok=True)
        (report_path or output_root / "CLASSICAL_UNSEEN_RESULTS.md").unlink(
            missing_ok=True
        )
        return manifest

    aggregate_names = {
        "exact_match": "exact_match_results.json",
        "word_tfidf": "word_tfidf_results.json",
        "character_tfidf": "character_tfidf_results.json",
        "magellan_random_forest": "magellan_random_forest_results.json",
        "xgboost": "xgboost_results.json",
    }
    payloads: dict[str, dict[str, Any]] = {name: {} for name in aggregate_names}
    for variant, result in completed.items():
        payloads["exact_match"][variant] = result["exact_match"]
        for model_name in EXPECTED_MODELS:
            payloads[model_name][variant] = result["models"][model_name]
    summary_files = []
    for name, filename in aggregate_names.items():
        path = output_root / filename
        path.write_text(
            json.dumps(payloads[name], indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        summary_files.append(filename)

    destination = report_path or output_root / "CLASSICAL_UNSEEN_RESULTS.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        _render_comparison_report(completed, SEEDS, matrix_signature, ("unseen",)),
        encoding="utf-8",
    )
    summary_files.append(str(destination))
    manifest["summary_files"] = summary_files
    manifest["cell_manifests"] = {
        variant: {
            "run_signature": cell_signatures[variant],
            "model_names": sorted(completed[variant]["models"]),
            "archive": completed[variant]["dataset_provenance"].get("archive", {}),
            "partitions": completed[variant]["dataset_provenance"].get("partitions", {}),
        }
        for variant in expected_variants
    }
    matrix_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest
