"""Auditable train/validation/test execution for the official WDC pairwise matrix."""

from __future__ import annotations

import hashlib
import json
import math
import time
import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal, cast

import joblib  # type: ignore[import-untyped]
import matplotlib.pyplot as plt
import numpy as np

from product_resolution.classical.evaluation import (
    METRIC_NAMES,
    binary_metrics,
    error_examples,
    negative_diagnostics,
    precision_recall_data,
    representative_errors,
    write_json,
)
from product_resolution.classical.exact import RULE_NAMES, exact_match_predictions
from product_resolution.classical.models import (
    fit_feature_logistic,
    fit_random_forest,
    fit_xgboost,
)
from product_resolution.classical.tfidf import fit_tfidf_model
from product_resolution.schema import (
    BenchmarkConfig,
    DevelopmentSize,
    EvaluationConfig,
    PairwiseExample,
    SplitName,
)
from product_resolution.validation import raise_for_errors, validate_splits

SEEDS = (42, 123, 2026)
CORNER_CASES: tuple[Literal[20, 50, 80], ...] = (20, 50, 80)
DEVELOPMENT_SIZES: tuple[DevelopmentSize, ...] = ("small", "medium", "large")
EVALUATIONS: tuple[EvaluationConfig, ...] = ("seen", "half-seen", "unseen")
PRIMARY_MODELS = (
    "word_tfidf",
    "character_tfidf",
    "identity_feature_logistic",
    "identity_random_forest",
    "identity_xgboost",
)
SUPPLEMENTARY_MODELS = (
    "price_aware_random_forest",
    "price_aware_xgboost",
)
METRIC_DEFINITIONS = {
    "precision": "TP / (TP + FP); 0 when no positives are predicted",
    "recall": "TP / (TP + FN); denominator is the positive-class support",
    "f1": "harmonic mean of positive-class precision and recall",
    "pr_auc": "average_precision_score (step-wise average precision)",
    "roc_auc": "roc_auc_score; null when the test split has one class",
    "false_positive_rate": "FP / (FP + TN); denominator is negative-class support",
    "false_negative_rate": "FN / (FN + TP); denominator is positive-class support",
}


def benchmark_configs() -> list[BenchmarkConfig]:
    """Return the 27 official pairwise configurations in stable matrix order."""
    configs = [
        BenchmarkConfig(
            task="pairwise",
            corner_case_percent=corner_case,
            development_size=development_size,
            evaluation=evaluation,
        )
        for corner_case in CORNER_CASES
        for development_size in DEVELOPMENT_SIZES
        for evaluation in EVALUATIONS
    ]
    if len(configs) != 27 or len({_variant_name(item) for item in configs}) != 27:
        raise ValueError("The official classical pairwise matrix must contain 27 unique cells")
    return configs


def _validate_seeds(seeds: tuple[int, ...]) -> None:
    if not seeds:
        raise ValueError("At least one random seed is required")
    if any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in seeds):
        raise ValueError("Seeds must be non-negative integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be unique")


def _validate_split(
    examples: list[PairwiseExample],
    config: BenchmarkConfig,
    split: SplitName,
) -> None:
    if not examples:
        raise ValueError(f"{split} split is empty for {config}")
    for item in examples:
        if item.label not in (0, 1):
            raise ValueError(f"Pair {item.pair_id!r} has a non-binary label")
        if item.metadata.config != config or item.metadata.split != split:
            raise ValueError(f"Pair {item.pair_id!r} does not match requested config/split")
        if item.left.offer_id == item.right.offer_id:
            raise ValueError(f"Pair {item.pair_id!r} has the same offer on both sides")
    labels = {item.label for item in examples}
    if labels != {0, 1}:
        raise ValueError(
            f"{split} split for {_variant_name(config)} must contain both label classes"
        )


def _variant_name(config: BenchmarkConfig) -> str:
    return f"{config.corner_case_percent}_{config.development_size}_{config.evaluation}"


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.floating | float):
        return float(value) if math.isfinite(float(value)) else None
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _split_provenance(
    train: list[PairwiseExample],
    validation: list[PairwiseExample],
    test: list[PairwiseExample],
) -> dict[str, Any]:
    provenance: dict[str, Any] = {}
    for split, examples in (
        ("train", train),
        ("validation", validation),
        ("test", test),
    ):
        provenance[split] = {
            "source_files": sorted({item.metadata.source_file for item in examples}),
            "source_sha256": sorted(
                {
                    item.metadata.source_sha256
                    for item in examples
                    if item.metadata.source_sha256
                }
            ),
            "rows": len(examples),
            "positive_pairs": sum(item.label == 1 for item in examples),
            "negative_pairs": sum(item.label == 0 for item in examples),
            "hard_negative_pairs": sum(
                item.label == 0 and item.is_hard_negative for item in examples
            ),
            "random_negative_pairs": sum(
                item.label == 0 and not item.is_hard_negative for item in examples
            ),
        }
    return provenance


def _archive_provenance(
    config: BenchmarkConfig,
    split_provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve the archive manifest from the canonical extracted split location."""
    source_files = [
        file_name
        for split_data in split_provenance.values()
        for file_name in split_data.get("source_files", [])
    ]
    for source_file in source_files:
        source_path = Path(source_file)
        extracted_root = next(
            (parent for parent in source_path.parents if parent.name == "extracted"),
            None,
        )
        if extracted_root is None:
            continue
        data_dir = extracted_root.parent
        archive_path = data_dir / f"{config.archive_name}.zip"
        manifest_path = data_dir / "download_manifest.json"
        archive_record: dict[str, Any] = {
            "archive_name": config.archive_name,
            "archive_path": str(archive_path),
            "manifest_path": str(manifest_path),
            "url": None,
            "retrieved_at": None,
            "sha256": None,
            "size_bytes": None,
            "zip_crc_verified": False,
        }
        if archive_path.is_file():
            archive_record["sha256"] = _sha256(archive_path)
            archive_record["size_bytes"] = archive_path.stat().st_size
            try:
                with zipfile.ZipFile(archive_path) as archive:
                    archive_record["zip_crc_verified"] = archive.testzip() is None
            except (OSError, zipfile.BadZipFile):
                archive_record["zip_crc_verified"] = False
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                record = manifest.get("archives", {}).get(config.archive_name, {})
                if isinstance(record, dict):
                    archive_record["url"] = record.get("url")
                    archive_record["retrieved_at"] = record.get("retrieved_at")
                    archive_record["manifest_sha256"] = record.get("sha256")
                    archive_record["manifest_size_bytes"] = record.get("size_bytes")
                    archive_record["manifest_integrity_check"] = record.get("integrity_check")
                    archive_record["manifest_matches_archive"] = (
                        record.get("sha256") == archive_record["sha256"]
                        and record.get("size_bytes") == archive_record["size_bytes"]
                    )
            except (OSError, json.JSONDecodeError):
                archive_record["manifest_error"] = "download manifest could not be parsed"
        return archive_record
    return {
        "archive_name": config.archive_name,
        "status": "unresolved",
        "reason": "input files are not located beneath an extracted WDC Products archive",
    }


def _save_predictions(
    path: Path,
    examples: list[PairwiseExample],
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for pair, label, score in zip(examples, labels, scores, strict=True):
            record = {
                "pair_id": pair.pair_id,
                "label": int(label),
                "score": float(score),
                "prediction": int(score >= threshold),
                "is_hard_negative": bool(pair.is_hard_negative),
            }
            stream.write(json.dumps(record, allow_nan=False) + "\n")


def _save_confusion_matrix(path: Path, matrix: dict[str, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray([[matrix["tn"], matrix["fp"]], [matrix["fn"], matrix["tp"]]])
    fig, axis = plt.subplots(figsize=(4.5, 4))
    axis.imshow(values)
    axis.set_xticks([0, 1], labels=["No match", "Match"])
    axis.set_yticks([0, 1], labels=["No match", "Match"])
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_title("Confusion matrix")
    for (row, column), value in np.ndenumerate(values):
        axis.text(column, row, str(int(value)), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _save_pr_curve(path: Path, curve: dict[str, list[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(6, 4))
    axis.plot(curve["recall"], curve["precision"])
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title("Precision-recall curve")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _run_one_model(
    model_name: str,
    model: Any,
    test: list[PairwiseExample],
    output_dir: Path,
    seed: int,
    fit_seconds: float,
    section: Literal["primary", "supplementary_price_aware"],
) -> dict[str, Any]:
    labels = np.asarray([item.label for item in test], dtype=np.int8)
    inference_start = time.perf_counter()
    scores = model.predict_scores(test)
    inference_seconds = time.perf_counter() - inference_start
    threshold = float(model.threshold)
    metrics = binary_metrics(labels, scores, threshold)
    validation_metrics = model.validation_metrics
    curve = precision_recall_data(labels, scores)
    model_dir = output_dir / section / model_name / f"seed_{seed}"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.joblib"
    joblib.dump(model, model_path)
    _save_predictions(model_dir / "predictions.jsonl", test, labels, scores, threshold)
    write_json(model_dir / "metrics.json", _json_safe(metrics))
    write_json(model_dir / "validation_metrics.json", _json_safe(validation_metrics))
    write_json(model_dir / "precision_recall_curve.json", _json_safe(curve))
    write_json(model_dir / "confusion_matrix.json", metrics["confusion_matrix"])
    _save_confusion_matrix(model_dir / "confusion_matrix.png", metrics["confusion_matrix"])

    errors = error_examples(test, labels, scores, threshold)
    representatives = representative_errors(errors, limit_per_type=10)
    write_json(model_dir / "error_examples.json", errors)
    write_json(model_dir / "representative_errors_for_manual_review.json", representatives)
    negative_report = negative_diagnostics(test, labels, scores, threshold)
    write_json(model_dir / "negative_diagnostics.json", negative_report)
    _save_pr_curve(model_dir / "precision_recall_curve.png", curve)

    importance = model.feature_importance() if hasattr(model, "feature_importance") else {}
    if importance:
        write_json(model_dir / "feature_importance.json", importance)
    parameters = getattr(model, "parameters", {"C": getattr(model, "selected_c", None)})
    feature_profile = getattr(model, "feature_profile", "identity")
    feature_names = getattr(model, "feature_names", ())
    configuration = {
        "model": model_name,
        "section": section,
        "seed": seed,
        "feature_profile": feature_profile,
        "feature_names": list(feature_names),
        "threshold": threshold,
        "parameters": parameters,
        "fit_seconds_including_validation_selection": fit_seconds,
        "test_inference_seconds": inference_seconds,
        "test_pairs": len(test),
        "test_milliseconds_per_pair": (
            inference_seconds * 1000.0 / len(test) if test else None
        ),
        "test_pairs_per_second": (
            len(test) / inference_seconds if inference_seconds > 0 else None
        ),
        "model_artifact": str(model_path),
    }
    write_json(model_dir / "model_config.json", _json_safe(configuration))
    return {
        "seed": seed,
        "validation": _json_safe(validation_metrics),
        "test": _json_safe(metrics),
        "negative_diagnostics": negative_report,
        "error_count": len(errors),
        "representative_errors": representatives,
        "fit_seconds": fit_seconds,
        "test_inference_seconds": inference_seconds,
        "test_milliseconds_per_pair": configuration["test_milliseconds_per_pair"],
        "test_pairs_per_second": configuration["test_pairs_per_second"],
        "parameters": _json_safe(parameters),
        "feature_importance": _json_safe(importance),
        "model_artifact": str(model_path),
    }


def _summarize_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    summary_metrics = (*METRIC_NAMES, "fit_seconds", "test_inference_seconds")
    for metric in summary_metrics:
        values = (
            [run["test"][metric] for run in runs if run["test"][metric] is not None]
            if metric in METRIC_NAMES
            else [run[metric] for run in runs if run[metric] is not None]
        )
        summary[metric] = {
            "mean": float(np.mean(values)) if values else None,
            "std": (
                float(np.std(values, ddof=1))
                if len(values) > 1
                else (0.0 if values else None)
            ),
            "runs": len(values),
        }
    pair_latencies = [
        run["test_milliseconds_per_pair"]
        for run in runs
        if run["test_milliseconds_per_pair"] is not None
    ]
    summary["test_milliseconds_per_pair"] = {
        "mean": float(np.mean(pair_latencies)) if pair_latencies else None,
        "std": (
            float(np.std(pair_latencies, ddof=1))
            if len(pair_latencies) > 1
            else (0.0 if pair_latencies else None)
        ),
        "runs": len(pair_latencies),
    }
    return summary


def _format_metric(value: float | None, std: float | None = None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4f}" if std is None else f"{value:.4f} ± {std:.4f}"


def _render_comparison_report(
    completed: Mapping[str, Mapping[str, Any]],
    statuses: list[dict[str, Any]],
    seeds: tuple[int, ...],
) -> str:
    lines = [
        "# Classical WDC Products pairwise benchmark",
        "",
        f"- Completed configurations: {len(completed)} / 27",
        f"- Seeds for learned models: {', '.join(str(seed) for seed in seeds)}",
        "- Primary input profile: brand, title and description only",
        "- Supplementary ablation: identity + compatible-currency price features",
        "- Threshold and hyperparameter selection: validation only",
        "- Test results: one frozen evaluation per model/seed/configuration",
        "- Uncertainty: seed mean and sample standard deviation; no significance claim",
        "",
        "## Matrix execution status",
        "",
        "| Corner | Development size | Test condition | Status | Rows (train/valid/test) | Reason |",
        "|---:|---|---|---|---|---|",
    ]
    for item in statuses:
        config = item["configuration"]
        counts = item.get("partition_rows", {})
        count_text = "/".join(
            str(counts.get(name, "n/a")) for name in ("train", "validation", "test")
        )
        reason = str(
            item.get("error", "")
            or "; ".join(item.get("integrity_errors", []))
        )
        lines.append(
            f"| {config['corner_case_percent']}% | {config['development_size']} | "
            f"{config['evaluation']} | {item['status']} | {count_text} | {reason[:180]} |"
        )

    if completed:
        lines.extend(
            [
                "",
                "## Primary identity-only leaderboard",
                "",
                "| Variant | Method | Precision | Recall | F1 | PR-AUC (AP) | ROC-AUC | FPR | FNR | Fit s | Test ms/pair |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for variant, result in completed.items():
            for rule, rule_result in result["exact_match"].items():
                metrics = rule_result["test"]
                lines.append(
                    f"| {variant} | exact:{rule} | "
                    + " | ".join(_format_metric(metrics.get(key)) for key in METRIC_NAMES)
                    + " | n/a | n/a |"
                )
            for model_name, model_result in result["primary_identity_only"].items():
                summary = model_result["summary"]
                lines.append(
                    f"| {variant} | {model_name} | "
                    + " | ".join(
                        _format_metric(summary[key]["mean"], summary[key]["std"])
                        for key in METRIC_NAMES
                    )
                    + " | "
                    + _format_metric(
                        summary["fit_seconds"]["mean"],
                        summary["fit_seconds"]["std"],
                    )
                    + " | "
                    + _format_metric(
                        summary["test_milliseconds_per_pair"]["mean"],
                        summary["test_milliseconds_per_pair"]["std"],
                    )
                    + " |"
                )

        lines.extend(
            [
                "",
                "## Supplementary price-aware ablation (not part of primary leaderboard)",
                "",
                "| Variant | Ablation method | Precision | Recall | F1 | PR-AUC (AP) | ROC-AUC | FPR | FNR |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for variant, result in completed.items():
            for model_name, model_result in result["supplementary_price_aware_ablation"].items():
                summary = model_result["summary"]
                lines.append(
                    f"| {variant} | {model_name} | "
                    + " | ".join(
                        _format_metric(summary[key]["mean"], summary[key]["std"])
                        for key in METRIC_NAMES
                    )
                    + " |"
                )

    lines.extend(
        [
            "",
            "## Individual seed metrics and diagnostics",
            "",
            "Every per-seed result is retained in the variant JSON and per_seed_metrics.json, "
            "including validation/test metrics, selected parameters, thresholds, fit/inference "
            "time, hard-negative and random-negative false-positive counts/rates, and "
            "representative false-positive/false-negative pairs for manual review.",
            "",
            "Automatically assigned diagnostic labels are triage hints only. Representative "
            "pairs retain the actual brand, title and description values so a reviewer can "
            "inspect the mismatch rather than relying on the label.",
            "",
            "## Metric and feature protocol",
            "",
            "- Positive class is a true entity match (label 1).",
            "- PR-AUC is average precision, not trapezoidal integration.",
            "- ROC-AUC is null when a test split contains only one class.",
            "- Primary TF-IDF word and character vectorizers are fit only on train offers.",
            "- Primary structured features use the explicit identity allowlist.",
            "- Price-aware features are written to a separate output section and excluded "
            "from all primary comparison tables.",
            "- Fit time includes vectorizer/model fitting and validation candidate/threshold "
            "selection; inference cost is measured on the full test split.",
            "- No statistical significance is claimed from the three seeds.",
            "",
        ]
    )
    if len(completed) != 27:
        lines.extend(
            [
                "## Acceptance limitation",
                "",
                f"Only {len(completed)} of 27 configurations completed. The failed or "
                "blocked configurations above remain unscored. No substitute data, "
                "repartitioning, synthetic values or estimated metrics were used.",
                "",
            ]
        )
    return "\n".join(lines)


def _validate_model_config(model_config: Mapping[str, Any]) -> None:
    policy = model_config.get("feature_policy", {})
    expected_identity = ["brand", "title", "description"]
    if policy.get("primary_fields", expected_identity) != expected_identity:
        raise ValueError("Primary model fields must be exactly brand, title, description")
    if policy.get("primary_profile", "identity") != "identity":
        raise ValueError("Primary models must use the identity feature profile")
    required_exclusions = {
        "price",
        "price_currency",
        "offer_id",
        "product_entity_id",
        "pair_id",
        "label",
        "cluster_id",
        "split",
        "evaluation",
        "is_hard_negative",
        "source_fields",
        "source_file",
        "source_sha256",
        "source_metadata",
    }
    exclusions = set(policy.get("excluded_primary_fields", required_exclusions))
    missing_exclusions = required_exclusions - exclusions
    if missing_exclusions:
        raise ValueError(
            f"Primary feature policy is missing exclusions: {sorted(missing_exclusions)}"
        )
    tfidf = model_config.get("tfidf", {})
    if tfidf.get("class_weight", "balanced") != "balanced":
        raise ValueError("TF-IDF logistic regression must use balanced class weights")
    logistic = model_config.get("identity_feature_logistic", {})
    if logistic.get("class_weight", "balanced") != "balanced":
        raise ValueError("Identity feature logistic regression must use balanced class weights")
    forest = model_config.get("random_forest", {})
    if forest.get("class_weight", "balanced_subsample") != "balanced_subsample":
        raise ValueError("Random Forest must use balanced_subsample class weights")
    for candidate in forest.get("candidates", ()):
        if candidate.get("class_weight", "balanced_subsample") != "balanced_subsample":
            raise ValueError("Random Forest candidates must retain balanced_subsample class weights")
    xgboost = model_config.get("xgboost", {})
    if xgboost.get("imbalance_strategy", "scale_pos_weight_from_training_labels") != (
        "scale_pos_weight_from_training_labels"
    ):
        raise ValueError("XGBoost imbalance weights must derive from training labels")
    if int(xgboost.get("n_jobs", 1)) != 1 or int(forest.get("n_jobs", 1)) != 1:
        raise ValueError("Forest and XGBoost must use one worker for reproducible runs")
    ablation = model_config.get("supplementary_price_aware_ablation", {})
    if ablation.get("enabled", True) is not True:
        raise ValueError("The separately labelled price-aware ablation must remain enabled")
    if ablation.get("excluded_from_primary_leaderboard", True) is not True:
        raise ValueError("Price-aware results must remain excluded from the primary leaderboard")


def run_variant(
    config: BenchmarkConfig,
    train: list[PairwiseExample],
    validation: list[PairwiseExample],
    test: list[PairwiseExample],
    output_root: Path,
    seeds: tuple[int, ...] = SEEDS,
    model_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit and freeze every model on train/validation before any test evaluation."""
    if config.task != "pairwise":
        raise ValueError("Classical pairwise baselines require task='pairwise'")
    _validate_seeds(seeds)
    _validate_split(train, config, "train")
    _validate_split(validation, config, "validation")
    _validate_split(test, config, "test")
    raise_for_errors(validate_splits(train, validation, test, config.evaluation))

    variant_dir = output_root / _variant_name(config)
    variant_dir.mkdir(parents=True, exist_ok=True)
    model_config = model_config or {}
    _validate_model_config(model_config)
    labels_validation = np.asarray([item.label for item in validation], dtype=np.int8)
    labels_test = np.asarray([item.label for item in test], dtype=np.int8)
    split_provenance = _split_provenance(train, validation, test)
    archive_provenance = _archive_provenance(config, split_provenance)
    write_json(
        variant_dir / "dataset_provenance.json",
        {
            "benchmark": config.__dict__,
            "archive": archive_provenance,
            "splits": split_provenance,
        },
    )

    # Exact rules are fixed a priori. Learned baseline fits are all completed
    # before any test predictions are generated below.
    validation_start = time.perf_counter()
    validation_exact = exact_match_predictions(validation)
    exact_validation_seconds = time.perf_counter() - validation_start
    exact_results: dict[str, Any] = {}
    for rule in RULE_NAMES:
        validation_prediction = validation_exact[rule]
        validation_metrics = binary_metrics(
            labels_validation,
            validation_prediction.astype(float),
            0.5,
        )
        test_metrics = binary_metrics(labels_test, test_prediction.astype(float), 0.5)
        exact_results[rule] = {
            "validation": _json_safe(validation_metrics),
            "test": _json_safe(test_metrics),
            "validation_prediction_seconds_all_rules": exact_validation_seconds,
            "test_inference_seconds_all_rules": exact_test_seconds,
        }
        rule_dir = variant_dir / "exact_match" / rule
        rule_dir.mkdir(parents=True, exist_ok=True)
        _save_predictions(
            rule_dir / "predictions.jsonl",
            test,
            labels_test,
            test_prediction.astype(float),
            0.5,
        )
        write_json(rule_dir / "metrics.json", _json_safe(test_metrics))
        write_json(rule_dir / "validation_metrics.json", _json_safe(validation_metrics))
        exact_errors = error_examples(
            test,
            labels_test,
            test_prediction.astype(float),
            0.5,
        )
        write_json(rule_dir / "error_examples.json", exact_errors)
        write_json(
            rule_dir / "representative_errors_for_manual_review.json",
            representative_errors(exact_errors, limit_per_type=10),
        )
        write_json(
            rule_dir / "negative_diagnostics.json",
            negative_diagnostics(test, labels_test, test_prediction.astype(float), 0.5),
        )
        curve = precision_recall_data(labels_test, test_prediction.astype(float))
        write_json(rule_dir / "precision_recall_curve.json", curve)
        _save_pr_curve(rule_dir / "precision_recall_curve.png", curve)
        _save_confusion_matrix(
            rule_dir / "confusion_matrix.png",
            test_metrics["confusion_matrix"],
        )

    tfidf_settings = model_config.get("tfidf", {})
    rf_settings = model_config.get("random_forest", {})
    xgb_settings = model_config.get("xgboost", {})
    feature_logistic_settings = model_config.get("identity_feature_logistic", {})

    # Stage 1: fit all primary and supplementary models and freeze their
    # candidate parameters and validation thresholds before looking at test.
    fitted: dict[
        str,
        list[tuple[Any, int, float, Literal["primary", "supplementary_price_aware"]]],
    ] = {name: [] for name in (*PRIMARY_MODELS, *SUPPLEMENTARY_MODELS)}
    for seed in seeds:
        fit_start = time.perf_counter()
        word_model = fit_tfidf_model(
            train,
            validation,
            seed,
            tuple(float(value) for value in tfidf_settings.get("c_values", (0.1, 1.0, 10.0))),
            tuple(int(value) for value in tfidf_settings.get("word_ngram_range", (1, 2))),
            tuple(int(value) for value in tfidf_settings.get("character_ngram_range", (3, 5))),
            feature_mode="word",
            class_weight=tfidf_settings.get("class_weight", "balanced"),
        )
        fitted["word_tfidf"].append(
            (word_model, seed, time.perf_counter() - fit_start, "primary")
        )

        fit_start = time.perf_counter()
        character_model = fit_tfidf_model(
            train,
            validation,
            seed,
            tuple(float(value) for value in tfidf_settings.get("c_values", (0.1, 1.0, 10.0))),
            tuple(int(value) for value in tfidf_settings.get("word_ngram_range", (1, 2))),
            tuple(int(value) for value in tfidf_settings.get("character_ngram_range", (3, 5))),
            feature_mode="character",
            class_weight=tfidf_settings.get("class_weight", "balanced"),
        )
        fitted["character_tfidf"].append(
            (character_model, seed, time.perf_counter() - fit_start, "primary")
        )

        fit_start = time.perf_counter()
        feature_logistic = fit_feature_logistic(
            train,
            validation,
            seed,
            tuple(
                float(value)
                for value in feature_logistic_settings.get("c_values", (0.1, 1.0, 10.0))
            ),
            class_weight=feature_logistic_settings.get("class_weight", "balanced"),
        )
        fitted["identity_feature_logistic"].append(
            (feature_logistic, seed, time.perf_counter() - fit_start, "primary")
        )

        rf_candidates = (
            tuple(rf_settings["candidates"]) if "candidates" in rf_settings else None
        )
        fit_start = time.perf_counter()
        identity_rf = fit_random_forest(
            train,
            validation,
            seed,
            rf_candidates,
            feature_profile="identity",
            class_weight=rf_settings.get("class_weight", "balanced_subsample"),
        )
        fitted["identity_random_forest"].append(
            (identity_rf, seed, time.perf_counter() - fit_start, "primary")
        )

        xgb_candidates = (
            tuple(xgb_settings["candidates"]) if "candidates" in xgb_settings else None
        )
        fit_start = time.perf_counter()
        identity_xgb = fit_xgboost(
            train,
            validation,
            seed,
            int(xgb_settings.get("early_stopping_rounds", 40)),
            xgb_candidates,
            feature_profile="identity",
        )
        fitted["identity_xgboost"].append(
            (identity_xgb, seed, time.perf_counter() - fit_start, "primary")
        )

        ablation = model_config.get("supplementary_price_aware_ablation", {})
        if ablation.get("enabled", True):
            fit_start = time.perf_counter()
            price_rf = fit_random_forest(
                train,
                validation,
                seed,
                rf_candidates,
                feature_profile="price_aware",
                class_weight=rf_settings.get("class_weight", "balanced_subsample"),
            )
            fitted["price_aware_random_forest"].append(
                (price_rf, seed, time.perf_counter() - fit_start, "supplementary_price_aware")
            )
            fit_start = time.perf_counter()
            price_xgb = fit_xgboost(
                train,
                validation,
                seed,
                int(xgb_settings.get("early_stopping_rounds", 40)),
                xgb_candidates,
                feature_profile="price_aware",
            )
            fitted["price_aware_xgboost"].append(
                (price_xgb, seed, time.perf_counter() - fit_start, "supplementary_price_aware")
            )

    # Stage 2: with all hyperparameters and thresholds frozen, score test.
    # Stage 2: with every learned model and threshold frozen, open the test split.
    test_exact_start = time.perf_counter()
    test_exact = exact_match_predictions(test)
    exact_test_seconds = time.perf_counter() - test_exact_start
    for rule in RULE_NAMES:
        test_prediction = test_exact[rule]
        test_metrics = binary_metrics(
            labels_test,
            test_prediction.astype(float),
            0.5,
        )
        exact_results[rule]["test"] = _json_safe(test_metrics)
        exact_results[rule]["test_inference_seconds_all_rules"] = exact_test_seconds
        rule_dir = variant_dir / "exact_match" / rule
        _save_predictions(
            rule_dir / "predictions.jsonl",
            test,
            labels_test,
            test_prediction.astype(float),
            0.5,
        )
        write_json(rule_dir / "metrics.json", _json_safe(test_metrics))
        exact_errors = error_examples(
            test,
            labels_test,
            test_prediction.astype(float),
            0.5,
        )
        write_json(rule_dir / "error_examples.json", exact_errors)
        write_json(
            rule_dir / "representative_errors_for_manual_review.json",
            representative_errors(exact_errors, limit_per_type=10),
        )
        write_json(
            rule_dir / "negative_diagnostics.json",
            negative_diagnostics(test, labels_test, test_prediction.astype(float), 0.5),
        )
        curve = precision_recall_data(labels_test, test_prediction.astype(float))
        write_json(rule_dir / "precision_recall_curve.json", curve)
        _save_pr_curve(rule_dir / "precision_recall_curve.png", curve)
        _save_confusion_matrix(
            rule_dir / "confusion_matrix.png",
            test_metrics["confusion_matrix"],
        )

    primary_results: dict[str, Any] = {}
    supplementary_results: dict[str, Any] = {}
    for model_name in PRIMARY_MODELS:
        runs = []
        for model, seed, fit_seconds, section in fitted[model_name]:
            runs.append(
                _run_one_model(
                    model_name,
                    model,
                    test,
                    variant_dir,
                    seed,
                    fit_seconds,
                    section,
                )
            )
        primary_results[model_name] = {
            "runs": runs,
            "summary": _summarize_runs(runs),
            "feature_profile": "identity",
        }

    for model_name in SUPPLEMENTARY_MODELS:
        runs = []
        for model, seed, fit_seconds, section in fitted[model_name]:
            runs.append(
                _run_one_model(
                    model_name,
                    model,
                    test,
                    variant_dir,
                    seed,
                    fit_seconds,
                    section,
                )
            )
        supplementary_results[model_name] = {
            "runs": runs,
            "summary": _summarize_runs(runs),
            "feature_profile": "price_aware_supplementary_ablation",
        }

    result = {
        "status": "complete",
        "benchmark": config.__dict__,
        "archive_provenance": archive_provenance,
        "dataset_provenance": split_provenance,
        "model_config": model_config,
        "seeds": list(seeds),
        "feature_policy": {
            "primary_profile": "identity",
            "primary_fields": ["brand", "title", "description"],
            "excluded_primary_fields": [
                "price",
                "price_currency",
                "offer_id",
                "product_entity_id",
                "pair_id",
                "label",
                "split",
                "evaluation",
                "is_hard_negative",
                "source_fields",
                "source_metadata",
            ],
        },
        "metric_definitions": METRIC_DEFINITIONS,
        "exact_match": exact_results,
        "primary_identity_only": primary_results,
        "supplementary_price_aware_ablation": supplementary_results,
        "test_used_for_model_selection": False,
    }
    write_json(variant_dir / "variant_results.json", _json_safe(result))
    return cast(dict[str, Any], _json_safe(result))


def run_benchmark_matrix(
    load_split: Callable[[BenchmarkConfig, SplitName], list[PairwiseExample]],
    output_root: Path = Path("reports/results"),
    seeds: tuple[int, ...] = SEEDS,
    model_config: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Run all 27 configurations, record integrity blockers, and preserve partial evidence."""
    _validate_seeds(seeds)
    if tuple(seeds) != SEEDS:
        raise ValueError(f"The official empirical matrix must use exactly seeds {SEEDS}")
    model_config = model_config or {}
    _validate_model_config(model_config)
    configs = benchmark_configs()
    output_root.mkdir(parents=True, exist_ok=True)

    completed: dict[str, dict[str, Any]] = {}
    statuses: list[dict[str, Any]] = []
    for config in configs:
        variant = _variant_name(config)
        split_rows: dict[str, list[PairwiseExample]] = {}
        try:
            for split in ("train", "validation", "test"):
                split_rows[split] = load_split(config, split)
        except Exception as error:
            statuses.append(
                {
                    "configuration": config.__dict__,
                    "status": "incomplete",
                    "partition_rows": {
                        name: len(rows) if name in split_rows else None
                        for name in ("train", "validation", "test")
                    },
                    "error": f"{type(error).__name__}: {error}",
                    "split_sha256": {
                        name: sorted(
                            {
                                item.metadata.source_sha256
                                for item in rows
                                if item.metadata.source_sha256
                            }
                        )
                        for name, rows in split_rows.items()
                    },
                }
            )
            continue

        split_provenance = _split_provenance(
            split_rows["train"],
            split_rows["validation"],
            split_rows["test"],
        )
        archive_provenance = _archive_provenance(config, split_provenance)
        integrity_errors = validate_splits(
            split_rows["train"],
            split_rows["validation"],
            split_rows["test"],
            config.evaluation,
        )
        if integrity_errors:
            statuses.append(
                {
                    "configuration": config.__dict__,
                    "status": "integrity_failed",
                    "partition_rows": {
                        name: len(rows) for name, rows in split_rows.items()
                    },
                    "archive_provenance": archive_provenance,
                    "dataset_provenance": split_provenance,
                    "integrity_errors": integrity_errors,
                }
            )
            continue

        try:
            result = run_variant(
                config,
                split_rows["train"],
                split_rows["validation"],
                split_rows["test"],
                output_root,
                seeds,
                model_config,
            )
            completed[variant] = result
            statuses.append(
                {
                    "configuration": config.__dict__,
                    "status": "complete",
                    "partition_rows": {
                        name: len(rows) for name, rows in split_rows.items()
                    },
                    "archive_provenance": result["archive_provenance"],
                    "dataset_provenance": result["dataset_provenance"],
                }
            )
        except Exception as error:
            statuses.append(
                {
                    "configuration": config.__dict__,
                    "status": "execution_failed",
                    "partition_rows": {
                        name: len(rows) for name, rows in split_rows.items()
                    },
                    "archive_provenance": archive_provenance,
                    "dataset_provenance": split_provenance,
                    "error": f"{type(error).__name__}: {error}",
                }
            )

    exact_aggregate = {
        variant: result["exact_match"] for variant, result in completed.items()
    }
    primary_aggregate = {
        variant: result["primary_identity_only"]
        for variant, result in completed.items()
    }
    supplementary_aggregate = {
        variant: result["supplementary_price_aware_ablation"]
        for variant, result in completed.items()
    }
    per_seed_metrics = {
        variant: {
            "exact_match": result["exact_match"],
            "primary_identity_only": {
                model: value["runs"]
                for model, value in result["primary_identity_only"].items()
            },
            "supplementary_price_aware_ablation": {
                model: value["runs"]
                for model, value in result["supplementary_price_aware_ablation"].items()
            },
        }
        for variant, result in completed.items()
    }
    for name, payload in (
        ("exact_match.json", exact_aggregate),
        ("primary_identity_only_results.json", primary_aggregate),
        ("supplementary_price_aware_ablation_results.json", supplementary_aggregate),
        ("per_seed_metrics.json", per_seed_metrics),
    ):
        write_json(output_root / name, _json_safe(payload))

    completed_count = len(completed)
    manifest = {
        "status": "complete" if completed_count == 27 else "incomplete",
        "expected_configurations": 27,
        "completed_configurations": completed_count,
        "blocked_configurations": 27 - completed_count,
        "seeds": list(seeds),
        "benchmark_matrix": {
            "corner_case_percentages": list(CORNER_CASES),
            "development_sizes": list(DEVELOPMENT_SIZES),
            "evaluation_modes": list(EVALUATIONS),
        },
        "feature_policy": {
            "primary": ["brand", "title", "description"],
            "supplementary_ablation": [
                "brand",
                "title",
                "description",
                "price",
                "price_currency",
            ],
        },
        "test_used_for_model_selection": False,
        "configurations": statuses,
    }
    write_json(output_root / "matrix_manifest.json", manifest)
    report = _render_comparison_report(completed, statuses, seeds)
    (output_root / "classical_comparison_report.md").write_text(
        report,
        encoding="utf-8",
    )
    if completed_count != 27:
        raise RuntimeError(
            f"Classical official matrix incomplete: {completed_count}/27 configurations "
            "completed; see matrix_manifest.json and classical_comparison_report.md"
        )
    return completed
