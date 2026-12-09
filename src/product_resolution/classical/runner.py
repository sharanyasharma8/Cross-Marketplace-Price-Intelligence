"""Reproducible, resumable execution for the classical pairwise baseline matrix."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import platform
import shutil
import sys
import time
from collections.abc import Callable, Mapping
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal, cast

import joblib  # type: ignore[import-untyped]
import matplotlib.pyplot as plt
import numpy as np

from product_resolution.classical.evaluation import (
    binary_metrics,
    error_examples,
    negative_diagnostics,
    precision_recall_data,
    representative_errors,
    write_json,
)
from product_resolution.classical.exact import RULE_NAMES, exact_match_predictions
from product_resolution.classical.models import fit_random_forest, fit_xgboost
from product_resolution.classical.normalization import normalize_text
from product_resolution.classical.structured import build_structured_features
from product_resolution.classical.tfidf import fit_tfidf_model
from product_resolution.loader import load_benchmark_split
from product_resolution.schema import (
    BenchmarkConfig,
    DevelopmentSize,
    EvaluationConfig,
    PairwiseExample,
    SplitName,
    offer_to_features,
)
from product_resolution.validation import raise_for_errors, validate_splits

SEEDS = (42, 123, 2026)
CORNER_CASES: tuple[Literal[20, 50, 80], ...] = (20, 50, 80)
DEVELOPMENT_SIZES: tuple[DevelopmentSize, ...] = ("small", "medium", "large")
EVALUATIONS: tuple[EvaluationConfig, ...] = ("seen", "half-seen", "unseen")

METRIC_DEFINITIONS = {
    "precision": "TP / (TP + FP); undefined denominator is reported as 0",
    "recall": "TP / (TP + FN); denominator is positive support",
    "f1": "harmonic mean of positive-class precision and recall",
    "pr_auc": "average_precision_score (step-wise precision-recall summary), not trapezoidal area",
    "roc_auc": "area under ROC curve; null when one class is absent",
    "false_positive_rate": "FP / (FP + TN); denominator is negative support",
    "false_negative_rate": "FN / (FN + TP); denominator is positive support",
}


def _matrix_dimensions(
    model_config: Mapping[str, Any] | None,
) -> tuple[
    tuple[Literal[20, 50, 80], ...],
    tuple[DevelopmentSize, ...],
    tuple[EvaluationConfig, ...],
]:
    matrix = (model_config or {}).get("benchmark_matrix", {})
    if matrix.get("task", "pairwise") != "pairwise":
        raise ValueError("The classical baseline matrix must use task='pairwise'")

    corners = tuple(matrix.get("corner_case_percentages", CORNER_CASES))
    sizes = tuple(matrix.get("development_sizes", DEVELOPMENT_SIZES))
    evaluations = tuple(matrix.get("evaluation_modes", EVALUATIONS))
    if len(corners) != len(set(corners)) or set(corners) != set(CORNER_CASES):
        raise ValueError("Matrix corner_case_percentages must be exactly [20, 50, 80]")
    if len(sizes) != len(set(sizes)) or set(sizes) != set(DEVELOPMENT_SIZES):
        raise ValueError("Matrix development_sizes must be exactly ['small', 'medium', 'large']")
    if len(evaluations) != len(set(evaluations)) or set(evaluations) != set(EVALUATIONS):
        raise ValueError("Matrix evaluation_modes must be exactly ['seen', 'half-seen', 'unseen']")
    expected = int(matrix.get("expected_variants", 27))
    if expected != 27:
        raise ValueError("The official pairwise classical matrix must contain 27 variants")
    return (
        cast(tuple[Literal[20, 50, 80], ...], corners),
        cast(tuple[DevelopmentSize, ...], sizes),
        cast(tuple[EvaluationConfig, ...], evaluations),
    )


def _validate_model_config(model_config: Mapping[str, Any] | None) -> None:
    settings = model_config or {}
    matrix = settings.get("benchmark_matrix", {})
    if not isinstance(matrix, Mapping):
        raise ValueError("benchmark_matrix must be a JSON object")
    policy = settings.get("feature_policy", {})
    if policy:
        allowed = tuple(policy.get("allowed_identity_fields", ()))
        if allowed != ("brand", "title", "description"):
            raise ValueError(
                "Classical feature policy must allow only brand, title and description"
            )
        required_forbidden = {
            "offer_id",
            "pair_id",
            "label",
            "cluster_id",
            "product_entity_id",
            "source_fields",
            "source_file",
            "source_sha256",
            "source_metadata",
            "source",
            "url",
            "split",
            "evaluation",
            "is_hard_negative",
            "price",
            "price_currency",
            "priceCurrency",
            "category",
            "product_type",
            "model_number",
            "specifications",
            "attributes",
        }
        forbidden = set(policy.get("forbidden_predictive_fields", ()))
        missing = required_forbidden - forbidden
        if missing:
            raise ValueError(
                f"Feature policy is missing forbidden predictive fields: {sorted(missing)}"
            )
    tfidf = settings.get("tfidf", {})
    if tfidf.get("classifier", "logistic_regression") != "logistic_regression":
        raise ValueError("The configured TF-IDF classifier must be logistic_regression")
    if tfidf.get("class_weight", "balanced") != "balanced":
        raise ValueError("TF-IDF logistic regression must use class_weight='balanced'")
    random_forest = settings.get("random_forest", {})
    if random_forest.get("class_weight", "balanced_subsample") != "balanced_subsample":
        raise ValueError("Random Forest must use class_weight='balanced_subsample'")
    for candidate in random_forest.get("candidates", ()):
        if candidate.get("class_weight", "balanced_subsample") != "balanced_subsample":
            raise ValueError(
                "Random Forest candidates must retain balanced_subsample class weights"
            )
    xgboost = settings.get("xgboost", {})
    if xgboost.get("imbalance_strategy", "scale_pos_weight_from_training_labels") != (
        "scale_pos_weight_from_training_labels"
    ):
        raise ValueError("XGBoost imbalance weights must be derived from training labels")
    if int(xgboost.get("n_jobs", 1)) != 1:
        raise ValueError("XGBoost n_jobs must be 1 for deterministic benchmark execution")


def benchmark_configs(model_config: Mapping[str, Any] | None = None) -> list[BenchmarkConfig]:
    """Return and validate all 27 official pairwise benchmark configurations."""
    _validate_model_config(model_config)
    corners, sizes, evaluations = _matrix_dimensions(model_config)
    configs = [
        BenchmarkConfig(
            task="pairwise",
            corner_case_percent=corner_case,
            development_size=development_size,
            evaluation=evaluation,
        )
        for corner_case in corners
        for development_size in sizes
        for evaluation in evaluations
    ]
    if len(configs) != 27 or len({_variant_name(item) for item in configs}) != 27:
        raise ValueError("The configured pairwise benchmark matrix is not 27 unique variants")
    return configs


def select_benchmark_configs(
    model_config: Mapping[str, Any] | None = None,
    evaluation_modes: tuple[EvaluationConfig, ...] | None = None,
) -> list[BenchmarkConfig]:
    """Select only the nine source-integrity-approved unseen configurations."""
    if evaluation_modes is None:
        requested_modes = ("unseen",)
    else:
        if not evaluation_modes:
            raise ValueError("evaluation_modes must contain the approved unseen mode")
        if len(evaluation_modes) != len(set(evaluation_modes)):
            raise ValueError("evaluation_modes must be unique")
        unknown = set(evaluation_modes) - set(EVALUATIONS)
        if unknown:
            raise ValueError(f"Unsupported evaluation modes: {sorted(unknown)}")
        if evaluation_modes != ("unseen",):
            raise ValueError(
                "Only the unseen evaluation mode is approved for scoring; "
                "seen and half-seen partitions are blocked by source-level overlap."
            )
        requested_modes = ("unseen",)

    full_configs = benchmark_configs(model_config)
    selected = [config for config in full_configs if config.evaluation in requested_modes]
    if len(selected) != 9:
        raise ValueError(f"Expected the nine approved unseen variants, got {len(selected)}")
    return selected


def _validate_seeds(seeds: tuple[int, ...]) -> None:
    if not seeds:
        raise ValueError("At least one random seed is required")
    if any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in seeds):
        raise ValueError("Random seeds must be non-negative integers")
    if len(seeds) != len(set(seeds)):
        raise ValueError("Random seeds must be unique")


def _validate_split(
    examples: list[PairwiseExample], config: BenchmarkConfig, split: SplitName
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
        raise ValueError(f"{split} split for {_variant_name(config)} must contain both classes")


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


def _implementation_provenance() -> dict[str, Any]:
    """Fingerprint the code paths and runtime libraries that can affect results."""
    source_objects = (
        benchmark_configs,
        fit_random_forest,
        fit_xgboost,
        fit_tfidf_model,
        binary_metrics,
        exact_match_predictions,
        build_structured_features,
        normalize_text,
        validate_splits,
        offer_to_features,
        load_benchmark_split,
    )
    source_paths = {Path(__file__).resolve()}
    provenance_path = Path(__file__).with_name("provenance.py")
    if provenance_path.is_file():
        source_paths.add(provenance_path.resolve())
    for source_object in source_objects:
        source_file = inspect.getsourcefile(source_object)
        if source_file:
            source_paths.add(Path(source_file).resolve())

    source_digests = {}
    for path_obj in sorted(source_paths, key=lambda item: str(item)):
        digest = hashlib.sha256(path_obj.read_bytes()).hexdigest()
        source_digests[path_obj.name] = digest

    packages = ("numpy", "scipy", "scikit-learn", "xgboost", "matplotlib", "joblib")
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None

    return {
        "source_file_sha256": source_digests,
        "package_versions": versions,
        "python_version": sys.version,
        "platform": platform.platform(),
    }


def _signature(value: Any) -> str:
    encoded = json.dumps(
        _json_safe(value), sort_keys=True, separators=(",", ":"), default=str, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_json_safe(value), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _source_metadata(
    train: list[PairwiseExample],
    validation: list[PairwiseExample],
    test: list[PairwiseExample],
) -> dict[str, Any]:
    return {
        split: {
            "source_files": sorted({item.metadata.source_file for item in examples}),
            "source_sha256": sorted(
                {item.metadata.source_sha256 for item in examples if item.metadata.source_sha256}
            ),
            "rows": len(examples),
        }
        for split, examples in (("train", train), ("validation", validation), ("test", test))
    }


def _save_predictions(
    path: Path,
    examples: list[PairwiseExample],
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for pair, label, score in zip(examples, labels, scores, strict=True):
            record = {
                "pair_id": pair.pair_id,
                "label": int(label),
                "score": float(score),
                "prediction": int(score >= threshold),
                "is_hard_negative": bool(pair.is_hard_negative),
            }
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    temporary.replace(path)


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
    temporary = path.with_name(path.stem + ".tmp" + path.suffix)
    fig.savefig(temporary, dpi=140)
    plt.close(fig)
    temporary.replace(path)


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
    temporary = path.with_name(path.stem + ".tmp" + path.suffix)
    fig.savefig(temporary, dpi=140)
    plt.close(fig)
    temporary.replace(path)


def _run_one_model(
    model_name: str,
    model: Any,
    test: list[PairwiseExample],
    output_dir: Path,
    seed: int,
    fit_seconds: float,
) -> dict[str, Any]:
    labels = np.asarray([item.label for item in test], dtype=np.int8)
    inference_started = time.perf_counter()
    scores = model.predict_scores(test)
    inference_seconds = time.perf_counter() - inference_started
    threshold = float(model.threshold)
    metrics = binary_metrics(labels, scores, threshold)
    validation_metrics = model.validation_metrics
    curve = precision_recall_data(labels, scores)
    model_dir = output_dir / model_name / f"seed_{seed}"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.joblib"
    temporary_model_path = model_dir / "model.joblib.tmp"
    joblib.dump(model, temporary_model_path)
    temporary_model_path.replace(model_path)
    _save_predictions(model_dir / "predictions.jsonl", test, labels, scores, threshold)
    write_json(model_dir / "metrics.json", _json_safe(metrics))
    write_json(model_dir / "validation_metrics.json", _json_safe(validation_metrics))
    write_json(model_dir / "precision_recall_curve.json", _json_safe(curve))
    write_json(model_dir / "confusion_matrix.json", metrics["confusion_matrix"])
    _save_confusion_matrix(model_dir / "confusion_matrix.png", metrics["confusion_matrix"])
    errors = error_examples(test, labels, scores, threshold)
    representatives = representative_errors(errors, limit_per_type=10)
    diagnostics = negative_diagnostics(test, labels, scores, threshold)
    write_json(model_dir / "error_examples.json", errors)
    write_json(model_dir / "representative_errors_for_manual_review.json", representatives)
    write_json(model_dir / "negative_diagnostics.json", diagnostics)
    _save_pr_curve(model_dir / "precision_recall_curve.png", curve)
    importance = model.feature_importance() if hasattr(model, "feature_importance") else {}
    if importance:
        write_json(model_dir / "feature_importance.json", importance)
    parameters = getattr(model, "parameters", {"C": getattr(model, "selected_c", None)})
    timing = {
        "fit_seconds_including_validation_selection": float(fit_seconds),
        "test_inference_seconds": float(inference_seconds),
        "test_milliseconds_per_pair": float(inference_seconds * 1000 / len(test)),
        "test_pairs_per_second": float(len(test) / inference_seconds)
        if inference_seconds > 0
        else None,
        "test_pair_count": len(test),
    }
    config = {
        "model": model_name,
        "seed": seed,
        "threshold": threshold,
        "parameters": parameters,
        "class_weight": getattr(model, "class_weight", None),
        "feature_mode": getattr(model, "feature_mode", None),
        "timing": timing,
        "model_artifact": str(model_path),
    }
    write_json(model_dir / "model_config.json", _json_safe(config))
    write_json(model_dir / "timing.json", timing)
    return {
        "seed": seed,
        "validation": _json_safe(validation_metrics),
        "test": _json_safe(metrics),
        "parameters": _json_safe(parameters),
        "feature_mode": getattr(model, "feature_mode", None),
        "timing": timing,
        "fit_seconds": timing["fit_seconds_including_validation_selection"],
        "inference_seconds": timing["test_inference_seconds"],
        "test_milliseconds_per_pair": timing["test_milliseconds_per_pair"],
        "test_pairs_per_second": timing["test_pairs_per_second"],
        "model_artifact": str(model_path),
        "feature_importance": _json_safe(importance),
        "error_examples": errors,
        "representative_errors_for_manual_review": representatives,
        "negative_diagnostics": diagnostics,
    }


def _summarize_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    metric_names = (
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "roc_auc",
        "false_positive_rate",
        "false_negative_rate",
    )
    summary = {}
    for metric in metric_names:
        values = [run["test"][metric] for run in runs if run["test"][metric] is not None]
        summary[metric] = {
            "mean": float(np.mean(values)) if values else None,
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else (0.0 if values else None),
            "runs": len(values),
        }
    for timing_name, run_key in (
        ("fit_seconds", "fit_seconds"),
        ("inference_seconds", "inference_seconds"),
        ("test_milliseconds_per_pair", "test_milliseconds_per_pair"),
        ("test_pairs_per_second", "test_pairs_per_second"),
    ):
        values = [
            float(run[run_key])
            for run in runs
            if run.get(run_key) is not None
        ]
        summary[timing_name] = {
            "mean": float(np.mean(values)) if values else None,
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else (0.0 if values else None),
            "runs": len(values),
        }
    return summary


def _format_metric(value: float | None, std: float | None = None) -> str:
    if value is None:
        return "n/a"
    if std is None:
        return f"{value:.4f}"
    return f"{value:.4f} ± {std:.4f}"


def _report_text(value: Any, limit: int = 72) -> str:
    text = " ".join(str(value or "").split())
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return text.replace("|", "\\|")


def _report_side(side: Mapping[str, Any]) -> str:
    return " / ".join(
        _report_text(side.get(field), 48) for field in ("brand", "title", "description")
    )


def _render_comparison_report(
    all_results: Mapping[str, Mapping[str, Any]],
    seeds: tuple[int, ...],
    matrix_signature: str,
    evaluation_modes: tuple[EvaluationConfig, ...] | None = None,
) -> str:
    full_matrix = evaluation_modes is None
    selected_modes = EVALUATIONS if evaluation_modes is None else evaluation_modes
    expected_selected = 27 if full_matrix else 9 * len(selected_modes)
    full_matrix_complete = full_matrix and len(all_results) == 27
    lines = [
        "# Classical WDC Products pairwise baseline results",
        "",
        f"- Matrix signature: {matrix_signature}",
        f"- Run scope: {'full official matrix' if full_matrix else 'evaluation-mode subset'}",
        f"- Evaluation modes executed: {', '.join(selected_modes)}",
        f"- Selected configurations completed: {len(all_results)} / {expected_selected}",
        "- Official full-matrix configurations: 27",
        f"- Full 27-cell matrix completed: {'yes' if full_matrix_complete else 'no'}",
        f"- Random seeds: {', '.join(str(seed) for seed in seeds)}",
        (
            "- Test partitions are scored only after all learned-model selection "
            "and thresholds are frozen."
        ),
        "",
    ]
    if not full_matrix:
        lines.extend(
            [
                (
                    "This is an explicitly scoped subset experiment, not completion "
                    "of the 27-cell matrix."
                ),
                (
                    "The full matrix definition remains 3 corner-case proportions × "
                    "3 development sizes × 3 evaluation modes."
                ),
                "",
            ]
        )
    if selected_modes == ("unseen",):
        lines.extend(
            [
                "## Why unseen mode was selected",
                "",
                (
                    "Only the nine unseen configurations are included. The independent "
                    "WDC data-quality assessment found all nine unseen partitions pass "
                    "cross-split offer/pair disjointness. The nine seen and nine half-seen "
                    "configurations contain cross-partition overlaps. Those 18 cells are "
                    "excluded; no records are filtered, reassigned or regenerated."
                ),
                (
                    "For each selected cell, unseen entity membership is revalidated "
                    "against train plus validation. Pairwise row integrity and all "
                    "train/validation/test overlap checks are repeated before fitting."
                ),
                "",
            ]
        )
    metrics = (
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "roc_auc",
        "false_positive_rate",
        "false_negative_rate",
    )
    lines.extend(
        [
            "## Held-out test comparison",
            "",
            (
                "| Variant | Baseline | N | Positive / negative support | "
                "Predicted positive / negative | TN / FP / FN / TP | "
                "Precision | Recall | F1 | PR-AUC (AP) | ROC-AUC | FPR | FNR |"
            ),
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for variant, result in all_results.items():
        for rule, exact in result["exact_match"].items():
            item = exact["test"]
            cm = item["confusion_matrix"]
            lines.append(
                f"| {variant} | exact:{rule} | {item['n_examples']} | "
                f"{item['positive_support']} / {item['negative_support']} | "
                f"{item['predicted_positive']} / {item['predicted_negative']} | "
                f"{cm['tn']} / {cm['fp']} / {cm['fn']} / {cm['tp']} | "
                + " | ".join(_format_metric(item[name]) for name in metrics)
                + " |"
            )
        for model_name, model_result in result["models"].items():
            runs = model_result["runs"]
            first = runs[0]["test"] if runs else {}
            summary = model_result["summary"]

            def count_summary(model_runs: list[dict[str, Any]], field: str) -> str:
                values = [float(run["test"][field]) for run in model_runs]
                if not values:
                    return "n/a"
                std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                return _format_metric(float(np.mean(values)), std)

            cm_values = {
                key: [float(run["test"]["confusion_matrix"][key]) for run in runs]
                for key in ("tn", "fp", "fn", "tp")
            }
            cm_summary = " / ".join(
                _format_metric(
                    float(np.mean(values)),
                    float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                )
                for values in (cm_values[key] for key in ("tn", "fp", "fn", "tp"))
            )
            lines.append(
                f"| {variant} | {model_name} | {first.get('n_examples', 'n/a')} | "
                f"{first.get('positive_support', 'n/a')} / "
                f"{first.get('negative_support', 'n/a')} | "
                f"{count_summary(runs, 'predicted_positive')} / "
                f"{count_summary(runs, 'predicted_negative')} | "
                f"{cm_summary} | "
                + " | ".join(
                    _format_metric(summary[name]["mean"], summary[name]["std"]) for name in metrics
                )
                + " |"
            )

    lines.extend(
        [
            "",
            "## Runtime and throughput",
            "",
            (
                "Fit time includes model/vectorizer fitting, validation candidate selection "
                "and threshold selection. Inference timing covers model score generation "
                "on the full held-out test split; it excludes metric/report writing."
            ),
            "",
            (
                "| Variant | Method | Fit seconds (mean ± sample SD) | "
                "Test inference seconds | Test ms/pair | Test pairs/second |"
            ),
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for variant, result in all_results.items():
        for rule, exact in result["exact_match"].items():
            timing = exact.get("timing", {})
            lines.append(
                f"| {variant} | exact:{rule} (all rules timed together) | n/a | "
                f"{_format_metric(timing.get('test_inference_seconds_all_rules'))} | "
                f"{_format_metric(timing.get('test_milliseconds_per_pair_all_rules'))} | "
                f"{_format_metric(timing.get('test_pairs_per_second_all_rules'))} |"
            )
        for model_name, model_result in result["models"].items():
            summary = model_result["summary"]
            timing_cells = [
                _format_metric(
                    summary[key]["mean"], summary[key]["std"]
                )
                for key in (
                    "fit_seconds",
                    "inference_seconds",
                    "test_milliseconds_per_pair",
                    "test_pairs_per_second",
                )
            ]
            lines.append(
                f"| {variant} | {model_name} | " + " | ".join(timing_cells) + " |"
            )

    lines.extend(
        [
            "",
            "## Archive and partition provenance",
            "",
            "| Variant | Archive | Archive SHA-256 | Archive bytes | ZIP CRC |",
            "|---|---|---|---:|---|",
        ]
    )
    for variant, result in all_results.items():
        archive = result.get("dataset_provenance", {}).get("archive", {})
        lines.append(
            f"| {variant} | {_report_text(archive.get('name', 'not supplied'))} | "
            f"{_report_text(archive.get('sha256', 'not supplied'), 64)} | "
            f"{archive.get('size_bytes', 'n/a')} | "
            f"{_report_text(archive.get('zip_crc', 'not supplied'))} |"
        )
    lines.extend(
        [
            "",
            "| Variant | Split | Partition file | Rows | Partition SHA-256 |",
            "|---|---|---|---:|---|",
        ]
    )
    for variant, result in all_results.items():
        partitions = result.get("dataset_provenance", {}).get("partitions", {})
        for split in ("train", "validation", "test"):
            item = partitions.get(split, {})
            lines.append(
                f"| {variant} | {split} | {_report_text(item.get('path', 'not supplied'))} | "
                f"{item.get('rows', 'n/a')} | "
                f"{_report_text(item.get('sha256', 'not supplied'), 64)} |"
            )

    lines.extend(
        [
            "",
            "## Hard-negative versus random-negative diagnostics",
            "",
            (
                "Rates use negative test pairs as the denominator. Learned-model counts "
                "pool seeds on the same fixed test records, so those counts describe "
                "repeated model fits rather than independent observations."
            ),
            "",
            (
                "| Variant | Baseline | Hard negatives: FP / N (FPR) | "
                "Random negatives: FP / N (FPR) |"
            ),
            "|---|---|---:|---:|",
        ]
    )
    for variant, result in all_results.items():
        for rule, exact in result["exact_match"].items():
            diagnostics = exact.get("negative_diagnostics", {})
            cells = []
            for group in ("hard_negative", "random_negative"):
                item = diagnostics.get(group, {})
                cells.append(
                    f"{item.get('false_positives', 'n/a')} / {item.get('count', 'n/a')} "
                    f"({_format_metric(item.get('false_positive_rate'))})"
                )
            lines.append(f"| {variant} | exact:{rule} | {cells[0]} | {cells[1]} |")
        for name, model_result in result["models"].items():
            cells = []
            for group in ("hard_negative", "random_negative"):
                count = sum(
                    run.get("negative_diagnostics", {}).get(group, {}).get("count", 0)
                    for run in model_result["runs"]
                )
                false_positives = sum(
                    run.get("negative_diagnostics", {}).get(group, {}).get("false_positives", 0)
                    for run in model_result["runs"]
                )
                rate = false_positives / count if count else None
                cells.append(
                    f"{false_positives} / {count} ({_format_metric(rate)})" if count else "n/a"
                )
            lines.append(f"| {variant} | {name} | {cells[0]} | {cells[1]} |")

    lines.extend(
        [
            "",
            "## Actual held-out error examples",
            "",
            (
                "False positives are ordered by highest predicted match score; false "
                "negatives by lowest predicted match score. Learned examples retain the "
                "seed that produced the error. Diagnostic labels are heuristic review "
                "hints, not adjudicated root causes."
            ),
            "",
            (
                "| Variant | Baseline | Seed | Error | Pair ID | Score | Diagnostic | "
                "Hard negative | Left: brand / title / description | "
                "Right: brand / title / description |"
            ),
            "|---|---|---:|---|---|---:|---|---|---|---|",
        ]
    )
    for variant, result in all_results.items():
        error_runs: list[tuple[str, str, list[dict[str, Any]]]] = []
        for rule, exact in result["exact_match"].items():
            error_runs.append(("exact:" + rule, "fixed", exact.get("error_examples", [])))
        for name, model_result in result["models"].items():
            for run in model_result["runs"]:
                error_runs.append(
                    (name, str(run.get("seed", "unknown")), run.get("error_examples", []))
                )
        for name, seed, examples in error_runs:
            for error_type in ("false_positive", "false_negative"):
                selected = [x for x in examples if x.get("error_type") == error_type]
                selected.sort(
                    key=lambda x: float(x.get("score", 0.0)),
                    reverse=error_type == "false_positive",
                )
                for item in selected[:2]:
                    original = item.get("original_values", {})
                    lines.append(
                        f"| {variant} | {name} | {seed} | {error_type} | "
                        f"{_report_text(item.get('pair_id'))} | "
                        f"{float(item.get('score', 0.0)):.4f} | "
                        f"{_report_text(item.get('diagnostic'))} | "
                        f"{'yes' if item.get('is_hard_negative') else 'no'} | "
                        f"{_report_side(original.get('left', {}))} | "
                        f"{_report_side(original.get('right', {}))} |"
                    )

    lines.extend(
        [
            "",
            "## Protocol and interpretation",
            "",
            (
                "- Predictive inputs are limited to brand, title and description. IDs, labels, "
                "split/evaluation metadata, source metadata, prices/currency and hard-negative "
                "flags are excluded from feature builders."
            ),
            (
                "- Word and character TF-IDF vocabularies are fitted on training offers only; "
                "regularization and thresholds are selected on validation."
            ),
            (
                "- The existing Magellan-style structured representation feeds Random Forest "
                "and XGBoost; class weights and scale_pos_weight are derived from training labels."
            ),
            (
                "- Candidate settings and XGBoost early stopping are chosen on validation only. "
                "Test data is not passed to fitting, vocabulary construction or selection."
            ),
            (
                "- All learned models and thresholds are frozen before test predictions. "
                "Exact-match rules are deterministic."
            ),
            (
                "- Learned-model metrics, predicted counts and confusion cells are mean ± sample "
                "standard deviation across seeds. Exact rules are single deterministic evaluations."
            ),
            (
                "- PR-AUC is average precision, not trapezoidal area. ROC-AUC is null for "
                "one-class test partitions."
            ),
            (
                "- Generated error labels are heuristics. The displayed examples support human "
                "review of variants, specification conflicts, aliases and incomplete records."
            ),
            "",
            "## Limitations and reproduction",
            "",
            (
                "Archive digests are pinned from the independent data-quality acquisition; "
                "WDC does not publish upstream checksums. ZIP CRC, download-manifest records, "
                "extraction manifests and selected partition hashes are verified before fitting."
            ),
            (
                "Three seeds provide descriptive variability estimates, not a significance test. "
                "This report excludes the 18 integrity-blocked seen/half-seen configurations "
                "and must not be represented as a completed 27-cell matrix."
            ),
            (
                "Any archive, extraction or partition hash mismatch fails before fitting; "
                "no synthetic or estimated results are substituted."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def run_variant(
    config: BenchmarkConfig,
    train: list[PairwiseExample],
    validation: list[PairwiseExample],
    test: list[PairwiseExample],
    output_root: Path,
    seeds: tuple[int, ...] = SEEDS,
    model_config: dict[str, Any] | None = None,
    overwrite: bool = False,
    archive_provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Train/evaluate one matrix cell, preserving completed outputs by default."""
    if config.task != "pairwise":
        raise ValueError("Classical pairwise baselines require task='pairwise'")
    _validate_seeds(seeds)
    _validate_model_config(model_config)
    _validate_split(train, config, "train")
    _validate_split(validation, config, "validation")
    _validate_split(test, config, "test")
    raise_for_errors(validate_splits(train, validation, test, config.evaluation))

    variant_dir = output_root / _variant_name(config)
    model_config = model_config or {}
    source_metadata = _source_metadata(train, validation, test)
    dataset_provenance = {"splits": source_metadata, **dict(archive_provenance or {})}
    implementation = _implementation_provenance()
    run_signature = _signature(
        {
            "benchmark": config.__dict__,
            "seeds": seeds,
            "model_config": model_config,
            "dataset_provenance": dataset_provenance,
            "implementation": implementation,
        }
    )
    result_path = variant_dir / "variant_results.json"
    progress_path = variant_dir / "variant_progress.json"

    if result_path.exists() and not overwrite:
        try:
            existing = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = {}
        if existing.get("status") == "complete" and existing.get("run_signature") == run_signature:
            artifact_paths = [variant_dir / "dataset_provenance.json"]
            exact_artifacts = (
                "predictions.jsonl",
                "error_examples.json",
                "representative_errors_for_manual_review.json",
                "negative_diagnostics.json",
                "timing.json",
                "metrics.json",
                "validation_metrics.json",
                "precision_recall_curve.json",
                "precision_recall_curve.png",
                "confusion_matrix.json",
                "confusion_matrix.png",
            )
            for rule in RULE_NAMES:
                rule_dir = variant_dir / "exact_match" / rule
                artifact_paths.extend(rule_dir / name for name in exact_artifacts)
            model_artifacts = (
                "predictions.jsonl",
                "metrics.json",
                "validation_metrics.json",
                "precision_recall_curve.json",
                "precision_recall_curve.png",
                "confusion_matrix.json",
                "confusion_matrix.png",
                "error_examples.json",
                "representative_errors_for_manual_review.json",
                "negative_diagnostics.json",
                "model_config.json",
                "timing.json",
            )
            for model_name, model_result in existing.get("models", {}).items():
                for model_run in model_result.get("runs", []):
                    model_dir = variant_dir / model_name / f"seed_{model_run['seed']}"
                    artifact_paths.append(Path(model_run["model_artifact"]))
                    artifact_paths.extend(model_dir / name for name in model_artifacts)
                    if model_run.get("feature_importance"):
                        artifact_paths.append(model_dir / "feature_importance.json")
            missing_artifacts = [str(path) for path in artifact_paths if not path.exists()]
            if not missing_artifacts:
                return cast(dict[str, Any], existing)
            raise FileExistsError(
                f"Completed variant {_variant_name(config)} is missing artifacts: "
                f"{missing_artifacts[:5]}; use --overwrite to rebuild it."
            )
        raise FileExistsError(
            f"Existing results for {_variant_name(config)} do not match this run. "
            "Use --overwrite to replace them explicitly."
        )

    if variant_dir.exists():
        progress: dict[str, Any] = {}
        if progress_path.exists():
            try:
                progress = json.loads(progress_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                progress = {}
        resumable_incomplete = (
            not result_path.exists()
            and progress.get("status") == "running"
            and progress.get("run_signature") == run_signature
        )
        if overwrite or resumable_incomplete:
            shutil.rmtree(variant_dir)
        else:
            raise FileExistsError(
                f"Output directory already exists for {_variant_name(config)} but is not "
                "a verified completed run. Use --overwrite after reviewing the directory."
            )

    variant_dir.mkdir(parents=True, exist_ok=True)
    _atomic_json(
        progress_path,
        {"status": "running", "run_signature": run_signature, "stage": "started"},
    )

    # The test split is not passed to any fitting, vocabulary-building,
    # candidate-search, early-stopping or threshold-selection function.
    fitted_models: list[tuple[str, Any, int, float]] = []
    tfidf_settings = model_config.get("tfidf", {})
    c_values = tuple(
        float(value) for value in tfidf_settings.get("c_values", (0.1, 1.0, 10.0))
    )
    word_ngram_range = cast(
        tuple[int, int],
        tuple(int(value) for value in tfidf_settings.get("word_ngram_range", (1, 2))),
    )
    character_ngram_range = cast(
        tuple[int, int],
        tuple(int(value) for value in tfidf_settings.get("character_ngram_range", (3, 5))),
    )
    for seed in seeds:
        for feature_mode, model_name in (
            ("word", "word_tfidf"),
            ("character", "character_tfidf"),
        ):
            fit_started = time.perf_counter()
            tfidf_model = fit_tfidf_model(
                train,
                validation,
                seed,
                c_values,
                word_ngram_range,
                character_ngram_range,
                feature_mode=feature_mode,
                class_weight=tfidf_settings.get("class_weight", "balanced"),
            )
            fitted_models.append(
                (model_name, tfidf_model, seed, time.perf_counter() - fit_started)
            )

        rf_settings = model_config.get("random_forest", {})
        rf_candidates = tuple(rf_settings["candidates"]) if "candidates" in rf_settings else None
        fit_started = time.perf_counter()
        rf_model = fit_random_forest(
            train,
            validation,
            seed,
            rf_candidates,
            rf_settings.get("class_weight", "balanced_subsample"),
        )
        fitted_models.append(
            ("magellan_random_forest", rf_model, seed, time.perf_counter() - fit_started)
        )

        xgb_settings = model_config.get("xgboost", {})
        xgb_candidates = tuple(xgb_settings["candidates"]) if "candidates" in xgb_settings else None
        fit_started = time.perf_counter()
        xgb_model = fit_xgboost(
            train,
            validation,
            seed,
            int(xgb_settings.get("early_stopping_rounds", 40)),
            xgb_candidates,
        )
        fitted_models.append(("xgboost", xgb_model, seed, time.perf_counter() - fit_started))

    _atomic_json(
        progress_path,
        {
            "status": "running",
            "run_signature": run_signature,
            "stage": "all_model_selection_complete_test_scoring_started",
        },
    )

    # All learned-model candidates, parameters and thresholds are fixed on
    # train/validation before any test metrics or predictions are computed.
    labels_validation = np.asarray([item.label for item in validation], dtype=np.int8)
    labels_test = np.asarray([item.label for item in test], dtype=np.int8)
    validation_exact_started = time.perf_counter()
    validation_predictions = exact_match_predictions(validation)
    validation_exact_seconds = time.perf_counter() - validation_exact_started
    test_exact_started = time.perf_counter()
    test_predictions = exact_match_predictions(test)
    test_exact_seconds = time.perf_counter() - test_exact_started
    exact_results: dict[str, Any] = {}
    for rule in RULE_NAMES:
        rule_errors = error_examples(test, labels_test, test_predictions[rule].astype(float), 0.5)
        rule_representatives = representative_errors(rule_errors, limit_per_type=10)
        rule_diagnostics = negative_diagnostics(
            test, labels_test, test_predictions[rule].astype(float), 0.5
        )
        exact_timing = {
            "validation_exact_seconds_all_rules": float(validation_exact_seconds),
            "test_inference_seconds_all_rules": float(test_exact_seconds),
            "test_milliseconds_per_pair_all_rules": float(test_exact_seconds * 1000 / len(test)),
            "test_pairs_per_second_all_rules": (
                float(len(test) / test_exact_seconds) if test_exact_seconds > 0 else None
            ),
            "test_pair_count": len(test),
        }
        exact_results[rule] = {
            "validation": _json_safe(
                binary_metrics(labels_validation, validation_predictions[rule], 0.5)
            ),
            "test": _json_safe(binary_metrics(labels_test, test_predictions[rule], 0.5)),
            "error_examples": rule_errors,
            "representative_errors_for_manual_review": rule_representatives,
            "negative_diagnostics": rule_diagnostics,
            "timing": exact_timing,
        }
        rule_dir = variant_dir / "exact_match" / rule
        rule_dir.mkdir(parents=True, exist_ok=True)
        _save_predictions(
            rule_dir / "predictions.jsonl",
            test,
            labels_test,
            test_predictions[rule].astype(float),
            0.5,
        )
        write_json(rule_dir / "metrics.json", exact_results[rule]["test"])
        write_json(rule_dir / "validation_metrics.json", exact_results[rule]["validation"])
        write_json(rule_dir / "error_examples.json", rule_errors)
        write_json(
            rule_dir / "representative_errors_for_manual_review.json",
            rule_representatives,
        )
        write_json(rule_dir / "negative_diagnostics.json", rule_diagnostics)
        write_json(rule_dir / "timing.json", exact_timing)
        rule_curve = precision_recall_data(labels_test, test_predictions[rule].astype(float))
        write_json(rule_dir / "precision_recall_curve.json", rule_curve)
        _save_pr_curve(rule_dir / "precision_recall_curve.png", rule_curve)
        _save_confusion_matrix(
            rule_dir / "confusion_matrix.png",
            exact_results[rule]["test"]["confusion_matrix"],
        )
        write_json(
            rule_dir / "confusion_matrix.json",
            exact_results[rule]["test"]["confusion_matrix"],
        )

    source_metadata = _source_metadata(train, validation, test)
    _atomic_json(
        variant_dir / "dataset_provenance.json",
        {"benchmark": config.__dict__, **dataset_provenance},
    )

    result: dict[str, Any] = {
        "status": "running",
        "run_signature": run_signature,
        "benchmark": config.__dict__,
        "dataset_provenance": dataset_provenance,
        "model_config": model_config,
        "seeds": list(seeds),
        "metric_definitions": METRIC_DEFINITIONS,
        "implementation": implementation,
        "exact_match": exact_results,
        "models": {
            name: {"runs": [], "summary": {}}
            for name in (
                "word_tfidf",
                "character_tfidf",
                "magellan_random_forest",
                "xgboost",
            )
        },
    }
    for model_name, model, seed, fit_seconds in fitted_models:
        result["models"][model_name]["runs"].append(
            _run_one_model(model_name, model, test, variant_dir, seed, fit_seconds)
        )
    for model_results in result["models"].values():
        model_results["summary"] = _summarize_runs(model_results["runs"])

    result["status"] = "complete"
    _atomic_json(result_path, result)
    _atomic_json(
        progress_path,
        {"status": "complete", "run_signature": run_signature, "stage": "complete"},
    )
    return cast(dict[str, Any], _json_safe(result))


def run_benchmark_matrix(
    load_split: Callable[[BenchmarkConfig, SplitName], list[PairwiseExample]],
    output_root: Path = Path("reports/results/classical_unseen"),
    seeds: tuple[int, ...] = SEEDS,
    model_config: dict[str, Any] | None = None,
    overwrite: bool = False,
    evaluation_modes: tuple[EvaluationConfig, ...] | None = None,
    archive_provenance: Mapping[str, Mapping[str, Any]] | None = None,
    report_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Run/resume only the nine source-integrity-approved unseen configurations."""
    _validate_seeds(seeds)
    _validate_model_config(model_config)
    configs = select_benchmark_configs(model_config, evaluation_modes)
    selected_modes: tuple[EvaluationConfig, ...] = ("unseen",)
    is_full_matrix = False
    variants = [_variant_name(config) for config in configs]
    expected_count = 9
    if len(configs) != expected_count:
        raise ValueError(f"Selected run expected {expected_count} variants, got {len(configs)}")
    if archive_provenance is not None:
        missing = set(variants) - set(archive_provenance)
        if missing:
            raise ValueError(f"Missing archive/partition provenance for {sorted(missing)}")

    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "matrix_manifest.json"
    implementation = _implementation_provenance()
    archive_evidence = dict(archive_provenance or {})
    matrix_signature = _signature(
        {
            "matrix": (model_config or {}).get("benchmark_matrix", {}),
            "seeds": seeds,
            "model_config": model_config or {},
            "run_scope": "full_27" if is_full_matrix else "evaluation_mode_subset",
            "evaluation_modes": selected_modes,
            "variants": variants,
            "archive_provenance": archive_evidence,
            "implementation": implementation,
        }
    )
    context = {
        "run_signature": matrix_signature,
        "run_scope": "full_27" if is_full_matrix else "evaluation_mode_subset",
        "evaluation_modes": list(selected_modes),
        "is_full_matrix": is_full_matrix,
        "full_matrix_expected_variant_count": 27,
        "expected_variant_count": expected_count,
        "expected_variants": variants,
        "seeds": list(seeds),
        "model_config": model_config or {},
        "archive_provenance": archive_evidence,
        "implementation": implementation,
    }

    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = {}
        if manifest.get("run_signature") != matrix_signature and not overwrite:
            raise FileExistsError(
                f"Existing matrix manifest in {output_root} belongs to a different run. "
                "Use --overwrite after reviewing it."
            )
    else:
        aggregates = (
            "exact_match.json",
            "word_tfidf_results.json",
            "character_tfidf_results.json",
            "magellan_results.json",
            "xgboost_results.json",
        )
        if any((output_root / name).exists() for name in aggregates) and not overwrite:
            raise FileExistsError(
                "Aggregate result files exist without a matching matrix manifest; "
                "use --overwrite after reviewing existing results."
            )
    if overwrite:
        manifest = {}
    completed = (
        set(manifest.get("completed_variants", []))
        if manifest.get("run_signature") == matrix_signature
        else set()
    )

    # Load and validate all selected partitions before the first model fit.
    loaded: dict[
        str,
        tuple[list[PairwiseExample], list[PairwiseExample], list[PairwiseExample]],
    ] = {}
    for config in configs:
        variant = _variant_name(config)
        train = load_split(config, "train")
        validation = load_split(config, "validation")
        test = load_split(config, "test")
        _validate_split(train, config, "train")
        _validate_split(validation, config, "validation")
        _validate_split(test, config, "test")
        raise_for_errors(validate_splits(train, validation, test, config.evaluation))

        if archive_provenance is not None:
            partitions = archive_provenance[variant].get("partitions", {})
            observed = _source_metadata(train, validation, test)
            for split in ("train", "validation", "test"):
                expected = partitions.get(split, {})
                current = observed[split]
                if (
                    expected.get("sha256") not in current["source_sha256"]
                    or expected.get("path") not in current["source_files"]
                    or expected.get("rows") != current["rows"]
                ):
                    raise ValueError(
                        f"Loaded {split} partition provenance disagrees with approved "
                        f"archive/extraction evidence for {variant}"
                    )
        loaded[variant] = (train, validation, test)

    _atomic_json(
        manifest_path,
        {
            **context,
            "status": "running",
            "completed_variants": sorted(completed),
            "full_matrix_complete": False,
        },
    )
    results: dict[str, dict[str, Any]] = {}
    outputs: dict[str, dict[str, Any]] = {
        "exact_match": {},
        "word_tfidf_results": {},
        "character_tfidf_results": {},
        "magellan_results": {},
        "xgboost_results": {},
    }
    for config in configs:
        variant = _variant_name(config)
        train, validation, test = loaded[variant]
        result = run_variant(
            config,
            train,
            validation,
            test,
            output_root,
            seeds,
            model_config,
            overwrite=overwrite,
            archive_provenance=archive_evidence.get(variant),
        )
        results[variant] = result
        outputs["exact_match"][variant] = result["exact_match"]
        for key, target in (
            ("word_tfidf", "word_tfidf_results"),
            ("character_tfidf", "character_tfidf_results"),
            ("magellan_random_forest", "magellan_results"),
            ("xgboost", "xgboost_results"),
        ):
            outputs[target][variant] = result["models"][key]
        completed.add(variant)
        _atomic_json(
            manifest_path,
            {
                **context,
                "status": "running",
                "completed_variants": sorted(completed),
                "full_matrix_complete": False,
            },
        )

    for name, content in outputs.items():
        _atomic_json(output_root / f"{name}.json", content)
    final_report = report_path or output_root / "classical_comparison_report.md"
    final_report.parent.mkdir(parents=True, exist_ok=True)
    final_report.write_text(
        _render_comparison_report(results, seeds, matrix_signature, selected_modes),
        encoding="utf-8",
    )
    _atomic_json(
        manifest_path,
        {
            **context,
            "status": "complete",
            "completed_variants": sorted(completed),
            "full_matrix_complete": bool(is_full_matrix and len(completed) == 27),
            "metric_definitions": METRIC_DEFINITIONS,
            "summary_files": [
                "exact_match.json",
                "word_tfidf_results.json",
                "character_tfidf_results.json",
                "magellan_results.json",
                "xgboost_results.json",
                str(final_report),
            ],
        },
    )
    return results
