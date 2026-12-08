"""Reproducible, resumable execution for the classical pairwise baseline matrix."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import platform
import shutil
import sys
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
    for source_object in source_objects:
        source_path = inspect.getsourcefile(source_object)
        if source_path:
            source_paths.add(Path(source_path).resolve())

    source_digests = {}
    for source_path in sorted(source_paths, key=lambda item: str(item)):
        digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
        source_digests[source_path.name] = digest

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
) -> dict[str, Any]:
    labels = np.asarray([item.label for item in test], dtype=np.int8)
    scores = model.predict_scores(test)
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
    write_json(
        model_dir / "error_examples.json",
        error_examples(test, labels, scores, threshold),
    )
    write_json(
        model_dir / "negative_diagnostics.json",
        negative_diagnostics(test, labels, scores, threshold),
    )
    _save_pr_curve(model_dir / "precision_recall_curve.png", curve)
    importance = model.feature_importance() if hasattr(model, "feature_importance") else {}
    if importance:
        write_json(model_dir / "feature_importance.json", importance)
    parameters = getattr(model, "parameters", {"C": getattr(model, "selected_c", None)})
    config = {
        "model": model_name,
        "seed": seed,
        "threshold": threshold,
        "parameters": parameters,
        "class_weight": getattr(model, "class_weight", None),
        "model_artifact": str(model_path),
    }
    write_json(model_dir / "model_config.json", _json_safe(config))
    return {
        "seed": seed,
        "validation": _json_safe(validation_metrics),
        "test": _json_safe(metrics),
        "parameters": _json_safe(parameters),
        "model_artifact": str(model_path),
        "feature_importance": _json_safe(importance),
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
    return summary


def _format_metric(value: float | None, std: float | None = None) -> str:
    if value is None:
        return "n/a"
    if std is None:
        return f"{value:.4f}"
    return f"{value:.4f} ± {std:.4f}"


def _render_comparison_report(
    all_results: Mapping[str, Mapping[str, Any]],
    seeds: tuple[int, ...],
    matrix_signature: str,
) -> str:
    lines = [
        "# Classical WDC Products pairwise baseline comparison",
        "",
        f"- Matrix signature: `{matrix_signature}`",
        f"- Configurations completed: {len(all_results)} / 27",
        f"- Random seeds: {', '.join(str(seed) for seed in seeds)}",
        "- Evaluation: fixed official test partition per matrix variant; no test-based selection",
        "",
        "## Test-set comparison",
        "",
        (
            "| Variant | Baseline | N | Positive / negative support | Precision | Recall | "
            "F1 | PR-AUC (AP) | ROC-AUC | FPR | FNR |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    metric_names = (
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "roc_auc",
        "false_positive_rate",
        "false_negative_rate",
    )

    for variant, result in all_results.items():
        for rule, exact in result["exact_match"].items():
            metrics = exact["test"]
            lines.append(
                f"| {variant} | exact:{rule} | {metrics['n_examples']} | "
                f"{metrics['positive_support']} / {metrics['negative_support']} | "
                + " | ".join(_format_metric(metrics[name]) for name in metric_names)
                + " |"
            )
        for model_name, model_result in result["models"].items():
            runs = model_result["runs"]
            support = runs[0]["test"] if runs else {}
            summary = model_result["summary"]
            lines.append(
                f"| {variant} | {model_name} | {support.get('n_examples', 'n/a')} | "
                f"{support.get('positive_support', 'n/a')} / "
                f"{support.get('negative_support', 'n/a')} | "
                + " | ".join(
                    _format_metric(
                        summary[name]["mean"],
                        summary[name]["std"],
                    )
                    for name in metric_names
                )
                + " |"
            )

    lines.extend(
        [
            "",
            "## Methodology and interpretation",
            "",
            "- Exact rules use fixed identity-only comparisons and have no learned threshold.",
            (
                "- TF-IDF plus logistic regression, Random Forest and XGBoost are fitted on "
                "training data; their hyperparameters and thresholds are selected using "
                "validation data only."
            ),
            (
                "- TF-IDF vocabularies are fitted on training offers only. All predictive "
                "features use brand, title and description; prices, currency, identifiers, "
                "labels, cluster IDs, source metadata and hard-negative flags are excluded."
            ),
            (
                "- Training class imbalance is handled using balanced logistic regression "
                "and Random Forest weights, plus XGBoost `scale_pos_weight` derived only "
                "from training labels."
            ),
            (
                "- For learned models, metric values are the mean across configured seeds "
                "and the displayed ± value is the sample standard deviation. Exact-rule "
                "metrics are single deterministic evaluations."
            ),
            (
                "- Precision, recall, F1, false-positive rate and false-negative rate use "
                "the positive match class (label 1). PR-AUC is average precision, not "
                "trapezoidal area; ROC-AUC is undefined and recorded as null for a one-class "
                "test split."
            ),
            (
                "- Each metric JSON records example count, positive/negative supports, "
                "predicted-class counts, confusion-matrix cells and denominator counts."
            ),
            (
                "- Completed variants are reusable only when benchmark config, seeds, "
                "source-file checksums, source-code checksums and relevant package versions "
                "match the saved run signature."
            ),
            "",
            "## Limitations",
            "",
            (
                "Synthetic unit fixtures validate implementation behaviour only. They are "
                "not WDC benchmark evidence. This report contains empirical comparisons "
                "only after the official source partitions have been loaded and all 27 matrix "
                "cells have completed. Missing or ambiguous partitions must fail visibly; "
                "no substitute or estimated result is permitted."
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
    implementation = _implementation_provenance()
    run_signature = _signature(
        {
            "benchmark": config.__dict__,
            "seeds": seeds,
            "model_config": model_config,
            "dataset_provenance": source_metadata,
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
                "negative_diagnostics.json",
                "model_config.json",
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
    fitted_models: list[tuple[str, Any, int]] = []
    for seed in seeds:
        tfidf_settings = model_config.get("tfidf", {})
        tfidf_model = fit_tfidf_model(
            train,
            validation,
            seed,
            tuple(float(value) for value in tfidf_settings.get("c_values", (0.1, 1.0, 10.0))),
            cast(
                tuple[int, int],
                tuple(int(value) for value in tfidf_settings.get("word_ngram_range", (1, 2))),
            ),
            cast(
                tuple[int, int],
                tuple(int(value) for value in tfidf_settings.get("character_ngram_range", (3, 5))),
            ),
            tfidf_settings.get("class_weight", "balanced"),
        )
        fitted_models.append(("tfidf", tfidf_model, seed))

        rf_settings = model_config.get("random_forest", {})
        rf_candidates = tuple(rf_settings["candidates"]) if "candidates" in rf_settings else None
        rf_model = fit_random_forest(
            train,
            validation,
            seed,
            rf_candidates,
            rf_settings.get("class_weight", "balanced_subsample"),
        )
        fitted_models.append(("magellan_random_forest", rf_model, seed))

        xgb_settings = model_config.get("xgboost", {})
        xgb_candidates = tuple(xgb_settings["candidates"]) if "candidates" in xgb_settings else None
        xgb_model = fit_xgboost(
            train,
            validation,
            seed,
            int(xgb_settings.get("early_stopping_rounds", 40)),
            xgb_candidates,
        )
        fitted_models.append(("xgboost", xgb_model, seed))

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
    validation_predictions = exact_match_predictions(validation)
    test_predictions = exact_match_predictions(test)
    exact_results: dict[str, Any] = {}
    for rule in RULE_NAMES:
        exact_results[rule] = {
            "validation": _json_safe(
                binary_metrics(labels_validation, validation_predictions[rule], 0.5)
            ),
            "test": _json_safe(binary_metrics(labels_test, test_predictions[rule], 0.5)),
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
        {"benchmark": config.__dict__, "splits": source_metadata},
    )

    result: dict[str, Any] = {
        "status": "running",
        "run_signature": run_signature,
        "benchmark": config.__dict__,
        "dataset_provenance": source_metadata,
        "model_config": model_config,
        "seeds": list(seeds),
        "metric_definitions": METRIC_DEFINITIONS,
        "implementation": implementation,
        "exact_match": exact_results,
        "models": {
            name: {"runs": [], "summary": {}}
            for name in ("tfidf", "magellan_random_forest", "xgboost")
        },
    }
    for model_name, model, seed in fitted_models:
        result["models"][model_name]["runs"].append(
            _run_one_model(model_name, model, test, variant_dir, seed)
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
    output_root: Path = Path("reports/results"),
    seeds: tuple[int, ...] = SEEDS,
    model_config: dict[str, Any] | None = None,
    overwrite: bool = False,
) -> dict[str, dict[str, Any]]:
    """Run/resume all 27 variants and persist a completion manifest."""
    _validate_seeds(seeds)
    _validate_model_config(model_config)
    configs = benchmark_configs(model_config)
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "matrix_manifest.json"
    implementation = _implementation_provenance()
    matrix_signature = _signature(
        {
            "matrix": (model_config or {}).get("benchmark_matrix", {}),
            "seeds": seeds,
            "model_config": model_config or {},
            "variants": [_variant_name(config) for config in configs],
            "implementation": implementation,
        }
    )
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
        aggregate_paths = [
            output_root / name
            for name in (
                "exact_match.json",
                "tfidf_results.json",
                "magellan_results.json",
                "xgboost_results.json",
            )
        ]
        if any(path.exists() for path in aggregate_paths) and not overwrite:
            raise FileExistsError(
                "Aggregate classical result files exist without a matching matrix manifest; "
                "use --overwrite after reviewing the existing results."
            )

    if overwrite:
        manifest = {}
    completed_variants = (
        set(manifest.get("completed_variants", []))
        if manifest.get("run_signature") == matrix_signature
        else set()
    )
    _atomic_json(
        manifest_path,
        {
            "status": "running",
            "run_signature": matrix_signature,
            "expected_variants": [_variant_name(config) for config in configs],
            "completed_variants": sorted(completed_variants),
            "seeds": list(seeds),
            "model_config": model_config or {},
            "implementation": implementation,
        },
    )

    all_results: dict[str, dict[str, Any]] = {}
    result_files: dict[str, dict[str, Any]] = {
        "exact_match": {},
        "tfidf_results": {},
        "magellan_results": {},
        "xgboost_results": {},
    }
    for config in configs:
        train = load_split(config, "train")
        validation = load_split(config, "validation")
        test = load_split(config, "test")
        variant = _variant_name(config)
        result = run_variant(
            config,
            train,
            validation,
            test,
            output_root,
            seeds,
            model_config,
            overwrite=overwrite,
        )
        all_results[variant] = result
        result_files["exact_match"][variant] = result["exact_match"]
        for key, target in (
            ("tfidf", "tfidf_results"),
            ("magellan_random_forest", "magellan_results"),
            ("xgboost", "xgboost_results"),
        ):
            result_files[target][variant] = result["models"][key]
        completed_variants.add(variant)
        _atomic_json(
            manifest_path,
            {
                "status": "running",
                "run_signature": matrix_signature,
                "expected_variants": [_variant_name(item) for item in configs],
                "completed_variants": sorted(completed_variants),
                "seeds": list(seeds),
                "model_config": model_config or {},
                "implementation": implementation,
            },
        )

    for name, result_content in result_files.items():
        _atomic_json(output_root / f"{name}.json", result_content)
    report_path = output_root / "classical_comparison_report.md"
    report_path.write_text(
        _render_comparison_report(all_results, seeds, matrix_signature),
        encoding="utf-8",
    )
    _atomic_json(
        manifest_path,
        {
            "status": "complete",
            "run_signature": matrix_signature,
            "expected_variants": [_variant_name(config) for config in configs],
            "completed_variants": sorted(completed_variants),
            "seeds": list(seeds),
            "model_config": model_config or {},
            "implementation": implementation,
            "metric_definitions": METRIC_DEFINITIONS,
            "summary_files": [
                "exact_match.json",
                "tfidf_results.json",
                "magellan_results.json",
                "xgboost_results.json",
                "classical_comparison_report.md",
            ],
        },
    )
    return all_results
