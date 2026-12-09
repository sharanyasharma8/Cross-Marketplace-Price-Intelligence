"""Reproducible execution and artifact writing for the classical baseline suite."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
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


def benchmark_configs() -> list[BenchmarkConfig]:
    """Return the 27 official pairwise benchmark configurations."""
    return [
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


def select_benchmark_configs(
    evaluation_modes: tuple[EvaluationConfig, ...] | None = None,
) -> list[BenchmarkConfig]:
    """Select only the nine source-integrity-approved unseen configurations."""
    requested = evaluation_modes or ("unseen",)
    if requested != ("unseen",):
        raise ValueError(
            "Current WDC Products source-integrity evidence approves only unseen "
            "configurations for scoring; seen and half-seen are blocked."
        )
    selected = [config for config in benchmark_configs() if config.evaluation == "unseen"]
    if len(selected) != 9:
        raise RuntimeError(f"Expected nine approved unseen configurations, found {len(selected)}")
    return selected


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


def _variant_name(config: BenchmarkConfig) -> str:
    return f"{config.corner_case_percent}_{config.development_size}_{config.evaluation}"


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating | float):
        return float(value) if math.isfinite(float(value)) else None
    return value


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
    joblib.dump(model, model_path)
    _save_predictions(model_dir / "predictions.jsonl", test, labels, scores, threshold)
    write_json(model_dir / "metrics.json", _json_safe(metrics))
    write_json(model_dir / "validation_metrics.json", _json_safe(validation_metrics))
    write_json(model_dir / "precision_recall_curve.json", _json_safe(curve))
    write_json(model_dir / "confusion_matrix.json", metrics["confusion_matrix"])
    _save_confusion_matrix(model_dir / "confusion_matrix.png", metrics["confusion_matrix"])
    write_json(model_dir / "error_examples.json", error_examples(test, labels, scores, threshold))
    write_json(
        model_dir / "negative_diagnostics.json",
        negative_diagnostics(test, labels, scores, threshold),
    )
    _save_pr_curve(model_dir / "precision_recall_curve.png", curve)
    importance = model.feature_importance() if hasattr(model, "feature_importance") else {}
    if importance:
        write_json(model_dir / "feature_importance.json", importance)
    config = {
        "model": model_name,
        "seed": seed,
        "threshold": threshold,
        "parameters": getattr(model, "parameters", {"C": getattr(model, "selected_c", None)}),
        "model_artifact": str(model_path),
    }
    write_json(model_dir / "model_config.json", _json_safe(config))
    return {
        "seed": seed,
        "validation": _json_safe(validation_metrics),
        "test": _json_safe(metrics),
        "parameters": _json_safe(config["parameters"]),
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


def run_variant(
    config: BenchmarkConfig,
    train: list[PairwiseExample],
    validation: list[PairwiseExample],
    test: list[PairwiseExample],
    output_root: Path,
    seeds: tuple[int, ...] = SEEDS,
    model_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train/evaluate all four baseline approaches on one unchanged benchmark variant."""
    if config.task != "pairwise":
        raise ValueError("Classical pairwise baselines require task='pairwise'")
    _validate_split(train, config, "train")
    _validate_split(validation, config, "validation")
    _validate_split(test, config, "test")
    raise_for_errors(validate_splits(train, validation, test, config.evaluation))
    variant_dir = output_root / _variant_name(config)
    model_config = model_config or {}
    labels_validation = np.asarray([item.label for item in validation], dtype=np.int8)
    labels_test = np.asarray([item.label for item in test], dtype=np.int8)

    exact_results: dict[str, Any] = {}
    for rule in RULE_NAMES:
        validation_predictions = exact_match_predictions(validation)[rule]
        test_predictions = exact_match_predictions(test)[rule]
        exact_results[rule] = {
            "validation": _json_safe(
                binary_metrics(labels_validation, validation_predictions, 0.5)
            ),
            "test": _json_safe(binary_metrics(labels_test, test_predictions, 0.5)),
        }
        rule_dir = variant_dir / "exact_match" / rule
        rule_dir.mkdir(parents=True, exist_ok=True)
        _save_predictions(
            rule_dir / "predictions.jsonl",
            test,
            labels_test,
            test_predictions.astype(float),
            0.5,
        )
        write_json(rule_dir / "metrics.json", exact_results[rule]["test"])
        write_json(rule_dir / "validation_metrics.json", exact_results[rule]["validation"])
        rule_curve = precision_recall_data(labels_test, test_predictions.astype(float))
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

    source_metadata = {
        split: {
            "source_files": sorted({item.metadata.source_file for item in examples}),
            "source_sha256": sorted(
                {item.metadata.source_sha256 for item in examples if item.metadata.source_sha256}
            ),
            "rows": len(examples),
        }
        for split, examples in (("train", train), ("validation", validation), ("test", test))
    }
    write_json(
        variant_dir / "dataset_provenance.json",
        {"benchmark": config.__dict__, "splits": source_metadata},
    )

    result: dict[str, Any] = {
        "benchmark": config.__dict__,
        "dataset_provenance": source_metadata,
        "model_config": model_config,
        "seeds": list(seeds),
        "exact_match": exact_results,
        "models": {},
    }
    for model_name in ("tfidf", "magellan_random_forest", "xgboost"):
        result["models"][model_name] = {"runs": [], "summary": {}}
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
        )
        result["models"]["tfidf"]["runs"].append(
            _run_one_model("tfidf", tfidf_model, test, variant_dir, seed)
        )
        rf_settings = model_config.get("random_forest", {})
        rf_candidates = tuple(rf_settings["candidates"]) if "candidates" in rf_settings else None
        rf_model = fit_random_forest(train, validation, seed, rf_candidates)
        result["models"]["magellan_random_forest"]["runs"].append(
            _run_one_model("magellan_random_forest", rf_model, test, variant_dir, seed)
        )
        xgb_settings = model_config.get("xgboost", {})
        xgb_candidates = tuple(xgb_settings["candidates"]) if "candidates" in xgb_settings else None
        xgb_model = fit_xgboost(
            train,
            validation,
            seed,
            int(xgb_settings.get("early_stopping_rounds", 40)),
            xgb_candidates,
        )
        result["models"]["xgboost"]["runs"].append(
            _run_one_model("xgboost", xgb_model, test, variant_dir, seed)
        )
    for model_results in result["models"].values():
        model_results["summary"] = _summarize_runs(model_results["runs"])
    write_json(variant_dir / "variant_results.json", _json_safe(result))
    return cast(dict[str, Any], _json_safe(result))


def run_benchmark_matrix(
    load_split: Callable[[BenchmarkConfig, SplitName], list[PairwiseExample]],
    output_root: Path = Path("reports/results/classical_unseen"),
    seeds: tuple[int, ...] = SEEDS,
    model_config: dict[str, Any] | None = None,
    evaluation_modes: tuple[EvaluationConfig, ...] | None = None,
) -> dict[str, dict[str, Any]]:
    """Run the nine source-integrity-approved unseen configurations."""
    all_results: dict[str, dict[str, Any]] = {}
    result_files: dict[str, dict[str, Any]] = {
        "exact_match": {},
        "tfidf_results": {},
        "magellan_results": {},
        "xgboost_results": {},
    }
    selected_configs = select_benchmark_configs(evaluation_modes)
    for config in selected_configs:
        train = load_split(config, "train")
        validation = load_split(config, "validation")
        test = load_split(config, "test")
        variant = f"{config.corner_case_percent}_{config.development_size}_{config.evaluation}"
        result = run_variant(config, train, validation, test, output_root, seeds, model_config)
        all_results[variant] = result
        result_files["exact_match"][variant] = result["exact_match"]
        for key, target in (
            ("tfidf", "tfidf_results"),
            ("magellan_random_forest", "magellan_results"),
            ("xgboost", "xgboost_results"),
        ):
            result_files[target][variant] = result["models"][key]
    for name, result_content in result_files.items():
        write_json(output_root / f"{name}.json", result_content)
    write_json(
        output_root / "matrix_manifest.json",
        {
            "status": "complete_for_approved_scope" if len(all_results) == 9 else "incomplete",
            "scope": "unseen_only",
            "expected_configurations": 9,
            "completed_configurations": len(all_results),
            "full_matrix_expected_configurations": 27,
            "full_matrix_complete": False,
            "scored_evaluation_modes": ["unseen"],
            "blocked_evaluation_modes": ["seen", "half-seen"],
            "seeds": list(seeds),
            "configurations": sorted(all_results),
        },
    )
    if len(all_results) != 9:
        raise RuntimeError(
            f"Approved unseen benchmark incomplete: {len(all_results)}/9 configurations."
        )
    return all_results
