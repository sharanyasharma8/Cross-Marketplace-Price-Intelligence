"""Run a train/validation-only structured identity feature ablation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, cast

import numpy as np

from product_resolution.calibration.decisions import apply_decision_policy, select_thresholds
from product_resolution.calibration.metrics import calibration_metrics
from product_resolution.classical.development_splits import extract_development_members
from product_resolution.classical.evaluation import (
    binary_metrics,
    error_examples,
    negative_diagnostics,
    representative_errors,
)
from product_resolution.classical.identity_attributes import (
    ATTRIBUTE_NAMES,
    COMPARISON_STATES,
    compare_attribute,
    extract_identity_attributes,
)
from product_resolution.classical.models import fit_random_forest, fit_xgboost
from product_resolution.classical.provenance import APPROVED_ARCHIVES
from product_resolution.classical.structured import structured_feature_names
from product_resolution.classical.tfidf import TfidfMode, fit_tfidf_model
from product_resolution.download import download_archive
from product_resolution.loader import load_benchmark_split
from product_resolution.resolution.cluster_metrics import clustering_metrics
from product_resolution.resolution.clustering import constrained_union_find
from product_resolution.retrieval.common import offer_id
from product_resolution.schema import BenchmarkConfig, PairwiseExample
from product_resolution.validation import validate_pairwise, validate_split_overlap

SEEDS = (42, 123, 2026)
FIXED_RF_CANDIDATE = (
    {
        "n_estimators": 150,
        "max_depth": None,
        "min_samples_leaf": 2,
        "max_features": "sqrt",
    },
)
GROUP_PROFILES = (
    "typed_model",
    "typed_specs",
    "typed_pack",
    "typed_variants",
    "typed_all",
    "typed_without_model",
    "typed_without_specs",
    "typed_without_pack",
    "typed_without_variants",
    "typed_without_product_type",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load_development(
    data_root: Path,
) -> tuple[list[PairwiseExample], list[PairwiseExample], dict[str, Any]]:
    """Load train and validation only; the held-out partition is never opened."""
    config = BenchmarkConfig("pairwise", 50, "small", "unseen")
    archive = download_archive("50pair", data_root)
    expected = APPROVED_ARCHIVES["50pair"]
    digest = _sha256(archive)
    if archive.stat().st_size != expected["size_bytes"] or digest != expected["sha256"]:
        raise ValueError("Downloaded 50pair archive does not match the approved source hash/size.")
    extracted_root = extract_development_members(archive, data_root, config)

    loaded: dict[str, list[PairwiseExample]] = {}
    split_provenance: dict[str, dict[str, Any]] = {}
    for split in ("train", "validation"):
        rows = load_benchmark_split(extracted_root, config, split)
        if not rows or not all(isinstance(row, PairwiseExample) for row in rows):
            raise TypeError(f"Expected non-empty pairwise {split} records.")
        pairs = cast(list[PairwiseExample], list(rows))
        errors = validate_pairwise(pairs)
        if errors:
            raise ValueError(f"{split} partition failed pairwise validation: {errors[:10]}")
        loaded[split] = pairs
        source_path = Path(pairs[0].metadata.source_file)
        source_hash = _sha256(source_path)
        if any(
            row.metadata.source_file != str(source_path)
            or row.metadata.source_sha256 != pairs[0].metadata.source_sha256
            for row in pairs
        ):
            raise ValueError(f"{split} rows contain inconsistent partition provenance.")
        split_provenance[split] = {
            "path": str(source_path),
            "sha256": source_hash,
            "row_count": len(pairs),
            "metadata_sha256": pairs[0].metadata.source_sha256,
        }

    overlap_errors = validate_split_overlap(loaded["train"], loaded["validation"], "validation")
    if overlap_errors:
        raise ValueError(f"Train/validation overlap check failed: {overlap_errors[:10]}")

    provenance = {
        "benchmark": asdict(config),
        "archive": {
            "name": "50pair",
            "url": (
                "https://data.dws.informatik.uni-mannheim.de/largescaleproductcorpus/"
                "data/wdc-products/50pair.zip"
            ),
            "size_bytes": archive.stat().st_size,
            "sha256": digest,
            "approved_sha256": expected["sha256"],
        },
        "partitions": split_provenance,
        "partitions_opened": ["train", "validation"],
        "heldout_test_rows_loaded": 0,
        "heldout_test_partition_parsed": False,
        "heldout_test_members_extracted": 0,
        "archive_member_policy": (
            "Only the uniquely selected train and validation members were extracted "
            "and deserialized. The archive integrity check may read ZIP member bytes "
            "solely for CRC validation; held-out test rows are never parsed."
        ),
    }
    return loaded["train"], loaded["validation"], provenance


def _cluster_validation(
    validation: list[PairwiseExample],
    scores: np.ndarray,
    match_threshold: float,
) -> dict[str, Any]:
    """Evaluate clustering on the observed validation pair graph only."""
    offers: dict[str, Any] = {}
    edges = []
    for pair, score in zip(validation, scores, strict=True):
        for offer in (pair.left, pair.right):
            identifier = offer_id(offer)
            offers.setdefault(identifier, offer)
        if float(score) >= match_threshold:
            edges.append(
                {
                    "left_id": offer_id(pair.left),
                    "right_id": offer_id(pair.right),
                    "score": float(score),
                }
            )
    ordered_ids = sorted(offers)
    ordered_offers = [offers[identifier] for identifier in ordered_ids]
    groups = constrained_union_find(ordered_offers, edges, threshold=match_threshold)
    truth = [offers[identifier].product_entity_id for identifier in ordered_ids]
    if any(value is None for value in truth):
        raise ValueError("Validation clustering diagnostics require ground-truth entity IDs.")
    predicted = [groups[identifier] for identifier in ordered_ids]
    metrics = clustering_metrics(truth, predicted, offer_ids=ordered_ids)
    metrics["validation_graph_edge_count"] = len(edges)
    metrics["diagnostic_scope"] = (
        "Observed validation pair graph only; not an end-to-end catalogue clustering benchmark."
    )
    return metrics


def _evaluate(
    model_name: str,
    model: Any,
    validation: list[PairwiseExample],
    seed: int,
    fit_seconds: float,
    attribute_states: dict[str, list[str]],
    include_clustering: bool = False,
) -> dict[str, Any]:
    labels = np.asarray([pair.label for pair in validation], dtype=np.int8)
    started = time.perf_counter()
    scores = np.asarray(model.predict_scores(validation), dtype=np.float64)
    inference_seconds = time.perf_counter() - started
    if scores.shape != labels.shape or not np.isfinite(scores).all():
        raise ValueError(f"{model_name} returned invalid validation scores.")
    if np.any((scores < 0) | (scores > 1)):
        raise ValueError(f"{model_name} did not return probabilities.")

    threshold = float(model.threshold)
    metrics = binary_metrics(labels, scores, threshold)
    decisions = select_thresholds(
        scores,
        labels,
        false_positive_cost=5.0,
        false_negative_cost=1.0,
        review_cost=0.25,
    )
    policy_decisions = apply_decision_policy(
        scores,
        match_threshold=float(decisions["match_threshold"]),
        reject_threshold=float(decisions["reject_threshold"]),
    )
    decision_counts = Counter(policy_decisions)
    automatic = np.asarray([value == "automatic_match" for value in policy_decisions])
    true_positive = int(np.count_nonzero(automatic & (labels == 1)))
    false_positive = int(np.count_nonzero(automatic & (labels == 0)))
    negative_detail = negative_diagnostics(validation, labels, scores, threshold)
    for group, hard in (("hard_negative", True), ("random_negative", False)):
        indexes = [
            index
            for index, pair in enumerate(validation)
            if labels[index] == 0 and pair.is_hard_negative is hard
        ]
        negative_detail[group]["mean_score"] = float(np.mean(scores[indexes])) if indexes else None
        negative_detail[group]["threshold"] = threshold

    errors = error_examples(validation, labels, scores, threshold)
    return {
        "model": model_name,
        "seed": seed,
        "feature_profile": getattr(model, "feature_profile", getattr(model, "feature_mode", "n/a")),
        "model_parameters": dict(getattr(model, "parameters", {})),
        "threshold": threshold,
        "validation": metrics,
        "calibration": calibration_metrics(scores, labels),
        "negative_diagnostics": negative_detail,
        "decision_policy": decisions,
        "decision_coverage": {
            "automatic_match_count": int(decision_counts["automatic_match"]),
            "manual_review_count": int(decision_counts["manual_review"]),
            "reject_count": int(decision_counts["reject"]),
            "automatic_match_rate": float(decision_counts["automatic_match"] / len(labels)),
            "manual_review_rate": float(decision_counts["manual_review"] / len(labels)),
            "reject_rate": float(decision_counts["reject"] / len(labels)),
            "automatic_match_precision": (
                float(true_positive / (true_positive + false_positive))
                if true_positive + false_positive
                else 0.0
            ),
            "automatic_match_recall": float(
                true_positive / max(1, int(np.count_nonzero(labels == 1)))
            ),
            "validation_cost_per_pair": float(decisions["validation_cost_per_pair"]),
        },
        "validation_clustering": (
            _cluster_validation(validation, scores, float(decisions["match_threshold"]))
            if include_clustering
            else None
        ),
        "missing_attribute_performance": _missing_attribute_performance(
            labels, scores, threshold, attribute_states
        ),
        "representative_errors": representative_errors(errors, limit_per_type=5),
        "error_count": len(errors),
        "fit_seconds": float(fit_seconds),
        "validation_inference_seconds": float(inference_seconds),
        "validation_pair_count": len(validation),
    }


def _validation_attribute_states(
    validation: list[PairwiseExample],
) -> dict[str, list[str]]:
    """Parse each validation pair once for missingness and per-attribute diagnostics."""
    output = {attribute: [] for attribute in ATTRIBUTE_NAMES}
    for pair in validation:
        left = extract_identity_attributes(pair.left)
        right = extract_identity_attributes(pair.right)
        for attribute in ATTRIBUTE_NAMES:
            output[attribute].append(compare_attribute(left, right, attribute).state.value)
    return output


def _missing_attribute_performance(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    attribute_states: dict[str, list[str]],
) -> dict[str, Any]:
    """Measure score quality on validation subsets where an attribute is missing/ambiguous."""
    output: dict[str, Any] = {}
    for attribute, states in attribute_states.items():
        output[attribute] = {}
        for group in ("missing", "ambiguous"):
            indexes = np.asarray([state == group for state in states], dtype=bool)
            count = int(indexes.sum())
            if count == 0:
                output[attribute][group] = {"count": 0, "metrics": None}
                continue
            metrics = binary_metrics(labels[indexes], scores[indexes], threshold)
            output[attribute][group] = {
                "count": count,
                "metrics": metrics,
            }
    return output


def _attribute_diagnostics(
    validation: list[PairwiseExample],
    attribute_states: dict[str, list[str]],
) -> dict[str, Any]:
    """Summarize extraction coverage and contradiction evidence by validation label."""
    output: dict[str, Any] = {}
    for attribute in ATTRIBUTE_NAMES:
        counts: Counter[str] = Counter(attribute_states[attribute])
        by_class: dict[str, Counter[str]] = {
            "positive": Counter(),
            "hard_negative": Counter(),
            "random_negative": Counter(),
        }
        for pair, state in zip(validation, attribute_states[attribute], strict=True):
            group = (
                "positive"
                if pair.label == 1
                else "hard_negative"
                if pair.is_hard_negative
                else "random_negative"
            )
            by_class[group][state] += 1
        output[attribute] = {
            "state_counts": {state.value: int(counts[state.value]) for state in COMPARISON_STATES},
            "by_label_and_negative_type": {
                group: {state.value: int(values[state.value]) for state in COMPARISON_STATES}
                for group, values in by_class.items()
            },
        }
    return output


def _aggregate_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    metric_names = ("precision", "recall", "f1", "pr_auc", "false_positive_rate")
    summary: dict[str, Any] = {"seed_count": len(runs), "metrics": {}}
    for name in metric_names:
        values = [float(item["validation"][name]) for item in runs]
        summary["metrics"][name] = {
            "mean": float(statistics.mean(values)),
            "population_std": float(statistics.pstdev(values)),
            "per_seed": values,
        }
    summary["thresholds"] = [float(item["threshold"]) for item in runs]
    summary["calibration"] = {
        key: float(statistics.mean(float(item["calibration"][key]) for item in runs))
        for key in ("brier_score", "log_loss", "expected_calibration_error")
    }
    summary["hard_negative_false_positive_rate"] = float(
        statistics.mean(
            float(item["negative_diagnostics"]["hard_negative"]["false_positive_rate"] or 0.0)
            for item in runs
        )
    )
    summary["random_negative_false_positive_rate"] = float(
        statistics.mean(
            float(item["negative_diagnostics"]["random_negative"]["false_positive_rate"] or 0.0)
            for item in runs
        )
    )
    summary["decision_coverage_mean"] = {
        key: float(statistics.mean(float(item["decision_coverage"][key]) for item in runs))
        for key in (
            "automatic_match_rate",
            "manual_review_rate",
            "reject_rate",
            "automatic_match_precision",
            "automatic_match_recall",
        )
    }
    clustering_runs = [item for item in runs if item.get("validation_clustering") is not None]
    summary["clustering_validation_seed_count"] = len(clustering_runs)
    summary["clustering_mean"] = (
        {
            key: float(
                statistics.mean(
                    float(item["validation_clustering"][key]) for item in clustering_runs
                )
            )
            for key in (
                "b_cubed_precision",
                "b_cubed_recall",
                "b_cubed_f1",
                "pairwise_precision",
                "pairwise_recall",
                "pairwise_f1",
                "false_positive_pairs",
                "false_negative_pairs",
            )
        }
        if clustering_runs
        else None
    )
    return summary


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _write_progress_checkpoint(
    output_root: Path,
    status: str,
    runs: dict[str, list[dict[str, Any]]],
    planned_model_runs: int,
    provenance: dict[str, Any] | None,
    reproducibility: dict[str, Any],
    run_configuration: dict[str, Any],
) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    completed = sum(len(items) for items in runs.values())
    payload = {
        "status": status,
        "completed_model_runs": completed,
        "planned_model_runs": planned_model_runs,
        "seeds": list(SEEDS),
        "provenance": provenance,
        "reproducibility": reproducibility,
        "run_configuration": run_configuration,
        "runs": runs,
    }
    target = output_root / "identity_attribute_ablation.json"
    temporary = output_root / "identity_attribute_ablation.json.tmp"
    temporary.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, target)

    lines = [
        "# Typed identity-attribute ablation",
        "",
        f"Status: **{status}**",
        f"Completed model runs: **{completed}/{planned_model_runs}**",
        "",
        "This file is updated after each completed model run.",
        "An incomplete run is not an accepted experiment.",
        "",
        "| Model/profile | Seed | Precision | Recall | F1 | PR-AUC | Fit seconds |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model_name, items in sorted(runs.items()):
        for item in items:
            metrics = item["validation"]
            lines.append(
                f"| {model_name} | {item['seed']} | {metrics['precision']:.4f} | "
                f"{metrics['recall']:.4f} | {metrics['f1']:.4f} | "
                f"{metrics['pr_auc']:.4f} | {item['fit_seconds']:.2f} |"
            )
    (output_root / "IDENTITY_ATTRIBUTE_ABLATION.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def _render_report(result: dict[str, Any]) -> str:
    lines = [
        "# Typed identity-attribute ablation (train/validation only)",
        "",
        f"- Benchmark cell: {result['provenance']['benchmark']}",
        f"- Seeds: {result['seeds']}",
        f"- Train rows: {result['provenance']['partitions']['train']['row_count']:,}",
        f"- Validation rows: {result['provenance']['partitions']['validation']['row_count']:,}",
        "- Held-out test rows parsed or loaded: **0**",
        "- Predictive fields: **brand, title, description only**",
        f"- Experiment source commit: {result['reproducibility']['commit_sha']}",
        f"- Configuration SHA-256: {result['reproducibility']['config_sha256']}",
        "",
        "## Validation model comparison",
        "",
        "| Model/profile | Precision | Recall | F1 | PR-AUC | "
        "Hard-negative FPR | Random-negative FPR |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    primary_profiles = {
        "rf_group__baseline",
        "rf_group__typed_all",
        "xgb__baseline",
        "xgb__typed_all",
        "word_tfidf",
        "character_tfidf",
    }
    for name, summary in result["summaries"].items():
        if name not in primary_profiles:
            continue
        metrics = summary["metrics"]
        lines.append(
            f"| {name} | {metrics['precision']['mean']:.4f} | "
            f"{metrics['recall']['mean']:.4f} | {metrics['f1']['mean']:.4f} | "
            f"{metrics['pr_auc']['mean']:.4f} | "
            f"{summary['hard_negative_false_positive_rate']:.4f} | "
            f"{summary['random_negative_false_positive_rate']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Validation graph clustering diagnostics",
            "",
            "Computed on the seed-42 validation pair graph for the RF baseline, RF full typed",
            "profile, and XGBoost baseline and full typed profile. This is a diagnostic on the",
            "observed validation graph, not an end-to-end catalogue clustering benchmark.",
            "",
            "| Model/profile | B-cubed F1 | Pair P | Pair R | Pair F1 | "
            "False-merge pairs | Fragmented pairs |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, summary in result["summaries"].items():
        cluster = summary["clustering_mean"]
        if cluster is None:
            continue
        lines.append(
            f"| {name} | {cluster['b_cubed_f1']:.4f} | "
            f"{cluster['pairwise_precision']:.4f} | {cluster['pairwise_recall']:.4f} | "
            f"{cluster['pairwise_f1']:.4f} | {cluster['false_positive_pairs']:.1f} | "
            f"{cluster['false_negative_pairs']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Feature-group additions",
            "",
            "Each profile adds one typed attribute group to the historical 18-column",
            "representation. Group-only profiles exclude alias-aware brand features, so these",
            "comparisons isolate the selected group.",
            "",
            "| RF profile | Delta validation F1 vs baseline | Delta PR-AUC vs baseline |",
            "|---|---:|---:|",
        ]
    )
    baseline = result["summaries"]["rf_group__baseline"]["metrics"]
    for profile in ("typed_model", "typed_specs", "typed_pack", "typed_variants"):
        summary = result["summaries"][f"rf_group__{profile}"]["metrics"]
        lines.append(
            f"| {profile} | {summary['f1']['mean'] - baseline['f1']['mean']:+.4f} | "
            f"{summary['pr_auc']['mean'] - baseline['pr_auc']['mean']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## Feature-group removals",
            "",
            "These profiles remove one group from the full typed representation. The alias-aware",
            "brand features and all other typed groups remain in place.",
            "",
            "| RF profile | Delta validation F1 vs full typed | Delta PR-AUC vs full typed |",
            "|---|---:|---:|",
        ]
    )
    typed_all = result["summaries"]["rf_group__typed_all"]["metrics"]
    for group in ("model", "specs", "pack", "variants", "product_type"):
        summary = result["summaries"][f"rf_group__typed_without_{group}"]["metrics"]
        lines.append(
            f"| without {group} | {summary['f1']['mean'] - typed_all['f1']['mean']:+.4f} | "
            f"{summary['pr_auc']['mean'] - typed_all['pr_auc']['mean']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation and limitations",
            "",
            "- All model and threshold selection use the validation partition. These are",
            "  development estimates, not independent final performance estimates.",
            "- RF baseline, typed profiles and group ablations use one fixed candidate and the",
            "  same seeds. XGBoost baseline and full typed profile use one fixed configured",
            "  candidate and the same seeds.",
            "- TF-IDF word and character models are reference text baselines. Their",
            "  vocabularies are fitted on training offers only.",
            "- The experiment uses one approved WDC Products configuration: 50% corner-case,",
            "  small, unseen. It does not establish generalisation to other configurations or",
            "  marketplace domains.",
            "- Match, review and reject thresholds are selected on validation using assumed",
            "  costs (FP=5, FN=1, review=0.25). Coverage is in-sample.",
            "- Clustering metrics use the graph induced by validation pairs. Entity IDs are",
            "  evaluation labels only, never predictive features. Clustering is measured once at",
            "  seed 42 for each principal model.",
            "- Missing-attribute subgroup results describe the RF full typed profile only.",
            "  Small subgroups should not be over-interpreted.",
            "- Parser output is rule-based and confidence-tagged. Brand aliases and product-type",
            "  cues use finite vocabularies. Locale-specific units, uncommon model schemes, bundle",
            "  listings, promotional text and selectable options can remain ambiguous.",
            "- Missing values are not synthesized. Weak or conflicting extraction never becomes",
            "  a hard cluster veto. Transformer, retrieval, candidate-generation and held-out test",
            "  reports are unchanged.",
            "",
            "## Extraction coverage by attribute",
            "",
            "| Attribute | Exact | Normalized | Partial | Missing | Contradiction | Ambiguous |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for attribute, detail in result["attribute_diagnostics"].items():
        counts = detail["state_counts"]
        lines.append(
            f"| {attribute} | {counts['exact_agreement']} | {counts['normalized_agreement']} | "
            f"{counts['partial_agreement']} | {counts['missing']} | "
            f"{counts['contradiction']} | {counts['ambiguous']} |"
        )
    lines.extend(
        [
            "",
            "## Sensitivity to missing attributes",
            "",
            "The JSON records validation metrics for missing and ambiguous subsets. The table",
            "reports missing-subset F1 for the repeated-seed RF full typed profile.",
            "",
            "| Attribute | Missing-pair count | Mean validation F1 |",
            "|---|---:|---:|",
        ]
    )
    for attribute in ATTRIBUTE_NAMES:
        subsets = [
            run["missing_attribute_performance"][attribute]["missing"]
            for run in result["runs"]["rf_group__typed_all"]
            if run["missing_attribute_performance"][attribute]["missing"]["metrics"] is not None
        ]
        if subsets:
            lines.append(
                f"| {attribute} | {subsets[0]['count']} | "
                f"{statistics.mean(item['metrics']['f1'] for item in subsets):.4f} |"
            )
        else:
            lines.append(f"| {attribute} | 0 | n/a |")
    lines.extend(
        [
            "",
            "## Representative validation errors",
            "",
            "See the JSON result for bounded validation false positives and false negatives per",
            "model. These examples are diagnostic, not adjudicated product facts.",
            "",
            "## Reproducibility",
            "",
            f"- Python: {result['reproducibility']['python']}",
            f"- Platform: {result['reproducibility']['platform']}",
            f"- Processor: {result['reproducibility']['processor'] or 'not reported'}",
            f"- CPU count: {result['reproducibility']['cpu_count']}",
            f"- NumPy: {result['reproducibility']['numpy']}",
            f"- scikit-learn: {result['reproducibility']['scikit_learn']}",
            f"- XGBoost: {result['reproducibility']['xgboost']}",
            f"- Run configuration: {json.dumps(result['run_configuration'], sort_keys=True)}",
            "",
            "## Provenance",
            "",
            f"- 50pair archive SHA-256: {result['provenance']['archive']['sha256']}",
            f"- Train split SHA-256: {result['provenance']['partitions']['train']['sha256']}",
            f"- Validation split SHA-256: "
            f"{result['provenance']['partitions']['validation']['sha256']}",
            "- Partitions parsed: train, validation only.",
        ]
    )
    return "\n".join(lines) + "\n"


def run(output_root: Path, data_root: Path) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    config_path = Path("config/classical_baselines.json")
    model_config = json.loads(config_path.read_text(encoding="utf-8"))
    tfidf_settings = model_config.get("tfidf", {})
    c_values = tuple(float(value) for value in tfidf_settings.get("c_values", (0.1, 1.0, 10.0)))
    word_ngrams = tuple(int(value) for value in tfidf_settings.get("word_ngram_range", (1, 2)))
    char_ngrams = tuple(int(value) for value in tfidf_settings.get("character_ngram_range", (3, 5)))
    rf_settings = model_config.get("random_forest", {})
    xgb_settings = model_config.get("xgboost", {})
    configured_xgb_candidates = tuple(dict(value) for value in xgb_settings.get("candidates", ()))
    if not configured_xgb_candidates:
        raise ValueError("At least one configured XGBoost candidate is required.")
    fixed_xgb_candidate = configured_xgb_candidates[0]
    fixed_xgb_candidates = (fixed_xgb_candidate,)
    xgb_early_stopping = int(xgb_settings.get("early_stopping_rounds", 40))

    run_configuration = {
        "seeds": list(SEEDS),
        "tfidf": {
            "c_values": list(c_values),
            "word_ngram_range": list(word_ngrams),
            "character_ngram_range": list(char_ngrams),
            "class_weight": tfidf_settings.get("class_weight", "balanced"),
        },
        "random_forest": {
            "candidate": FIXED_RF_CANDIDATE[0],
            "class_weight": rf_settings.get("class_weight", "balanced_subsample"),
        },
        "xgboost": {
            "candidate": fixed_xgb_candidate,
            "early_stopping_rounds": xgb_early_stopping,
        },
        "clustering_seed": SEEDS[0],
    }
    planned_model_runs = len(SEEDS) * (2 + 1 + len(GROUP_PROFILES) + 2)
    runs_by_model: dict[str, list[dict[str, Any]]] = {}
    reproducibility = {
        "commit_sha": os.getenv("GITHUB_SHA", "local"),
        "git_ref": os.getenv("GITHUB_REF", "local"),
        "config_sha256": _sha256(config_path),
        "script_sha256": _sha256(Path(__file__)),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "scikit_learn": _package_version("scikit-learn"),
        "xgboost": _package_version("xgboost"),
    }
    _write_progress_checkpoint(
        output_root,
        "loading_data",
        runs_by_model,
        planned_model_runs,
        None,
        reproducibility,
        run_configuration,
    )
    train, validation, provenance = _load_development(data_root)
    attribute_states = _validation_attribute_states(validation)
    _write_progress_checkpoint(
        output_root,
        "training",
        runs_by_model,
        planned_model_runs,
        provenance,
        reproducibility,
        run_configuration,
    )

    def record_run(model_name: str, item: dict[str, Any]) -> None:
        runs_by_model.setdefault(model_name, []).append(item)
        _write_progress_checkpoint(
            output_root,
            "training",
            runs_by_model,
            planned_model_runs,
            provenance,
            reproducibility,
            run_configuration,
        )

    for seed in SEEDS:
        for feature_mode in ("word", "character"):
            model_name = f"{feature_mode}_tfidf"
            started = time.perf_counter()
            model = fit_tfidf_model(
                train,
                validation,
                seed,
                c_values,
                word_ngrams,  # type: ignore[arg-type]
                char_ngrams,  # type: ignore[arg-type]
                feature_mode=cast(TfidfMode, feature_mode),
                class_weight=tfidf_settings.get("class_weight", "balanced"),
            )
            record_run(
                model_name,
                _evaluate(
                    model_name,
                    model,
                    validation,
                    seed,
                    time.perf_counter() - started,
                    attribute_states,
                ),
            )

        for profile in ("baseline", *GROUP_PROFILES):
            model_name = f"rf_group__{profile}"
            started = time.perf_counter()
            model = fit_random_forest(
                train,
                validation,
                seed,
                FIXED_RF_CANDIDATE,
                rf_settings.get("class_weight", "balanced_subsample"),
                feature_profile=profile,
            )
            record_run(
                model_name,
                _evaluate(
                    model_name,
                    model,
                    validation,
                    seed,
                    time.perf_counter() - started,
                    attribute_states,
                    include_clustering=seed == SEEDS[0] and profile in {"baseline", "typed_all"},
                ),
            )

        for profile in ("baseline", "typed_all"):
            model_name = f"xgb__{profile}"
            started = time.perf_counter()
            model = fit_xgboost(
                train,
                validation,
                seed,
                xgb_early_stopping,
                fixed_xgb_candidates,
                feature_profile=profile,
            )
            record_run(
                model_name,
                _evaluate(
                    model_name,
                    model,
                    validation,
                    seed,
                    time.perf_counter() - started,
                    attribute_states,
                    include_clustering=seed == SEEDS[0],
                ),
            )

    summaries = {name: _aggregate_runs(items) for name, items in runs_by_model.items()}
    result = {
        "status": "complete",
        "experiment": "typed_identity_attribute_validation_ablation",
        "seeds": list(SEEDS),
        "training_row_count": len(train),
        "validation_row_count": len(validation),
        "predictive_allowlist": ["brand", "title", "description"],
        "forbidden_predictive_fields": [
            "offer_id",
            "pair_id",
            "label",
            "is_hard_negative",
            "product_entity_id",
            "price",
            "price_currency",
            "source_fields",
            "category",
            "source_metadata.model_number",
            "source_metadata.specifications",
            "source_metadata.attributes",
        ],
        "provenance": provenance,
        "reproducibility": reproducibility,
        "run_configuration": run_configuration,
        "summaries": summaries,
        "runs": runs_by_model,
        "attribute_diagnostics": _attribute_diagnostics(validation, attribute_states),
        "feature_profiles": {
            "baseline": list(structured_feature_names("baseline")),
            "typed_all": list(structured_feature_names("typed_all")),
            "group_profiles": list(GROUP_PROFILES),
            "group_addition_profiles": [
                "typed_model",
                "typed_specs",
                "typed_pack",
                "typed_variants",
            ],
            "group_removal_profiles": [
                "typed_without_model",
                "typed_without_specs",
                "typed_without_pack",
                "typed_without_variants",
                "typed_without_product_type",
            ],
            "group_ablation_candidate": FIXED_RF_CANDIDATE[0],
            "cluster_diagnostic_seed": SEEDS[0],
        },
    }
    (output_root / "identity_attribute_ablation.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (output_root / "IDENTITY_ATTRIBUTE_ABLATION.md").write_text(
        _render_report(result),
        encoding="utf-8",
    )
    return result



def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/wdc-products"))
    parser.add_argument(
        "--output-root", type=Path, default=Path("reports/identity_attribute_ablation")
    )
    args = parser.parse_args()
    result = run(args.output_root, args.data_root)
    print(
        json.dumps(
            {
                "status": result["status"],
                "train_rows": result["training_row_count"],
                "validation_rows": result["validation_row_count"],
                "model_profiles": sorted(result["summaries"]),
                "report": str(args.output_root / "IDENTITY_ATTRIBUTE_ABLATION.md"),
                "heldout_test_rows_loaded": result["provenance"]["heldout_test_rows_loaded"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
