"""Run a train/validation-only structured identity feature ablation."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from collections import Counter
from dataclasses import asdict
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
from product_resolution.classical.structured import (
    _PROFILE_ATTRIBUTES,
    structured_feature_names,
)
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
        "n_estimators": 300,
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
    clustering_runs = [
        item for item in runs if item.get("validation_clustering") is not None
    ]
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
        "",
        "## Validation model comparison",
        "",
        "| Model/profile | Precision | Recall | F1 | PR-AUC | "
        "Hard-negative FPR | Random-negative FPR |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, summary in result["summaries"].items():
        if name.startswith("rf_group__"):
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
            "Computed on the seed-42 validation pair graph for the TF-IDF, RF and XGBoost "
            "baseline/full-typed profiles only. Group and single-attribute ablations retain "
            "pairwise metrics without repeating expensive cluster construction.",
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
            "## Feature-group ablations",
            "",
            "All repeated-seed RF group profiles use the same training examples and validation "
            "examples, one fixed RF candidate, threshold-selection rule and seeds. Each typed "
            "profile adds only the named text-derived feature group to the historical 18-feature "
            "RF representation, or removes the named group from typed_all.",
            "",
            "| RF profile | Delta validation F1 vs baseline | Delta PR-AUC vs baseline |",
            "|---|---:|---:|",
        ]
    )
    baseline = result["summaries"]["rf_group__baseline"]["metrics"]
    for name, summary in result["summaries"].items():
        if not name.startswith("rf_group__") or name == "rf_group__baseline":
            continue
        lines.append(
            f"| {name.removeprefix('rf_group__')} | "
            f"{summary['metrics']['f1']['mean'] - baseline['f1']['mean']:+.4f} | "
            f"{summary['metrics']['pr_auc']['mean'] - baseline['pr_auc']['mean']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## Single-attribute ablations",
            "",
            "These use seed 42 and one fixed RF candidate rather than the four-candidate search. "
            "They isolate one attribute's contribution with lower compute, but are exploratory "
            "single-seed evidence and must not be compared as a statistically stable estimate.",
            "",
            "| Attribute removed from typed_all | Delta F1 vs fixed typed_all | "
            "Delta PR-AUC vs fixed typed_all |",
            "|---|---:|---:|",
        ]
    )
    fixed_full = result["single_attribute_ablation"]["fixed_rf__typed_all"]["validation"]
    for attribute in result["single_attribute_ablation"]["attributes"]:
        current = result["single_attribute_ablation"][f"without__{attribute}"]["validation"]
        lines.append(
            f"| {attribute} | {current['f1'] - fixed_full['f1']:+.4f} | "
            f"{current['pr_auc'] - fixed_full['pr_auc']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation and limitations",
            "",
            "- These are development estimates on one approved WDC Products configuration: 50% "
            "corner-case, small, unseen. They are not a final test estimate or evidence of "
            "generalization to the other eight approved configurations.",
            "- Precision, recall, F1 and PR-AUC are measured on the validation partition used for "
            "model/profile selection and threshold tuning. Treat them as development evidence, not "
            "an unbiased final performance claim.",
            "- Calibration metrics describe raw validation probabilities; no held-out calibration "
            "estimate is claimed.",
            "- Match/review/reject thresholds are chosen on validation with assumed costs "
            "(FP=5, FN=1, review=0.25). Resulting coverage is in-sample.",
            "- Clustering metrics use only the graph induced by validation pairs. Ground-truth "
            "entity IDs are evaluation labels only, never features. Cluster metrics are computed "
            "once per principal model at seed 42; feature-subset ablations report "
            "pairwise metrics.",
            "- Parser output is rule-based and confidence-tagged. Brand aliases and product-type "
            "cues are finite vocabularies; locale-specific units, uncommon model schemes, bundle "
            "listings, promotional text and selectable options can remain ambiguous.",
            "- Missing values are not synthesized. Weak or conflicting extraction never becomes "
            "a hard cluster veto. Transformer, retrieval, candidate-generation and test reports "
            "are unchanged.",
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
            "The JSON records per-model validation metrics for subsets where each attribute is "
            "missing or ambiguous. The table below reports missing-subset F1 for the repeated-seed "
            "RF typed_all profile; counts and other metrics remain in the JSON.",
            "",
            "| Attribute | Missing-pair count | Mean validation F1 |",
            "|---|---:|---:|",
        ]
    )
    for attribute in ATTRIBUTE_NAMES:
        subsets = [
            run["missing_attribute_performance"][attribute]["missing"]
            for run in result["runs"]["rf__typed_all"]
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
            "See the paired JSON result for bounded high-confidence false positives and low-score "
            "false negatives per model. These are diagnostic, not adjudicated product facts.",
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
    train, validation, provenance = _load_development(data_root)
    attribute_states = _validation_attribute_states(validation)
    config_path = Path("config/classical_baselines.json")
    model_config = json.loads(config_path.read_text(encoding="utf-8"))
    tfidf_settings = model_config.get("tfidf", {})
    c_values = tuple(float(value) for value in tfidf_settings.get("c_values", (0.1, 1.0, 10.0)))
    word_ngrams = tuple(int(value) for value in tfidf_settings.get("word_ngram_range", (1, 2)))
    char_ngrams = tuple(int(value) for value in tfidf_settings.get("character_ngram_range", (3, 5)))
    rf_settings = model_config.get("random_forest", {})
    rf_candidates = tuple(dict(value) for value in rf_settings["candidates"])
    xgb_settings = model_config.get("xgboost", {})
    xgb_candidates = tuple(dict(value) for value in xgb_settings["candidates"])
    xgb_early_stopping = int(xgb_settings.get("early_stopping_rounds", 40))

    runs_by_model: dict[str, list[dict[str, Any]]] = {}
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
            item = _evaluate(
                model_name,
                model,
                validation,
                seed,
                time.perf_counter() - started,
                attribute_states,
                include_clustering=seed == SEEDS[0],
            )
            runs_by_model.setdefault(model_name, []).append(item)

        # Primary baseline-vs-full comparison uses the configured candidate search.
        for profile in ("baseline", "typed_all"):
            model_name = f"rf__{profile}"
            started = time.perf_counter()
            model = fit_random_forest(
                train,
                validation,
                seed,
                rf_candidates,
                rf_settings.get("class_weight", "balanced_subsample"),
                feature_profile=profile,
            )
            item = _evaluate(
                model_name,
                model,
                validation,
                seed,
                time.perf_counter() - started,
                attribute_states,
                include_clustering=seed == SEEDS[0],
            )
            runs_by_model.setdefault(model_name, []).append(item)

        # Feature-group ablations use one identical, predeclared RF configuration.
        # This keeps group deltas paired and avoids repeating a four-way search for
        # every feature subset.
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
            item = _evaluate(
                model_name,
                model,
                validation,
                seed,
                time.perf_counter() - started,
                attribute_states,
            )
            runs_by_model.setdefault(model_name, []).append(item)

        for profile in ("baseline", "typed_all"):
            model_name = f"xgb__{profile}"
            started = time.perf_counter()
            model = fit_xgboost(
                train,
                validation,
                seed,
                xgb_early_stopping,
                xgb_candidates,
                feature_profile=profile,
            )
            item = _evaluate(
                model_name,
                model,
                validation,
                seed,
                time.perf_counter() - started,
                attribute_states,
                include_clustering=seed == SEEDS[0],
            )
            runs_by_model.setdefault(model_name, []).append(item)

    # Use the first fixed-parameter RF runs as the seed-42 reference for the
    # single-attribute ablation. The group and single-attribute ablations share
    # the same candidate, data and split.
    single_attribute: dict[str, Any] = {
        "seed": SEEDS[0],
        "candidate": FIXED_RF_CANDIDATE[0],
        "attributes": list(ATTRIBUTE_NAMES),
    }
    single_attribute["fixed_rf__baseline"] = runs_by_model["rf_group__baseline"][0]
    single_attribute["fixed_rf__typed_all"] = runs_by_model["rf_group__typed_all"][0]
    fixed_full = single_attribute["fixed_rf__typed_all"]
    for attribute in ATTRIBUTE_NAMES:
        profile = f"typed_without_{attribute}"
        if profile not in _PROFILE_ATTRIBUTES:
            raise ValueError(f"Missing single-attribute ablation profile: {profile}")
        model = fit_random_forest(
            train,
            validation,
            SEEDS[0],
            FIXED_RF_CANDIDATE,
            rf_settings.get("class_weight", "balanced_subsample"),
            feature_profile=profile,
        )
        single_attribute[f"without__{attribute}"] = _evaluate(
            f"without__{attribute}",
            model,
            validation,
            SEEDS[0],
            0.0,
            attribute_states,
        )
    single_attribute["fixed_typed_all_reference"] = fixed_full["validation"]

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
        "summaries": summaries,
        "runs": runs_by_model,
        "single_attribute_ablation": single_attribute,
        "attribute_diagnostics": _attribute_diagnostics(validation, attribute_states),
        "feature_profiles": {
            "baseline": list(structured_feature_names("baseline")),
            "typed_all": list(structured_feature_names("typed_all")),
            "group_profiles": list(GROUP_PROFILES),
            "group_ablation_candidate": FIXED_RF_CANDIDATE[0],
            "cluster_diagnostic_seed": SEEDS[0],
            "single_attribute_profiles": [
                f"typed_without_{attribute}" for attribute in ATTRIBUTE_NAMES
            ],
        },
    }
    output_root.mkdir(parents=True, exist_ok=True)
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
