"""Run the pre-registered cross-source/domain-generalisation experiment.

Two phases are mandatory:
  fit  - lock test identity population, fit models, calibrators, and thresholds on train/validation.
  test - verify the lock, create a one-shot marker, then open test labels and score once.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import logit

from product_resolution.calibration.scalers import TemperatureScaler
from product_resolution.marketplace_eval.contracts import load_jsonl
from product_resolution.marketplace_eval.evaluation import (
    candidate_pairs,
    evaluate_locked_test,
)
from product_resolution.marketplace_eval.models import (
    FittedMatcher,
    fit_classical_matchers,
    fit_transformer_matchers,
    load_classical_matcher,
    load_transformer_matcher,
)
from product_resolution.marketplace_eval.protocol import (
    PRE_REGISTERED_PROTOCOL,
    create_test_lock,
    freeze_validation_policy,
    save_json,
    select_candidate_depth,
    sha256_file,
    verify_test_lock,
)
from product_resolution.marketplace_eval.splits import (
    assign_domain_splits,
    generate_pair_records,
    retrieve_cross_domain_candidates,
    retrieve_cross_domain_candidates_with_stats,
)



def _runtime_environment() -> dict[str, Any]:
    """Capture execution environment and relevant package versions."""
    packages = (
        "numpy",
        "scikit-learn",
        "scipy",
        "torch",
        "transformers",
        "tokenizers",
        "xgboost",
        "joblib",
    )
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    torch_details: dict[str, Any] = {}
    try:
        import torch

        torch_details = {
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_version": torch.version.cuda,
            "device_count": int(torch.cuda.device_count()),
        }
    except ImportError:
        torch_details = {"cuda_available": False, "torch_installed": False}
    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "package_versions": versions,
        "torch": torch_details,
    }

def _parse_seeds(value: str) -> list[int]:
    try:
        seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Seeds must be comma-separated integers.") from exc
    if not seeds or len(seeds) != len(set(seeds)):
        raise argparse.ArgumentTypeError("Provide one or more unique training seeds.")
    return seeds


def _score_transform(scores: np.ndarray, transform: str) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    if not np.isfinite(values).all():
        raise ValueError("Model returned non-finite scores.")
    if transform == "probability_to_logit":
        return np.asarray(logit(np.clip(values, 1e-6, 1.0 - 1e-6)), dtype=np.float64)
    if transform == "identity":
        return values
    raise ValueError(f"Unknown model score transform {transform!r}.")


def _write_markdown(path: Path, results: dict[str, Any]) -> None:
    lines = [
        "# Cross-source marketplace evaluation",
        "",
        f"**Protocol:** {results['protocol_id']}",
        f"**Test run:** {results['test_run_id']}",
        f"**Scientific decision:** {results['scientific_decision']['decision']}",
        f"**Primary model:** {results['scientific_decision']['primary_model']}",
        "",
        "This is a source-domain generalisation experiment. A hostname is not proof of a legal merchant or marketplace identity.",
        "Prices are observed historical snapshots; currencies are not converted and no forecasting/live-monitoring claim is made.",
        "",
        "## Model comparison",
        "",
        "| Model | PR-AUC | Precision | Recall | F1 | Auto-match coverage | Cluster pairwise F1 | Price-pair precision | Price-pair recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model in results["models"]:
        pair = model["test_pairwise"]
        cluster = model["cluster_quality"]
        price = model["same_currency_price_quality"]
        values = [
            model["model"],
            pair.get("pr_auc"),
            pair.get("precision"),
            pair.get("recall"),
            pair.get("f1"),
            pair.get("automatic_match_coverage"),
            cluster.get("pairwise_f1"),
            price.get("precision"),
            price.get("recall"),
        ]
        lines.append(
            "| " + " | ".join(
                str(value) if value is not None else "NA"
                for value in values
            ) + " |"
        )
    lines.extend(
        [
            "",
            "## Evidence boundary",
            "",
            "- The test population and input hash were locked before model fitting and validation policy selection.",
            "- All model/threshold selection and calibration used train/validation only.",
            "- The test start marker is single-use. A second evaluation attempt is refused.",
            "- Source-domain generalisation is not marketplace-platform generalisation unless independent marketplace IDs are present.",
            "- Price metrics use only distinct-domain, same-currency, positive, parseable observed-price pairs.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")



def _select_validation_champion(models: list[dict[str, Any]]) -> dict[str, Any]:
    """Select one primary model family and seed without inspecting test outcomes."""
    by_family: dict[str, list[dict[str, Any]]] = {}
    for row in models:
        family = re.sub(r"_seed\d+$", "", str(row["model"]))
        by_family.setdefault(family, []).append(row)
    if not by_family:
        raise ValueError("No model produced a validation-fitted decision policy.")
    family_summary = []
    for family, rows in by_family.items():
        costs = [
            float(row["decision_policy"]["validation_cost_per_pair"])
            for row in rows
        ]
        pr_values = [
            float(row["validation_metrics"]["pr_auc"])
            for row in rows
            if row["validation_metrics"].get("pr_auc") is not None
        ]
        family_summary.append(
            {
                "family": family,
                "mean_validation_cost": float(np.mean(costs)),
                "mean_validation_pr_auc": float(np.mean(pr_values)) if pr_values else None,
                "seed_count": len(rows),
            }
        )
    family_summary.sort(
        key=lambda row: (
            row["mean_validation_cost"],
            -(row["mean_validation_pr_auc"] or 0.0),
            row["family"],
        )
    )
    selected_family = family_summary[0]["family"]
    seed_rows = by_family[selected_family]
    seed_rows.sort(
        key=lambda row: (
            float(row["decision_policy"]["validation_cost_per_pair"]),
            -(float(row["validation_metrics"]["pr_auc"] or 0.0)),
            int(row["training_seed"] or 0),
        )
    )
    selected = seed_rows[0]
    return {
        "model": selected["model"],
        "family": selected_family,
        "training_seed": selected["training_seed"],
        "selection_basis": "minimum mean validation expected decision cost by family; then minimum individual seed cost; validation PR-AUC is the tie-break",
        "test_outcomes_used": False,
        "family_validation_summary": family_summary,
    }


def _scientific_decision(
    models: list[dict[str, Any]],
    champion_name: str,
    test_offers: list[Any],
    test_domains: set[str],
) -> dict[str, Any]:
    """Apply pre-registered criteria to explicit cross-merchant evidence."""
    champion = next((row for row in models if row["model"] == champion_name), None)
    if champion is None:
        raise ValueError("Validation-selected champion is absent from test results.")

    entity_domains: dict[str, set[str]] = {}
    entity_merchants: dict[str, set[str]] = {}
    for offer in test_offers:
        if offer.product_entity_id:
            entity_domains.setdefault(offer.product_entity_id, set()).add(offer.source_domain)
            if offer.merchant_id:
                entity_merchants.setdefault(offer.product_entity_id, set()).add(
                    offer.merchant_id
                )
    cross_domain_groups = sum(len(domains) >= 2 for domains in entity_domains.values())
    cross_merchant_groups = sum(
        len(merchants) >= 2
        for merchants in entity_merchants.values()
    )
    distinct_merchants = {offer.merchant_id for offer in test_offers if offer.merchant_id}
    merchant_offer_coverage = (
        sum(offer.merchant_id is not None for offer in test_offers) / len(test_offers)
        if test_offers else 0.0
    )
    source_record_hash_coverage = (
        sum(offer.record_sha256 is not None for offer in test_offers) / len(test_offers)
        if test_offers else 0.0
    )

    pair = champion["cross_merchant_pairwise"]
    interval = (
        pair.get("product_group_bootstrap", {})
        .get("intervals", {})
        .get("precision")
    )
    precision_lower = interval.get("lower_95") if isinstance(interval, dict) else None
    cluster = champion["cross_merchant_cluster_quality"]
    price = champion["cross_merchant_price_quality"]
    candidate = champion["cross_merchant_candidate_recall"].get("candidate_recall")
    candidate_support = champion["cross_merchant_candidate_recall"].get(
        "gold_cross_merchant_positive_pairs", 0
    )
    criteria = [
        {
            "criterion": "at_least_three_locked_test_source_domains",
            "required": 3,
            "observed": len(test_domains),
            "passed": len(test_domains) >= 3,
        },
        {
            "criterion": "at_least_30_cross_domain_product_groups",
            "required": 30,
            "observed": cross_domain_groups,
            "passed": cross_domain_groups >= 30,
        },
        {
            "criterion": "complete_test_source_record_hash_coverage",
            "required": 1.0,
            "observed": source_record_hash_coverage,
            "passed": source_record_hash_coverage >= 1.0,
        },
        {
            "criterion": "verified_merchant_id_offer_coverage",
            "required": 0.95,
            "observed": merchant_offer_coverage,
            "passed": merchant_offer_coverage >= 0.95,
        },
        {
            "criterion": "at_least_three_verified_merchants",
            "required": 3,
            "observed": len(distinct_merchants),
            "passed": len(distinct_merchants) >= 3,
        },
        {
            "criterion": "at_least_30_cross_merchant_product_groups",
            "required": 30,
            "observed": cross_merchant_groups,
            "passed": cross_merchant_groups >= 30,
        },
        {
            "criterion": "at_least_30_cross_merchant_candidate_positive_pairs",
            "required": 30,
            "observed": candidate_support,
            "passed": candidate_support >= 30,
        },
        {
            "criterion": "at_least_30_held_out_cross_merchant_hard_negatives",
            "required": 30,
            "observed": pair.get("hard_negative_count", 0),
            "passed": pair.get("hard_negative_count", 0) >= 30,
        },
        {
            "criterion": "cross_merchant_candidate_recall",
            "required": 0.95,
            "observed": candidate,
            "passed": candidate is not None and candidate >= 0.95,
        },
        {
            "criterion": "cross_merchant_automatic_match_precision",
            "required": 0.99,
            "observed": pair.get("automatic_match_precision"),
            "passed": pair.get("automatic_match_precision") is not None
            and pair["automatic_match_precision"] >= 0.99,
        },
        {
            "criterion": "cross_merchant_automatic_precision_bootstrap_lower_95",
            "required": 0.95,
            "observed": precision_lower,
            "passed": precision_lower is not None and precision_lower >= 0.95,
        },
        {
            "criterion": "cross_merchant_automatic_match_coverage",
            "required": 0.01,
            "observed": pair.get("automatic_match_coverage"),
            "passed": pair.get("automatic_match_coverage") is not None
            and pair["automatic_match_coverage"] >= 0.01,
        },
        {
            "criterion": "cross_merchant_cluster_pairwise_precision",
            "required": 0.99,
            "observed": cluster.get("precision"),
            "passed": cluster.get("precision") is not None and cluster["precision"] >= 0.99,
        },
        {
            "criterion": "cross_merchant_cluster_pairwise_recall",
            "required": 0.50,
            "observed": cluster.get("recall"),
            "passed": cluster.get("recall") is not None and cluster["recall"] >= 0.50,
        },
        {
            "criterion": "cross_merchant_same_currency_price_precision",
            "required": 0.99,
            "observed": price.get("precision"),
            "passed": price.get("precision") is not None and price["precision"] >= 0.99,
        },
        {
            "criterion": "cross_merchant_same_currency_price_recall",
            "required": 0.50,
            "observed": price.get("recall"),
            "passed": price.get("recall") is not None and price["recall"] >= 0.50,
        },
        {
            "criterion": "cross_merchant_eligible_priced_offer_coverage",
            "required": 0.05,
            "observed": price.get("eligible_priced_offer_coverage"),
            "passed": (
                price.get("eligible_priced_offer_coverage") is not None
                and price["eligible_priced_offer_coverage"] >= 0.05
            ),
        },
    ]
    passed = all(bool(row["passed"]) for row in criteria)
    return {
        "decision": "GO" if passed else "NO_GO",
        "primary_model": champion_name,
        "selection_method": "validation_only",
        "criteria": criteria,
        "failed_criteria": [row["criterion"] for row in criteria if not row["passed"]],
        "interpretation": (
            "The validation-selected model meets every pre-registered cross-merchant "
            "matching and same-currency price comparison criterion."
            if passed
            else "The system has not demonstrated reliable cross-merchant product matching "
            "and trustworthy same-currency price comparisons. Missing verified merchant IDs, "
            "insufficient denominators, or non-estimable metrics are no-go outcomes."
        ),
        "decision_scope": (
            "research benchmark only; this does not guarantee production performance, "
            "real-time monitoring, or price forecasting"
        ),
    }


def _fit(args: argparse.Namespace) -> None:
    output = Path(args.output_dir)
    lock_path = output / "marketplace_evaluation_lock.json"
    policy_path = output / "frozen_validation_policies.json"
    registry_path = output / "model_registry.json"
    report_path = output / "validation_model_comparison.json"
    if any(path.exists() for path in (lock_path, policy_path, registry_path, report_path)):
        raise FileExistsError(
            "Output already contains a lock or fitted artifacts. Use a new output directory; "
            "the test population and frozen policy must not be overwritten."
        )

    # Pass 1 is label-blind. Test product labels are not materialized in MarketplaceOffer.
    offers_unlabelled = load_jsonl(args.input, include_labels_for_domains=set())
    split = assign_domain_splits(offers_unlabelled, seed=args.split_seed)
    train_domains = {domain for domain, name in split.assignments.items() if name == "train"}
    validation_domains = {
        domain for domain, name in split.assignments.items() if name == "validation"
    }
    train_val_domains = train_domains | validation_domains

    # Pass 2 reads gold labels only for training and validation domains.
    labelled_development = load_jsonl(
        args.input,
        include_labels_for_domains=train_val_domains,
    )
    train_offers = split.offers_for(labelled_development, "train")
    validation_offers = split.offers_for(labelled_development, "validation")
    if any(offer.product_entity_id is None for offer in train_offers + validation_offers):
        raise ValueError("Training and validation records require evaluation-only product labels.")

    selected_depth, depth_selection = select_candidate_depth(
        validation_offers,
        depths=[20, 50, 100],
        target_recall=0.95,
    )
    lock = create_test_lock(
        input_path=args.input,
        offers=offers_unlabelled,
        split=split,
        candidate_depth=selected_depth,
        split_seed=args.split_seed,
    )
    lock["test_domains"] = sorted(
        domain for domain, name in split.assignments.items() if name == "test"
    )
    lock["validation_retrieval_depth_selection"] = depth_selection
    save_json(lock_path, lock)

    pair_seed = 20261210
    train_pairs = generate_pair_records(
        train_offers,
        seed=pair_seed,
        candidate_depth=100,
        hard_similarity_min=0.12,
        negatives_per_positive=2,
        max_pairs_per_product=100,
    )
    training_negative_strata = {
        "hard": sum(row.negative_stratum == "hard" for row in train_pairs),
        "random": sum(row.negative_stratum == "random" for row in train_pairs),
    }
    if not training_negative_strata["hard"] or not training_negative_strata["random"]:
        raise ValueError(
            "The training population must retain both hard and independently sampled random negatives."
        )
    validation_candidates = retrieve_cross_domain_candidates(
        validation_offers,
        depth=selected_depth,
    )
    validation_pairs = candidate_pairs(validation_offers, validation_candidates)
    if len({row.label for row in validation_pairs}) != 2:
        raise ValueError("The frozen validation candidate population must contain both labels.")

    development_manifest_path = output / "development_pair_manifest.json"
    save_json(
        development_manifest_path,
        {
            "input_sha256": sha256_file(args.input),
            "domain_assignments": dict(sorted(split.assignments.items())),
            "training_pair_seed": pair_seed,
            "training_pairs": [
                {
                    "pair_id": row.pair_id,
                    "left_offer_id": row.left.offer_id,
                    "right_offer_id": row.right.offer_id,
                    "label": row.label,
                    "negative_stratum": row.negative_stratum,
                    "query_group": row.query_group,
                    "query_domain": row.query_domain,
                    "candidate_domain": row.candidate_domain,
                }
                for row in train_pairs
            ],
            "validation_candidates": [
                {
                    "query_id": row.query_id,
                    "candidate_id": row.candidate_id,
                    "retrieval_score": row.retrieval_score,
                    "retrieval_rank": row.retrieval_rank,
                    "query_domain": row.query_domain,
                    "candidate_domain": row.candidate_domain,
                }
                for row in validation_candidates
            ],
            "validation_pairs": [
                {
                    "pair_id": row.pair_id,
                    "left_offer_id": row.left.offer_id,
                    "right_offer_id": row.right.offer_id,
                    "label": row.label,
                    "negative_stratum": row.negative_stratum,
                    "query_group": row.query_group,
                    "query_domain": row.query_domain,
                    "candidate_domain": row.candidate_domain,
                    "retrieval_score": row.retrieval_score,
                }
                for row in validation_pairs
            ],
        },
    )

    matchers = [
        FittedMatcher(
            name="tfidf_word_char",
            kind="tfidf",
            seed=None,
            model=None,
            artifact_path=None,
            fit_seconds=0.0,
        )
    ]
    classical, classical_skips = fit_classical_matchers(
        train_pairs,
        validation_pairs,
        output_dir=output / "models" / "classical",
        seeds=args.seeds,
        include_xgboost=True,
    )
    matchers.extend(classical)
    skipped = dict(classical_skips)
    if args.train_transformers:
        transformers, transformer_skips = fit_transformer_matchers(
            train_pairs,
            validation_pairs,
            output_dir=output / "models" / "transformers",
            seeds=args.seeds,
            epochs=args.transformer_epochs,
            batch_size=args.transformer_batch_size,
        )
        matchers.extend(transformers)
        skipped.update(transformer_skips)
    else:
        skipped["distilbert_roberta"] = (
            "Transformer training was not requested. Re-run the fit phase in a fresh "
            "output directory with --train-transformers if the required compute and pinned "
            "model downloads are available."
        )

    frozen: dict[str, Any] = {
        "protocol_id": PRE_REGISTERED_PROTOCOL["protocol_id"],
        "test_lock_sha256": sha256_file(lock_path),
        "development_pair_manifest_sha256": sha256_file(development_manifest_path),
        "validation_candidate_pair_count": len(validation_pairs),
        "training_pair_count": len(train_pairs),
        "training_negative_strata": {
            **training_negative_strata,
        },
        "policies": {},
    }
    validation_results: dict[str, Any] = {
        "protocol_id": PRE_REGISTERED_PROTOCOL["protocol_id"],
        "runtime_environment": _runtime_environment(),
        "split": {
            "domain_counts": {
                name: sum(value == name for value in split.assignments.values())
                for name in ("train", "validation", "test")
            },
            "offer_counts": {
                "train": len(train_offers),
                "validation": len(validation_offers),
                "test": lock["test_offer_count"],
            },
            "product_labels_not_loaded_for_test": True,
        },
        "candidate_depth_selection": depth_selection,
        "validation_candidates": len(validation_candidates),
        "models": [],
        "not_run": skipped,
    }
    registry_models = []
    for matcher in matchers:
        transform = "identity" if matcher.kind == "transformer" else "probability_to_logit"
        raw_scores = matcher.score_pairs(validation_pairs)
        calibration_input = _score_transform(raw_scores, transform)
        policy = freeze_validation_policy(
            raw_validation_scores=calibration_input,
            validation_pairs=validation_pairs,
            score_transform="identity",
            output_dir=output / "policies",
            model_name=matcher.name,
        )
        frozen["policies"][matcher.name] = {
            "score_transform_before_calibration": transform,
            **policy,
        }
        metadata = matcher.metadata()
        metadata["score_transform_before_calibration"] = transform
        registry_models.append(metadata)
        validation_results["models"].append(
            {
                "model": matcher.name,
                "training_seed": matcher.seed,
                "artifact": metadata,
                "validation_metrics": policy["validation_metrics"],
                "decision_policy": policy["decision_policy"],
                "calibration": policy["calibration"],
            }
        )

    champion = _select_validation_champion(validation_results["models"])
    frozen["validation_champion"] = champion
    validation_results["validation_champion"] = champion
    frozen["policies_frozen"] = True
    frozen["test_labels_loaded"] = False
    save_json(
        registry_path,
        {
            "models": registry_models,
            "not_run": skipped,
            "training_seeds": args.seeds,
            "transformer_training_requested": args.train_transformers,
        },
    )
    frozen["model_registry_sha256"] = sha256_file(registry_path)
    save_json(policy_path, frozen)
    save_json(report_path, validation_results)
    print(
        json.dumps(
            {
                "status": "fit_complete_test_not_opened",
                "lock": str(lock_path),
                "candidate_depth": selected_depth,
                "models_fit": [item["model"] for item in registry_models],
                "models_not_run": skipped,
            },
            indent=2,
        )
    )


def _load_matcher(entry: dict[str, Any]) -> FittedMatcher:
    name = str(entry["model"])
    seed = entry.get("training_seed")
    kind = str(entry["kind"])
    artifact_path = entry.get("artifact_path")
    if kind == "tfidf":
        return FittedMatcher(name, "tfidf", None, None, None, 0.0)
    if kind == "classical":
        return load_classical_matcher(artifact_path, name=name, seed=int(seed))
    if kind == "transformer":
        return load_transformer_matcher(
            artifact_path,
            name=name,
            seed=int(seed),
            revision=str(entry["model_revision"]),
        )
    raise ValueError(f"Unknown model registry kind: {kind}")


def _test(args: argparse.Namespace) -> None:
    output = Path(args.output_dir)
    lock_path = output / "marketplace_evaluation_lock.json"
    policy_path = output / "frozen_validation_policies.json"
    registry_path = output / "model_registry.json"
    development_manifest_path = output / "development_pair_manifest.json"
    marker_path = output / "test_started.json"
    report_path = output / "test_evaluation.json"
    manifest_path = output / "test_reproducibility_manifest.json"
    for required in (lock_path, policy_path, registry_path, development_manifest_path):
        if not required.is_file():
            raise FileNotFoundError(f"Required frozen artifact is missing: {required}")
    if any(path.exists() for path in (marker_path, report_path, manifest_path)):
        raise FileExistsError(
            "The locked test evaluation has already been attempted. The test phase is single-use."
        )

    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    frozen = json.loads(policy_path.read_text(encoding="utf-8"))
    registry = json.loads(registry_path.read_text(encoding="utf-8"))

    # Verify all frozen files before the single-use test marker is created.
    from product_resolution.marketplace_eval.models import artifact_sha256

    if frozen.get("model_registry_sha256") != sha256_file(registry_path):
        raise ValueError("Model registry changed after validation policies were frozen.")
    if frozen.get("development_pair_manifest_sha256") != sha256_file(
        development_manifest_path
    ):
        raise ValueError("Training/validation pair manifest changed after policy freeze.")
    for model_entry in registry.get("models", []):
        artifact_path = model_entry.get("artifact_path")
        if model_entry.get("kind") != "tfidf":
            observed_hash = artifact_sha256(artifact_path)
            if observed_hash is None or observed_hash != model_entry.get("artifact_sha256"):
                raise ValueError(
                    f"Model artifact hash mismatch for {model_entry.get('model')!r}."
                )
    for policy_entry in frozen.get("policies", {}).values():
        if sha256_file(policy_entry["calibrator_path"]) != policy_entry["calibrator_sha256"]:
            raise ValueError("A validation-fitted calibrator changed after policy freeze.")
        if sha256_file(policy_entry["policy_path"]) != policy_entry["policy_sha256"]:
            raise ValueError("A validation decision policy changed after policy freeze.")

    # Label-blind verification must pass before the single-use test marker is created.
    offers_unlabelled = load_jsonl(args.input, include_labels_for_domains=set())
    split = assign_domain_splits(offers_unlabelled, seed=int(lock["split_seed"]))
    verify_test_lock(lock, input_path=args.input, offers=offers_unlabelled, split=split)
    if frozen.get("test_labels_loaded") is not False or frozen.get("policies_frozen") is not True:
        raise ValueError("Test cannot open until all validation policies are frozen.")
    if frozen.get("test_lock_sha256") != sha256_file(lock_path):
        raise ValueError("Frozen policies are bound to a different test lock.")

    marker = {
        "status": "started",
        "test_input_sha256": sha256_file(args.input),
        "test_population_sha256": lock["test_offer_population_sha256"],
        "lock_sha256": sha256_file(lock_path),
        "warning": "This marker is single-use; a failed attempt must not be repeated on this test set.",
    }
    save_json(marker_path, marker)

    # Candidate retrieval uses label-blind test offers and is frozen first.
    test_domains = set(lock["test_domains"])
    test_offers_unlabelled = split.offers_for(offers_unlabelled, "test")
    test_candidates, test_retrieval_stats = retrieve_cross_domain_candidates_with_stats(
        test_offers_unlabelled,
        depth=int(lock["candidate_depth"]),
    )
    candidate_runtime = float(test_retrieval_stats["total_seconds"])
    candidate_path = output / "candidate_retrieval_results.json"
    save_json(
        candidate_path,
        {
            "depth": int(lock["candidate_depth"]),
            "candidate_population": [
                {
                    "query_id": row.query_id,
                    "candidate_id": row.candidate_id,
                    "retrieval_score": row.retrieval_score,
                    "retrieval_rank": row.retrieval_rank,
                    "query_domain": row.query_domain,
                    "candidate_domain": row.candidate_domain,
                }
                for row in test_candidates
            ],
            "candidate_pair_count": len(test_candidates),
            "retrieval_runtime_seconds": candidate_runtime,
            "index_stats": test_retrieval_stats,
            "labels_opened": False,
        },
    )

    # Only after the candidate population is frozen are test gold labels loaded.
    labelled_offers = load_jsonl(
        args.input,
        include_labels_for_domains=test_domains,
    )
    test_offers = split.offers_for(labelled_offers, "test")
    if len(test_offers) != int(lock["test_offer_count"]):
        raise ValueError("Loaded held-out offer count differs from locked population.")
    if any(offer.product_entity_id is None for offer in test_offers):
        raise ValueError("Held-out evaluation labels are missing from the locked test population.")
    started = time.perf_counter()
    outputs = []
    pair_predictions_by_model: dict[str, list[dict[str, Any]]] = {}
    champion_name = str(frozen["validation_champion"]["model"])
    for entry in registry["models"]:
        name = str(entry["model"])
        policy_entry = frozen["policies"][name]
        matcher = _load_matcher(entry)
        calibrator = TemperatureScaler.load(policy_entry["calibrator_path"])
        decision_policy = json.loads(
            Path(policy_entry["policy_path"]).read_text(encoding="utf-8")
        )
        transform = str(policy_entry["score_transform_before_calibration"])

        def scorer(rows: list[Any], model: FittedMatcher = matcher, score_type: str = transform) -> np.ndarray:
            return _score_transform(model.score_pairs(rows), score_type)

        result = evaluate_locked_test(
            test_offers,
            test_candidates,
            model_name=name,
            score_pairs=scorer,
            calibrator=calibrator,
            decision_policy=decision_policy,
            artifact_info=entry,
            bootstrap_replicates=args.bootstrap_replicates,
        )
        pair_predictions_by_model[name] = result.pop("pair_predictions")
        result["primary_validation_selected"] = name == champion_name
        outputs.append(result)

    pair_predictions_path = output / "pairwise_test_predictions.json"
    save_json(
        pair_predictions_path,
        {
            "models": pair_predictions_by_model,
            "candidate_population_sha256": sha256_file(candidate_path),
            "labels_opened_after_candidate_population_frozen": True,
        },
    )

    decision = _scientific_decision(
        outputs,
        champion_name,
        test_offers,
        test_domains,
    )
    report = {
        "protocol_id": PRE_REGISTERED_PROTOCOL["protocol_id"],
        "runtime_environment": _runtime_environment(),
        "test_run_id": hashlib.sha256(
            (lock["test_offer_population_sha256"] + sha256_file(policy_path)).encode("utf-8")
        ).hexdigest()[:16],
        "test_input_sha256": sha256_file(args.input),
        "test_offer_population_sha256": lock["test_offer_population_sha256"],
        "test_offer_count": len(test_offers),
        "test_domain_count": len(test_domains),
        "test_domains": sorted(test_domains),
        "test_source_record_hash_coverage": lock["test_source_record_hash_coverage"],
        "marketplace_identity": {
            "offers_with_explicit_marketplace_id": sum(
                offer.marketplace_id is not None for offer in test_offers
            ),
            "offer_coverage": sum(
                offer.marketplace_id is not None for offer in test_offers
            ) / len(test_offers),
            "distinct_explicit_marketplace_ids": len(
                {offer.marketplace_id for offer in test_offers if offer.marketplace_id}
            ),
            "platform_generalisation_estimable": (
                len({offer.marketplace_id for offer in test_offers if offer.marketplace_id}) >= 3
                and all(offer.marketplace_id is not None for offer in test_offers)
            ),
        },
        "candidate_retrieval": {
            "result_path": str(candidate_path),
            "result_sha256": sha256_file(candidate_path),
            "candidate_pair_count": len(test_candidates),
            "retrieval_runtime_seconds": candidate_runtime,
            "index_fit_seconds": test_retrieval_stats["index_fit_seconds"],
            "index_search_seconds": test_retrieval_stats["search_seconds"],
            "index_memory_bytes": test_retrieval_stats["index_memory_bytes"],
            "depth_selected_on": "validation_only",
        },
        "pairwise_predictions": {
            "result_path": str(pair_predictions_path),
            "result_sha256": sha256_file(pair_predictions_path),
            "prediction_count": sum(len(values) for values in pair_predictions_by_model.values()),
        },
        "validation_champion": frozen["validation_champion"],
        "scientific_decision": decision,
        "models": outputs,
        "test_scoring_runtime_seconds": time.perf_counter() - started,
        "claim_boundary": (
            "A domain-held-out result measures generalisation to unseen hostnames. It does not "
            "establish generalisation to unseen marketplace platforms unless explicit marketplace "
            "IDs represent independently verified platform identities."
        ),
    }
    save_json(report_path, report)
    code_files = [
        Path(__file__),
        Path(__file__).parents[1] / "product_resolution" / "marketplace_eval" / "contracts.py",
        Path(__file__).parents[1] / "product_resolution" / "marketplace_eval" / "splits.py",
        Path(__file__).parents[1] / "product_resolution" / "marketplace_eval" / "evaluation.py",
        Path(__file__).parents[1] / "product_resolution" / "marketplace_eval" / "metrics.py",
        Path(__file__).parents[1] / "product_resolution" / "marketplace_eval" / "models.py",
        Path(__file__).parents[1] / "product_resolution" / "marketplace_eval" / "protocol.py",
    ]
    manifest = {
        "protocol_id": PRE_REGISTERED_PROTOCOL["protocol_id"],
        "lock_sha256": sha256_file(lock_path),
        "frozen_validation_policies_sha256": sha256_file(policy_path),
        "model_registry_sha256": sha256_file(registry_path),
        "development_pair_manifest_sha256": sha256_file(development_manifest_path),
        "input_sha256": sha256_file(args.input),
        "candidate_retrieval_path": str(candidate_path),
        "candidate_retrieval_sha256": sha256_file(candidate_path),
        "pairwise_predictions_path": str(pair_predictions_path),
        "pairwise_predictions_sha256": sha256_file(pair_predictions_path),
        "test_source_record_sha256": lock["test_source_record_sha256"],
        "test_report_sha256": sha256_file(report_path),
        "code_sha256": {
            path.name: sha256_file(path) for path in code_files if path.is_file()
        },
        "runtime_environment": report["runtime_environment"],
        "test_attempt": "single_use_completed",
        "test_report_path": str(report_path),
        "test_labels_opened_after_policy_freeze": True,
    }
    save_json(manifest_path, manifest)
    marker["status"] = "completed"
    marker["report_sha256"] = sha256_file(report_path)
    save_json(marker_path, marker)
    _write_markdown(output / "MARKETPLACE_EVALUATION_REPORT.md", report)
    print(
        json.dumps(
            {
                "status": "locked_test_evaluated_once",
                "report": str(report_path),
                "manifest": str(manifest_path),
                "models": [item["model"] for item in outputs],
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("fit", "test"), required=True)
    parser.add_argument("--input", required=True, help="JSONL in the Account 3 ExternalOffer contract")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split-seed", type=int, default=20261210)
    parser.add_argument("--seeds", type=_parse_seeds, default=_parse_seeds("42,123,2026"))
    parser.add_argument("--train-transformers", action="store_true")
    parser.add_argument("--transformer-epochs", type=int, default=3)
    parser.add_argument("--transformer-batch-size", type=int, default=8)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    args = parser.parse_args()
    if args.phase == "fit":
        _fit(args)
    else:
        _test(args)


if __name__ == "__main__":
    main()
