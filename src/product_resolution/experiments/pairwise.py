"""Validation-calibrated pairwise evaluation and dense retrieval-based resolution."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

from product_resolution.calibration.decisions import (
    apply_decision_policy,
    risk_coverage_curve,
    save_decision_policy,
    select_thresholds,
)
from product_resolution.calibration.metrics import calibration_metrics
from product_resolution.calibration.scalers import IsotonicCalibrator, TemperatureScaler
from product_resolution.models.bi_encoder import TransformerBiEncoder
from product_resolution.price_intelligence.aggregation import aggregate_prices
from product_resolution.resolution.cluster_metrics import clustering_metrics
from product_resolution.resolution.clustering import complete_linkage, constrained_union_find
from product_resolution.resolution.graph_builder import build_match_graph
from product_resolution.retrieval.common import get_value, identity_features, offer_id
from product_resolution.retrieval.embedding_index import build_embedding_index
from product_resolution.retrieval.reranker import rerank_candidates
from product_resolution.schema import OfferFeatures, PairwiseExample
from product_resolution.validation import (
    raise_for_errors,
    validate_pairwise,
    validate_split_overlap,
    validate_splits,
)

FeaturePair = tuple[OfferFeatures, OfferFeatures]
Calibrator = TemperatureScaler | IsotonicCalibrator


def _feature_pair(example: PairwiseExample) -> FeaturePair:
    return identity_features(example.left), identity_features(example.right)


def _score_pairs(scorer: Any, pairs: list[FeaturePair]) -> np.ndarray:
    if hasattr(scorer, "score_pairs"):
        values = scorer.score_pairs(pairs)
    elif callable(scorer):
        values = scorer(pairs)
    else:
        raise TypeError("The trained scorer must expose score_pairs(pairs) or be callable.")
    scores = np.asarray(values, dtype=float).reshape(-1)
    if len(scores) != len(pairs):
        raise ValueError("The scorer must return one logit per input pair.")
    if not np.isfinite(scores).all():
        raise ValueError("The scorer returned a non-finite logit.")
    return scores


def _unique_test_offers(examples: Sequence[PairwiseExample]) -> list[Any]:
    offers: dict[str, Any] = {}
    signatures: dict[str, tuple[Any, ...]] = {}
    for example in examples:
        for offer in (example.left, example.right):
            identifier = offer_id(offer)
            signature = (
                identity_features(offer),
                get_value(offer, "product_entity_id"),
            )
            if identifier in signatures and signatures[identifier] != signature:
                raise ValueError(f"Offer {identifier} has inconsistent test-split attributes.")
            signatures[identifier] = signature
            offers.setdefault(identifier, offer)
    return [offers[key] for key in sorted(offers)]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _directory_hashes(directory: Path) -> dict[str, str]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {directory}")
    return {
        path.relative_to(directory).as_posix(): _sha256_file(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def verify_report_manifest(
    report_path: str | Path,
    manifest_path: str | Path,
) -> dict[str, Any]:
    """Verify the detached manifest's SHA-256 against the exact saved report bytes."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("hash_algorithm") != "sha256":
        raise ValueError("The reproducibility manifest has an unsupported integrity format.")
    expected_digest = manifest.get("report_sha256")
    if not isinstance(expected_digest, str) or len(expected_digest) != 64:
        raise ValueError("The reproducibility manifest does not contain a valid report SHA-256.")
    actual_digest = _sha256_file(Path(report_path))
    if actual_digest != expected_digest:
        raise ValueError("The saved report SHA-256 does not match the detached manifest.")
    return manifest


def verify_reproducibility_index(
    index_path: str | Path,
    report_path: str | Path,
    manifest_path: str | Path,
) -> dict[str, Any]:
    """Verify the detached index binds the exact report and manifest bytes."""
    index = json.loads(Path(index_path).read_text(encoding="utf-8"))
    if (
        not isinstance(index, dict)
        or index.get("index_format_version") != 1
        or index.get("hash_algorithm") != "sha256"
    ):
        raise ValueError("The detached reproducibility index has an unsupported format.")
    manifest = verify_report_manifest(report_path, manifest_path)
    expected = {
        "report_path": str(Path(report_path)),
        "report_sha256": manifest["report_sha256"],
        "manifest_path": str(Path(manifest_path)),
        "manifest_sha256": _sha256_file(Path(manifest_path)),
    }
    for key, value in expected.items():
        if index.get(key) != value:
            raise ValueError(f"Detached reproducibility index has an invalid {key}.")
    return index


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _retrieval_resolution(
    test: Sequence[PairwiseExample],
    bi_encoder: TransformerBiEncoder,
    scorer: Any,
    calibrator: Calibrator,
    decision_policy: dict[str, Any],
    candidate_k: int,
    clustering_method: str,
) -> dict[str, Any]:
    """Run dense retrieval -> feature-safe reranking -> frozen policy -> clusters/prices.

    The left side of each official test pair is treated as the query population and
    the right side as the candidate catalogue. This is a reproducible pairwise-test
    retrieval experiment, not a substitute for the separate WDC Block benchmark.
    """
    if candidate_k < 1:
        raise ValueError("candidate_k must be positive.")

    query_map: dict[str, Any] = {}
    catalogue_map: dict[str, Any] = {}
    known_pair_labels: dict[tuple[str, str], int] = {}
    positives_by_query: dict[str, set[str]] = {}
    for example in test:
        left_id = offer_id(example.left)
        right_id = offer_id(example.right)
        query_map.setdefault(left_id, example.left)
        catalogue_map.setdefault(right_id, example.right)
        known_pair_labels[(left_id, right_id)] = int(example.label)
        if example.label == 1:
            positives_by_query.setdefault(left_id, set()).add(right_id)

    queries = [query_map[key] for key in sorted(query_map)]
    catalogue = [catalogue_map[key] for key in sorted(catalogue_map)]
    if not queries or not catalogue:
        raise ValueError("The held-out pairwise split must contain query and candidate offers.")

    index_started = time.perf_counter()
    index = build_embedding_index(
        catalogue,
        bi_encoder.encode_offers,
        use_faiss=False,
    )
    index_build_seconds = time.perf_counter() - index_started

    query_started = time.perf_counter()
    query_embeddings = bi_encoder.encode_offers(queries)
    if query_embeddings.shape[0] != len(queries):
        raise RuntimeError("The bi-encoder returned an unexpected number of query embeddings.")

    per_query: dict[str, list[dict[str, Any]]] = {}
    accepted_edges: list[dict[str, Any]] = []
    retrieved_pair_keys: set[tuple[str, str]] = set()
    decision_counts = {
        "automatic_match": 0,
        "manual_review": 0,
        "reject": 0,
    }
    for query, query_vector in zip(queries, query_embeddings, strict=True):
        query_id = offer_id(query)
        retrieval_rows = index.search(query_vector, k=candidate_k, query_id=query_id)
        candidate_offers = [row["offer"] for row in retrieval_rows]
        ranked_rows = rerank_candidates(query, candidate_offers, scorer)
        if ranked_rows:
            logits = np.asarray([row["score"] for row in ranked_rows], dtype=float)
            probabilities = calibrator.predict_proba(logits)
            decisions = apply_decision_policy(
                probabilities.tolist(),
                match_threshold=float(decision_policy["match_threshold"]),
                reject_threshold=float(decision_policy["reject_threshold"]),
            )
        else:
            probabilities = np.asarray([], dtype=float)
            decisions = []

        output_rows: list[dict[str, Any]] = []
        for row, probability, decision in zip(
            ranked_rows,
            probabilities,
            decisions,
            strict=True,
        ):
            candidate_id = str(row["offer_id"])
            retrieved_pair_keys.add((query_id, candidate_id))
            decision_counts[decision] += 1
            output = {
                "offer_id": candidate_id,
                "raw_logit": float(row["score"]),
                "match_probability": float(probability),
                "decision": decision,
            }
            output_rows.append(output)
            if decision == "automatic_match":
                accepted_edges.append(
                    {
                        "left_id": query_id,
                        "right_id": candidate_id,
                        "score": float(probability),
                    }
                )
        per_query[query_id] = output_rows
    query_seconds = time.perf_counter() - query_started

    positive_pairs = {
        (query_id, candidate_id)
        for query_id, candidate_ids in positives_by_query.items()
        for candidate_id in candidate_ids
    }
    retrieved_positive_pairs = positive_pairs & retrieved_pair_keys
    known_retrieved = [
        (pair, label) for pair, label in known_pair_labels.items() if pair in retrieved_pair_keys
    ]
    if known_retrieved:
        known_truth = np.asarray([label for _, label in known_retrieved], dtype=int)
        known_predictions = np.asarray(
            [
                int(
                    next(
                        row["decision"]
                        for row in per_query[query_id]
                        if row["offer_id"] == candidate_id
                    )
                    == "automatic_match"
                )
                for (query_id, candidate_id), _ in known_retrieved
            ],
            dtype=int,
        )
        precision, recall, f1, _ = precision_recall_fscore_support(
            known_truth,
            known_predictions,
            average="binary",
            zero_division=0,
        )
        observed_pair_metrics: dict[str, float | int | None] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "evaluated_test_pairs": int(len(known_retrieved)),
        }
    else:
        observed_pair_metrics = {
            "precision": None,
            "recall": None,
            "f1": None,
            "evaluated_test_pairs": 0,
        }

    all_offers = _unique_test_offers(test)
    graph = build_match_graph(
        all_offers,
        accepted_edges,
        threshold=float(decision_policy["match_threshold"]),
    )
    cluster_functions = {
        "constrained_union_find": constrained_union_find,
        "complete_linkage": complete_linkage,
    }
    predicted_entities = cluster_functions[clustering_method](
        all_offers,
        graph["edges"],
        threshold=float(decision_policy["match_threshold"]),
    )
    true_entities = [get_value(offer, "product_entity_id") for offer in all_offers]
    if any(value is None for value in true_entities):
        raise ValueError("Test offers must contain product_entity_id for clustering evaluation.")
    cluster_metrics = clustering_metrics(
        [str(value) for value in true_entities],
        [predicted_entities[offer_id(offer)] for offer in all_offers],
        offer_ids=[offer_id(offer) for offer in all_offers],
    )
    price_comparisons = aggregate_prices(all_offers, entity_ids=predicted_entities)

    return {
        "protocol": {
            "query_population": "left side of official WDC Products test pairs",
            "candidate_catalogue": "right side of official WDC Products test pairs",
            "candidate_k": candidate_k,
            "index_backend": index.backend,
            "test_used_for_model_or_threshold_selection": False,
            "benchmark_scope_note": (
                "This is a pairwise-test retrieval/resolution experiment. "
                "It is not the separate WDC Block benchmark."
            ),
        },
        "retrieval": {
            "query_count": len(queries),
            "catalogue_count": len(catalogue),
            "retrieved_candidate_count": len(retrieved_pair_keys),
            "positive_test_pairs": len(positive_pairs),
            "positive_test_pairs_retrieved": len(retrieved_positive_pairs),
            "positive_pair_recall_at_k": (
                len(retrieved_positive_pairs) / len(positive_pairs) if positive_pairs else None
            ),
            "index_build_seconds": index_build_seconds,
            "query_retrieval_and_rerank_seconds": query_seconds,
            "index_memory_bytes": index.memory_bytes,
        },
        "reranked_observed_test_pairs": observed_pair_metrics,
        "decision_counts_over_retrieved_candidates": decision_counts,
        "entity_resolution": {
            "accepted_match_edges": len(graph["edges"]),
            "resolved_entity_ids": predicted_entities,
            "clustering_metrics": cluster_metrics,
            "historical_currency_separated_prices": price_comparisons,
        },
        "per_query": per_query,
    }


def run_pairwise_experiment(
    train: Sequence[PairwiseExample],
    validation: Sequence[PairwiseExample],
    test: Sequence[PairwiseExample] | Callable[[], Sequence[PairwiseExample]],
    scorer: Any,
    *,
    artifact_dir: str | Path,
    output_path: str | Path,
    seed: int = 42,
    calibration_method: str = "temperature",
    false_positive_cost: float = 5.0,
    false_negative_cost: float = 1.0,
    review_cost: float = 0.25,
    max_review_rate: float | None = None,
    clustering_method: str = "constrained_union_find",
    bi_encoder: TransformerBiEncoder | None = None,
    candidate_k: int = 50,
    checkpoint_dirs: dict[str, str | Path] | None = None,
    training_summary: dict[str, Any] | None = None,
    training_provenance: dict[str, Any] | None = None,
    checkpoint_reuse_evidence: dict[str, Any] | None = None,
    run_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit calibration/policy on validation, then evaluate pairwise and resolution paths."""
    if not train or not validation:
        raise ValueError("Train and validation partitions must both be non-empty.")
    development_rows = [*train, *validation]
    if any(row.metadata.config.task != "pairwise" for row in development_rows):
        raise ValueError("Pairwise resolution accepts only pairwise WDC records.")
    if any(row.metadata.config.evaluation != "unseen" for row in development_rows):
        raise ValueError(
            "WDC Products pairwise resolution requires evaluation='unseen'; "
            "seen and half-seen are not permitted."
        )
    config = train[0].metadata.config
    if any(row.metadata.config != config for row in development_rows):
        raise ValueError("Train and validation must use one identical benchmark configuration.")
    if any(
        row.metadata.split != split
        for split, rows in (("train", train), ("validation", validation))
        for row in rows
    ):
        raise ValueError("Development pairwise records carry incorrect split metadata.")
    raise_for_errors(validate_pairwise(train))
    raise_for_errors(validate_pairwise(validation))
    raise_for_errors(validate_split_overlap(train, validation, "validation"))
    if calibration_method not in {"temperature", "isotonic"}:
        raise ValueError("calibration_method must be 'temperature' or 'isotonic'.")
    if clustering_method == "connected_components":
        raise ValueError(
            "connected_components ignores cross-cluster identity contradictions and is not "
            "permitted when pairwise results feed automatic price aggregation."
        )
    if clustering_method not in {"constrained_union_find", "complete_linkage"}:
        raise ValueError("Unknown or non-conservative clustering method for price aggregation.")
    if candidate_k < 1:
        raise ValueError("candidate_k must be positive.")

    train_labels = {row.label for row in train}
    validation_labels = np.asarray([row.label for row in validation], dtype=int)
    if train_labels != {0, 1}:
        raise ValueError("The training partition must contain both binary classes.")
    if set(np.unique(validation_labels)) != {0, 1}:
        raise ValueError("The validation partition must contain both binary classes.")
    if set(np.unique(test_labels)) - {0, 1}:
        raise ValueError("The test partition contains a non-binary label.")

    artifact_path = Path(artifact_dir)
    artifact_path.mkdir(parents=True, exist_ok=True)
    if not hasattr(scorer, "score_pairs") and not callable(scorer):
        raise TypeError("The trained scorer must expose score_pairs(pairs) or be callable.")

    validation_pairs = [_feature_pair(row) for row in validation]
    validation_logits = _score_pairs(scorer, validation_pairs)
    calibrator: Calibrator
    if calibration_method == "temperature":
        calibrator = TemperatureScaler().fit(validation_logits, validation_labels)
    else:
        calibrator = IsotonicCalibrator().fit(validation_logits, validation_labels)
    validation_probabilities = calibrator.predict_proba(validation_logits)
    decision_policy = select_thresholds(
        validation_probabilities.tolist(),
        validation_labels.tolist(),
        false_positive_cost=false_positive_cost,
        false_negative_cost=false_negative_cost,
        review_cost=review_cost,
        max_review_rate=max_review_rate,
    )

    # Persist validation-fitted calibration and policy before opening the held-out
    # test partition. The CLI supplies test as a callable for this ordering.
    calibration_path = artifact_path / "calibrator.json"
    if isinstance(calibrator, TemperatureScaler):
        calibrator.save(
            calibration_path,
            provenance={"fit_split": "validation", "validation_pair_count": len(validation)},
        )
    else:
        calibrator.save(
            calibration_path,
            provenance={"fit_split": "validation", "validation_pair_count": len(validation)},
        )
    policy_path = artifact_path / "decision_policy.json"
    save_decision_policy(decision_policy, policy_path)

    test_rows = list(test()) if callable(test) else list(test)
    if not test_rows:
        raise ValueError("The held-out test partition must be non-empty.")
    if any(row.metadata.config != config for row in test_rows):
        raise ValueError("Test must use the same benchmark configuration as train and validation.")
    if any(row.metadata.split != "test" for row in test_rows):
        raise ValueError("Held-out records must carry test split metadata.")
    raise_for_errors(validate_splits(train, validation, test_rows, "unseen"))
    test_labels = np.asarray([row.label for row in test_rows], dtype=int)
    if set(np.unique(test_labels)) - {0, 1}:
        raise ValueError("The test partition contains a non-binary label.")

    # The held-out test set is scored only after the calibrator and policy are frozen.
    test_pairs = [_feature_pair(row) for row in test_rows]
    test_logits = _score_pairs(scorer, test_pairs)
    test_probabilities = calibrator.predict_proba(test_logits)
    decisions = apply_decision_policy(
        test_probabilities.tolist(),
        match_threshold=float(decision_policy["match_threshold"]),
        reject_threshold=float(decision_policy["reject_threshold"]),
    )
    decided_mask = np.asarray([decision != "manual_review" for decision in decisions])
    decided_predictions = np.asarray(
        [int(decision == "automatic_match") for decision in decisions],
        dtype=int,
    )
    if decided_mask.any():
        precision, recall, f1, _ = precision_recall_fscore_support(
            test_labels[decided_mask],
            decided_predictions[decided_mask],
            average="binary",
            zero_division=0,
        )
        selective_metrics: dict[str, float | int | None] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "decided_pairs": int(decided_mask.sum()),
            "decision_coverage": float(decided_mask.mean()),
        }
    else:
        selective_metrics = {
            "precision": None,
            "recall": None,
            "f1": None,
            "decided_pairs": 0,
            "decision_coverage": 0.0,
        }

    test_error_examples: list[dict[str, Any]] = []
    for example, logit, probability, decision in zip(
        test_rows,
        test_logits,
        test_probabilities,
        decisions,
        strict=True,
    ):
        error_type = None
        if decision == "automatic_match" and example.label == 0:
            error_type = "false_positive"
        elif decision == "reject" and example.label == 1:
            error_type = "false_negative"
        if error_type is not None and len(test_error_examples) < 100:
            test_error_examples.append(
                {
                    "pair_id": example.pair_id,
                    "true_label": int(example.label),
                    "raw_logit": float(logit),
                    "match_probability": float(probability),
                    "decision": decision,
                    "error_type": error_type,
                }
            )

    test_offers = _unique_test_offers(test_rows)
    edges = []
    for example, probability, decision in zip(test_rows, test_probabilities, decisions, strict=True):
        if decision == "automatic_match":
            edges.append(
                {
                    "left_id": offer_id(example.left),
                    "right_id": offer_id(example.right),
                    "score": float(probability),
                }
            )
    cluster_functions = {
        "constrained_union_find": constrained_union_find,
        "complete_linkage": complete_linkage,
    }
    predicted_entities = cluster_functions[clustering_method](
        test_offers,
        edges,
        threshold=float(decision_policy["match_threshold"]),
    )
    true_entities = [get_value(offer, "product_entity_id") for offer in test_offers]
    if any(value is None for value in true_entities):
        raise ValueError("Test offers must contain product_entity_id for clustering evaluation.")
    clustering = clustering_metrics(
        [str(value) for value in true_entities],
        [predicted_entities[offer_id(offer)] for offer in test_offers],
        offer_ids=[offer_id(offer) for offer in test_offers],
    )
    offer_lookup = {offer_id(offer): offer for offer in test_offers}
    for error_type in ("incorrect_merges", "fragmented_entities"):
        for example in clustering["error_examples"][error_type]:
            for side in ("left", "right"):
                item_id = example[f"{side}_offer_id"]
                offer = offer_lookup[item_id]
                example[f"{side}_offer"] = {
                    field: get_value(offer, field)
                    for field in ("brand", "title", "description", "product_type")
                }
    prices = aggregate_prices(test_offers, entity_ids=predicted_entities)

    dense_resolution = None
    if bi_encoder is not None:
        dense_resolution = _retrieval_resolution(
            test_rows,
            bi_encoder,
            scorer,
            calibrator,
            decision_policy,
            candidate_k,
            clustering_method,
        )

    checkpoint_hashes = {}
    for model_name, model_path_value in (checkpoint_dirs or {}).items():
        model_path = Path(model_path_value)
        checkpoint_hashes[model_name] = {
            "path": str(model_path),
            "files_sha256": _directory_hashes(model_path),
        }

    result = {
        "benchmark": {
            "task": "pairwise",
            "configuration": {
                "archive": train[0].metadata.config.archive_name,
                "development_size": train[0].metadata.config.development_size,
                "evaluation": train[0].metadata.config.evaluation,
                "corner_case_percent": train[0].metadata.config.corner_case_percent,
            },
            "train_pairs": len(train),
            "validation_pairs": len(validation),
            "test_pairs": len(test_rows),
        },
        "model": {
            "scorer_class": type(scorer).__name__,
            "bi_encoder_class": type(bi_encoder).__name__ if bi_encoder is not None else None,
            "seed": seed,
            "training_pairs": len(train),
            "feature_profile": "identity",
            "scoring_interface": "OfferFeatures pair",
            "candidate_k": candidate_k,
        },
        "training_summary": training_summary,
        "training_provenance": training_provenance,
        "checkpoint_reuse_evidence": checkpoint_reuse_evidence,
        "run_provenance": run_provenance,
        "checkpoint_hashes": checkpoint_hashes,
        "calibration": {
            "method": calibration_method,
            "fit_split": "validation",
            "validation": calibration_metrics(validation_probabilities, validation_labels),
            "test": calibration_metrics(test_probabilities, test_labels),
            "artifact": str(calibration_path),
            "artifact_sha256": _sha256_file(calibration_path),
        },
        "decision_policy": {
            **decision_policy,
            "fit_split": "validation",
            "artifact": str(policy_path),
            "artifact_sha256": _sha256_file(policy_path),
        },
        "test_pairwise": {
            "selective_metrics": selective_metrics,
            "decision_counts": {
                name: decisions.count(name)
                for name in ("automatic_match", "manual_review", "reject")
            },
            "risk_coverage": risk_coverage_curve(test_probabilities.tolist(), test_labels.tolist()),
            "error_examples": test_error_examples,
        },
        "clustering": clustering,
        "resolved_entity_ids": predicted_entities,
        "observed_offer_price_summaries": prices,
        "retrieval_resolution": dense_resolution,
        "provenance": {
            "train_source_files": sorted({row.metadata.source_file for row in train}),
            "validation_source_files": sorted({row.metadata.source_file for row in validation}),
            "test_source_files": sorted({row.metadata.source_file for row in test_rows}),
            "train_sha256": sorted(
                {row.metadata.source_sha256 for row in train if row.metadata.source_sha256}
            ),
            "validation_sha256": sorted(
                {row.metadata.source_sha256 for row in validation if row.metadata.source_sha256}
            ),
            "test_sha256": sorted(
                {row.metadata.source_sha256 for row in test_rows if row.metadata.source_sha256}
            ),
            "calibration_fit_split": "validation",
            "threshold_selection_split": "validation",
            "test_used_for_selection": False,
        },
    }
    serializable = _json_safe(result)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = artifact_path / "reproducibility_manifest.json"

    # The report contains the detached manifest location, but never its digest. This
    # keeps the integrity contract non-circular: finalize/hash the report first, then
    # write a manifest that authenticates those exact report bytes.
    serializable["reproducibility_manifest"] = str(manifest_path)
    report_bytes = (json.dumps(serializable, indent=2, allow_nan=False) + "\n").encode("utf-8")
    output.write_bytes(report_bytes)
    report_sha256 = hashlib.sha256(report_bytes).hexdigest()

    provenance = serializable["provenance"]
    manifest = {
        "manifest_format_version": 2,
        "hash_algorithm": "sha256",
        "benchmark": serializable["benchmark"],
        "seed": seed,
        "train_source_files": provenance["train_source_files"],
        "validation_source_files": provenance["validation_source_files"],
        "test_source_files": provenance["test_source_files"],
        "source_sha256": {
            "train": provenance["train_sha256"],
            "validation": provenance["validation_sha256"],
            "test": provenance["test_sha256"],
        },
        "training_provenance": serializable["training_provenance"],
        "checkpoint_reuse_evidence": serializable["checkpoint_reuse_evidence"],
        "run_provenance": serializable["run_provenance"],
        "checkpoint_hashes": serializable["checkpoint_hashes"],
        "calibrator_sha256": _sha256_file(calibration_path),
        "decision_policy_sha256": _sha256_file(policy_path),
        "calibration_fit_split": serializable["calibration"]["fit_split"],
        "threshold_selection_split": serializable["decision_policy"]["fit_split"],
        "report_path": str(output),
        "report_sha256": report_sha256,
        "test_used_for_selection": provenance["test_used_for_selection"],
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    verify_report_manifest(output, manifest_path)

    # This detached index binds the finalized report to its detached manifest
    # without introducing a report/manifest hash cycle.
    index_path = artifact_path / "reproducibility_index.json"
    integrity_index = {
        "index_format_version": 1,
        "hash_algorithm": "sha256",
        "report_path": str(output),
        "report_sha256": report_sha256,
        "manifest_path": str(manifest_path),
        "manifest_sha256": _sha256_file(manifest_path),
    }
    index_path.write_text(
        json.dumps(integrity_index, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return cast(dict[str, Any], serializable)
