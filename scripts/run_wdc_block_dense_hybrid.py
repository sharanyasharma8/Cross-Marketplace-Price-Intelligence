"""Evaluate the verified Transformer bi-encoder for WDC Block dense and hybrid retrieval.

This experiment is separate from WDC Products pairwise classification. It reuses
the approved train/validation-only bi-encoder, indexes WDC Block Table B identity
text, selects K and RRF settings on the existing query-disjoint validation population,
then evaluates the derived test population once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from product_resolution.data.wdc_block import download_wdc_block
from product_resolution.models.bi_encoder import TransformerBiEncoder
from product_resolution.retrieval.dense_index import DenseIndex
from product_resolution.retrieval.metrics import evaluate_labeled_retrieval
from product_resolution.retrieval.tfidf_index import TfidfIndex
from product_resolution.schema import Offer

if __package__:
    from .run_wdc_block_small import (
        EXPECTED_ARCHIVE,
        EXPECTED_SOURCE_URL,
        VALIDATION_TARGET,
        _archive_member_audit,
        _disjoint_query_ids,
        _labelled_pairs,
        _load_candidate_benchmark_data,
        _process_memory_bytes,
        _selected_split_counts,
        _split_label_counts,
    )
else:
    from run_wdc_block_small import (
        EXPECTED_ARCHIVE,
        EXPECTED_SOURCE_URL,
        VALIDATION_TARGET,
        _archive_member_audit,
        _disjoint_query_ids,
        _labelled_pairs,
        _load_candidate_benchmark_data,
        _process_memory_bytes,
        _selected_split_counts,
        _split_label_counts,
    )

EXPECTED_ARCHIVE_SHA256 = "dd18af229f14376c50dc63c67f44354bb05d9e7b1ddfde5efdedb85a0edefc88"
TRAIN_SHA256 = "1915a92de76ddbf63a6c4d7ff3162df98f505033a8ad12ee7072b78b083d77c6"
VALIDATION_SHA256 = "892e8d39cc8230dce5039a4bded16be1237d5c5c37b94a37404226d349ef3df8"
BI_ENCODER_WEIGHTS_SHA256 = "d09abe00d07fd67d16f7003c9a2e562f8cef16b60d55a562f319e958af0a54c7"
RRF_CONSTANTS = (10, 30, 60)
RRF_WEIGHTS = ((1.0, 1.0), (1.0, 2.0), (2.0, 1.0))
DEFAULT_MAX_K = 200
REPORT_K_VALUES = (1, 5, 10, 20, 50, 100, 200)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_official_archive(archive_path: Path, source_manifest: dict[str, Any]) -> None:
    """Fail closed unless the downloaded bytes match the pinned official WDC Block archive."""
    if (
        archive_path.name != EXPECTED_ARCHIVE
        or source_manifest.get("source_url") != EXPECTED_SOURCE_URL
    ):
        raise ValueError("Downloaded WDC Block archive does not match the canonical source.")
    actual_sha256 = _sha256(archive_path)
    if (
        actual_sha256 != EXPECTED_ARCHIVE_SHA256
        or source_manifest.get("sha256") != EXPECTED_ARCHIVE_SHA256
        or source_manifest.get("archive_size_bytes") != archive_path.stat().st_size
    ):
        raise ValueError("Downloaded WDC Block archive does not match the pinned SHA-256 and size.")


def _clean_text(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "<na>"}:
        return None
    return text


def _identity_records(frame: pd.DataFrame, prefix: str) -> list[dict[str, Any]]:
    """Return only offer ID plus the three approved predictive text fields."""
    records: list[dict[str, Any]] = []
    for row in frame.to_dict(orient="records"):
        raw_id = _clean_text(row.get("offer_id"))
        if raw_id is None:
            raise ValueError("WDC Block offer record has a missing offer ID.")
        records.append(
            {
                "offer_id": f"{prefix}:{raw_id}",
                "brand": _clean_text(row.get("brand")),
                "title": _clean_text(row.get("title")),
                "description": _clean_text(row.get("description")),
            }
        )
    return records


def _to_offer(record: dict[str, Any]) -> Offer:
    """Build a typed identity-only offer for the saved bi-encoder."""
    return Offer(
        offer_id=str(record["offer_id"]),
        brand=record.get("brand"),
        title=record.get("title"),
        description=record.get("description"),
        price=None,
        price_currency=None,
        product_entity_id=None,
        source_fields={},
    )


def _verify_bi_encoder_checkpoint(checkpoint_root: Path) -> dict[str, Any]:
    """Fail closed unless the bi-encoder came from the exact approved development bytes."""
    model_dir = checkpoint_root / "bi_encoder"
    summary_path = checkpoint_root / "training_run_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing Transformer training summary: {summary_path}")
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Missing bi-encoder checkpoint directory: {model_dir}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    provenance = summary.get("dataset_provenance", {})
    benchmark = provenance.get("benchmark_config", {})
    if summary.get("test_split_loaded") is not False or provenance.get("test_loaded") is not False:
        raise ValueError("Bi-encoder training provenance does not prove test exclusion.")
    if (
        benchmark.get("task") != "pairwise"
        or benchmark.get("corner_case_percent") != 80
        or benchmark.get("development_size") != "small"
    ):
        raise ValueError("Bi-encoder was not trained on the approved WDC Products 80-small task.")

    expected_splits = {
        "train": TRAIN_SHA256,
        "validation": VALIDATION_SHA256,
    }
    for split_name, expected_hash in expected_splits.items():
        split = provenance.get(split_name, {})
        if split.get("split") != split_name or split.get("source_sha256") != [expected_hash]:
            raise ValueError(
                f"Bi-encoder {split_name} source hash differs from the approved WDC Products split."
            )

    model_provenance = json.loads(
        (model_dir / "dataset_provenance.json").read_text(encoding="utf-8")
    )
    if model_provenance.get("test_loaded") is not False:
        raise ValueError("Bi-encoder checkpoint provenance does not exclude test data.")
    for split_name, expected_hash in expected_splits.items():
        split = model_provenance.get(split_name, {})
        if split.get("source_sha256") != [expected_hash]:
            raise ValueError(
                f"Bi-encoder checkpoint {split_name} hash differs from the approved source."
            )

    history = json.loads((model_dir / "training_history.json").read_text(encoding="utf-8"))
    model_summary = summary.get("models", {}).get("bi_encoder", {})
    if history.get("selection_metric") != "validation_pr_auc" or history.get(
        "best_epoch"
    ) != model_summary.get("best_epoch"):
        raise ValueError("Bi-encoder checkpoint was not selected using validation PR-AUC.")

    weights_path = model_dir / "model_state.pt"
    weights_sha = _sha256(weights_path)
    if weights_sha != BI_ENCODER_WEIGHTS_SHA256:
        raise ValueError("Bi-encoder model weights do not match the approved artifact checksum.")

    model_config = json.loads((model_dir / "transformer_config.json").read_text(encoding="utf-8"))
    if (
        model_config.get("model_checkpoint") != "distilbert-base-uncased"
        or model_config.get("embedding_dim") != 256
        or model_config.get("pooling") != "mean"
    ):
        raise ValueError("Bi-encoder architecture does not match the verified model artifact.")

    return {
        "source_training_run_id": 48116085488,
        "source_artifact_id": 16198399535,
        "historical_benchmark_evaluation_label": benchmark.get("evaluation"),
        "approved_train_sha256": TRAIN_SHA256,
        "approved_validation_sha256": VALIDATION_SHA256,
        "test_loaded_during_training": False,
        "checkpoint_selection_metric": history["selection_metric"],
        "best_epoch": history.get("best_epoch"),
        "weights_sha256": weights_sha,
        "model_config": model_config,
        "predictive_fields": ["brand", "title", "description"],
        "checkpoint_type": "TransformerBiEncoder",
    }


def _search_lexical(
    index: TfidfIndex,
    queries: list[dict[str, Any]],
    k: int,
) -> tuple[dict[str, list[dict[str, Any]]], float]:
    start = time.perf_counter()
    results = {str(query["offer_id"]): index.search(query, k=k) for query in queries}
    return results, time.perf_counter() - start


def _search_dense(
    index: DenseIndex,
    queries: list[dict[str, Any]],
    embeddings: np.ndarray,
    k: int,
) -> tuple[dict[str, list[dict[str, Any]]], float]:
    if len(queries) != len(embeddings):
        raise ValueError("Query records and dense embeddings have different lengths.")
    start = time.perf_counter()
    results = {
        str(query["offer_id"]): index.search(
            embeddings[position],
            k=k,
            query_id=str(query["offer_id"]),
        )
        for position, query in enumerate(queries)
    }
    return results, time.perf_counter() - start


def reciprocal_rank_fusion(
    lexical_rows: list[dict[str, Any]],
    dense_rows: list[dict[str, Any]],
    *,
    rrf_constant: int,
    lexical_weight: float,
    dense_weight: float,
    k: int,
) -> list[dict[str, Any]]:
    """Fuse two ranked candidate lists with deterministic reciprocal-rank fusion."""
    if rrf_constant < 1 or k < 1:
        raise ValueError("rrf_constant and k must be positive.")
    if not np.isfinite([lexical_weight, dense_weight]).all():
        raise ValueError("RRF weights must be finite.")
    if lexical_weight <= 0 or dense_weight <= 0:
        raise ValueError("RRF weights must be positive.")

    scores: dict[str, float] = {}
    payloads: dict[str, dict[str, Any]] = {}
    for rows, weight in ((lexical_rows, lexical_weight), (dense_rows, dense_weight)):
        seen: set[str] = set()
        for rank, row in enumerate(rows, start=1):
            candidate_id = str(row["offer_id"])
            if candidate_id in seen:
                continue
            seen.add(candidate_id)
            scores[candidate_id] = scores.get(candidate_id, 0.0) + weight / (rrf_constant + rank)
            payloads.setdefault(candidate_id, row)

    ranked_ids = sorted(scores, key=lambda value: (-scores[value], value))[:k]
    return [
        {
            "offer_id": candidate_id,
            "score": float(scores[candidate_id]),
            "offer": payloads[candidate_id].get("offer"),
        }
        for candidate_id in ranked_ids
    ]


def _fuse_populations(
    lexical: dict[str, list[dict[str, Any]]],
    dense: dict[str, list[dict[str, Any]]],
    query_ids: list[str],
    *,
    rrf_constant: int,
    lexical_weight: float,
    dense_weight: float,
    k: int,
) -> dict[str, list[dict[str, Any]]]:
    return {
        query_id: reciprocal_rank_fusion(
            lexical.get(query_id, []),
            dense.get(query_id, []),
            rrf_constant=rrf_constant,
            lexical_weight=lexical_weight,
            dense_weight=dense_weight,
            k=k,
        )
        for query_id in query_ids
    }


def _selected_k(
    metrics: dict[str, Any], target: float, max_k: int = DEFAULT_MAX_K
) -> tuple[int, bool]:
    for k in range(1, max_k + 1):
        if metrics["by_k"][str(k)]["pair_completeness_at_k"] >= target:
            return k, True
    return max_k, False


def _rrf_validation_key(
    metrics: dict[str, Any],
    rrf_constant: int,
    lexical_weight: float,
    dense_weight: float,
    max_k: int = DEFAULT_MAX_K,
) -> tuple[float, float, float, int, float, float]:
    at_max_k = metrics["by_k"][str(max_k)]
    return (
        -float(at_max_k["pair_completeness_at_k"]),
        -float(at_max_k["mrr_at_k"]),
        -float(at_max_k["candidate_precision_labelled_at_k"]),
        rrf_constant,
        lexical_weight,
        dense_weight,
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _render_report(result: dict[str, Any]) -> str:
    """Render a completed result using the JSON-only supplementary report renderer."""
    if __package__:
        from .render_wdc_block_dense_hybrid_report import render_report
    else:
        from render_wdc_block_dense_hybrid_report import render_report

    return render_report(result)


def run(
    checkpoint_root: Path,
    *,
    archive: Path | None = None,
    output: Path = Path("reports/metrics/wdc_block_dense_hybrid.json"),
    manifest_output: Path = Path("reports/metrics/wdc_block_dense_hybrid_manifest.json"),
    report_output: Path = Path("reports/metrics/wdc_block_dense_hybrid.md"),
    validation_target: float = VALIDATION_TARGET,
    max_k: int = DEFAULT_MAX_K,
) -> dict[str, Any]:
    if not np.isfinite(validation_target) or not 0 <= validation_target <= 1:
        raise ValueError("validation_target must be finite and between 0 and 1.")
    if isinstance(max_k, bool) or not isinstance(max_k, int) or max_k < 1:
        raise ValueError("max_k must be a positive integer.")
    checkpoint_evidence = _verify_bi_encoder_checkpoint(checkpoint_root)

    if archive is None:
        archive_path, source_manifest = download_wdc_block(
            dataset_size="small",
            development_size="small",
            force=False,
        )
        source_verification = "official_download"
        _verify_official_archive(archive_path, source_manifest)
    else:
        archive_path = archive
        source_manifest = {
            "source": "local_archive",
            "source_verification": "unverified_local_archive",
        }
        source_verification = "unverified_local_archive"

    archive_audit = _archive_member_audit(archive_path)
    block_data, split_pair_overlap_counts, pair_label_audit = _load_candidate_benchmark_data(
        archive_path
    )

    table_a = _identity_records(block_data.table_a, "A")
    table_b = _identity_records(block_data.table_b, "B")
    validation_ids = set(block_data.validation["left_id"].astype(str))
    test_ids = set(block_data.test["left_id"].astype(str))
    validation_ids, test_ids, overlap_count = _disjoint_query_ids(validation_ids, test_ids)

    def _queries_for_ids(ids: set[str]) -> list[dict[str, Any]]:
        selected = []
        for row in table_a:
            query_id = str(row["offer_id"]).removeprefix("A:")
            if query_id in ids:
                selected.append(row)
        return selected

    validation_queries = _queries_for_ids(validation_ids)
    test_queries = _queries_for_ids(test_ids)
    validation_pairs = _labelled_pairs(block_data.validation, validation_ids)
    test_pairs = _labelled_pairs(block_data.test, test_ids)
    if not validation_queries or not test_queries:
        raise ValueError(
            "The derived WDC Block validation/test query populations must be non-empty."
        )

    source_counts = {
        "train": _split_label_counts(block_data.train),
        "validation": _split_label_counts(block_data.validation),
        "test": _split_label_counts(block_data.test),
    }
    selected_counts = {
        "validation": _selected_split_counts(block_data.validation, validation_ids),
        "test": _selected_split_counts(block_data.test, test_ids),
    }

    model = TransformerBiEncoder.load_pretrained(checkpoint_root / "bi_encoder")
    model.model_config = replace(model.model_config, batch_size=64)
    model.eval()

    catalogue_offers = [_to_offer(record) for record in table_b]
    validation_offers = [_to_offer(record) for record in validation_queries]
    catalogue_encode_start = time.perf_counter()
    catalogue_embeddings = model.encode_offers(catalogue_offers)
    catalogue_encode_seconds = time.perf_counter() - catalogue_encode_start
    validation_encode_start = time.perf_counter()
    validation_embeddings = model.encode_offers(validation_offers)
    validation_encode_seconds = time.perf_counter() - validation_encode_start

    lexical = TfidfIndex()
    lexical_build_start = time.perf_counter()
    lexical.fit(table_b)
    lexical_build_seconds = time.perf_counter() - lexical_build_start

    dense_numpy = DenseIndex(use_faiss=False, approximate=False)
    numpy_build_start = time.perf_counter()
    dense_numpy.fit(table_b, catalogue_embeddings)
    numpy_build_seconds = time.perf_counter() - numpy_build_start

    dense_faiss = DenseIndex(use_faiss=True, approximate=False)
    faiss_build_start = time.perf_counter()
    dense_faiss.fit(table_b, catalogue_embeddings)
    faiss_build_seconds = time.perf_counter() - faiss_build_start
    faiss_available = dense_faiss.backend == "faiss_exact"

    validation_lexical, validation_lexical_seconds = _search_lexical(
        lexical, validation_queries, max_k
    )
    validation_numpy, validation_numpy_seconds = _search_dense(
        dense_numpy, validation_queries, validation_embeddings, max_k
    )
    validation_faiss: dict[str, list[dict[str, Any]]] = {}
    validation_faiss_seconds = 0.0
    if faiss_available:
        validation_faiss, validation_faiss_seconds = _search_dense(
            dense_faiss, validation_queries, validation_embeddings, max_k
        )
        for query_id in validation_numpy:
            numpy_ids = [row["offer_id"] for row in validation_numpy[query_id]]
            faiss_ids = [row["offer_id"] for row in validation_faiss[query_id]]
            if numpy_ids != faiss_ids:
                raise RuntimeError(
                    f"Faiss/NumPy exact ranking parity failed for validation query {query_id!r}."
                )

    validation_metrics: dict[str, dict[str, Any]] = {
        "lexical_tfidf_word_char": evaluate_labeled_retrieval(
            validation_queries,
            table_b,
            validation_lexical,
            validation_pairs,
            k_values=tuple(range(1, max_k + 1)),
        ),
        "dense_numpy_exact": evaluate_labeled_retrieval(
            validation_queries,
            table_b,
            validation_numpy,
            validation_pairs,
            k_values=tuple(range(1, max_k + 1)),
        ),
    }
    if faiss_available:
        validation_metrics["dense_faiss_exact"] = evaluate_labeled_retrieval(
            validation_queries,
            table_b,
            validation_faiss,
            validation_pairs,
            k_values=tuple(range(1, max_k + 1)),
        )

    validation_query_ids = [str(row["offer_id"]) for row in validation_queries]
    rrf_trials: list[dict[str, Any]] = []
    for rrf_constant in RRF_CONSTANTS:
        for lexical_weight, dense_weight in RRF_WEIGHTS:
            fused = _fuse_populations(
                validation_lexical,
                validation_numpy,
                validation_query_ids,
                rrf_constant=rrf_constant,
                lexical_weight=lexical_weight,
                dense_weight=dense_weight,
                k=max_k,
            )
            metrics = evaluate_labeled_retrieval(
                validation_queries,
                table_b,
                fused,
                validation_pairs,
                k_values=tuple(range(1, max_k + 1)),
            )
            rrf_trials.append(
                {
                    "rrf_constant": rrf_constant,
                    "lexical_weight": lexical_weight,
                    "dense_weight": dense_weight,
                    "validation_metrics": metrics,
                    "selection_key": _rrf_validation_key(
                        metrics, rrf_constant, lexical_weight, dense_weight, max_k
                    ),
                }
            )

    if not rrf_trials:
        raise RuntimeError("RRF validation grid produced no candidates.")
    selected_trial = min(rrf_trials, key=lambda trial: trial["selection_key"])
    selected_rrf = {
        "rrf_constant": selected_trial["rrf_constant"],
        "lexical_weight": selected_trial["lexical_weight"],
        "dense_weight": selected_trial["dense_weight"],
    }
    validation_metrics["hybrid_rrf"] = selected_trial["validation_metrics"]

    selected_k = {
        name: _selected_k(metrics, validation_target, max_k)
        for name, metrics in validation_metrics.items()
    }

    # Model, RRF parameters and K are frozen above. Test data is only retrieved/scored
    # below this point, once per reported method.
    test_offers = [_to_offer(record) for record in test_queries]
    test_encode_start = time.perf_counter()
    test_embeddings = model.encode_offers(test_offers)
    test_encode_seconds = time.perf_counter() - test_encode_start
    test_lexical, test_lexical_seconds = _search_lexical(lexical, test_queries, max_k)
    test_numpy, test_numpy_seconds = _search_dense(
        dense_numpy, test_queries, test_embeddings, max_k
    )
    test_faiss: dict[str, list[dict[str, Any]]] = {}
    test_faiss_seconds = 0.0
    if faiss_available:
        test_faiss, test_faiss_seconds = _search_dense(
            dense_faiss, test_queries, test_embeddings, max_k
        )
        for query_id in test_numpy:
            numpy_ids = [row["offer_id"] for row in test_numpy[query_id]]
            faiss_ids = [row["offer_id"] for row in test_faiss[query_id]]
            if numpy_ids != faiss_ids:
                raise RuntimeError(
                    f"Faiss/NumPy exact ranking parity failed for test query {query_id!r}."
                )

    test_query_ids = [str(row["offer_id"]) for row in test_queries]
    test_fused = _fuse_populations(
        test_lexical,
        test_numpy,
        test_query_ids,
        **selected_rrf,
        k=max_k,
    )

    ranked_test: dict[str, dict[str, list[dict[str, Any]]]] = {
        "lexical_tfidf_word_char": test_lexical,
        "dense_numpy_exact": test_numpy,
        "hybrid_rrf": test_fused,
    }
    retrieval_seconds: dict[str, float] = {
        "lexical_tfidf_word_char": test_lexical_seconds,
        "dense_numpy_exact": test_numpy_seconds,
        "hybrid_rrf": test_lexical_seconds + test_numpy_seconds,
    }
    build_seconds: dict[str, float] = {
        "lexical_tfidf_word_char": lexical_build_seconds,
        "dense_numpy_exact": catalogue_encode_seconds + numpy_build_seconds,
        "hybrid_rrf": lexical_build_seconds + catalogue_encode_seconds + numpy_build_seconds,
    }
    index_bytes: dict[str, int] = {
        "lexical_tfidf_word_char": int(lexical.memory_bytes),
        "dense_numpy_exact": int(dense_numpy.memory_bytes),
        "hybrid_rrf": int(lexical.memory_bytes + dense_numpy.memory_bytes),
    }
    if faiss_available:
        ranked_test["dense_faiss_exact"] = test_faiss
        retrieval_seconds["dense_faiss_exact"] = test_faiss_seconds
        build_seconds["dense_faiss_exact"] = catalogue_encode_seconds + faiss_build_seconds
        index_bytes["dense_faiss_exact"] = int(dense_faiss.memory_bytes)

    metrics_by_method: dict[str, Any] = {}
    process_rss, memory_measurement = _process_memory_bytes()
    for name, ranked in ranked_test.items():
        validation_name = "dense_numpy_exact" if name == "dense_faiss_exact" else name
        k, target_reached = selected_k[validation_name]
        test_metrics = evaluate_labeled_retrieval(
            test_queries,
            table_b,
            ranked,
            test_pairs,
            k_values=tuple(
                sorted({value for value in REPORT_K_VALUES if value <= max_k} | {k, max_k})
            ),
        )
        metrics_by_method[name] = {
            "selected_k": k,
            "validation_target_reached": target_reached,
            "validation_pair_completeness_at_selected_k": validation_metrics[validation_name][
                "by_k"
            ][str(k)]["pair_completeness_at_k"],
            "test_metrics": test_metrics,
            "index_build_seconds": float(build_seconds[name]),
            "test_query_seconds": float(retrieval_seconds[name]),
            "mean_test_query_seconds": float(retrieval_seconds[name] / len(test_queries)),
            "index_memory_bytes": index_bytes[name],
            "process_rss_bytes_after_search": process_rss,
            "process_rss_measurement": memory_measurement,
            "test_candidate_count_at_search_depth": sum(len(rows) for rows in ranked.values()),
            "test_search_depth": max_k,
        }

    dataset = {
        "name": "WDC Block small",
        "archive_name": archive_path.name,
        "archive_sha256": _sha256(archive_path),
        "archive_member_audit": archive_audit,
        "source_verification": source_verification,
        "source_manifest": source_manifest,
        "table_a_records": len(table_a),
        "table_b_records": len(table_b),
        "train_pairs": len(block_data.train),
        "validation_pairs": len(block_data.validation),
        "test_pairs": len(block_data.test),
        "validation_query_ids": len(validation_queries),
        "test_query_ids": len(test_queries),
        "validation_test_query_overlap_before_partition": overlap_count,
        "cross_split_pair_overlap_counts": split_pair_overlap_counts,
        "pair_label_cluster_id_audit": pair_label_audit,
        "overlapping_query_assignment_policy": "sha256_sorted_alternation",
        "source_split_label_counts": source_counts,
        "selected_query_split_label_counts": selected_counts,
        "validation_target_pair_completeness": validation_target,
        "validation_max_k": max_k,
        "validation_queries_scored": len(validation_queries),
        "test_queries_scored": len(test_queries),
        "git_commit_sha": os.environ.get("GITHUB_SHA"),
        "github_actions_run_id": os.environ.get("GITHUB_RUN_ID"),
    }
    notes = [
        (
            "This is a WDC Block candidate-generation experiment, "
            "separate from WDC Products pairwise classification."
        ),
        (
            "Only brand, title and description are predictive text. "
            "Offer IDs are lookup-only for joining and self-match filtering."
        ),
        (
            "The Transformer bi-encoder was trained on approved WDC Products "
            "80-small train/validation partitions; no WDC Block labels or test "
            "information were used for training."
        ),
        "The WDC Block pairwise train split is audited but not used to fit or tune the encoder.",
        (
            "All indexes are fitted on Table B. WDC Block relevance comes only "
            "from explicit validation/test pair-file labels."
        ),
        "Table A/Table B cluster IDs are table-local and are never compared across tables.",
        "Derived validation/test query IDs use the existing SHA-256 sorted alternation policy.",
        f"The 99.5% pair-completeness target is not relaxed; "
        f"target-unmet methods retain K={max_k}.",
        "RRF constant and source weights are selected on derived validation only.",
        f"Test rankings are generated once per method at search depth K={max_k} "
        "after all selection is frozen.",
        (
            "Memory reports include vector/index bytes and process RSS; "
            "RSS is process-wide, not incremental index allocation."
        ),
    ]
    model_parameter_bytes = int(
        sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    )
    result = {
        "dataset": dataset,
        "checkpoint": checkpoint_evidence,
        "embedding": {
            "catalogue_encoding_seconds": catalogue_encode_seconds,
            "validation_query_encoding_seconds": validation_encode_seconds,
            "test_query_encoding_seconds": test_encode_seconds,
            "catalogue_embedding_bytes": int(catalogue_embeddings.nbytes),
            "model_parameter_bytes": model_parameter_bytes,
            "embedding_dimension": int(catalogue_embeddings.shape[1]),
            "faiss_backend": dense_faiss.backend,
            "faiss_exact_available": faiss_available,
            "faiss_index_build_seconds": faiss_build_seconds if faiss_available else None,
            "faiss_validation_search_seconds": (
                validation_faiss_seconds if faiss_available else None
            ),
            "faiss_test_search_seconds": test_faiss_seconds if faiss_available else None,
            "numpy_index_build_seconds": numpy_build_seconds,
            "numpy_validation_search_seconds": validation_numpy_seconds,
            "numpy_test_search_seconds": test_numpy_seconds,
            "lexical_validation_search_seconds": validation_lexical_seconds,
            "lexical_test_search_seconds": test_lexical_seconds,
        },
        "selection": {
            "max_k": max_k,
            "validation_target_pair_completeness": validation_target,
            "cutoffs_evaluated": list(range(1, max_k + 1)),
            "rrf": selected_rrf,
            "rrf_selection_objective": (
                f"maximum validation pair completeness@{max_k}, then MRR@{max_k}, "
                f"then labelled precision@{max_k}, then deterministic ascending parameter order"
            ),
            "rrf_validation_trials": [
                {
                    "rrf_constant": trial["rrf_constant"],
                    "lexical_weight": trial["lexical_weight"],
                    "dense_weight": trial["dense_weight"],
                    "validation_pair_completeness_at_max_k": trial["validation_metrics"]["by_k"][
                        str(max_k)
                    ]["pair_completeness_at_k"],
                    "validation_mrr_at_max_k": trial["validation_metrics"]["by_k"][str(max_k)][
                        "mrr_at_k"
                    ],
                    "validation_labelled_precision_at_max_k": trial["validation_metrics"]["by_k"][
                        str(max_k)
                    ]["candidate_precision_labelled_at_k"],
                }
                for trial in rrf_trials
            ],
            "method_selected_k": {
                name: {"k": value[0], "target_reached": value[1]}
                for name, value in selected_k.items()
            },
            "test_used_for_selection": False,
        },
        "validation_metrics": validation_metrics,
        "methods": metrics_by_method,
        "notes": notes,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    report_output.parent.mkdir(parents=True, exist_ok=True)
    manifest_output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(_json_safe(result), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    report_output.write_text(_render_report(_json_safe(result)), encoding="utf-8")

    source_paths = [
        "scripts/run_wdc_block_dense_hybrid.py",
        "scripts/run_wdc_block_small.py",
        "src/product_resolution/data/wdc_block.py",
        "src/product_resolution/models/bi_encoder.py",
        "src/product_resolution/models/common.py",
        "src/product_resolution/retrieval/common.py",
        "src/product_resolution/retrieval/dense_index.py",
        "src/product_resolution/retrieval/metrics.py",
        "src/product_resolution/retrieval/tfidf_index.py",
        "configs/retrieval/wdc_block_dense_hybrid.yaml",
        ".github/workflows/wdc-block-dense-hybrid.yml",
        "uv.lock",
    ]
    manifest = {
        "benchmark": "WDC Block small — dense and hybrid",
        "source_file_sha256": {path: _sha256(Path(path)) for path in source_paths},
        "run": {
            "git_commit_sha": os.environ.get("GITHUB_SHA"),
            "github_actions_run_id": os.environ.get("GITHUB_RUN_ID"),
            "github_actions_run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
        },
        "dataset": dataset,
        "checkpoint": checkpoint_evidence,
        "protocol": {
            "retrieval_features": ["brand", "title", "description"],
            "excluded_features": [
                "offer_id",
                "id",
                "product_entity_id",
                "cluster_id",
                "pair_label",
                "label",
                "pair_id",
                "price",
                "price_currency",
                "priceCurrency",
                "category",
                "product_type",
                "model_number",
                "specifications",
                "attributes",
                "is_hard_negative",
                "unseen",
            ],
            "table_id_namespace": "A:/B: identifiers are lookup-only",
            "index_fit_corpus": "WDC Block Table B",
            "relevance_ground_truth": "explicit WDC Block pair-file labels",
            "validation_test_query_policy": "sha256_sorted_alternation_for_overlapping_left_ids",
            "validation_target_pair_completeness": validation_target,
            "validation_k_range": [1, max_k],
            "rrf_constants": list(RRF_CONSTANTS),
            "rrf_weights_lexical_dense": [list(weights) for weights in RRF_WEIGHTS],
            "test_retrieval_passes_per_method": 1,
            "test_used_for_selection": False,
            "test_reported_as": (
                "derived query-disjoint population, not the untouched full official test population"
            ),
        },
        "execution": {
            "python_version": sys.version,
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
        },
        "outputs": {
            "results_json": str(output),
            "results_json_sha256": _sha256(output),
            "report_markdown": str(report_output),
            "report_markdown_sha256": _sha256(report_output),
        },
    }
    manifest_output.write_text(
        json.dumps(_json_safe(manifest), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return _json_safe(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=Path("artifacts/pretrained/artifacts/transformer/wdc_80_small"),
    )
    parser.add_argument("--archive", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/metrics/wdc_block_dense_hybrid.json"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("reports/metrics/wdc_block_dense_hybrid_manifest.json"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/metrics/wdc_block_dense_hybrid.md"),
    )
    parser.add_argument("--validation-target", type=float, default=VALIDATION_TARGET)
    parser.add_argument("--max-k", type=int, default=DEFAULT_MAX_K)
    args = parser.parse_args()
    result = run(
        args.checkpoint_root,
        archive=args.archive,
        output=args.output,
        manifest_output=args.manifest,
        report_output=args.report,
        validation_target=args.validation_target,
        max_k=args.max_k,
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "manifest": str(args.manifest),
                "report": str(args.report),
                "dataset": result["dataset"],
                "checkpoint": result["checkpoint"],
                "selection": result["selection"],
                "methods": {
                    name: {
                        "selected_k": value["selected_k"],
                        "validation_target_reached": value["validation_target_reached"],
                        "test_metrics": value["test_metrics"],
                    }
                    for name, value in result["methods"].items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
