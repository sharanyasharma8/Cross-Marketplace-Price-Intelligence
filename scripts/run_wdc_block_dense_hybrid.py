"""Controlled dense and hybrid WDC Block candidate retrieval experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from product_resolution.data.wdc_block import download_wdc_block
from product_resolution.models.bi_encoder import TransformerBiEncoder
from product_resolution.retrieval.dense_index import DenseIndex
from product_resolution.retrieval.fusion import reciprocal_rank_fusion
from product_resolution.retrieval.metrics import evaluate_labeled_retrieval
from product_resolution.retrieval.tfidf_index import TfidfIndex
from product_resolution.schema import Offer
from run_wdc_block_small import (
    EXPECTED_ARCHIVE,
    EXPECTED_SOURCE_URL,
    _disjoint_query_ids,
    _labelled_pairs,
    _load_candidate_benchmark_data,
    _namespace_offers,
    _selected_split_counts,
    _split_label_counts,
)

TARGET = 0.995
MAX_K = 50
RRF_CONSTANTS = (10, 20, 30, 60, 100)
REPORT_KS = (1, 5, 10, 20, 50)
TRAIN_SHA = "1915a92de76ddbf63a6c4d7ff3162df98f505033a8ad12ee7072b78b083d77c6"
VALID_SHA = "892e8d39cc8230dce5039a4bded16be1237d5c5c37b94a37404226d349ef3df8"
BI_ENCODER_SHA = "d09abe00d07fd67d16f7003c9a2e562f8cef16b60d55a562f319e958af0a54c7"
MODEL_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "<na>", "nat", "n/a"}:
        return None
    return text


def identity_offer(record: dict[str, Any]) -> Offer:
    """Create an encoder input with only brand, title and description populated."""
    return Offer(
        offer_id=str(record["offer_id"]),
        brand=optional_text(record.get("brand")),
        title=optional_text(record.get("title")),
        description=optional_text(record.get("description")),
        price=None,
        price_currency=None,
        product_entity_id=None,
        source_fields={},
    )


def verify_biencoder(checkpoint_root: Path) -> dict[str, Any]:
    summary_path = checkpoint_root / "training_run_summary.json"
    model_dir = checkpoint_root / "bi_encoder"
    if not summary_path.is_file() or not model_dir.is_dir():
        raise FileNotFoundError("Reusable training summary or bi_encoder checkpoint is missing.")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    provenance = summary.get("dataset_provenance", {})
    config = provenance.get("benchmark_config", {})
    if summary.get("test_split_loaded") is not False or provenance.get("test_loaded") is not False:
        raise ValueError("Bi-encoder training provenance does not confirm test exclusion.")
    if (
        config.get("task") != "pairwise"
        or config.get("corner_case_percent") != 80
        or config.get("development_size") != "small"
    ):
        raise ValueError("Bi-encoder was trained on a different WDC Products task.")

    approved = {"train": TRAIN_SHA, "validation": VALID_SHA}
    for split, expected in approved.items():
        if provenance.get(split, {}).get("source_sha256") != [expected]:
            raise ValueError(
                f"Bi-encoder {split} source hash is not the approved "
                "WDC Products file."
            )
    model_provenance = json.loads(
        (model_dir / "dataset_provenance.json").read_text(encoding="utf-8")
    )
    if model_provenance.get("test_loaded") is not False:
        raise ValueError("Bi-encoder model provenance does not confirm test exclusion.")
    for split, expected in approved.items():
        if model_provenance.get(split, {}).get("source_sha256") != [expected]:
            raise ValueError(f"Bi-encoder checkpoint {split} hash mismatch.")

    weights = model_dir / "model_state.pt"
    weights_sha = file_sha256(weights)
    if weights_sha != BI_ENCODER_SHA:
        raise ValueError("Bi-encoder weights do not match the approved artifact.")
    checkpoint_meta = json.loads(
        (model_dir / "checkpoint_metadata.json").read_text(encoding="utf-8")
    )
    if checkpoint_meta.get("resolved_revision") != MODEL_REVISION:
        raise ValueError("Bi-encoder backbone revision does not match training provenance.")
    model_config = json.loads((model_dir / "transformer_config.json").read_text(encoding="utf-8"))
    if model_config.get("model_checkpoint") != "distilbert-base-uncased":
        raise ValueError("Unexpected bi-encoder backbone.")
    history = json.loads((model_dir / "training_history.json").read_text(encoding="utf-8"))
    model_summary = summary.get("models", {}).get("bi_encoder", {})
    if (
        history.get("selection_metric") != "validation_pr_auc"
        or history.get("best_epoch") != model_summary.get("best_epoch")
        or model_summary.get("checkpoint_revision") != MODEL_REVISION
    ):
        raise ValueError("Bi-encoder checkpoint selection was not verified as validation-only.")
    if not (model_dir / "backbone" / "config.json").is_file():
        raise FileNotFoundError("Local bi-encoder backbone configuration is missing.")
    tokenizer_dir = model_dir / "tokenizer"
    if not any((tokenizer_dir / name).is_file() for name in ("tokenizer.json", "vocab.txt")):
        raise FileNotFoundError("Local bi-encoder tokenizer assets are missing.")

    return {
        "training_run_id": 48116085488,
        "training_artifact_id": 16198399535,
        "historical_training_evaluation_label": config.get("evaluation"),
        "train_sha256": TRAIN_SHA,
        "validation_sha256": VALID_SHA,
        "test_loaded_during_training": False,
        "weights_sha256": weights_sha,
        "resolved_backbone_revision": MODEL_REVISION,
        "best_epoch": history.get("best_epoch"),
        "selection_metric": history.get("selection_metric"),
        "embedding_dimension": int(model_config["embedding_dim"]),
        "inputs": ["brand", "title", "description"],
        "local_tokenizer_and_backbone_verified": True,
    }


def metrics(
    queries: list[dict[str, Any]],
    catalogue: list[dict[str, Any]],
    rankings: dict[str, list[dict[str, Any]]],
    labels: list[tuple[str, str, int]],
    cutoffs: tuple[int, ...],
) -> dict[str, Any]:
    return evaluate_labeled_retrieval(queries, catalogue, rankings, labels, k_values=cutoffs)


def by_k(value: dict[str, Any], k: int) -> dict[str, Any]:
    return value["by_k"][str(k)]


def process_rss() -> tuple[int, str]:
    try:
        import psutil

        return int(psutil.Process().memory_info().rss), "psutil_current_rss"
    except ImportError:
        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform.startswith("linux"):
            peak *= 1024
        return peak, "resource_peak_rss"


def query_coverage(rankings: dict[str, list[dict[str, Any]]]) -> float:
    if not rankings:
        return 0.0
    return sum(bool(rows) for rows in rankings.values()) / len(rankings)


def _render_report(result: dict[str, Any]) -> str:
    selection = result["selection"]
    lines = [
        "# WDC Block small — dense and hybrid retrieval",
        "",
        (
            "This is a separate candidate-generation experiment. "
            "It is not WDC Products pairwise classification."
        ),
        "",
        f"- Archive: {result['dataset']['archive_name']}",
        f"- Archive SHA-256: {result['dataset']['archive_sha256']}",
        f"- Training run/artifact: {result['checkpoint']['training_run_id']} / "
        f"{result['checkpoint']['training_artifact_id']}",
        f"- Derived validation: {result['dataset']['validation_queries']} queries, "
        f"{result['dataset']['validation_pair_rows']} labelled pairs",
        f"- Derived test: {result['dataset']['test_queries']} queries, "
        f"{result['dataset']['test_pair_rows']} labelled pairs",
        f"- Configured validation target: {selection['target']:.3%}",
        f"- Selected RRF constant: {selection['rrf_constant']}",
        f"- Selected K: {selection['k']}; target met: {selection['target_met']}",
        "",
        "## Validation at K=50",
        "",
        "| Method | Pair completeness | Mean query recall | MRR | "
        "Labelled precision | Label coverage | Reduction ratio |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, item in result["methods"].items():
        row = by_k(item["validation"], 50)
        lines.append(
            f"| {name} | {row['pair_completeness_at_k']:.4f} | "
            f"{row['mean_query_recall_at_k']:.4f} | {row['mrr_at_k']:.4f} | "
            f"{row['candidate_precision_labelled_at_k']:.4f} | "
            f"{row['labelled_candidate_coverage_at_k']:.4f} | "
            f"{row['reduction_ratio_at_k']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Derived-test results after freeze",
            "",
            "| Method | K | Pair completeness | Mean query recall | MRR | "
            "Labelled precision | Label coverage | Reduction ratio |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, item in result["methods"].items():
        for k in sorted(set((1, 5, 10, 20, 50, selection["k"]))):
            if str(k) not in item["test"]["by_k"]:
                continue
            row = by_k(item["test"], k)
            lines.append(
                f"| {name} | {k} | {row['pair_completeness_at_k']:.4f} | "
                f"{row['mean_query_recall_at_k']:.4f} | {row['mrr_at_k']:.4f} | "
                f"{row['candidate_precision_labelled_at_k']:.4f} | "
                f"{row['labelled_candidate_coverage_at_k']:.4f} | "
                f"{row['reduction_ratio_at_k']:.4f} |"
            )
    lines.extend(
        [
            "",
            "## Performance",
            "",
            "| Method | Index build s | Test retrieval s | Mean query ms | "
            "Query candidate coverage | Mean candidates/query | "
            "Index memory estimate bytes | Process RSS MiB |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, item in result["methods"].items():
        perf = item["performance"]
        lines.append(
            f"| {name} | {perf['index_build_seconds']:.4f} | "
            f"{perf['test_retrieval_seconds']:.4f} | {perf['mean_query_ms']:.3f} | "
            f"{perf['query_candidate_coverage']:.4f} | {perf['mean_candidates_per_query']:.2f} | "
            f"{perf['index_memory_bytes']:,} | "
            f"{perf['process_rss_bytes'] / (1024**2):.1f} |"
        )
    parity = result["faiss_numpy_parity"]
    lines.extend(
        [
            "",
            "## NumPy/FAISS exact parity",
            "",
            f"- Derived validation queries compared: {parity['queries_compared']}",
            f"- Candidate IDs identical: {parity['candidate_ids_identical']}",
            f"- Scores allclose at atol={parity['score_atol']}: {parity['scores_allclose']}",
            "",
            "## Protocol and limitations",
            "",
            "- Dense vectors use the verified, already-trained bi-encoder; "
            "no training or fine-tuning occurs in this experiment.",
            "- Dense and lexical predictive text contains only brand, title and description. "
            "IDs are for joins and candidate identity only; price, currency, category, "
            "product type and specifications are excluded.",
            "- RRF constant and K are selected only on the 206-query derived validation "
            "population. The derived test population is retrieved once after the freeze.",
            "- SHA-256 query-overlap assignment leaves 993 derived test queries; "
            "this is not the full untouched official test population.",
            "- Labelled precision excludes unlabelled candidates. Label coverage is "
            "reported separately because missing annotations are unknown, not negatives.",
            "- Index memory is an implementation estimate. Dense vector bytes exclude "
            "FAISS native allocations and encoder weights; process RSS includes the "
            "encoder, libraries and runtime.",
            "- These are candidate-generation scores, not pairwise matching, "
            "clustering or live-price results.",
        ]
    )
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> dict[str, Any]:
    checkpoint_root = Path(args.checkpoint_root)
    checkpoint = verify_biencoder(checkpoint_root)

    archive, source_manifest = download_wdc_block(
        dataset_size="small", development_size="small", force=args.force_download
    )
    if archive.name != EXPECTED_ARCHIVE or source_manifest.get("source_url") != EXPECTED_SOURCE_URL:
        raise ValueError("Downloaded archive does not match canonical WDC Block small source.")
    data, pair_overlaps, pair_audit = _load_candidate_benchmark_data(archive)
    table_a = _namespace_offers(data.table_a.to_dict(orient="records"), "A")
    table_b = _namespace_offers(data.table_b.to_dict(orient="records"), "B")

    validation_ids = set(data.validation["left_id"].astype(str))
    test_ids = set(data.test["left_id"].astype(str))
    validation_ids, test_ids, overlap_count = _disjoint_query_ids(validation_ids, test_ids)
    validation_queries = [
        row for row in table_a if str(row["offer_id"]).removeprefix("A:") in validation_ids
    ]
    validation_labels = _labelled_pairs(data.validation, validation_ids)
    if len(validation_queries) != 206 or overlap_count != 13:
        raise ValueError(
            "Derived validation population differs from established WDC Block protocol."
        )

    # Convert the source catalogue and queries to typed, identity-only encoder inputs.
    catalogue_for_encoder = [identity_offer(row) for row in table_b]
    validation_for_encoder = [identity_offer(row) for row in validation_queries]
    model_load_start = time.perf_counter()
    encoder = TransformerBiEncoder.load_pretrained(checkpoint_root / "bi_encoder")
    model_load_seconds = time.perf_counter() - model_load_start

    candidate_embed_start = time.perf_counter()
    catalogue_vectors = encoder.encode_offers(catalogue_for_encoder)
    candidate_embedding_seconds = time.perf_counter() - candidate_embed_start
    validation_embed_start = time.perf_counter()
    validation_vectors = encoder.encode_offers(validation_for_encoder)
    validation_embedding_seconds = time.perf_counter() - validation_embed_start
    validation_vector_map = {
        str(row["offer_id"]): vector
        for row, vector in zip(validation_queries, validation_vectors, strict=True)
    }

    lexical = TfidfIndex().fit(table_b)
    numpy_index = DenseIndex(use_faiss=False).fit(table_b, catalogue_vectors)
    faiss_index = DenseIndex(use_faiss=True, approximate=False).fit(table_b, catalogue_vectors)
    if faiss_index.backend != "faiss_exact":
        raise RuntimeError("FAISS exact backend was not available; refusing to mislabel backend.")

    validation_lexical: dict[str, list[dict[str, Any]]] = {}
    validation_numpy: dict[str, list[dict[str, Any]]] = {}
    validation_faiss: dict[str, list[dict[str, Any]]] = {}
    start = time.perf_counter()
    for query in validation_queries:
        qid = str(query["offer_id"])
        validation_lexical[qid] = lexical.search(query, k=MAX_K)
    val_lexical_seconds = time.perf_counter() - start
    start = time.perf_counter()
    for query in validation_queries:
        qid = str(query["offer_id"])
        validation_numpy[qid] = numpy_index.search(
            validation_vector_map[qid], k=MAX_K, query_id=qid
        )
    val_numpy_seconds = time.perf_counter() - start
    start = time.perf_counter()
    for query in validation_queries:
        qid = str(query["offer_id"])
        validation_faiss[qid] = faiss_index.search(
            validation_vector_map[qid], k=MAX_K, query_id=qid
        )
    val_faiss_seconds = time.perf_counter() - start

    parity_ids = True
    parity_scores = True
    for query in validation_queries:
        qid = str(query["offer_id"])
        nrows, frows = validation_numpy[qid], validation_faiss[qid]
        parity_ids = parity_ids and [x["offer_id"] for x in nrows] == [x["offer_id"] for x in frows]
        parity_scores = parity_scores and bool(
            np.allclose(
                [x["score"] for x in nrows],
                [x["score"] for x in frows],
                rtol=0.0,
                atol=1e-5,
            )
        )
    if not parity_ids or not parity_scores:
        raise AssertionError("NumPy and FAISS exact retrieval differ on derived validation.")

    val_cutoffs = tuple(range(1, MAX_K + 1))
    val_lexical_metrics = metrics(
        validation_queries, table_b, validation_lexical, validation_labels, val_cutoffs
    )
    val_numpy_metrics = metrics(
        validation_queries, table_b, validation_numpy, validation_labels, val_cutoffs
    )
    val_faiss_metrics = metrics(
        validation_queries, table_b, validation_faiss, validation_labels, val_cutoffs
    )

    rrf_candidates: dict[int, dict[str, list[dict[str, Any]]]] = {}
    rrf_metrics: dict[int, dict[str, Any]] = {}
    for constant in RRF_CONSTANTS:
        fused = {
            str(query["offer_id"]): reciprocal_rank_fusion(
                (
                    validation_lexical[str(query["offer_id"])],
                    validation_faiss[str(query["offer_id"])],
                ),
                constant,
                MAX_K,
            )
            for query in validation_queries
        }
        rrf_candidates[constant] = fused
        rrf_metrics[constant] = metrics(
            validation_queries, table_b, fused, validation_labels, val_cutoffs
        )

    def selection_key(constant: int) -> tuple[float, float, float, float, int]:
        row = by_k(rrf_metrics[constant], 50)
        return (
            row["pair_completeness_at_k"],
            row["mean_query_recall_at_k"],
            row["mrr_at_k"],
            row["candidate_precision_labelled_at_k"],
            -constant,
        )

    selected_constant = max(RRF_CONSTANTS, key=selection_key)
    selected_val = rrf_metrics[selected_constant]
    selected_k = next(
        (
            k
            for k in range(1, MAX_K + 1)
            if by_k(selected_val, k)["pair_completeness_at_k"] >= TARGET
        ),
        MAX_K,
    )
    target_met = by_k(selected_val, selected_k)["pair_completeness_at_k"] >= TARGET
    frozen_selection = {
        "rrf_constant": selected_constant,
        "k": selected_k,
        "target": TARGET,
        "target_met": target_met,
        "validation_pair_completeness_at_k": by_k(selected_val, selected_k)[
            "pair_completeness_at_k"
        ],
        "selection_scope": "derived validation only",
        "test_accessed_before_freeze": False,
        "rrf_selection_rule": (
            "pair completeness@50, then mean query recall, MRR, labelled precision, "
            "then smaller constant"
        ),
        "rrf_candidates": list(RRF_CONSTANTS),
    }

    # Freeze all retrieval choices before constructing or encoding derived test queries.
    test_queries = [row for row in table_a if str(row["offer_id"]).removeprefix("A:") in test_ids]
    test_labels = _labelled_pairs(data.test, test_ids)
    if len(test_queries) != 993:
        raise ValueError("Derived test population differs from established WDC Block protocol.")

    start = time.perf_counter()
    test_vectors = encoder.encode_offers([identity_offer(row) for row in test_queries])
    test_embedding_seconds = time.perf_counter() - start
    test_vector_map = {
        str(row["offer_id"]): vector for row, vector in zip(test_queries, test_vectors, strict=True)
    }

    test_lexical: dict[str, list[dict[str, Any]]] = {}
    test_numpy: dict[str, list[dict[str, Any]]] = {}
    test_faiss: dict[str, list[dict[str, Any]]] = {}
    test_hybrid: dict[str, list[dict[str, Any]]] = {}
    start = time.perf_counter()
    for query in test_queries:
        qid = str(query["offer_id"])
        test_lexical[qid] = lexical.search(query, k=MAX_K)
    lexical_test_seconds = time.perf_counter() - start
    start = time.perf_counter()
    for query in test_queries:
        qid = str(query["offer_id"])
        test_numpy[qid] = numpy_index.search(test_vector_map[qid], k=MAX_K, query_id=qid)
    numpy_test_seconds = time.perf_counter() - start
    start = time.perf_counter()
    for query in test_queries:
        qid = str(query["offer_id"])
        test_faiss[qid] = faiss_index.search(test_vector_map[qid], k=MAX_K, query_id=qid)
    faiss_test_seconds = time.perf_counter() - start
    start = time.perf_counter()
    for query in test_queries:
        qid = str(query["offer_id"])
        test_hybrid[qid] = reciprocal_rank_fusion(
            (test_lexical[qid], test_faiss[qid]), selected_constant, MAX_K
        )
    rrf_test_seconds = time.perf_counter() - start

    test_cutoffs = tuple(sorted(set((*REPORT_KS, selected_k))))
    # The only derived-test metric pass: all rankings and K/fusion choices are frozen.
    test_metrics = {
        "tfidf_word_char": metrics(test_queries, table_b, test_lexical, test_labels, test_cutoffs),
        "dense_numpy_exact": metrics(test_queries, table_b, test_numpy, test_labels, test_cutoffs),
        "dense_faiss_exact": metrics(test_queries, table_b, test_faiss, test_labels, test_cutoffs),
        "hybrid_tfidf_dense_rrf_faiss": metrics(
            test_queries, table_b, test_hybrid, test_labels, test_cutoffs
        ),
    }
    rss_bytes, rss_measurement = process_rss()

    performance = {
        "tfidf_word_char": {
            "index_build_seconds": lexical.fit_seconds,
            "test_retrieval_seconds": lexical_test_seconds,
            "mean_query_ms": lexical_test_seconds / len(test_queries) * 1000,
            "index_memory_bytes": lexical.memory_bytes,
            "query_candidate_coverage": query_coverage(test_lexical),
            "mean_candidates_per_query": (
                sum(len(rows) for rows in test_lexical.values()) / len(test_queries)
            ),
        },
        "dense_numpy_exact": {
            "index_build_seconds": numpy_index.fit_seconds,
            "test_retrieval_seconds": numpy_test_seconds,
            "mean_query_ms": numpy_test_seconds / len(test_queries) * 1000,
            "index_memory_bytes": numpy_index.memory_bytes,
            "query_candidate_coverage": query_coverage(test_numpy),
            "mean_candidates_per_query": (
                sum(len(rows) for rows in test_numpy.values()) / len(test_queries)
            ),
        },
        "dense_faiss_exact": {
            "index_build_seconds": faiss_index.fit_seconds,
            "test_retrieval_seconds": faiss_test_seconds,
            "mean_query_ms": faiss_test_seconds / len(test_queries) * 1000,
            "index_memory_bytes": faiss_index.memory_bytes,
            "query_candidate_coverage": query_coverage(test_faiss),
            "mean_candidates_per_query": (
                sum(len(rows) for rows in test_faiss.values()) / len(test_queries)
            ),
        },
        "hybrid_tfidf_dense_rrf_faiss": {
            "index_build_seconds": lexical.fit_seconds + faiss_index.fit_seconds,
            "test_retrieval_seconds": lexical_test_seconds + faiss_test_seconds + rrf_test_seconds,
            "mean_query_ms": (
                (lexical_test_seconds + faiss_test_seconds + rrf_test_seconds)
                / len(test_queries)
                * 1000
            ),
            "index_memory_bytes": lexical.memory_bytes + faiss_index.memory_bytes,
            "query_candidate_coverage": query_coverage(test_hybrid),
            "mean_candidates_per_query": (
                sum(len(rows) for rows in test_hybrid.values()) / len(test_queries)
            ),
        },
    }

    val_method_metrics = {
        "tfidf_word_char": val_lexical_metrics,
        "dense_numpy_exact": val_numpy_metrics,
        "dense_faiss_exact": val_faiss_metrics,
        "hybrid_tfidf_dense_rrf_faiss": selected_val,
    }
    methods = {
        name: {
            "validation": val_method_metrics[name],
            "test": test_metrics[name],
            "performance": {
                **performance[name],
                "process_rss_bytes": rss_bytes,
                "process_rss_measurement": rss_measurement,
            },
        }
        for name in test_metrics
    }

    return {
        "dataset": {
            "archive_name": archive.name,
            "archive_sha256": data.archive_sha256,
            "source_url": source_manifest.get("source_url"),
            "table_a_records": len(table_a),
            "table_b_records": len(table_b),
            "train_source": _split_label_counts(data.train),
            "validation_source": _split_label_counts(data.validation),
            "test_source": _split_label_counts(data.test),
            "validation_queries": len(validation_queries),
            "validation_pair_rows": len(validation_labels),
            "validation_selected_population": _selected_split_counts(
                data.validation, validation_ids
            ),
            "test_queries": len(test_queries),
            "test_pair_rows": len(test_labels),
            "test_selected_population": _selected_split_counts(data.test, test_ids),
            "overlap_query_count": overlap_count,
            "query_assignment_policy": "sha256_sorted_alternation",
            "pair_overlap_counts": pair_overlaps,
            "pair_label_audit": pair_audit,
            "possible_test_comparisons": len(test_queries) * len(table_b),
        },
        "checkpoint": checkpoint,
        "feature_contract": {
            "allowed_fields": ["brand", "title", "description"],
            "excluded_fields": [
                "offer_id",
                "product_entity_id",
                "price",
                "price_currency",
                "category",
                "product_type",
                "specifications",
            ],
            "encoder_input": "typed Offer with only brand/title/description populated",
        },
        "selection": frozen_selection,
        "rrf_validation": {
            str(constant): {
                key: by_k(value, 50)[key]
                for key in (
                    "pair_completeness_at_k",
                    "mean_query_recall_at_k",
                    "mrr_at_k",
                    "candidate_precision_labelled_at_k",
                    "labelled_candidate_coverage_at_k",
                )
            }
            for constant, value in rrf_metrics.items()
        },
        "faiss_numpy_parity": {
            "faiss_backend": faiss_index.backend,
            "queries_compared": len(validation_queries),
            "candidate_ids_identical": parity_ids,
            "scores_allclose": parity_scores,
            "score_atol": 1e-5,
        },
        "timing": {
            "model_load_seconds": model_load_seconds,
            "candidate_embedding_seconds": candidate_embedding_seconds,
            "validation_embedding_seconds": validation_embedding_seconds,
            "test_embedding_seconds": test_embedding_seconds,
            "validation_lexical_seconds": val_lexical_seconds,
            "validation_numpy_seconds": val_numpy_seconds,
            "validation_faiss_seconds": val_faiss_seconds,
            "test_lexical_seconds": lexical_test_seconds,
            "test_numpy_seconds": numpy_test_seconds,
            "test_faiss_seconds": faiss_test_seconds,
            "test_rrf_seconds": rrf_test_seconds,
        },
        "methods": methods,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "github_actions_run_id": os.environ.get("GITHUB_RUN_ID"),
            "git_commit_sha": os.environ.get("GITHUB_SHA"),
        },
        "notes": [
            "The bi-encoder checkpoint was verified against train/validation-only "
            "WDC Products provenance; it was not retrained or fine-tuned.",
            "Model inputs are only brand, title and description.",
            "Validation alone selected the RRF constant and K; the derived test "
            "population was retrieved once after freeze.",
            "Derived test is not the untouched official WDC Block test partition.",
            "Labelled precision is calculated only for retrieved pairs with explicit "
            "source labels; unlabelled candidates are unknown.",
            "Dense index bytes estimate stored vectors only and exclude encoder "
            "memory and FAISS native allocation.",
            "Process RSS includes Python, encoder weights, tokenizers and runtime allocations.",
            "Candidate-generation results are not pairwise classification or clustering results.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("reports/metrics/wdc_block_dense_hybrid.json"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/metrics/wdc_block_dense_hybrid.md"),
    )
    args = parser.parse_args()
    started = time.perf_counter()
    result = run(args)
    result["timing"]["total_seconds"] = time.perf_counter() - started
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n",
        encoding="utf-8",
    )
    args.report.write_text(_render_report(result), encoding="utf-8")
    print(
        json.dumps(
            {
                "rrf_constant": result["selection"]["rrf_constant"],
                "k": result["selection"]["k"],
                "target_met": result["selection"]["target_met"],
                "test_pair_completeness": {
                    name: by_k(item["test"], result["selection"]["k"])["pair_completeness_at_k"]
                    for name, item in result["methods"].items()
                },
                "report": str(args.report),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
