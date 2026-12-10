"""Validation-tuned, field-aware WDC Block candidate generation benchmark.

Protocol, fusion weights, RRF constant and candidate depth are selected on the
validation query population only. The test population is searched once after a
frozen retrieval configuration is written. Test error examples are never emitted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

from product_resolution.retrieval.bm25_index import BM25Index
from product_resolution.retrieval.common import offer_text
from product_resolution.retrieval.dense_index import DenseIndex
from product_resolution.retrieval.field_aware_hybrid import (
    WEIGHT_PROFILES,
    FieldAwareHybridIndex,
    model_codes,
    specifications,
)
from product_resolution.retrieval.metrics import evaluate_labeled_retrieval
from product_resolution.retrieval.rule_blocker import RuleBlocker
from product_resolution.retrieval.tfidf_index import TfidfIndex

try:
    import run_wdc_block_small as baseline
except ModuleNotFoundError:
    from scripts import run_wdc_block_small as baseline

PROTOCOL = "source_test_preserving_v1"
VALIDATION_TARGET = 0.995
K_VALUES = (50, 100, 200, 500, 1000)
RRF_CONSTANTS = (30, 60)
SOURCE_ARCHIVE_SHA256 = "dd18af229f14376c50dc63c67f44354bb05d9e7b1ddfde5efdedb85a0edefc88"
EXPECTED_SOURCE_TEST = {"queries": 1000, "pairs": 4500, "positive": 500, "negative": 4000}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    paths = (
        "scripts/run_wdc_block_hybrid.py",
        "scripts/run_wdc_block_small.py",
        "src/product_resolution/retrieval/field_aware_hybrid.py",
        "src/product_resolution/retrieval/common.py",
        "src/product_resolution/retrieval/tfidf_index.py",
        "src/product_resolution/retrieval/bm25_index.py",
        "src/product_resolution/retrieval/rule_blocker.py",
        "src/product_resolution/retrieval/metrics.py",
        "src/product_resolution/retrieval/dense_index.py",
        "configs/retrieval/wdc_block_small.yaml",
        "configs/retrieval/wdc_block_hybrid.yaml",
        ".github/workflows/wdc-block-hybrid-benchmark.yml",
        "tests/test_field_aware_hybrid.py",
        "tests/test_wdc_block_hybrid.py",
        "uv.lock",
    )
    return {name: _sha256(root / name) for name in paths}


def _partition_query_ids(
    validation_ids: set[str], test_ids: set[str], protocol: str
) -> tuple[set[str], set[str], int]:
    """Create explicit, label-blind query populations."""
    overlap = validation_ids & test_ids
    if protocol == PROTOCOL:
        selected_validation = validation_ids - overlap
        selected_test = set(test_ids)
    elif protocol == "sha256_sorted_alternation_legacy":
        selected_validation, selected_test, _ = baseline._disjoint_query_ids(
            validation_ids, test_ids
        )
    else:
        raise ValueError(f"Unsupported query protocol: {protocol}")
    if selected_validation & selected_test:
        raise ValueError("The evaluated validation and test query IDs must be disjoint.")
    if not selected_validation or not selected_test:
        raise ValueError("The evaluated validation and test populations must be non-empty.")
    if protocol == PROTOCOL and selected_test != test_ids:
        raise AssertionError("The source-test-preserving protocol must retain every test query.")
    return selected_validation, selected_test, len(overlap)


def _rank_map(
    index: Any, queries: list[dict[str, Any]], depth: int
) -> tuple[dict[str, list[dict[str, Any]]], float]:
    started = time.perf_counter()
    ranked = {
        str(query["offer_id"]): [
            {"offer_id": str(row["offer_id"]), "score": float(row["score"])}
            for row in index.search(query, k=depth)
        ]
        for query in queries
    }
    return ranked, time.perf_counter() - started


def _fuse_many(
    index: FieldAwareHybridIndex,
    component_ranks: dict[str, dict[str, list[str]]],
    k: int,
    profile: dict[str, float],
    rrf_constant: int,
) -> dict[str, list[dict[str, Any]]]:
    index.rrf_constant = rrf_constant
    return {
        query_id: index.fuse(ranks, k=k, weights=profile)
        for query_id, ranks in component_ranks.items()
    }


def _selected_k(metrics: dict[str, Any]) -> tuple[int, bool]:
    for k in K_VALUES:
        if metrics["by_k"][str(k)]["pair_completeness_at_k"] >= VALIDATION_TARGET:
            return k, True
    return K_VALUES[-1], False


def _profile_objective(metrics: dict[str, Any], name: str, constant: int) -> tuple[Any, ...]:
    selected_k, reached = _selected_k(metrics)
    if reached:
        selected = metrics["by_k"][str(selected_k)]
        return (
            0,
            selected_k,
            -selected["mrr_at_k"],
            -selected["candidate_precision_labelled_at_k"],
            name,
            constant,
        )
    widest = metrics["by_k"][str(K_VALUES[-1])]
    return (
        1,
        -widest["pair_completeness_at_k"],
        -widest["mean_query_recall_at_k"],
        -widest["mrr_at_k"],
        name,
        constant,
    )


def _token_set(value: Any) -> set[str]:
    import re

    return set(re.findall(r"[a-z0-9]+", str(value or "").lower()))


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def _text(record: Any, field: str) -> str:
    value = record.get(field) if isinstance(record, dict) else getattr(record, field, None)
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"", "nan", "none", "null", "<na>", "nat"} else text


def _normal_compact(value: str) -> str:
    import re

    return re.sub(r"[^a-z0-9]", "", value.lower())


def _rare_document_frequency(catalogue: list[dict[str, Any]]) -> Counter[str]:
    df: Counter[str] = Counter()
    for record in catalogue:
        df.update(_token_set(f"{_text(record, 'title')} {_text(record, 'description')}"))
    return df


def _diagnose_validation_misses(
    queries: list[dict[str, Any]],
    catalogue: list[dict[str, Any]],
    labelled_pairs: list[tuple[str, str, int]],
    retrieved: dict[str, list[dict[str, Any]]],
    k: int,
) -> dict[str, Any]:
    """Explain missed positive validation pairs using identity text only."""
    query_by_id = {str(row["offer_id"]): row for row in queries}
    candidate_by_id = {str(row["offer_id"]): row for row in catalogue}
    ranked = {
        query_id: {row["offer_id"] for row in rows[:k]} for query_id, rows in retrieved.items()
    }
    df = _rare_document_frequency(catalogue)
    categories = (
        "missing_brand",
        "abbreviated_or_reformatted_name",
        "model_number_formatting",
        "numeric_or_unit_variation",
        "rare_token_mismatch",
        "description_title_disagreement",
        "other_or_signal_missing",
    )
    counts: Counter[str] = Counter()
    missed_pairs = 0
    for query_id, candidate_id, label in labelled_pairs:
        if label != 1 or candidate_id in ranked.get(query_id, set()):
            continue
        query = query_by_id[query_id]
        candidate = candidate_by_id[candidate_id]
        missed_pairs += 1
        qbrand = _token_set(_text(query, "brand"))
        cbrand = _token_set(_text(candidate, "brand"))
        qtitle = _text(query, "title")
        ctitle = _text(candidate, "title")
        qdesc = _text(query, "description")
        cdesc = _text(candidate, "description")
        qtitle_tokens, ctitle_tokens = _token_set(qtitle), _token_set(ctitle)
        qdesc_tokens, cdesc_tokens = _token_set(qdesc), _token_set(cdesc)
        assigned = 0
        if not qbrand or not cbrand:
            counts["missing_brand"] += 1
            assigned += 1
        title_overlap = _jaccard(qtitle_tokens, ctitle_tokens)
        compact_similarity = SequenceMatcher(
            None, _normal_compact(qtitle), _normal_compact(ctitle)
        ).ratio()
        if compact_similarity >= 0.60 and title_overlap < 0.40:
            counts["abbreviated_or_reformatted_name"] += 1
            assigned += 1
        qmodels, cmodels = model_codes(query), model_codes(candidate)
        if qmodels["canonical"] & cmodels["canonical"] and not qmodels["raw"] & cmodels["raw"]:
            counts["model_number_formatting"] += 1
            assigned += 1
        qspec, cspec = specifications(query), specifications(candidate)
        if qspec and cspec and qspec.isdisjoint(cspec):
            counts["numeric_or_unit_variation"] += 1
            assigned += 1
        query_identity_tokens = _token_set(f"{qtitle} {qdesc}")
        candidate_identity_tokens = _token_set(f"{ctitle} {cdesc}")
        rare_query_tokens = {token for token in query_identity_tokens if df.get(token, 0) <= 5}
        if rare_query_tokens - candidate_identity_tokens:
            counts["rare_token_mismatch"] += 1
            assigned += 1
        desc_overlap = _jaccard(qdesc_tokens, cdesc_tokens)
        if (title_overlap >= 0.30 and desc_overlap < 0.10) or (
            desc_overlap >= 0.30 and title_overlap < 0.10
        ):
            counts["description_title_disagreement"] += 1
            assigned += 1
        if assigned == 0:
            counts["other_or_signal_missing"] += 1

    return {
        "evaluation_population": "validation_only",
        "cutoff": k,
        "missed_positive_pairs": missed_pairs,
        "category_counts_nonexclusive": {name: counts[name] for name in categories},
        "category_rates_over_missed_pairs": {
            name: (counts[name] / missed_pairs if missed_pairs else 0.0) for name in categories
        },
        "interpretation": (
            "Categories are deterministic text-based diagnostics and may overlap. "
            "No IDs, pair labels, price, currency, seller, cluster or split metadata are used "
            "as retrieval features. This diagnostic is computed on validation positives only."
        ),
    }


def _difficulty_strata(
    queries: list[dict[str, Any]],
    catalogue: list[dict[str, Any]],
    labelled_pairs: list[tuple[str, str, int]],
    retrieved: dict[str, list[dict[str, Any]]],
    cutoffs: tuple[int, ...],
) -> dict[str, Any]:
    """Report validation/test aggregate metrics by query-text difficulty group."""
    groups: dict[str, set[str]] = {
        "brand_present": set(),
        "brand_missing": set(),
        "short_title_le_3_tokens": set(),
        "title_4_to_8_tokens": set(),
        "long_title_gt_8_tokens": set(),
        "model_code_present": set(),
        "description_missing": set(),
    }
    for query in queries:
        query_id = str(query["offer_id"])
        brand = _text(query, "brand")
        title_tokens = _token_set(_text(query, "title"))
        description = _text(query, "description")
        if brand:
            groups["brand_present"].add(query_id)
        else:
            groups["brand_missing"].add(query_id)
        if len(title_tokens) <= 3:
            groups["short_title_le_3_tokens"].add(query_id)
        elif len(title_tokens) <= 8:
            groups["title_4_to_8_tokens"].add(query_id)
        else:
            groups["long_title_gt_8_tokens"].add(query_id)
        if model_codes(query)["canonical"]:
            groups["model_code_present"].add(query_id)
        if not description:
            groups["description_missing"].add(query_id)

    by_id = {str(query["offer_id"]): query for query in queries}
    output: dict[str, Any] = {}
    for name, selected in groups.items():
        subset = [by_id[query_id] for query_id in sorted(selected)]
        pair_rows = [pair for pair in labelled_pairs if pair[0] in selected]
        positives = sum(label == 1 for _, _, label in pair_rows)
        if not subset or not positives:
            output[name] = {
                "query_count": len(subset),
                "positive_pairs": positives,
                "metrics": None,
            }
            continue
        subset_results = {
            str(query["offer_id"]): retrieved[str(query["offer_id"])] for query in subset
        }
        metrics = evaluate_labeled_retrieval(
            subset, catalogue, subset_results, pair_rows, k_values=cutoffs
        )
        output[name] = {
            "query_count": len(subset),
            "positive_pairs": positives,
            "by_k": {
                str(k): {
                    "pair_completeness": metrics["by_k"][str(k)]["pair_completeness_at_k"],
                    "mean_query_recall": metrics["by_k"][str(k)]["mean_query_recall_at_k"],
                    "mrr": metrics["by_k"][str(k)]["mrr_at_k"],
                }
                for k in cutoffs
            },
        }
    return {
        "available_product_category_field": False,
        "strata_basis": (
            "query identity-text difficulty; no category column is present in source offers"
        ),
        "groups": output,
    }


def _hash_dense_embeddings(records: list[dict[str, Any]], hasher: HashingVectorizer) -> np.ndarray:
    """Build deterministic dense character-ngram vectors from permitted identity text."""
    sparse = hasher.transform([offer_text(record) for record in records])
    return np.asarray(sparse.toarray(), dtype=np.float32)


def _dense_rank_map(
    index: DenseIndex,
    hasher: HashingVectorizer,
    queries: list[dict[str, Any]],
    depth: int,
) -> tuple[dict[str, list[dict[str, Any]]], float]:
    started = time.perf_counter()
    ranked: dict[str, list[dict[str, Any]]] = {}
    for query in queries:
        query_id = str(query["offer_id"])
        embedding = np.asarray(hasher.transform([offer_text(query)]).toarray()[0], dtype=np.float32)
        ranked[query_id] = [
            {"offer_id": str(row["offer_id"]), "score": float(row["score"])}
            for row in index.search(embedding, k=depth, query_id=query_id)
        ]
    return ranked, time.perf_counter() - started


def _method_record(
    index: Any,
    queries: list[dict[str, Any]],
    catalogue: list[dict[str, Any]],
    labelled_pairs: list[tuple[str, str, int]],
    cutoffs: tuple[int, ...],
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    build_started = time.perf_counter()
    index.fit(catalogue)
    build_seconds = time.perf_counter() - build_started
    results, query_seconds = _rank_map(index, queries, max(cutoffs))
    metrics = evaluate_labeled_retrieval(queries, catalogue, results, labelled_pairs, cutoffs)
    rss, rss_kind = baseline._process_memory_bytes()
    return (
        {
            "validation_metrics": metrics,
            "index_build_seconds": build_seconds,
            "validation_query_seconds": query_seconds,
            "mean_validation_query_ms": query_seconds * 1000 / len(queries),
            "index_memory_bytes_estimate": int(getattr(index, "memory_bytes", 0)),
            "process_rss_bytes_after_search": rss,
            "process_rss_measurement": rss_kind,
        },
        results,
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"
    path.write_text(serialized, encoding="utf-8")


def _render_report(result: dict[str, Any]) -> str:
    dataset = result["dataset"]
    lines = [
        "# WDC Block field-aware hybrid candidate-generation benchmark",
        "",
        f"- Protocol: `{dataset['query_protocol']}`",
        f"- Git revision: `{dataset['git_commit_sha']}`",
        f"- Source archive SHA-256: `{dataset['archive_sha256']}`",
        f"- Validation target: {VALIDATION_TARGET:.3%}",
        f"- Validation queries/pairs: {dataset['validation_query_count']:,} / "
        f"{dataset['validation_pair_rows']:,}",
        f"- Complete source test queries/pairs: {dataset['test_query_count']:,} / "
        f"{dataset['test_pair_rows']:,}",
        "",
        "## Validation comparison and selection",
        "",
        "| Method/configuration | PC@50 | PC@100 | PC@200 | PC@500 | PC@1000 | MRR@50 | "
        "Precision@50 (labelled) | Label coverage@50 | K selected | 99.5% met? |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for name, item in result["validation"]["methods"].items():
        metrics = item["validation_metrics"]["by_k"]
        selected_k = item.get("selected_k", "—")
        reached = item.get("validation_target_reached", False)
        lines.append(
            f"| {name} | "
            + " | ".join(f"{metrics[str(k)]['pair_completeness_at_k']:.4f}" for k in K_VALUES)
            + f" | {metrics['50']['mrr_at_k']:.4f} | "
            + f"{metrics['50']['candidate_precision_labelled_at_k']:.4f} | "
            + f"{metrics['50']['labelled_candidate_coverage_at_k']:.4f} | "
            + f"{selected_k} | {'yes' if reached else 'no'} |"
        )
    lines.extend(
        [
            "",
            "The eight RRF configurations (four predeclared field-weight profiles × two RRF "
            "constants) were selected using validation metrics only. Rank fusion uses a "
            "reciprocal-rank function; raw scores from unlike indexes are never concatenated.",
            "",
            f"**Frozen selection:** profile `{result['frozen_config']['weight_profile']}`, "
            f"RRF constant `{result['frozen_config']['rrf_constant']}`, "
            f"selected K `{result['frozen_config']['selected_k']}`, "
            f"validation target reached: **{result['frozen_config']['target_reached']}**.",
            f"Frozen config SHA-256: `{result['frozen_config']['sha256']}`.",
            "",
            "## Component contribution and validation ablations",
            "",
            "| Component/ablation | PC@50 | PC@100 | PC@200 | PC@500 | PC@1000 | MRR@50 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, metric in result["validation"]["component_ablation"].items():
        by_k = metric["by_k"]
        lines.append(
            f"| {name} | "
            + " | ".join(f"{by_k[str(k)]['pair_completeness_at_k']:.4f}" for k in K_VALUES)
            + f" | {by_k['50']['mrr_at_k']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Validation miss diagnostics",
            "",
            "The following categories are computed only for positive validation pairs missed "
            "at the stated cutoff. Categories are nonexclusive.",
            "",
            "| Method | Cutoff | Missed positive pairs | "
            + " | ".join(
                [
                    "Missing brand",
                    "Abbreviated/reformatted",
                    "Model formatting",
                    "Numeric/unit",
                    "Rare token",
                    "Title/description disagreement",
                    "Other",
                ]
            )
            + " |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, diag in result["validation"]["miss_diagnostics"].items():
        counts = diag["category_counts_nonexclusive"]
        lines.append(
            f"| {name} | {diag['cutoff']} | {diag['missed_positive_pairs']} | "
            + " | ".join(
                str(counts[key])
                for key in (
                    "missing_brand",
                    "abbreviated_or_reformatted_name",
                    "model_number_formatting",
                    "numeric_or_unit_variation",
                    "rare_token_mismatch",
                    "description_title_disagreement",
                    "other_or_signal_missing",
                )
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Frozen test comparison",
            "",
            "Test retrieval was run once per method after validation method/weight/K selection "
            "and after writing the frozen configuration digest. No test error examples or "
            "test-level tuning diagnostics are included.",
            "",
            "| Method | PC@50 | PC@100 | PC@200 | PC@500 | PC@1000 | "
            "Mean query recall@K selected | "
            "MRR@K selected | Labelled precision@K selected | Label coverage@K selected | "
            "Candidate count@K | Reduction ratio |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, item in result["test"]["methods"].items():
        metrics = item["test_metrics"]["by_k"]
        k = int(item["selected_k"])
        chosen = metrics[str(k)]
        lines.append(
            f"| {name} | "
            + " | ".join(
                f"{metrics[str(cutoff)]['pair_completeness_at_k']:.4f}" for cutoff in K_VALUES
            )
            + f" | {chosen['mean_query_recall_at_k']:.4f} | {chosen['mrr_at_k']:.4f} | "
            + f"{chosen['candidate_precision_labelled_at_k']:.4f} | "
            + f"{chosen['labelled_candidate_coverage_at_k']:.4f} | "
            + f"{chosen['candidates_returned']:,} | {chosen['reduction_ratio_at_k']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Runtime and memory",
            "",
            "| Method | Build seconds | Query seconds | Mean query ms | "
            "Index-memory estimate bytes | "
            "Process RSS MiB |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name, item in result["test"]["methods"].items():
        lines.append(
            f"| {name} | {item['index_build_seconds']:.4f} | "
            f"{item['test_query_seconds']:.4f} | {item['mean_test_query_ms']:.3f} | "
            f"{item['index_memory_bytes_estimate']:,} | "
            f"{item['process_rss_bytes_after_search'] / (1024**2):.1f} |"
        )
    lines.extend(
        [
            "",
            "## Difficulty strata",
            "",
            "Source offer files do not contain a reliable product-category field. Results are "
            "instead reported by brand presence, title length, model-code presence and "
            "description availability.",
            "",
            json.dumps(result["test"]["difficulty_strata"], indent=2, sort_keys=True),
            "",
            "## Protocol and limitations",
            "",
            "- All-overlap-to-test protocol keeps all 1,000 source test query IDs "
            "and 4,500 source test pair rows.",
            "- The 13 overlapping validation query IDs are excluded from validation. "
            "The evaluated validation population is 199 queries and 315 pairs "
            "(125 positive / 190 negative).",
            "- Validation and test query IDs are disjoint. The test population is the "
            "complete source test split, not an independent test or a new dataset.",
            "- Source pair labels are used only as per-split evaluation relevance. "
            "Indexes are fitted on Table B identity fields only; train labels are not used.",
            "- Predictive fields are exactly brand, title and description. IDs, labels, "
            "clusters, prices, currencies, sellers, and source/split metadata are excluded.",
            "- The 99.5% validation target is not relaxed. Failure at K=1000 remains failure.",
            "- Labelled-subset precision is conditional on the explicit pair-label subset. "
            "Unlabelled candidates are unknown; label coverage is reported separately.",
            "- Model-code and specification features are extracted only from "
            "title/description text.",
            "- Validation miss diagnostics are nonexclusive, rule-based categories, not "
            "causal attribution. Test errors were not inspected or used to tune.",
            "",
        ]
    )
    return "\n".join(lines)


def run(output_dir: str, protocol: str = PROTOCOL) -> dict[str, Any]:
    if protocol not in {PROTOCOL, "sha256_sorted_alternation_legacy"}:
        raise ValueError("Unsupported protocol.")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    archive, source_manifest = baseline.download_wdc_block(
        dataset_size="small",
        development_size="small",
    )
    if archive.name != baseline.EXPECTED_ARCHIVE:
        raise ValueError("Downloaded archive name differs from the pinned WDC Block small archive.")
    if source_manifest.get("source_url") != baseline.EXPECTED_SOURCE_URL:
        raise ValueError("Downloaded archive source URL differs from the official configured URL.")
    archive_sha = baseline._sha256(archive)
    if archive_sha != SOURCE_ARCHIVE_SHA256:
        raise ValueError(f"Unexpected official WDC Block archive SHA-256: {archive_sha}")

    member_audit = baseline._archive_member_audit(archive)
    data, pair_overlap_counts, pair_label_audit = baseline._load_candidate_benchmark_data(archive)
    table_a = baseline._namespace_offers(data.table_a.to_dict(orient="records"), "A")
    table_b = baseline._namespace_offers(data.table_b.to_dict(orient="records"), "B")
    source_validation_ids = set(data.validation["left_id"].astype(str))
    source_test_ids = set(data.test["left_id"].astype(str))
    validation_ids, test_ids, overlap_count = _partition_query_ids(
        source_validation_ids, source_test_ids, protocol
    )
    if protocol == PROTOCOL:
        expected_validation = 199
        expected_test = 1000
        expected_validation_pairs = 315
        if len(validation_ids) != expected_validation or len(test_ids) != expected_test:
            raise ValueError("Source-test-preserving protocol query counts changed.")
        selected_validation_rows = data.validation[
            data.validation["left_id"].astype(str).isin(validation_ids)
        ]
        if len(selected_validation_rows) != expected_validation_pairs:
            raise ValueError("Source-test-preserving protocol validation pair count changed.")
        validation_labels = selected_validation_rows["label"].astype(int).value_counts().to_dict()
        if validation_labels.get(1, 0) != 125 or validation_labels.get(0, 0) != 190:
            raise ValueError("Source-test-preserving protocol validation labels changed.")
        if len(data.test) != EXPECTED_SOURCE_TEST["pairs"]:
            raise ValueError("The source test split is not the complete expected 4,500-pair file.")

    validation_queries = [
        row for row in table_a if str(row["offer_id"]).removeprefix("A:") in validation_ids
    ]
    test_queries = [row for row in table_a if str(row["offer_id"]).removeprefix("A:") in test_ids]
    validation_pairs = baseline._labelled_pairs(data.validation, validation_ids)
    test_pairs = baseline._labelled_pairs(data.test, test_ids)
    if not validation_queries or not test_queries:
        raise ValueError("Validation or test query population is empty.")

    dataset = {
        "archive_name": archive.name,
        "archive_sha256": archive_sha,
        "archive_size_bytes": archive.stat().st_size,
        "source_url": source_manifest["source_url"],
        "archive_member_audit": member_audit,
        "source_pair_overlap_counts": pair_overlap_counts,
        "pair_label_ground_truth_audit": pair_label_audit,
        "query_protocol": protocol,
        "source_validation_query_count": len(source_validation_ids),
        "source_test_query_count": len(source_test_ids),
        "overlapping_validation_test_query_count": overlap_count,
        "validation_query_count": len(validation_queries),
        "test_query_count": len(test_queries),
        "source_validation_pair_rows": len(data.validation),
        "source_test_pair_rows": len(data.test),
        "validation_pair_rows": len(
            data.validation[data.validation["left_id"].astype(str).isin(validation_ids)]
        ),
        "test_pair_rows": len(data.test[data.test["left_id"].astype(str).isin(test_ids)]),
        "validation_label_counts": baseline._selected_split_counts(data.validation, validation_ids),
        "test_label_counts": baseline._selected_split_counts(data.test, test_ids),
        "test_source_population_preserved": (
            len(test_queries) == len(source_test_ids) and len(test_pairs) == len(data.test)
            if protocol == PROTOCOL
            else False
        ),
        "git_commit_sha": os.environ.get("GITHUB_SHA", "local"),
        "github_actions_run_id": os.environ.get("GITHUB_RUN_ID"),
    }
    if protocol == PROTOCOL:
        actual = dataset["test_label_counts"]
        if (
            actual["pair_rows"] != EXPECTED_SOURCE_TEST["pairs"]
            or actual["positive_pairs"] != EXPECTED_SOURCE_TEST["positive"]
            or actual["negative_pairs"] != EXPECTED_SOURCE_TEST["negative"]
            or len(test_queries) != EXPECTED_SOURCE_TEST["queries"]
        ):
            raise ValueError(
                "The alternative protocol did not preserve the full source test population."
            )

    # Fixed baselines are measured on the alternative validation population.
    methods: dict[str, Any] = {
        "tfidf_word_char": TfidfIndex(),
        "bm25": BM25Index(),
        "bm25_char_trigram": BM25Index(with_trigrams=True),
        "rule_blocking": RuleBlocker(),
    }
    validation_methods: dict[str, Any] = {}
    validation_rankings: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for name, index in methods.items():
        item, ranked = _method_record(
            index, validation_queries, table_b, validation_pairs, K_VALUES
        )
        selected_k_for_method, target_for_method = _selected_k(item["validation_metrics"])
        item["selected_k"] = selected_k_for_method
        item["validation_target_reached"] = target_for_method
        validation_methods[name] = item
        validation_rankings[name] = ranked

    # Dense interface baseline: deterministic signed character n-gram hashing.
    dense_hasher = HashingVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        n_features=2048,
        alternate_sign=True,
        norm="l2",
        lowercase=True,
        strip_accents="unicode",
        dtype=np.float32,
    )
    dense_build_started = time.perf_counter()
    catalogue_embeddings = _hash_dense_embeddings(table_b, dense_hasher)
    dense_index = DenseIndex(use_faiss=True, approximate=False).fit(table_b, catalogue_embeddings)
    dense_build_seconds = time.perf_counter() - dense_build_started
    dense_rank_depth = min(len(table_b), max(500, 2 * max(K_VALUES)))
    dense_validation_ranked, dense_validation_seconds = _dense_rank_map(
        dense_index, dense_hasher, validation_queries, dense_rank_depth
    )
    dense_validation_metrics = evaluate_labeled_retrieval(
        validation_queries, table_b, dense_validation_ranked, validation_pairs, K_VALUES
    )
    dense_selected_k, dense_target_reached = _selected_k(dense_validation_metrics)
    dense_rss, dense_rss_kind = baseline._process_memory_bytes()
    validation_methods["dense_hash_char"] = {
        "validation_metrics": dense_validation_metrics,
        "selected_k": dense_selected_k,
        "validation_target_reached": dense_target_reached,
        "index_build_seconds": dense_build_seconds,
        "validation_query_seconds": dense_validation_seconds,
        "mean_validation_query_ms": dense_validation_seconds * 1000 / len(validation_queries),
        "index_memory_bytes_estimate": int(dense_index.memory_bytes),
        "backend": dense_index.backend,
        "vector_dimension": int(catalogue_embeddings.shape[1]),
        "process_rss_bytes_after_search": dense_rss,
        "process_rss_measurement": dense_rss_kind,
    }
    validation_rankings["dense_hash_char"] = dense_validation_ranked

    # Fit hybrid indexes once. Component ranks are reused across the predeclared
    # validation-only RRF grid, so parameter comparisons are paired.
    hybrid = FieldAwareHybridIndex()
    hybrid_build_started = time.perf_counter()
    hybrid.fit(table_b)
    hybrid_build_seconds = time.perf_counter() - hybrid_build_started
    max_k = max(K_VALUES)
    component_depth = dense_rank_depth
    validation_rank_started = time.perf_counter()
    validation_component_ranks = hybrid.rank_components_many(validation_queries, component_depth)
    for query_id, rows in dense_validation_ranked.items():
        validation_component_ranks[query_id]["dense_fallback"] = [
            str(row["offer_id"]) for row in rows
        ]
    validation_query_seconds = time.perf_counter() - validation_rank_started

    profile_metrics: dict[str, Any] = {}
    best_choice: tuple[Any, ...] | None = None
    best_params: dict[str, Any] | None = None
    for profile_name, weights in WEIGHT_PROFILES.items():
        for rrf_constant in RRF_CONSTANTS:
            fused = _fuse_many(hybrid, validation_component_ranks, max_k, weights, rrf_constant)
            metrics = evaluate_labeled_retrieval(
                validation_queries, table_b, fused, validation_pairs, k_values=K_VALUES
            )
            key = f"{profile_name}|rrf={rrf_constant}"
            profile_metrics[key] = {
                "validation_metrics": metrics,
                "selected_k": _selected_k(metrics)[0],
                "validation_target_reached": _selected_k(metrics)[1],
            }
            objective = _profile_objective(metrics, profile_name, rrf_constant)
            if best_choice is None or objective < best_choice:
                best_choice = objective
                best_params = {
                    "weight_profile": profile_name,
                    "weights": dict(weights),
                    "rrf_constant": rrf_constant,
                    "selected_k": _selected_k(metrics)[0],
                    "target_reached": _selected_k(metrics)[1],
                }
    if best_params is None:
        raise RuntimeError("Validation did not produce a hybrid configuration.")

    best_weights = best_params["weights"]
    selected_k = int(best_params["selected_k"])
    validation_hybrid = _fuse_many(
        hybrid, validation_component_ranks, max_k, best_weights, int(best_params["rrf_constant"])
    )
    best_hybrid_metrics = profile_metrics[
        f"{best_params['weight_profile']}|rrf={best_params['rrf_constant']}"
    ]["validation_metrics"]

    ablations: dict[str, Any] = {}
    hybrid.rrf_constant = int(best_params["rrf_constant"])
    for component in (
        "title",
        "brand",
        "description",
        "identity_fallback",
        "rare_token",
        "model_code",
        "specification",
        "dense_fallback",
    ):
        weights = {name: 0.0 for name in WEIGHT_PROFILES["balanced"]}
        weights[component] = 1.0
        fused = _fuse_many(
            hybrid, validation_component_ranks, max_k, weights, int(best_params["rrf_constant"])
        )
        ablations[f"component_only:{component}"] = evaluate_labeled_retrieval(
            validation_queries, table_b, fused, validation_pairs, k_values=K_VALUES
        )
    for component in (
        "title",
        "brand",
        "description",
        "identity_fallback",
        "rare_token",
        "model_code",
        "specification",
        "dense_fallback",
    ):
        weights = dict(best_weights)
        weights[component] = 0.0
        fused = _fuse_many(
            hybrid, validation_component_ranks, max_k, weights, int(best_params["rrf_constant"])
        )
        ablations[f"selected_profile_without:{component}"] = evaluate_labeled_retrieval(
            validation_queries, table_b, fused, validation_pairs, k_values=K_VALUES
        )

    # Diagnostic error analysis is validation-only.
    diagnostic_methods: dict[str, Any] = {}
    for name in ("tfidf_word_char", "bm25_char_trigram"):
        diagnostic_methods[f"{name}@50"] = _diagnose_validation_misses(
            validation_queries, table_b, validation_pairs, validation_rankings[name], 50
        )
    diagnostic_methods[f"field_aware_hybrid@{selected_k}"] = _diagnose_validation_misses(
        validation_queries, table_b, validation_pairs, validation_hybrid, selected_k
    )

    # Freeze the retrieval configuration and digest before any test query is searched.
    frozen = {
        "protocol": protocol,
        "feature_allow_list": ["brand", "title", "description"],
        "excluded_features": [
            "offer_id",
            "id",
            "product_entity_id",
            "cluster_id",
            "pair_id",
            "pair_label",
            "label",
            "price",
            "price_currency",
            "seller",
            "source_fields",
            "split_metadata",
            "hard_negative_flag",
            "category",
            "product_type",
            "model_number",
            "specifications",
            "attributes",
        ],
        "validation_target_pair_completeness": VALIDATION_TARGET,
        "candidate_cutoffs": list(K_VALUES),
        "max_candidate_depth": max_k,
        "component_rank_depth": component_depth,
        "weight_profile": best_params["weight_profile"],
        "weights": best_weights,
        "rrf_constant": int(best_params["rrf_constant"]),
        "selected_k": selected_k,
        "target_reached": bool(best_params["target_reached"]),
        "selection_rule": (
            "smallest cutoff meeting target; tie-break by higher validation MRR, then "
            "labelled-subset precision; if none meets target, maximize pair completeness "
            "at K=1000 then mean query recall and MRR"
        ),
        "validation_population": {
            "query_count": len(validation_queries),
            "pair_rows": len(validation_pairs),
            "positive_pairs": sum(label == 1 for _, _, label in validation_pairs),
        },
        "test_population": {
            "query_count": len(test_queries),
            "pair_rows": len(test_pairs),
            "positive_pairs": sum(label == 1 for _, _, label in test_pairs),
        },
    }
    frozen_bytes = json.dumps(frozen, sort_keys=True, separators=(",", ":")).encode("utf-8")
    frozen_sha = hashlib.sha256(frozen_bytes).hexdigest()
    frozen["sha256"] = frozen_sha
    frozen_path = output / "frozen_retrieval_config.json"
    _write_json(frozen_path, frozen)

    # Final test evaluation: one search per method, after the frozen config is written.
    test_methods: dict[str, Any] = {}
    for name, index in methods.items():
        build_seconds = float(getattr(index, "fit_seconds", 0.0))
        ranked, query_seconds = _rank_map(index, test_queries, max_k)
        metrics = evaluate_labeled_retrieval(test_queries, table_b, ranked, test_pairs, K_VALUES)
        rss, rss_kind = baseline._process_memory_bytes()
        test_methods[name] = {
            "selected_k": validation_methods[name]["selected_k"],
            "validation_target_reached": validation_methods[name]["validation_target_reached"],
            "test_metrics": metrics,
            "index_build_seconds": build_seconds,
            "test_query_seconds": query_seconds,
            "mean_test_query_ms": query_seconds * 1000 / len(test_queries),
            "index_memory_bytes_estimate": int(getattr(index, "memory_bytes", 0)),
            "process_rss_bytes_after_search": rss,
            "process_rss_measurement": rss_kind,
        }

    dense_test_ranked, dense_test_seconds = _dense_rank_map(
        dense_index, dense_hasher, test_queries, component_depth
    )
    dense_test_metrics = evaluate_labeled_retrieval(
        test_queries, table_b, dense_test_ranked, test_pairs, K_VALUES
    )
    dense_test_rss, dense_test_rss_kind = baseline._process_memory_bytes()
    test_methods["dense_hash_char"] = {
        "selected_k": dense_selected_k,
        "validation_target_reached": dense_target_reached,
        "test_metrics": dense_test_metrics,
        "index_build_seconds": dense_build_seconds,
        "test_query_seconds": dense_test_seconds,
        "mean_test_query_ms": dense_test_seconds * 1000 / len(test_queries),
        "index_memory_bytes_estimate": int(dense_index.memory_bytes),
        "process_rss_bytes_after_search": dense_test_rss,
        "process_rss_measurement": dense_test_rss_kind,
        "backend": dense_index.backend,
        "vector_dimension": int(catalogue_embeddings.shape[1]),
    }

    hybrid_test_rank_started = time.perf_counter()
    test_component_ranks = hybrid.rank_components_many(test_queries, component_depth)
    for query_id, rows in dense_test_ranked.items():
        test_component_ranks[query_id]["dense_fallback"] = [str(row["offer_id"]) for row in rows]
    hybrid_test_rank_seconds = time.perf_counter() - hybrid_test_rank_started
    hybrid_test_ranked = _fuse_many(
        hybrid, test_component_ranks, max_k, best_weights, int(best_params["rrf_constant"])
    )
    hybrid_test_metrics = evaluate_labeled_retrieval(
        test_queries, table_b, hybrid_test_ranked, test_pairs, K_VALUES
    )
    rss, rss_kind = baseline._process_memory_bytes()
    test_methods["field_aware_hybrid"] = {
        "selected_k": selected_k,
        "validation_target_reached": bool(best_params["target_reached"]),
        "test_metrics": hybrid_test_metrics,
        "index_build_seconds": hybrid_build_seconds,
        "test_query_seconds": hybrid_test_rank_seconds,
        "mean_test_query_ms": hybrid_test_rank_seconds * 1000 / len(test_queries),
        "index_memory_bytes_estimate": int(hybrid.memory_bytes),
        "process_rss_bytes_after_search": rss,
        "process_rss_measurement": rss_kind,
        "component_rank_depth": component_depth,
        "rrf_constant": int(best_params["rrf_constant"]),
        "weight_profile": best_params["weight_profile"],
    }

    # Test error analysis is intentionally limited to aggregate metrics and query
    # difficulty strata; no missed-pair examples or test-derived tuning are emitted.
    test_strata = _difficulty_strata(
        test_queries, table_b, test_pairs, hybrid_test_ranked, K_VALUES
    )
    validation_strata = _difficulty_strata(
        validation_queries, table_b, validation_pairs, validation_hybrid, K_VALUES
    )

    validation_methods["field_aware_hybrid"] = {
        "validation_metrics": best_hybrid_metrics,
        "selected_k": selected_k,
        "validation_target_reached": bool(best_params["target_reached"]),
        "weight_profile": best_params["weight_profile"],
        "weights": best_weights,
        "rrf_constant": int(best_params["rrf_constant"]),
        "component_rank_depth": component_depth,
        "index_build_seconds": hybrid_build_seconds,
        "validation_query_seconds": validation_query_seconds,
        "mean_validation_query_ms": validation_query_seconds * 1000 / len(validation_queries),
        "index_memory_bytes_estimate": int(hybrid.memory_bytes),
    }

    results: dict[str, Any] = {
        "dataset": dataset,
        "validation": {
            "methods": validation_methods,
            "hybrid_validation_grid": profile_metrics,
            "component_ablation": ablations,
            "miss_diagnostics": diagnostic_methods,
            "difficulty_strata": validation_strata,
        },
        "frozen_config": frozen,
        "test": {"methods": test_methods, "difficulty_strata": test_strata},
        "interpretation": {
            "validation_target_reached": bool(best_params["target_reached"]),
            "target": VALIDATION_TARGET,
            "selected_k": selected_k,
            "candidate_generation_bottleneck_resolved": bool(best_params["target_reached"]),
            "selected_method": "field_aware_hybrid",
            "dense_backend": dense_index.backend,
            "selection_used_test": False,
            "test_errors_inspected_or_used_for_tuning": False,
            "test_population_claim": (
                "complete original source test partition; query-disjoint from validation; "
                "not an independent test"
            ),
            "category_field_available": False,
        },
    }

    json_path = output / "wdc_block_hybrid_results.json"
    report_path = output / "wdc_block_hybrid_report.md"
    manifest_path = output / "wdc_block_hybrid_manifest.json"
    _write_json(json_path, results)
    report_path.write_text(_render_report(results), encoding="utf-8")
    manifest = {
        "benchmark": "WDC Block field-aware hybrid candidate generation",
        "run": {
            "git_commit_sha": os.environ.get("GITHUB_SHA", "local"),
            "github_actions_run_id": os.environ.get("GITHUB_RUN_ID"),
            "github_actions_run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
        },
        "source": {
            "archive_name": archive.name,
            "archive_url": source_manifest["source_url"],
            "archive_size_bytes": archive.stat().st_size,
            "archive_sha256": archive_sha,
            "archive_member_audit": member_audit,
            "publisher_authenticated_checksum": False,
        },
        "query_protocol": protocol,
        "query_population": {
            "source_validation_query_count": len(source_validation_ids),
            "source_test_query_count": len(source_test_ids),
            "overlap_query_count": overlap_count,
            "evaluated_validation_query_count": len(validation_queries),
            "evaluated_validation_pair_rows": len(validation_pairs),
            "evaluated_test_query_count": len(test_queries),
            "evaluated_test_pair_rows": len(test_pairs),
            "test_population_preserved": dataset["test_source_population_preserved"],
        },
        "feature_contract": frozen["feature_allow_list"],
        "excluded_features": frozen["excluded_features"],
        "frozen_config_sha256": frozen_sha,
        "frozen_config": frozen,
        "source_file_sha256": _source_hashes(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "pandas": pd.__version__,
        },
        "outputs": {
            "results_json_sha256": _sha256(json_path),
            "report_markdown_sha256": _sha256(report_path),
            "frozen_config_sha256": _sha256(frozen_path),
        },
        "scientific_safeguards": {
            "validation_only_selection": True,
            "test_searched_after_frozen_config": True,
            "test_error_diagnostics_emitted": False,
            "source_test_population_complete": dataset["test_source_population_preserved"],
            "source_pair_labels_used_to_fit_retrieval": False,
            "retrieval_fields": ["brand", "title", "description"],
        },
    }
    _write_json(manifest_path, manifest)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="reports/metrics/wdc_block_hybrid")
    parser.add_argument("--protocol", default=PROTOCOL)
    args = parser.parse_args()
    results = run(args.output_dir, args.protocol)
    print(
        json.dumps(
            {
                "output_dir": args.output_dir,
                "protocol": args.protocol,
                "validation_target_reached": results["interpretation"]["validation_target_reached"],
                "selected_k": results["interpretation"]["selected_k"],
                "validation": {
                    name: value["validation_metrics"]["by_k"]
                    for name, value in results["validation"]["methods"].items()
                },
                "test": {
                    name: value["test_metrics"]["by_k"]
                    for name, value in results["test"]["methods"].items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
