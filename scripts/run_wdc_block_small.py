"""Benchmark lexical blockers on the official WDC Block small dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

from product_resolution.data.wdc_block import download_wdc_block, load_wdc_block
from product_resolution.retrieval.bm25_index import BM25Index
from product_resolution.retrieval.metrics import evaluate_retrieval
from product_resolution.retrieval.rule_blocker import RuleBlocker
from product_resolution.retrieval.tfidf_index import TfidfIndex

EXPECTED_ARCHIVE = "wdcproducts80cc20rnd050un_block_s_train_s.zip"
VALIDATION_TARGET = 0.995
VALIDATION_MAX_K = 50
REPORT_K_VALUES = (1, 5, 10, 20)
EXPECTED_SMALL_PROFILE = {
    "table_a_records": 5_000,
    "table_b_records": 5_000,
    "train_positive_pairs": 266,
    "train_negative_pairs": 408,
    "validation_positive_pairs": 133,
    "validation_negative_pairs": 203,
    "test_positive_pairs": 500,
    "test_negative_pairs": 4_000,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _process_memory_bytes() -> tuple[int, str]:
    """Return current RSS when psutil is installed, otherwise portable peak RSS."""
    try:
        import psutil

        return int(psutil.Process().memory_info().rss), "psutil_current_rss"
    except ImportError:
        pass

    try:
        import resource

        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # Linux reports KiB; macOS and the BSDs report bytes.
        if sys.platform.startswith("linux"):
            peak *= 1024
        return peak, "resource_peak_rss"
    except (ImportError, OSError):
        return 0, "unavailable"


def _retrieval_record(row: dict[str, Any]) -> dict[str, Any]:
    """Expose only the three identity fields declared by the WDC benchmark config."""
    return {
        key: row.get(key)
        for key in ("offer_id", "brand", "title", "description")
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _render_report(results: dict[str, Any]) -> str:
    dataset = results["dataset"]
    lines = [
        "# WDC Block small — lexical blocking benchmark",
        "",
        f"- Archive: `{dataset['archive_name']}`",
        f"- Archive SHA-256: `{dataset['archive_sha256']}`",
        f"- Table A / Table B: {dataset['table_a_records']:,} / {dataset['table_b_records']:,} offers",
        (
            "- Pair rows (train / validation / test): "
            f"{dataset['train_pairs']:,} / {dataset['validation_pairs']:,} / "
            f"{dataset['test_pairs']:,}"
        ),
        f"- Positive / negative pairs (train): {dataset['pair_label_counts']['train']['positive']:,} / {dataset['pair_label_counts']['train']['negative']:,}",
        f"- Positive / negative pairs (validation): {dataset['pair_label_counts']['validation']['positive']:,} / {dataset['pair_label_counts']['validation']['negative']:,}",
        f"- Positive / negative pairs (test): {dataset['pair_label_counts']['test']['positive']:,} / {dataset['pair_label_counts']['test']['negative']:,}",
        f"- Official small-profile check: {dataset['official_small_profile_status']}",
        f"- Validation / test query IDs: {dataset['validation_query_ids']:,} / {dataset['test_query_ids']:,}",
        "",
        "## Results at the validation-selected depth",
        "",
        "| Method | K | Validation pair completeness | Target met | Test recall@K | Mean query recall@K | MRR@K | Precision@K | Reduction ratio@K | Test candidates | Build s | Test query s | Index bytes |",
        "|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for name, item in results["methods"].items():
        k = int(item["selected_k"])
        test = item["test_metrics"]["by_k"][str(k)]
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    str(k),
                    f"{item['validation_pair_completeness_at_selected_k']:.4f}",
                    "yes" if item["validation_target_reached"] else "no",
                    f"{test['recall_at_k']:.4f}",
                    f"{test['mean_query_recall_at_k']:.4f}",
                    f"{test['mrr_at_k']:.4f}",
                    f"{test['candidate_precision_at_k']:.4f}",
                    f"{test['reduction_ratio_at_k']:.4f}",
                    f"{test['candidates_returned']:,}",
                    f"{item['index_build_seconds']:.6f}",
                    f"{item['test_query_seconds']:.6f}",
                    f"{item['index_memory_bytes']:,}",
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Test metrics by cut-off",
            "",
            "| Method | K | Recall@K / pair completeness | Mean query recall@K | MRR@K | Precision@K | Reduction ratio@K | Candidates returned |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, item in results["methods"].items():
        for k, metric in item["test_metrics"]["by_k"].items():
            lines.append(
                f"| {name} | {k} | {metric['recall_at_k']:.4f} | "
                f"{metric['mean_query_recall_at_k']:.4f} | "
                f"{metric['mrr_at_k']:.4f} | "
                f"{metric['candidate_precision_at_k']:.4f} | "
                f"{metric['reduction_ratio_at_k']:.4f} | "
                f"{metric['candidates_returned']:,} |"
            )

    lines.extend(["", "## Protocol and interpretation", ""])
    lines.extend(f"- {note}" for note in results["notes"])
    lines.extend(
        [
            "- The documented WDC Block offer schema (id, brand, title, description, price, priceCurrency, cluster_id) is checked by the loader; raw input column names are preserved in the provenance manifest.",
            "- All retrieval indexes are fitted only on Table B offer records. The pairwise train split is loaded and integrity-checked, but these four candidate generators are unsupervised and do not fit on pair labels.",
            "- Offer IDs and cluster IDs are excluded from retrieval text. Cluster IDs are used only by the evaluation metrics to establish relevance.",
            "- Validation chooses the smallest K from 1–50 meeting the 99.5% pair-completeness target; if none meets it, K=50 is reported with the target marked unmet.",
            "- Test candidate lists are retrieved once per method at the largest reported test cut-off, after K is selected on validation. No test result is used to select K.",
            "- Query metrics score queries with at least one relevant Table B offer. The difference between query IDs and scored queries is reported below.",
            f"- Validation query IDs / scored: {dataset['validation_query_ids']:,} / {dataset['validation_queries_scored']:,}.",
            f"- Test query IDs / scored: {dataset['test_query_ids']:,} / {dataset['test_queries_scored']:,}.",
            "",
            "## Source verification",
            "",
        ]
    )
    if dataset["source_verification"] == "official_download":
        lines.append(
            "The archive was downloaded by the repository loader from the configured WDC Block source URL. Its SHA-256 and retrieval manifest are recorded in the JSON outputs."
        )
    else:
        lines.append(
            "The archive was supplied as a local file. Its bytes were hashed and its ZIP/schema/split integrity checks were run, but the file's origin has not been independently verified by this run. Do not describe the results as official-source verified until the archive provenance is confirmed."
        )
    lines.append("")
    return "\n".join(lines)


def run(
    archive: str | None,
    output: str,
    force_download: bool = False,
    manifest_output: str | None = None,
    report_output: str | None = None,
) -> dict:
    if archive is None:
        archive_path, source_manifest = download_wdc_block(
            dataset_size="small", development_size="small", force=force_download
        )
        if source_manifest.get("source_verified") is not True:
            raise RuntimeError(
                "The cached WDC Block archive has no verified download provenance. "
                "Re-download the official archive before benchmarking."
            )
        source_verification = "official_download"
    else:
        archive_path = Path(archive)
        source_manifest = {
            "source": "local_archive",
            "source_verification": "unverified_local_archive",
        }
        source_verification = "unverified_local_archive"

    data = load_wdc_block(
        archive_path, dataset_size="small", development_size="small"
    )
    table_a = data.table_a.to_dict(orient="records")
    table_b = data.table_b.to_dict(orient="records")

    pair_label_counts = {
        split: {
            "positive": int((frame["label"] == 1).sum()),
            "negative": int((frame["label"] == 0).sum()),
        }
        for split, frame in (
            ("train", data.train),
            ("validation", data.validation),
            ("test", data.test),
        )
    }
    observed_profile = {
        "table_a_records": len(table_a),
        "table_b_records": len(table_b),
        "train_positive_pairs": pair_label_counts["train"]["positive"],
        "train_negative_pairs": pair_label_counts["train"]["negative"],
        "validation_positive_pairs": pair_label_counts["validation"]["positive"],
        "validation_negative_pairs": pair_label_counts["validation"]["negative"],
        "test_positive_pairs": pair_label_counts["test"]["positive"],
        "test_negative_pairs": pair_label_counts["test"]["negative"],
    }
    official_profile_status = "not_asserted_for_local_archive"
    if archive_path.name == EXPECTED_ARCHIVE:
        mismatches = {
            key: {"expected": expected, "observed": observed_profile.get(key)}
            for key, expected in EXPECTED_SMALL_PROFILE.items()
            if observed_profile.get(key) != expected
        }
        if mismatches:
            raise ValueError(
                "The archive filename matches WDC Block small/small, but its "
                f"record or split profile does not: {mismatches}"
            )
        official_profile_status = "passed"

    validation_ids = set(data.validation["left_id"].astype(str))
    test_ids = set(data.test["left_id"].astype(str))
    validation_queries = [
        row for row in table_a if str(row["offer_id"]) in validation_ids
    ]
    test_queries = [row for row in table_a if str(row["offer_id"]) in test_ids]
    if not validation_queries or not test_queries:
        raise ValueError("WDC Block validation or test split contains no query offers.")

    retrieval_table_b = [_retrieval_record(row) for row in table_b]
    methods = {
        "tfidf_word_char": TfidfIndex(),
        "bm25": BM25Index(),
        "bm25_char_trigram": BM25Index(with_trigrams=True),
        "rule_blocking": RuleBlocker(),
    }
    results = {
        "dataset": {
            "name": "WDC Block small",
            "development_size": "small",
            "archive_name": archive_path.name,
            "expected_archive_name": EXPECTED_ARCHIVE,
            "archive_sha256": data.archive_sha256,
            "source_verification": source_verification,
            "table_a_records": len(table_a),
            "table_b_records": len(table_b),
            "train_pairs": len(data.train),
            "validation_pairs": len(data.validation),
            "test_pairs": len(data.test),
            "validation_query_ids": len(validation_queries),
            "test_query_ids": len(test_queries),
            "source_manifest": source_manifest,
            "official_small_profile_status": official_profile_status,
            "expected_small_profile": EXPECTED_SMALL_PROFILE,
            "observed_small_profile": observed_profile,
            "pair_label_counts": pair_label_counts,
            "input_schema_columns": {
                "table_a": list(data.table_a.columns),
                "table_b": list(data.table_b.columns),
                "train": list(data.train.columns),
                "validation": list(data.validation.columns),
                "test": list(data.test.columns),
            },
        },
        "methods": {},
        "notes": [
            "Each candidate generator is fitted on Table B only; the labelled pairwise train split is loaded and validated but is not used by these unsupervised retrieval methods.",
            "Retrieval depth is selected on validation data only using the configured 99.5% pair-completeness target.",
            "The smallest validation K meeting the target is selected; K=50 is used and explicitly marked as target-unmet when the target is not reached.",
            "For test reporting, each method retrieves once at max(20, selected K) after validation selection; metrics at all reported cut-offs are computed from that single ranked result set.",
            "Test data is evaluated once after validation selection and is not used for parameter, method, or depth selection.",
            "Offer IDs and cluster IDs are not retrieval features; cluster IDs are used only to derive ground-truth relevance for evaluation.",
            "The local-archive route validates ZIP/schema/split integrity but does not independently verify the archive's origin.",
            "Dense retrieval is exposed through a separate embedding interface and is not included in this lexical-blocker benchmark.",
        ],
    }

    for name, index in methods.items():
        build_start = time.perf_counter()
        index.fit(retrieval_table_b)
        build_seconds = time.perf_counter() - build_start

        validation_results = {
            str(query["offer_id"]): index.search(
                _retrieval_record(query), k=VALIDATION_MAX_K
            )
            for query in validation_queries
        }
        validation_metrics = evaluate_retrieval(
            validation_queries,
            table_b,
            validation_results,
            k_values=tuple(range(1, VALIDATION_MAX_K + 1)),
        )

        selected_k = next(
            (
                k
                for k in range(1, VALIDATION_MAX_K + 1)
                if validation_metrics["by_k"][str(k)]["pair_completeness_at_k"]
                >= VALIDATION_TARGET
            ),
            None,
        )
        target_reached = selected_k is not None
        if selected_k is None:
            selected_k = VALIDATION_MAX_K
        validation_completeness = validation_metrics["by_k"][str(selected_k)][
            "pair_completeness_at_k"
        ]

        test_k_values = tuple(sorted(set((*REPORT_K_VALUES, selected_k))))
        max_test_k = max(test_k_values)
        test_start = time.perf_counter()
        test_results = {
            str(query["offer_id"]): index.search(
                _retrieval_record(query), k=max_test_k
            )
            for query in test_queries
        }
        test_seconds = time.perf_counter() - test_start
        test_metrics = evaluate_retrieval(
            test_queries, table_b, test_results, k_values=test_k_values
        )
        process_rss, memory_measurement = _process_memory_bytes()

        results["methods"][name] = {
            "selected_k": selected_k,
            "validation_target_pair_completeness": VALIDATION_TARGET,
            "validation_target_reached": target_reached,
            "validation_pair_completeness_at_selected_k": validation_completeness,
            "validation_queries_scored": validation_metrics["queries_scored"],
            "validation_metrics": {
                str(k): validation_metrics["by_k"][str(k)]
                for k in (1, 5, 10, 20, 50)
            },
            "test_queries_scored": test_metrics["queries_scored"],
            "test_metrics": test_metrics,
            "index_build_seconds": float(build_seconds),
            "test_query_seconds": float(test_seconds),
            "mean_test_query_seconds": test_seconds / len(test_queries),
            "test_search_depth": max_test_k,
            "index_memory_bytes": int(getattr(index, "memory_bytes", 0)),
            "process_rss_bytes_after_search": process_rss,
            "process_rss_measurement": memory_measurement,
            "test_candidate_count_at_search_depth": sum(
                len(rows) for rows in test_results.values()
            ),
            "test_candidate_count_at_selected_k": test_metrics["by_k"][
                str(selected_k)
            ]["candidates_returned"],
        }

    # Preserve the query counts alongside method-level counts for a clear report.
    results["dataset"]["validation_queries_scored"] = min(
        item["validation_queries_scored"] for item in results["methods"].values()
    )
    results["dataset"]["test_queries_scored"] = min(
        item["test_queries_scored"] for item in results["methods"].values()
    )

    output_path = Path(output)
    report_path = (
        Path(report_output)
        if report_output
        else output_path.with_suffix(".md")
    )
    manifest_path = (
        Path(manifest_output)
        if manifest_output
        else output_path.with_name(f"{output_path.stem}_manifest.json")
    )
    results["outputs"] = {
        "results_json": str(output_path),
        "report_markdown": str(report_path),
        "manifest_json": str(manifest_path),
    }

    _write_json(output_path, results)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(_render_report(results), encoding="utf-8")

    manifest = {
        "benchmark": "WDC Block small",
        "dataset_size": "small",
        "development_size": "small",
        "source_verification": source_verification,
        "source_manifest": source_manifest,
        "archive": {
            "file_name": archive_path.name,
            "sha256": data.archive_sha256,
            "size_bytes": archive_path.stat().st_size,
        },
        "dataset_profile": {
            "expected_small_profile": EXPECTED_SMALL_PROFILE,
            "observed_small_profile": observed_profile,
            "status": official_profile_status,
            "pair_label_counts": pair_label_counts,
            "input_schema_columns": {
                "table_a": list(data.table_a.columns),
                "table_b": list(data.table_b.columns),
                "train": list(data.train.columns),
                "validation": list(data.validation.columns),
                "test": list(data.test.columns),
            },
        },
        "protocol": {
            "retrieval_features": ["brand", "title", "description"],
            "excluded_retrieval_features": [
                "offer_id",
                "cluster_id",
                "pair_label",
                "pair_id",
            ],
            "index_fit_corpus": "Table B",
            "validation_target_pair_completeness": VALIDATION_TARGET,
            "validation_k_range": [1, VALIDATION_MAX_K],
            "test_cutoffs": list(REPORT_K_VALUES),
            "test_retrieval_passes_per_method": 1,
            "test_used_for_selection": False,
            "train_pairs_used_for_fitting": False,
        },
        "execution": {
            "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "python_version": sys.version,
            "platform": platform.platform(),
            "pandas_version": pd.__version__,
        },
        "outputs": {
            "results_json": str(output_path),
            "results_json_sha256": _sha256(output_path),
            "report_markdown": str(report_path),
            "report_markdown_sha256": _sha256(report_path),
        },
    }
    _write_json(manifest_path, manifest)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", help="Use an already downloaded WDC Block small ZIP.")
    parser.add_argument("--output", default="reports/metrics/wdc_block_small.json")
    parser.add_argument(
        "--manifest",
        default="reports/metrics/wdc_block_small_manifest.json",
        help="Path for the separate provenance and output-checksum manifest.",
    )
    parser.add_argument(
        "--report",
        default="reports/metrics/wdc_block_small.md",
        help="Path for the Markdown benchmark report.",
    )
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()
    result = run(
        args.archive,
        args.output,
        args.force_download,
        manifest_output=args.manifest,
        report_output=args.report,
    )
    print(
        json.dumps(
            {
                "output": args.output,
                "manifest": args.manifest,
                "report": args.report,
                "dataset": result["dataset"],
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
