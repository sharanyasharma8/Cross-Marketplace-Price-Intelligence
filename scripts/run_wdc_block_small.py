"""Benchmark lexical blockers on WDC Block small."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from product_resolution.data.wdc_block import download_wdc_block, load_wdc_block
from product_resolution.retrieval.bm25_index import BM25Index
from product_resolution.retrieval.metrics import evaluate_retrieval
from product_resolution.retrieval.rule_blocker import RuleBlocker
from product_resolution.retrieval.tfidf_index import TfidfIndex


def run(archive: str | None, output: str, force_download: bool = False) -> dict:
    if archive is None:
        archive_path, manifest = download_wdc_block(
            dataset_size="small", development_size="small", force=force_download
        )
    else:
        archive_path = Path(archive)
        manifest = {"source": "local_archive"}
    data = load_wdc_block(archive_path, dataset_size="small", development_size="small")
    table_a = data.table_a.to_dict(orient="records")
    table_b = data.table_b.to_dict(orient="records")

    validation_ids = set(data.validation["left_id"].astype(str))
    test_ids = set(data.test["left_id"].astype(str))
    validation_queries = [row for row in table_a if str(row["offer_id"]) in validation_ids]
    test_queries = [row for row in table_a if str(row["offer_id"]) in test_ids]
    if not validation_queries or not test_queries:
        raise ValueError("WDC Block validation or test split contains no query offers.")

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
            "archive_sha256": data.archive_sha256,
            "table_a_records": len(table_a),
            "table_b_records": len(table_b),
            "train_pairs": len(data.train),
            "validation_pairs": len(data.validation),
            "test_pairs": len(data.test),
            "source_manifest": manifest,
        },
        "methods": {},
        "notes": [
            "Retrieval depth is selected on validation data only.",
            "Test data is evaluated once after validation selection.",
            "Dense retrieval is provided as an embedding interface and is not reported here "
            "until trained embeddings are supplied.",
        ],
    }

    for name, index in methods.items():
        index.fit(table_b)
        validation_results = {
            str(query["offer_id"]): index.search(query, k=50) for query in validation_queries
        }
        validation_metrics = evaluate_retrieval(
            validation_queries, table_b, validation_results, k_values=tuple(range(1, 51))
        )
        selected_k = None
        for k in range(1, 51):
            metric = validation_metrics["by_k"][str(k)]["pair_completeness_at_k"]
            if metric >= 0.995:
                selected_k = k
                break
        target_reached = selected_k is not None
        if selected_k is None:
            selected_k = 50
        validation_recall = validation_metrics["by_k"][str(selected_k)]["pair_completeness_at_k"]
        test_start = time.perf_counter()
        test_results = {
            str(query["offer_id"]): index.search(query, k=selected_k) for query in test_queries
        }
        test_seconds = time.perf_counter() - test_start
        try:
            import psutil

            process_rss = int(psutil.Process().memory_info().rss)
        except ImportError:
            try:
                import resource

                process_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
            except ImportError:
                process_rss = 0
        test_metrics = evaluate_retrieval(
            test_queries, table_b, test_results, k_values=(1, 5, 10, 20, selected_k)
        )
        results["methods"][name] = {
            "selected_k": selected_k,
            "validation_target_recall": 0.995,
            "validation_target_reached": target_reached,
            "validation_pair_completeness_at_selected_k": validation_recall,
            "validation_metrics": {
                str(k): validation_metrics["by_k"][str(k)] for k in (1, 5, 10, 20, 50)
            },
            "test_metrics": test_metrics,
            "index_build_seconds": float(getattr(index, "fit_seconds", 0.0)),
            "test_query_seconds": test_seconds,
            "mean_test_query_seconds": test_seconds / len(test_queries),
            "index_memory_bytes": int(getattr(index, "memory_bytes", 0)),
            "process_rss_bytes_after_search": process_rss,
            "test_candidate_count": sum(len(rows) for rows in test_results.values()),
        }

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", help="Use an already downloaded WDC Block small ZIP.")
    parser.add_argument("--output", default="reports/metrics/wdc_block_small.json")
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()
    result = run(args.archive, args.output, args.force_download)
    print(
        json.dumps(
            {
                "output": args.output,
                "dataset": result["dataset"],
                "methods": {
                    name: {"selected_k": value["selected_k"], "test_metrics": value["test_metrics"]}
                    for name, value in result["methods"].items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
