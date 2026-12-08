"""Benchmark lexical blockers on the official WDC Block small dataset."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import platform
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from product_resolution.data.wdc_block import (
    WDCBlockData,
    _kind,
    _normalise_offers,
    _normalise_pairs,
    _read_archive,
    download_wdc_block,
)
from product_resolution.retrieval.bm25_index import BM25Index
from product_resolution.retrieval.metrics import evaluate_labeled_retrieval
from product_resolution.retrieval.rule_blocker import RuleBlocker
from product_resolution.retrieval.tfidf_index import TfidfIndex

EXPECTED_ARCHIVE = "wdcproducts80cc20rnd050un_block_s_train_s.zip"
EXPECTED_SOURCE_URL = (
    "https://data.dws.informatik.uni-mannheim.de/largescaleproductcorpus/data/"
    "wdc-block/wdcproducts80cc20rnd050un_block_s_train_s.zip"
)
VALIDATION_TARGET = 0.995
VALIDATION_MAX_K = 50
REPORT_K_VALUES = (1, 5, 10, 20)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _disjoint_query_ids(
    validation_ids: set[str], test_ids: set[str]
) -> tuple[set[str], set[str], int]:
    """Partition reused query IDs deterministically without consulting pair labels."""
    overlap = validation_ids & test_ids
    ordered = sorted(overlap, key=lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest())
    validation_overlap = set(ordered[::2])
    test_overlap = overlap - validation_overlap
    validation_only = (validation_ids - overlap) | validation_overlap
    test_only = (test_ids - overlap) | test_overlap
    if not validation_only or not test_only:
        raise ValueError(
            "Cannot form non-empty, disjoint validation and test query populations "
            "from the supplied WDC Block pair splits."
        )
    return validation_only, test_only, len(overlap)


def _archive_member_audit(archive_path: Path) -> dict[str, Any]:
    """Inspect actual CSV members, types, labels, CRCs and byte checksums."""
    required = {"table_a", "table_b", "train", "validation", "test"}
    with zipfile.ZipFile(archive_path) as zipped:
        bad_member = zipped.testzip()
        if bad_member is not None:
            raise ValueError(f"WDC Block ZIP CRC verification failed for {bad_member!r}.")
        found: dict[str, list[str]] = {}
        for name in zipped.namelist():
            if name.lower().endswith(".csv"):
                kind = _kind(name)
                if kind in required:
                    found.setdefault(kind, []).append(name)
        ambiguous = {kind: names for kind, names in found.items() if len(names) != 1}
        missing = required - set(found)
        if ambiguous or missing:
            raise ValueError(
                "WDC Block CSV member audit failed: "
                f"ambiguous={ambiguous}, missing={sorted(missing)}."
            )

        audit: dict[str, Any] = {}
        for kind in sorted(required):
            member_name = found[kind][0]
            info = zipped.getinfo(member_name)
            raw = zipped.read(member_name)
            frame = pd.read_csv(io.BytesIO(raw))
            label_counts: dict[str, int] = {}
            if "label" in frame.columns:
                label_counts = {
                    str(label): int(count)
                    for label, count in frame["label"].value_counts(dropna=False).items()
                }
            audit[kind] = {
                "member_name": member_name,
                "size_bytes": len(raw),
                "crc32": f"{info.CRC:08x}",
                "sha256": hashlib.sha256(raw).hexdigest(),
                "row_count": len(frame),
                "columns": [str(column) for column in frame.columns],
                "dtypes": {str(column): str(dtype) for column, dtype in frame.dtypes.items()},
                "null_counts": {
                    str(column): int(count) for column, count in frame.isna().sum().items()
                },
                "label_counts": label_counts,
            }
    return {
        "zip_crc_verification": "passed_all_members",
        "csv_member_count": len(audit),
        "members": audit,
    }


def _split_label_counts(frame: pd.DataFrame) -> dict[str, int]:
    """Count pair labels and distinct endpoints in one source/selected split."""
    labels = frame["label"].astype(int)
    return {
        "pair_rows": int(len(frame)),
        "positive_pairs": int((labels == 1).sum()),
        "negative_pairs": int((labels == 0).sum()),
        "distinct_query_offers": int(frame["left_id"].astype(str).nunique()),
        "distinct_catalogue_offers": int(frame["right_id"].astype(str).nunique()),
    }


def _selected_split_counts(frame: pd.DataFrame, query_ids: set[str]) -> dict[str, int]:
    selected = frame[frame["left_id"].astype(str).isin(query_ids)]
    return _split_label_counts(selected)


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


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _source_file_hashes() -> dict[str, str]:
    """Hash the benchmark runner, retrieval implementation and run configuration."""
    root = Path(__file__).resolve().parents[1]
    paths = (
        "scripts/run_wdc_block_small.py",
        "src/product_resolution/data/wdc_block.py",
        "src/product_resolution/retrieval/common.py",
        "src/product_resolution/retrieval/tfidf_index.py",
        "src/product_resolution/retrieval/bm25_index.py",
        "src/product_resolution/retrieval/rule_blocker.py",
        "src/product_resolution/retrieval/metrics.py",
        "configs/retrieval/wdc_block_small.yaml",
        ".github/workflows/wdc-block-benchmark.yml",
        "uv.lock",
    )
    return {name: _sha256(root / name) for name in paths}


def _load_candidate_benchmark_data(
    archive_path: Path,
) -> tuple[WDCBlockData, dict[str, int], dict[str, Any]]:
    """Load WDC Block while auditing, rather than rejecting, cross-split pair reuse.

    The official pair files can repeat a labelled pair across partitions. Candidate
    generation does not fit on pair labels; the source pair labels and table entity
    IDs are audited independently because the official archive may contain a
    disagreement. Within-split duplicate rows and conflicting duplicate labels
    remain errors.
    """
    tables = _read_archive(archive_path)
    table_a = _normalise_offers(tables["table_a"], "table A")
    table_b = _normalise_offers(tables["table_b"], "table B")
    train = _normalise_pairs(tables["train"], "train")
    validation = _normalise_pairs(tables["validation"], "validation")
    test = _normalise_pairs(tables["test"], "test")

    ids_a = set(table_a["offer_id"].astype(str))
    ids_b = set(table_b["offer_id"].astype(str))
    split_frames = {"train": train, "validation": validation, "test": test}
    split_pairs: dict[str, set[tuple[str, str]]] = {}
    pair_labels: dict[tuple[str, str], int] = {}
    for name, pairs in split_frames.items():
        if not set(pairs["left_id"].astype(str)).issubset(ids_a):
            raise ValueError(f"{name} contains left IDs absent from table A.")
        if not set(pairs["right_id"].astype(str)).issubset(ids_b):
            raise ValueError(f"{name} contains right IDs absent from table B.")
        if pairs.duplicated(["left_id", "right_id"]).any():
            raise ValueError(f"{name} contains duplicate pair rows within its split.")
        pair_set = set(
            zip(pairs["left_id"].astype(str), pairs["right_id"].astype(str), strict=True)
        )
        split_pairs[name] = pair_set
        for row in pairs.itertuples(index=False):
            pair = (str(row.left_id), str(row.right_id))
            previous = pair_labels.get(pair)
            if previous is not None and previous != int(row.label):
                raise ValueError(f"{name} contains a pair with a conflicting label across splits.")
            pair_labels[pair] = int(row.label)

    label_audit = {
        "table_a_table_b_numeric_offer_id_overlap_count": len(ids_a & ids_b),
        "table_a_table_b_numeric_offer_id_overlap_examples": sorted(ids_a & ids_b)[:20],
        "retrieval_relevance_ground_truth": "official split pair labels",
        "table_cluster_id_policy": (
            "Table A and Table B cluster_id values are table-local and are not compared "
            "across tables; pair-file labels are the benchmark relevance ground truth."
        ),
        "source_pair_labels_are_used_for_retrieval_fit": False,
        "source_pair_cluster_id_columns_are_used_for_retrieval_fit": False,
    }

    overlaps = {
        "train_validation": len(split_pairs["train"] & split_pairs["validation"]),
        "train_test": len(split_pairs["train"] & split_pairs["test"]),
        "validation_test": len(split_pairs["validation"] & split_pairs["test"]),
    }
    data = WDCBlockData(
        table_a=table_a,
        table_b=table_b,
        train=train,
        validation=validation,
        test=test,
        archive_path=archive_path,
        archive_sha256=_sha256(archive_path),
        dataset_size="small",
        development_size="small",
    )
    return data, overlaps, label_audit


def _namespace_offers(records: list[dict[str, Any]], table_prefix: str) -> list[dict[str, Any]]:
    """Keep the A/B identifier namespaces separate for joins and self-match filtering."""
    return [{**record, "offer_id": f"{table_prefix}:{record['offer_id']}"} for record in records]


def _labelled_pairs(
    frame: pd.DataFrame,
    query_ids: set[str],
) -> list[tuple[str, str, int]]:
    """Namespace explicit source pair labels for the selected left-query population."""
    selected = frame[frame["left_id"].astype(str).isin(query_ids)]
    return [
        (f"A:{row.left_id}", f"B:{row.right_id}", int(row.label))
        for row in selected.itertuples(index=False)
    ]


def _render_report(results: dict[str, Any]) -> str:
    dataset = results["dataset"]
    lines = [
        "# WDC Block small — lexical blocking benchmark",
        "",
        f"- Archive: `{dataset['archive_name']}`",
        f"- Archive SHA-256: `{dataset['archive_sha256']}`",
        f"- Source URL: {dataset['source_manifest'].get('source_url', 'unavailable')}",
        f"- Git commit: `{dataset['git_commit_sha'] or 'unavailable'}`",
        f"- GitHub Actions run: `{dataset['github_actions_run_id'] or 'unavailable'}`",
        f"- Validation target: {dataset['validation_target_pair_completeness']:.4f}",
        f"- Table A / Table B: {dataset['table_a_records']:,} / "
        f"{dataset['table_b_records']:,} offers",
        (
            "- Pair rows (train / validation / test): "
            f"{dataset['train_pairs']:,} / {dataset['validation_pairs']:,} / "
            f"{dataset['test_pairs']:,}"
        ),
        f"- Validation / test query IDs: {dataset['validation_query_ids']:,} / "
        f"{dataset['test_query_ids']:,}",
        "",
        "## Archive member audit",
        "",
        "| Member | Rows | CRC32 | Columns | Labels (0 / 1) |",
        "|---|---:|---|---:|---:|",
    ]
    member_audit = dataset["archive_member_audit"]["members"]
    for kind in ("table_a", "table_b", "train", "validation", "test"):
        member = member_audit[kind]
        labels = member["label_counts"]
        label_text = f"{labels.get('0', 0):,} / {labels.get('1', 0):,}" if labels else "—"
        lines.append(
            f"| {member['member_name']} | {member['row_count']:,} | "
            f"{member['crc32']} | {len(member['columns'])} | {label_text} |"
        )
        dtypes = ", ".join(f"{name}={dtype}" for name, dtype in member["dtypes"].items())
        lines.append(f"  - columns/dtypes: {dtypes}")
    raw_counts = dataset["source_split_label_counts"]
    selected_counts = dataset["selected_query_split_label_counts"]
    lines.extend(
        [
            "",
            "### Split label populations",
            "",
            "| Split | Pair rows | Positive | Negative | Distinct A queries | Distinct B offers |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for split in ("train", "validation", "test"):
        count = raw_counts[split]
        lines.append(
            f"| {split} source | {count['pair_rows']:,} | {count['positive_pairs']:,} | "
            f"{count['negative_pairs']:,} | {count['distinct_query_offers']:,} | "
            f"{count['distinct_catalogue_offers']:,} |"
        )
    for split in ("validation", "test"):
        count = selected_counts[split]
        lines.append(
            f"| {split} evaluated query population | {count['pair_rows']:,} | "
            f"{count['positive_pairs']:,} | {count['negative_pairs']:,} | "
            f"{count['distinct_query_offers']:,} | {count['distinct_catalogue_offers']:,} |"
        )
    lines.extend(
        [
            "",
            "All CSV members passed the ZIP CRC check. Full member SHA-256, byte size, "
            "column names, inferred dtypes and null counts are recorded in the JSON "
            "results and provenance manifest.",
            "",
        ]
    )
    lines.extend(
        [
            "",
            "## Results at the validation-selected depth",
            "",
            "| Method | K | Validation pair completeness | Target met | "
            "Test recall@K | Mean query recall@K | MRR@K | Labelled precision@K | "
            "Label coverage@K | Reduction ratio@K | Test candidates | Build s | "
            "Test query s | Mean query ms | Index bytes | Process RSS MiB |",
            "|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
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
                    f"{test['candidate_precision_labelled_at_k']:.4f}",
                    f"{test['labelled_candidate_coverage_at_k']:.4f}",
                    f"{test['reduction_ratio_at_k']:.4f}",
                    f"{test['candidates_returned']:,}",
                    f"{item['index_build_seconds']:.6f}",
                    f"{item['test_query_seconds']:.6f}",
                    f"{item['mean_test_query_seconds'] * 1000:.3f}",
                    f"{item['index_memory_bytes']:,}",
                    f"{item['process_rss_bytes_after_search'] / (1024**2):.1f}",
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Test metrics by cut-off",
            "",
            "| Method | K | Recall@K / pair completeness | Mean query recall@K | "
            "MRR@K | Labelled precision@K | Label coverage@K | Reduction ratio@K | "
            "Candidates returned |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, item in results["methods"].items():
        for k, metric in item["test_metrics"]["by_k"].items():
            lines.append(
                f"| {name} | {k} | {metric['recall_at_k']:.4f} | "
                f"{metric['mean_query_recall_at_k']:.4f} | "
                f"{metric['mrr_at_k']:.4f} | "
                f"{metric['candidate_precision_labelled_at_k']:.4f} | "
                f"{metric['labelled_candidate_coverage_at_k']:.4f} | "
                f"{metric['reduction_ratio_at_k']:.4f} | "
                f"{metric['candidates_returned']:,} |"
            )

    lines.extend(["", "## Protocol and interpretation", ""])
    lines.extend(f"- {note}" for note in results["notes"])
    lines.extend(
        [
            "- All retrieval indexes are fitted only on Table B offer records. The pairwise "
            "train split is loaded and integrity-checked, but these four candidate generators "
            "are unsupervised and do not fit on pair labels.",
            "- The explicit pair labels in the matching validation/test split define "
            "relevance. Numeric offer IDs are namespaced as A:/B: only for joins and "
            "self-match filtering; neither IDs nor labels enter retrieval text.",
            "- Candidate precision is calculated only over retrieved pairs that have an "
            "explicit split label. Unlabelled retrieved pairs are unknown, not negatives; "
            "label coverage is reported as labelled retrieved pairs / all retrieved pairs.",
            "- Table A and Table B cluster_id values are table-local and are not compared "
            "across tables. Explicit pair-file labels are the benchmark relevance ground truth.",
            "- Validation chooses the smallest K from 1–50 meeting the 99.5% pair-completeness "
            "target; if none meets it, K=50 is reported with the target marked unmet.",
            "- Test candidate lists are retrieved once per method at the largest reported test "
            "cut-off, after K is selected on validation. No test result is used to select K.",
            "- Mean query recall is averaged over queries with at least one positive "
            "labelled pair. MRR includes every query in the selected split and gives zero "
            "to queries with no positive labelled pair.",
            f"- Validation query IDs / scored: {dataset['validation_query_ids']:,} / "
            f"{dataset['validation_queries_scored']:,}.",
            f"- Test query IDs / scored: {dataset['test_query_ids']:,} / "
            f"{dataset['test_queries_scored']:,}.",
            "",
            "## Source verification",
            "",
        ]
    )
    if dataset["source_verification"] == "official_download":
        lines.append(
            "The archive was downloaded by the repository loader from the configured "
            "WDC Block source URL. Its SHA-256 and retrieval manifest are recorded in "
            "the JSON outputs."
        )
    else:
        lines.append(
            "The archive was supplied as a local file. Its bytes were hashed and its "
            "ZIP/schema/split integrity checks were run, but the file's origin has not "
            "been independently verified by this run. Do not describe the results as "
            "official-source verified until the archive provenance is confirmed."
        )
    lines.append("")
    return "\n".join(lines)


def run(
    archive: str | None,
    output: str,
    force_download: bool = False,
    manifest_output: str | None = None,
    report_output: str | None = None,
    validation_target: float = VALIDATION_TARGET,
) -> dict:
    if not math.isfinite(validation_target) or not 0 <= validation_target <= 1:
        raise ValueError("validation_target must be finite and between 0 and 1.")
    if archive is None:
        archive_path, source_manifest = download_wdc_block(
            dataset_size="small", development_size="small", force=force_download
        )
        source_verification = "official_download"
        if archive_path.name != EXPECTED_ARCHIVE:
            raise ValueError(f"Official WDC Block archive must be named {EXPECTED_ARCHIVE!r}.")
        if source_manifest.get("source_url") != EXPECTED_SOURCE_URL:
            raise ValueError(
                "Official WDC Block archive source URL does not match the canonical source."
            )
    else:
        archive_path = Path(archive)
        source_manifest = {
            "source": "local_archive",
            "source_verification": "unverified_local_archive",
        }
        source_verification = "unverified_local_archive"

    archive_member_audit = _archive_member_audit(archive_path)
    data, split_pair_overlap_counts, pair_label_audit = _load_candidate_benchmark_data(archive_path)
    table_a = _namespace_offers(data.table_a.to_dict(orient="records"), "A")
    table_b = _namespace_offers(data.table_b.to_dict(orient="records"), "B")

    validation_ids = set(data.validation["left_id"].astype(str))
    test_ids = set(data.test["left_id"].astype(str))
    validation_ids, test_ids, overlap_query_count = _disjoint_query_ids(validation_ids, test_ids)
    validation_queries = [
        row for row in table_a if str(row["offer_id"]).removeprefix("A:") in validation_ids
    ]
    test_queries = [row for row in table_a if str(row["offer_id"]).removeprefix("A:") in test_ids]
    validation_labelled_pairs = _labelled_pairs(data.validation, validation_ids)
    test_labelled_pairs = _labelled_pairs(data.test, test_ids)
    source_split_label_counts = {
        "train": _split_label_counts(data.train),
        "validation": _split_label_counts(data.validation),
        "test": _split_label_counts(data.test),
    }
    selected_query_split_label_counts = {
        "validation": _selected_split_counts(data.validation, validation_ids),
        "test": _selected_split_counts(data.test, test_ids),
    }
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
            "validation_test_query_overlap_before_partition": overlap_query_count,
            "cross_split_pair_overlap_counts": split_pair_overlap_counts,
            "pair_label_cluster_id_audit": pair_label_audit,
            "overlapping_query_assignment_policy": "sha256_sorted_alternation",
            "source_manifest": source_manifest,
            "archive_member_audit": archive_member_audit,
            "source_split_label_counts": source_split_label_counts,
            "selected_query_split_label_counts": selected_query_split_label_counts,
            "validation_target_pair_completeness": validation_target,
            "git_commit_sha": os.environ.get("GITHUB_SHA"),
            "github_actions_run_id": os.environ.get("GITHUB_RUN_ID"),
            "github_actions_run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
        },
        "methods": {},
        "notes": [
            "Each candidate generator is fitted on Table B only; the labelled pairwise train "
            "split is loaded and validated but is not used by these unsupervised retrieval "
            "methods.",
            "Retrieval depth is selected on validation data only using the configured 99.5% "
            "pair-completeness target.",
            "The smallest validation K meeting the target is selected; K=50 is used and "
            "explicitly marked as target-unmet when the target is not reached.",
            "For test reporting, each method retrieves once at max(20, selected K) after "
            "validation selection; metrics at all reported cut-offs are computed from that "
            "single ranked result set.",
            "Test data is evaluated once after validation selection and is not used for "
            "parameter, method, or depth selection.",
            "Exact pair rows reused across source pair splits are audited and counted. "
            "Pair endpoints are checked against source table IDs; pair labels define "
            "relevance and never enter retrieval features.",
            "Any left-side query IDs reused across the source validation and test pair "
            "files are assigned to exactly one query population using deterministic "
            "SHA-256 ordering and alternating assignment; no pair labels are consulted.",
            "Offer IDs are namespaced by table only for joins and self-match filtering; IDs "
            "and labels are never retrieval features. Explicit source pair labels define "
            "validation and test relevance. Table A and Table B cluster_id values are "
            "table-local and are not compared across tables.",
            "The local-archive route validates ZIP/schema/split integrity but does not "
            "independently verify the archive's origin.",
            "Dense retrieval is exposed through a separate embedding interface and is not "
            "included in this lexical-blocker benchmark.",
        ],
    }

    for name, index in methods.items():
        build_start = time.perf_counter()
        index.fit(table_b)
        build_seconds = time.perf_counter() - build_start

        validation_results = {
            str(query["offer_id"]): index.search(query, k=VALIDATION_MAX_K)
            for query in validation_queries
        }
        validation_metrics = evaluate_labeled_retrieval(
            validation_queries,
            table_b,
            validation_results,
            validation_labelled_pairs,
            k_values=tuple(range(1, VALIDATION_MAX_K + 1)),
        )

        selected_k = next(
            (
                k
                for k in range(1, VALIDATION_MAX_K + 1)
                if validation_metrics["by_k"][str(k)]["pair_completeness_at_k"] >= validation_target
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
            str(query["offer_id"]): index.search(query, k=max_test_k) for query in test_queries
        }
        test_seconds = time.perf_counter() - test_start
        test_metrics = evaluate_labeled_retrieval(
            test_queries,
            table_b,
            test_results,
            test_labelled_pairs,
            k_values=test_k_values,
        )
        process_rss, memory_measurement = _process_memory_bytes()

        results["methods"][name] = {
            "selected_k": selected_k,
            "validation_target_pair_completeness": validation_target,
            "validation_target_reached": target_reached,
            "validation_pair_completeness_at_selected_k": validation_completeness,
            "validation_queries_scored": validation_metrics["queries_scored"],
            "validation_metrics": {
                str(k): validation_metrics["by_k"][str(k)] for k in (1, 5, 10, 20, 50)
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
            "test_candidate_count_at_selected_k": test_metrics["by_k"][str(selected_k)][
                "candidates_returned"
            ],
            "test_labelled_candidate_coverage_at_selected_k": test_metrics["by_k"][str(selected_k)][
                "labelled_candidate_coverage_at_k"
            ],
        }

    # Preserve the query counts alongside method-level counts for a clear report.
    results["dataset"]["validation_queries_scored"] = min(
        item["validation_queries_scored"] for item in results["methods"].values()
    )
    results["dataset"]["test_queries_scored"] = min(
        item["test_queries_scored"] for item in results["methods"].values()
    )

    output_path = Path(output)
    report_path = Path(report_output) if report_output else output_path.with_suffix(".md")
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
        "source_file_sha256": _source_file_hashes(),
        "run": {
            "git_commit_sha": os.environ.get("GITHUB_SHA"),
            "github_actions_run_id": os.environ.get("GITHUB_RUN_ID"),
            "github_actions_run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
        },
        "dataset_size": "small",
        "development_size": "small",
        "source_verification": source_verification,
        "source_manifest": source_manifest,
        "archive": {
            "file_name": archive_path.name,
            "sha256": data.archive_sha256,
            "size_bytes": archive_path.stat().st_size,
        },
        "archive_member_audit": archive_member_audit,
        "source_split_label_counts": source_split_label_counts,
        "selected_query_split_label_counts": selected_query_split_label_counts,
        "protocol": {
            "retrieval_features": ["brand", "title", "description"],
            "excluded_retrieval_features": [
                "offer_id",
                "id",
                "product_entity_id",
                "cluster_id",
                "cluster_id_left",
                "cluster_id_right",
                "pair_label",
                "label",
                "pair_id",
                "ltable_id",
                "rtable_id",
                "price",
                "price_currency",
                "priceCurrency",
                "pricecurrency",
                "category",
                "product_type",
                "model_number",
                "specifications",
                "attributes",
                "source_fields",
                "split_metadata",
                "hard_negative_flag",
                "is_hard_negative",
                "hard_negative",
                "unseen_flag",
            ],
            "table_id_namespace": "A:/B: identifiers used only for joins and self-match filtering",
            "relevance_ground_truth": "explicit source pair labels, independently per split",
            "candidate_precision": "labelled retrieved pairs only; unlabelled pairs remain unknown",
            "cluster_id_comparison": (
                "not performed across A/B tables because their cluster IDs are table-local"
            ),
            "index_fit_corpus": "Table B",
            "validation_target_pair_completeness": validation_target,
            "validation_k_range": [1, VALIDATION_MAX_K],
            "test_cutoffs": list(
                sorted(
                    set(REPORT_K_VALUES).union(
                        int(item["selected_k"]) for item in results["methods"].values()
                    )
                )
            ),
            "test_retrieval_passes_per_method": 1,
            "test_used_for_selection": False,
            "validation_test_query_policy": "sha256_sorted_alternation_for_overlapping_left_ids",
            "overlapping_source_query_ids_partitioned": overlap_query_count,
            "cross_split_pair_overlap_counts": split_pair_overlap_counts,
            "pair_label_cluster_id_audit": pair_label_audit,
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
            "results_json_size_bytes": output_path.stat().st_size,
            "results_json_sha256": _sha256(output_path),
            "report_markdown": str(report_path),
            "report_markdown_size_bytes": report_path.stat().st_size,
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
    parser.add_argument(
        "--validation-target",
        type=float,
        default=VALIDATION_TARGET,
        help="Required validation pair-completeness target in [0, 1].",
    )
    args = parser.parse_args()
    result = run(
        args.archive,
        args.output,
        args.force_download,
        manifest_output=args.manifest,
        report_output=args.report,
        validation_target=args.validation_target,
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
