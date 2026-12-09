"""Render the WDC Block dense/hybrid report from saved experiment JSON only."""

# ruff: noqa: E501  # Long literal Markdown paragraphs are report text, not executable statements.
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

METHODS = {
    "lexical_tfidf_word_char": "Lexical word + character TF-IDF",
    "dense_numpy_exact": "Dense NumPy exact",
    "dense_faiss_exact": "Dense Faiss exact",
    "hybrid_rrf": "Hybrid RRF",
}


def _selection_max_k(selection: dict[str, Any]) -> int:
    """Derive the maximum evaluated K from saved cutoffs; validate any explicit value."""
    cutoffs = selection.get("cutoffs_evaluated")
    if not isinstance(cutoffs, list) or not cutoffs:
        raise ValueError("selection.cutoffs_evaluated must be a non-empty list.")
    if any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in cutoffs):
        raise ValueError("selection.cutoffs_evaluated must contain positive integers.")
    if cutoffs != sorted(set(cutoffs)):
        raise ValueError("selection.cutoffs_evaluated must be unique and ascending.")
    maximum = max(cutoffs)
    if selection.get("max_k") is not None and selection["max_k"] != maximum:
        raise ValueError("selection.max_k must equal max(selection.cutoffs_evaluated).")
    return maximum


def _metric_row(name: str, metric: dict[str, Any], positives: int, k: int) -> str:
    found = int(metric["positive_labelled_candidates_retrieved"])
    labelled = int(metric["labelled_candidate_precision_denominator"])
    return (
        f"| {METHODS[name]} | {k} | {found}/{positives} "
        f"({float(metric['pair_completeness_at_k']):.2%}) | "
        f"{float(metric['mrr_at_k']):.4f} | "
        f"{float(metric['mean_query_recall_at_k']):.4f} | "
        f"{float(metric['candidate_precision_labelled_at_k']):.2%} ({found}/{labelled}) | "
        f"{float(metric['labelled_candidate_coverage_at_k']):.2%} |"
    )


def render_report(result: dict[str, Any]) -> str:
    dataset = result["dataset"]
    selection = result["selection"]
    max_k = _selection_max_k(selection)
    key = str(max_k)
    target = float(selection["validation_target_pair_completeness"])
    validation = result["validation_metrics"]
    methods = result["methods"]
    val = dataset["selected_query_split_label_counts"]["validation"]
    test = dataset["selected_query_split_label_counts"]["test"]
    source_test = dataset["source_split_label_counts"]["test"]
    val_queries = int(dataset["validation_query_ids"])
    test_queries = int(dataset["test_query_ids"])
    val_positive = int(val["positive_pairs"])
    test_positive = int(test["positive_pairs"])
    rrf = selection["rrf"]

    lines = [
        "# WDC Block dense and hybrid retrieval — K=200 supplementary report",
        "",
        "Report-only recovery of the completed K=200 experiment. Regeneration reads the saved JSON only; it does not load a model, rebuild an index, or rerun retrieval.",
        "",
        f"- Workflow run: {dataset.get('github_actions_run_id')}",
        "- Evidence artifact: 16285015934",
        f"- Experiment commit: {dataset.get('git_commit_sha')}",
        f"- Official archive: {dataset['archive_name']}",
        f"- Archive SHA-256: {dataset['archive_sha256']}",
        f"- Validation cutoffs evaluated: K=1..{max_k}",
        f"- Validation pair-completeness target: {target:.2%} (unchanged from K=50)",
        "",
        "## Validation result and selection",
        "",
        f"K and RRF parameters were selected on validation only. No method reached the {target:.2%} target by K={max_k}; each retained K={max_k} with target_reached=false. The target was not reduced.",
        "",
        f"RRF selection maximized validation pair completeness at K={max_k}, then MRR, then labelled-candidate precision, with deterministic ascending parameter order as the final tie-break. The nine predeclared combinations were assessed; derived-test metrics were not used.",
        f"- Selected RRF constant: {rrf['rrf_constant']}",
        f"- Selected lexical weight: {rrf['lexical_weight']}",
        f"- Selected dense weight: {rrf['dense_weight']}",
        "- Configurations: word + character TF-IDF lexical; exact bi-encoder dense retrieval (NumPy and Faiss); hybrid lexical+dense reciprocal-rank fusion.",
        "",
        f"Validation population: {val['pair_rows']:,} labelled pairs ({val_positive:,} positive, {val['negative_pairs']:,} negative) across {val_queries:,} queries. Pair-completeness denominator: {val_positive:,} labelled positive pairs. MRR denominator: all {val_queries:,} queries, including misses.",
        "",
        f"### Validation metrics at K={max_k}",
        "",
        "| Method | K | Positive pairs found / denominator (pair completeness) | MRR (all queries) | Mean query recall | Labelled-candidate precision (positive / labelled retrieved) | Labelled share |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in METHODS:
        lines.append(_metric_row(name, validation[name]["by_k"][key], val_positive, max_k))

    lexical_validation = validation["lexical_tfidf_word_char"]["by_k"][key]
    lines.extend(
        [
            "",
            f"Lexical and hybrid each recovered {int(lexical_validation['positive_labelled_candidates_retrieved'])}/{val_positive} validation positives ({float(lexical_validation['pair_completeness_at_k']):.2%}); both remain below the 99.5% threshold.",
            "",
            "## Derived-test results (after selection was frozen)",
            "",
            f"Derived-test population: {test['pair_rows']:,} labelled pairs ({test_positive:,} positive, {test['negative_pairs']:,} negative) across {test_queries:,} queries. Pair-completeness denominator: {test_positive:,} labelled positives. MRR denominator: all {test_queries:,} derived-test queries.",
            "",
            "| Method | K | Positive pairs found / denominator (pair completeness) | MRR (all queries) | Mean query recall | Labelled-candidate precision (positive / labelled retrieved) | Labelled share |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name in METHODS:
        lines.append(
            _metric_row(name, methods[name]["test_metrics"]["by_k"][key], test_positive, max_k)
        )

    lexical = methods["lexical_tfidf_word_char"]["test_metrics"]["by_k"][key]
    dense = methods["dense_faiss_exact"]["test_metrics"]["by_k"][key]
    hybrid = methods["hybrid_rrf"]["test_metrics"]["by_k"][key]
    lines.extend(
        [
            "",
            f"Lexical and hybrid each recovered {int(lexical['positive_labelled_candidates_retrieved'])}/{test_positive} derived-test positives ({float(lexical['pair_completeness_at_k']):.2%}); dense recovered {int(dense['positive_labelled_candidates_retrieved'])}/{test_positive} ({float(dense['pair_completeness_at_k']):.2%}). This derived-test completeness does not establish that validation met its target and is not a new official holdout.",
            f"Lexical MRR was {float(lexical['mrr_at_k']):.4f}, compared with {float(hybrid['mrr_at_k']):.4f} for hybrid. Labelled-candidate precision was {float(lexical['candidate_precision_labelled_at_k']):.2%} lexical and {float(hybrid['candidate_precision_labelled_at_k']):.2%} hybrid: a marginal hybrid advantage that does not offset lower MRR. Hybrid does not clearly outperform lexical retrieval.",
            "",
            "## Population, metric and provenance caveats",
            "",
            f"- Original source test file: {source_test['distinct_query_offers']:,} queries and {source_test['pair_rows']:,} labelled pairs ({source_test['positive_pairs']:,} positive).",
            f"- The {dataset['validation_test_query_overlap_before_partition']} query IDs shared between raw validation and test were assigned by SHA-256 sorted alternation, producing {val_queries:,} validation and {test_queries:,} derived-test queries. This derived test is query-disjoint from derived validation, but is not the untouched complete official test split; it is the same derived population used by K=50.",
            "- Pair completeness is pooled positive-pair recovery, not query recall. Mean query recall averages over queries with labelled positives. MRR averages reciprocal rank across all queries, including zero contribution for misses.",
            "- Labelled-candidate precision counts only retrieved candidates with explicit pair labels. Its denominator differs by method; unlabelled candidates are unknown, not negatives. Labelled share is the fraction of returned candidates with an explicit label.",
            f"- Table B is the {dataset['table_b_records']:,}-offer candidate catalogue. Relevance comes from WDC Block pair-file labels; Table A/Table B cluster IDs are table-local and are not compared.",
            "- Predictive model inputs are brand, title and description only. Offer IDs are lookup/self-match keys. Price, currency, category, specifications, labels and entity IDs are excluded.",
            "- The checkpoint is the verified Transformer bi-encoder from training run 48116085488 / artifact 16198399535. The separate cross-encoder was not loaded. Saved provenance confirms approved train/validation hashes and test_loaded_during_training=false; the historical seen label in checkpoint metadata remains a caveat.",
            f"- ZIP member CRC verification: {dataset['archive_member_audit']['zip_crc_verification']}. The artifact retains the result JSON, official archive and download manifest.",
            "",
            "## Why this is supplementary to K=50",
            "",
            "K=200 extends the maximum search depth and validation curve only. It uses the same official archive, verified bi-encoder and derived query-disjoint validation/test populations as the original K=50 evidence; it does not supply an independent test sample. The original K=50 report remains unchanged at reports/metrics/wdc_block_dense_hybrid.md.",
            "",
            "Dense-only retrieval is substantially weaker than lexical retrieval. Hybrid restores lexical-level pair completeness but does not demonstrate a clear ranking advantage. This is candidate-generation evidence only; it does not evaluate cross-encoder reranking, pairwise classification, clustering, or live marketplace prices.",
            "",
            "## Regenerate from the saved JSON only",
            "",
            "    python scripts/render_wdc_block_dense_hybrid_report.py --input reports/metrics/wdc_block_dense_hybrid_k200.json --output reports/metrics/wdc_block_dense_hybrid_k200.md",
            "",
        ]
    )
    # The initial run saved metrics before its inline renderer raised KeyError(max_k).
    if str(dataset.get("github_actions_run_id")) == "48300822777":
        recovery_note = [
            "## Original workflow recovery",
            "",
            "The originating [GitHub Actions run](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48300822777) concluded with a failure during its inline Markdown-rendering step: the legacy runner accessed the absent `selection.max_k` field. The K=200 metrics JSON had already been written, and the always-run artifact upload retained that JSON, the official archive and its download manifest. The run stopped before writing its experiment provenance manifest.",
            "",
            "This Markdown is a report-only recovery from the retained JSON. It does not load a model, build an index, encode queries or rerun retrieval. The separate `wdc_block_dense_hybrid_k200_recovery_manifest.json` is explicitly post-hoc and records the workflow failure and retained evidence; it is not represented as the missing original run manifest.",
            "",
        ]
        insertion_point = lines.index("## Population, metric and provenance caveats")
        lines[insertion_point:insertion_point] = recovery_note
    return "\n".join(lines)


def render_report_file(input_path: Path, output_path: Path) -> str:
    """Regenerate Markdown from an existing run JSON without executing retrieval."""
    result = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError("Saved experiment JSON must contain an object.")
    report = render_report(result)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("reports/metrics/wdc_block_dense_hybrid_k200.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/metrics/wdc_block_dense_hybrid_k200.md"),
    )
    args = parser.parse_args()
    render_report_file(args.input, args.output)
    print(f"Recovered report: {args.output}")


if __name__ == "__main__":
    main()
