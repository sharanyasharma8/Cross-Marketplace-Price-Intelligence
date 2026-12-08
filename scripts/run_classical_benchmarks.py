"""Run the full WDC matrix or the approved nine-cell unseen-mode subset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import cast

from product_resolution.classical.provenance import verify_approved_unseen_provenance
from product_resolution.classical.runner import (
    SEEDS,
    run_benchmark_matrix,
    select_benchmark_configs,
)
from product_resolution.loader import load_benchmark_split
from product_resolution.schema import BenchmarkConfig, PairwiseExample, SplitName


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw/wdc-products/extracted"),
        help="Directory containing extracted 20pair, 50pair, and 80pair archives",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Result directory; defaults to reports/results or reports/results/classical_unseen",
    )
    parser.add_argument("--config", type=Path, default=Path("config/classical_baselines.json"))
    parser.add_argument(
        "--seeds",
        default=None,
        help="Comma-separated deterministic seeds; defaults to the configured seed list.",
    )
    parser.add_argument(
        "--evaluation-modes",
        nargs="+",
        choices=("unseen",),
        default=None,
        help="Run only the approved unseen subset (nine configurations); omit for all 27.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=None,
        help=(
            "Optional Markdown report path; unseen runs default to "
            "reports/CLASSICAL_UNSEEN_RESULTS.md."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly replace existing completed or unverified benchmark outputs.",
    )
    args = parser.parse_args()
    model_config = json.loads(args.config.read_text(encoding="utf-8"))
    seed_values = (
        args.seeds
        if args.seeds is not None
        else ",".join(map(str, model_config.get("seeds", SEEDS)))
    )
    try:
        seeds = tuple(int(value.strip()) for value in seed_values.split(",") if value.strip())
    except ValueError:
        parser.error("--seeds must be a comma-separated list of integers")
    if not seeds:
        parser.error("At least one random seed is required")
    if len(seeds) != len(set(seeds)) or any(seed < 0 for seed in seeds):
        parser.error("Seeds must be unique non-negative integers")

    evaluation_modes = tuple(args.evaluation_modes) if args.evaluation_modes else None
    if evaluation_modes is not None and seeds != SEEDS:
        parser.error("The approved unseen experiment must use exactly seeds 42, 123, 2026")
    configs = select_benchmark_configs(model_config, evaluation_modes)
    archive_provenance = (
        verify_approved_unseen_provenance(args.data_dir, configs)
        if evaluation_modes == ("unseen",)
        else None
    )

    output_root = args.output_root or (
        Path("reports/results/classical_unseen")
        if evaluation_modes is not None
        else Path("reports/results")
    )
    report_path = args.report_path or (
        Path("reports/CLASSICAL_UNSEEN_RESULTS.md")
        if evaluation_modes == ("unseen",)
        else None
    )

    def load_split(config: BenchmarkConfig, split: SplitName) -> list[PairwiseExample]:
        rows = load_benchmark_split(args.data_dir, config, split)
        if not all(isinstance(row, PairwiseExample) for row in rows):
            raise TypeError(f"Expected pairwise records for {config}, split={split}")
        return cast(list[PairwiseExample], rows)

    run_benchmark_matrix(
        load_split,
        output_root,
        seeds,
        model_config,
        overwrite=args.overwrite,
        evaluation_modes=evaluation_modes,
        archive_provenance=archive_provenance,
        report_path=report_path,
    )


if __name__ == "__main__":
    main()
