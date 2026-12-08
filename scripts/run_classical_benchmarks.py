"""Run the full 27-configuration WDC pairwise classical baseline matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import cast

from product_resolution.classical.runner import SEEDS, run_benchmark_matrix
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
    parser.add_argument("--output-root", type=Path, default=Path("reports/results"))
    parser.add_argument("--config", type=Path, default=Path("config/classical_baselines.json"))
    parser.add_argument(
        "--seeds",
        default=None,
        help="Comma-separated deterministic seeds; defaults to the configured seed list.",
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

    def load_split(config: BenchmarkConfig, split: SplitName) -> list[PairwiseExample]:
        rows = load_benchmark_split(args.data_dir, config, split)
        if not all(isinstance(row, PairwiseExample) for row in rows):
            raise TypeError(f"Expected pairwise records for {config}, split={split}")
        return cast(list[PairwiseExample], rows)

    run_benchmark_matrix(
        load_split,
        args.output_root,
        seeds,
        model_config,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
