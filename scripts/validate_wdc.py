"""Validate train, validation, and test partitions for one WDC configuration."""

from __future__ import annotations

import argparse
from pathlib import Path

from product_resolution.loader import load_benchmark_split
from product_resolution.reproducibility import setup_logging
from product_resolution.schema import BenchmarkConfig
from product_resolution.validation import raise_for_errors, validate_splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/wdc-products/extracted"))
    parser.add_argument("--task", required=True, choices=("pairwise", "multiclass"))
    parser.add_argument("--corner-case-percent", required=True, type=int, choices=(20, 50, 80))
    parser.add_argument("--development-size", default="small", choices=("small", "medium", "large"))
    parser.add_argument("--evaluation", default="unseen", choices=("seen", "half-seen", "unseen"))
    args = parser.parse_args()
    setup_logging()
    config = BenchmarkConfig(
        args.task, args.corner_case_percent, args.development_size, args.evaluation
    )
    train = load_benchmark_split(args.data_dir, config, "train")
    validation = load_benchmark_split(args.data_dir, config, "validation")
    test = load_benchmark_split(args.data_dir, config, "test")
    raise_for_errors(validate_splits(train, validation, test, args.evaluation))
    print(
        f"Validated {config.archive_name}: "
        f"{len(train)} train, {len(validation)} validation, {len(test)} test records"
    )


if __name__ == "__main__":
    main()
