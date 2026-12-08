"""Validate and profile one official WDC benchmark partition."""

from __future__ import annotations

import argparse
from pathlib import Path

from product_resolution.loader import load_multiclass, load_pairwise
from product_resolution.profile import profile_dataset, write_profile
from product_resolution.reproducibility import setup_logging
from product_resolution.schema import BenchmarkConfig
from product_resolution.validation import (
    raise_for_errors,
    validate_multiclass,
    validate_pairwise,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--task", required=True, choices=("pairwise", "multiclass"))
    parser.add_argument("--corner-case-percent", required=True, type=int, choices=(20, 50, 80))
    parser.add_argument("--development-size", default="small", choices=("small", "medium", "large"))
    parser.add_argument("--evaluation", default="unseen", choices=("seen", "half-seen", "unseen"))
    parser.add_argument("--split", default="train", choices=("train", "validation", "test"))
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    setup_logging()
    config = BenchmarkConfig(
        args.task, args.corner_case_percent, args.development_size, args.evaluation
    )
    if args.task == "pairwise":
        rows = load_pairwise(args.input, config, args.split)
        raise_for_errors(validate_pairwise(rows))
    else:
        rows = load_multiclass(args.input, config, args.split)
        raise_for_errors(validate_multiclass(rows))
    json_path, markdown_path = write_profile(profile_dataset(rows), args.output_dir)
    print(f"Wrote {json_path} and {markdown_path}")


if __name__ == "__main__":
    main()
