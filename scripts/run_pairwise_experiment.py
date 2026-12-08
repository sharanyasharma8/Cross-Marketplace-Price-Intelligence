"""Run one reproducible WDC Products pairwise scoring experiment."""

from __future__ import annotations

import argparse
import importlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from product_resolution.experiments.pairwise import run_pairwise_experiment
from product_resolution.loader import load_pairwise
from product_resolution.reproducibility import setup_logging
from product_resolution.schema import BenchmarkConfig
from product_resolution.validation import raise_for_errors, validate_splits


def _load_callable(specification: str) -> Callable[..., Any]:
    module_name, separator, function_name = specification.partition(":")
    if not separator:
        raise ValueError("Scorer factory must use package.module:function syntax.")
    module = importlib.import_module(module_name)
    factory = getattr(module, function_name)
    if not callable(factory):
        raise TypeError(f"{specification} is not callable.")
    return factory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--scorer-factory", required=True)
    parser.add_argument("--corner-case-percent", type=int, choices=(20, 50, 80), default=80)
    parser.add_argument("--development-size", choices=("small", "medium", "large"), default="small")
    parser.add_argument("--evaluation", choices=("seen", "half-seen", "unseen"), default="seen")
    parser.add_argument("--calibration", choices=("temperature", "isotonic"), default="temperature")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts/models/pairwise"))
    parser.add_argument(
        "--output", type=Path, default=Path("reports/metrics/pairwise_resolution.json")
    )
    args = parser.parse_args()
    setup_logging()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    for split in ("train", "validation", "test"):
        if split not in manifest:
            parser.error(f"Manifest is missing the {split!r} file path.")
    config = BenchmarkConfig(
        task="pairwise",
        corner_case_percent=args.corner_case_percent,
        development_size=args.development_size,
        evaluation=args.evaluation,
    )
    train = load_pairwise(Path(manifest["train"]), config, split="train")
    validation = load_pairwise(Path(manifest["validation"]), config, split="validation")
    test = load_pairwise(Path(manifest["test"]), config, split="test")
    raise_for_errors(validate_splits(train, validation, test, args.evaluation))

    scorer_factory = _load_callable(args.scorer_factory)
    result = run_pairwise_experiment(
        train,
        validation,
        test,
        scorer_factory,
        artifact_dir=args.artifact_dir,
        output_path=args.output,
        seed=args.seed,
        calibration_method=args.calibration,
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "benchmark": result["benchmark"],
                "decision_policy": result["decision_policy"],
                "test_pairwise": result["test_pairwise"]["selective_metrics"],
                "clustering": result["clustering"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
