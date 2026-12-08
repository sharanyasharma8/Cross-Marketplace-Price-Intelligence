"""Run the full 27-configuration WDC pairwise classical baseline matrix."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import Callable

from product_resolution.classical.runner import SEEDS, run_benchmark_matrix
from product_resolution.schema import BenchmarkConfig, PairwiseExample, SplitName


def _load_callable(specification: str) -> Callable[..., object]:
    module_name, separator, function_name = specification.partition(":")
    if not separator:
        raise ValueError("Loader must use the form package.module:function")
    module = importlib.import_module(module_name)
    function = getattr(module, function_name)
    if not callable(function):
        raise TypeError(f"{specification} is not callable")
    return function


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--loader", default="product_resolution.loader:load_pairwise")
    parser.add_argument("--output-root", type=Path, default=Path("reports/results"))
    parser.add_argument("--config", type=Path, default=Path("config/classical_baselines.json"))
    parser.add_argument("--seeds", default=None)
    args = parser.parse_args()
    model_config = json.loads(args.config.read_text(encoding="utf-8"))
    seed_values = (
        args.seeds
        if args.seeds is not None
        else ",".join(map(str, model_config.get("seeds", SEEDS)))
    )
    seeds = tuple(int(value) for value in seed_values.split(",") if value.strip())
    if not seeds:
        parser.error("At least one random seed is required")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    loader = _load_callable(args.loader)

    def load_split(config: BenchmarkConfig, split: SplitName) -> list[PairwiseExample]:
        key = f"{config.corner_case_percent}_{config.development_size}_{config.evaluation}"
        try:
            path = Path(manifest["pairwise"][key][split])
        except KeyError as exc:
            raise KeyError(f"Manifest is missing pairwise.{key}.{split}") from exc
        examples = loader(path, config, split=split)
        return list(examples)

    run_benchmark_matrix(load_split, args.output_root, seeds, model_config)


if __name__ == "__main__":
    main()
