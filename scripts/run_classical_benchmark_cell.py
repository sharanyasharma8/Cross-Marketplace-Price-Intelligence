"""Run one source-integrity-approved WDC unseen configuration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import cast

from product_resolution.classical.provenance import verify_approved_unseen_provenance
from product_resolution.classical.runner import select_benchmark_configs
from product_resolution.classical.shards import run_benchmark_cell
from product_resolution.loader import load_benchmark_split
from product_resolution.schema import BenchmarkConfig, PairwiseExample, SplitName


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, help="One corner_size_unseen cell name")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw/wdc-products/extracted"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("reports/results/classical_unseen_shards"),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/classical_baselines.json"),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    model_config = json.loads(args.config.read_text(encoding="utf-8"))
    configs = select_benchmark_configs(model_config, ("unseen",))
    by_name = {
        f"{item.corner_case_percent}_{item.development_size}_{item.evaluation}": item
        for item in configs
    }
    if args.variant not in by_name:
        parser.error(
            f"--variant must be one of the nine approved unseen cells: {sorted(by_name)}"
        )

    config = by_name[args.variant]
    archive_evidence = verify_approved_unseen_provenance(args.data_dir, configs)

    def load_split(
        selected_config: BenchmarkConfig, split: SplitName
    ) -> list[PairwiseExample]:
        rows = load_benchmark_split(args.data_dir, selected_config, split)
        if not all(isinstance(row, PairwiseExample) for row in rows):
            raise TypeError(f"Expected pairwise records for {selected_config}, split={split}")
        return cast(list[PairwiseExample], rows)

    result = run_benchmark_cell(
        config,
        load_split,
        args.output_root,
        model_config,
        archive_evidence,
        overwrite=args.overwrite,
    )
    print(
        json.dumps(
            {
                "variant": args.variant,
                "status": result["status"],
                "run_signature": result["run_signature"],
                "seeds": result["seeds"],
                "models": sorted(result["models"]),
                "cell_manifest": str(args.output_root / args.variant / "cell_manifest.json"),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
