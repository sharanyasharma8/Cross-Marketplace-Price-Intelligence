"""Verify and aggregate the nine independent unseen-cell artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from product_resolution.classical.shards import aggregate_shards


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shard-root",
        type=Path,
        default=Path("cell-artifacts"),
        help="Directory containing one downloaded artifact directory per cell.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("reports/classical_unseen"),
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path("reports/CLASSICAL_UNSEEN_RESULTS.md"),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/classical_baselines.json"),
    )
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="Return non-zero unless all nine cells pass signature/provenance checks.",
    )
    args = parser.parse_args()
    model_config = json.loads(args.config.read_text(encoding="utf-8"))
    manifest = aggregate_shards(
        args.shard_root,
        args.output_root,
        model_config,
        report_path=args.report_path,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    if args.require_complete and manifest["status"] != "complete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
