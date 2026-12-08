"""Download the official WDC Products benchmark archives."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from product_resolution.download import (
    DATASET_NAMES,
    download_all,
    download_archive,
    extract_archive,
)
from product_resolution.reproducibility import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(*DATASET_NAMES, "all"), default="all")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/wdc-products"))
    parser.add_argument("--no-extract", action="store_true")
    args = parser.parse_args()
    setup_logging()
    if args.dataset == "all":
        results = download_all(args.data_dir, extract=not args.no_extract)
        for name, paths in results.items():
            logging.info("%s: %s", name, paths)
        return
    archive = download_archive(args.dataset, args.data_dir)
    logging.info("Downloaded archive: %s", archive)
    if not args.no_extract:
        logging.info("Extracted files: %s", extract_archive(archive, args.data_dir / "extracted"))


if __name__ == "__main__":
    main()
