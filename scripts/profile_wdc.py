"""Validate all official WDC splits and write a reproducible data-quality report."""

from __future__ import annotations

import argparse
import json
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

from product_resolution.download import archive_url, sha256_file
from product_resolution.loader import load_benchmark_split, load_multiclass, load_pairwise
from product_resolution.profile import (
    build_data_quality_report,
    profile_dataset,
    write_data_quality_report,
    write_profile,
)
from product_resolution.reproducibility import setup_logging
from product_resolution.schema import BenchmarkConfig, MulticlassExample, PairwiseExample
from product_resolution.validation import (
    raise_for_errors,
    validate_multiclass,
    validate_pairwise,
    validate_splits,
)


def _verify_archive(
    archive_path: Path, manifest_path: Path, dataset_name: str
) -> tuple[dict[str, Any], list[str]]:
    """Verify the local archive against its downloader provenance manifest."""

    errors: list[str] = []
    provenance: dict[str, Any] = {
        "path": str(archive_path),
        "manifest_path": str(manifest_path),
        "url": archive_url(dataset_name),
        "sha256": None,
        "size_bytes": None,
        "zip_crc_ok": False,
    }
    if not archive_path.is_file():
        errors.append(f"Archive does not exist: {archive_path}")
    else:
        provenance["sha256"] = sha256_file(archive_path)
        provenance["size_bytes"] = archive_path.stat().st_size
        try:
            with zipfile.ZipFile(archive_path) as archive:
                broken_member = archive.testzip()
            if broken_member is not None:
                errors.append(f"Archive CRC check failed for member: {broken_member}")
            else:
                provenance["zip_crc_ok"] = True
        except (OSError, zipfile.BadZipFile) as error:
            errors.append(f"Archive cannot be read as a valid ZIP: {error}")

    if not manifest_path.is_file():
        errors.append(f"Download manifest does not exist: {manifest_path}")
        return provenance, errors
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        errors.append(f"Download manifest is invalid: {error}")
        return provenance, errors

    archives = manifest.get("archives") if isinstance(manifest, dict) else None
    record = archives.get(dataset_name) if isinstance(archives, dict) else None
    if not isinstance(record, dict):
        errors.append(f"Download manifest has no provenance record for {dataset_name}")
        return provenance, errors

    provenance["retrieved_at"] = record.get("retrieved_at")
    try:
        retrieved_at = datetime.fromisoformat(record.get("retrieved_at"))
        valid_timestamp = retrieved_at.tzinfo is not None
    except (TypeError, ValueError):
        valid_timestamp = False
    if not valid_timestamp:
        errors.append("Download manifest has an invalid or timezone-naive retrieval timestamp")
    if record.get("integrity_check") != "zip_crc_and_local_sha256":
        errors.append("Download manifest is missing the expected local integrity marker")
    if record.get("url") != provenance["url"]:
        errors.append("Archive source URL does not match the official configured URL")
    if provenance["sha256"] is not None and record.get("sha256") != provenance["sha256"]:
        errors.append("Archive SHA-256 does not match download_manifest.json")
    if (
        provenance["size_bytes"] is not None
        and record.get("size_bytes") != provenance["size_bytes"]
    ):
        errors.append("Archive byte size does not match download_manifest.json")
    return provenance, errors


def _verify_partition_hashes(
    splits: dict[str, list[PairwiseExample] | list[MulticlassExample]],
) -> list[str]:
    """Recompute each distinct source partition hash after loading."""

    errors: list[str] = []
    checked: set[tuple[str, str | None]] = set()
    for split_name, rows in splits.items():
        for row in rows:
            source_file = row.metadata.source_file
            expected_hash = row.metadata.source_sha256
            key = (source_file, expected_hash)
            if key in checked:
                continue
            checked.add(key)
            if not expected_hash:
                errors.append(f"{split_name} source has no recorded SHA-256: {source_file}")
                continue
            path = Path(source_file)
            if not path.is_file():
                errors.append(f"{split_name} source partition is missing: {source_file}")
                continue
            try:
                actual_hash = sha256_file(path)
            except OSError as error:
                errors.append(
                    f"{split_name} source partition cannot be read: {source_file}: {error}"
                )
                continue
            if actual_hash != expected_hash:
                errors.append(f"{split_name} source partition hash changed: {source_file}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--input", type=Path, help="Profile one partition without cross-split checks"
    )
    source.add_argument(
        "--data-dir",
        type=Path,
        help="Root containing the extracted official archive directories",
    )
    parser.add_argument("--task", required=True, choices=("pairwise", "multiclass"))
    parser.add_argument("--corner-case-percent", required=True, type=int, choices=(20, 50, 80))
    parser.add_argument("--development-size", default="small", choices=("small", "medium", "large"))
    parser.add_argument("--evaluation", default="unseen", choices=("seen", "half-seen", "unseen"))
    parser.add_argument("--split", default="train", choices=("train", "validation", "test"))
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--download-manifest", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    setup_logging()
    config = BenchmarkConfig(
        args.task, args.corner_case_percent, args.development_size, args.evaluation
    )

    if args.input is not None:
        if args.task == "pairwise":
            rows = load_pairwise(args.input, config, args.split)
            raise_for_errors(validate_pairwise(rows))
        else:
            rows = load_multiclass(args.input, config, args.split)
            raise_for_errors(validate_multiclass(rows))
        json_path, markdown_path = write_profile(profile_dataset(rows), args.output_dir)
        print(f"Wrote {json_path} and {markdown_path}")
        return

    if args.data_dir is None:
        parser.error("Either --input or --data-dir is required.")

    splits: dict[str, list[PairwiseExample] | list[MulticlassExample]] = {}
    load_errors: list[str] = []
    for name in ("train", "validation", "test"):
        try:
            splits[name] = load_benchmark_split(args.data_dir, config, name)
        except Exception as error:
            splits[name] = []
            load_errors.append(
                f"{name} partition could not be loaded: {type(error).__name__}: {error}"
            )

    integrity_errors = load_errors + validate_splits(
        splits["train"], splits["validation"], splits["test"], args.evaluation
    )
    integrity_errors.extend(_verify_partition_hashes(splits))

    archive_dir = args.data_dir.parent if args.data_dir.name == "extracted" else args.data_dir
    archive_path = args.archive or archive_dir / f"{config.archive_name}.zip"
    manifest_path = args.download_manifest or archive_dir / "download_manifest.json"
    archive_provenance, archive_errors = _verify_archive(
        archive_path, manifest_path, config.archive_name
    )
    integrity_errors.extend(archive_errors)

    report = build_data_quality_report(splits, config, archive_provenance, integrity_errors)
    json_path, markdown_path = write_data_quality_report(report, args.output_dir)
    print(f"Wrote {json_path} and {markdown_path}")
    print(
        f"Integrity {'passed' if report['integrity_checks']['passed'] else 'failed'}; "
        f"{sum(len(rows) for rows in splits.values())} rows across three splits."
    )
    if integrity_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
