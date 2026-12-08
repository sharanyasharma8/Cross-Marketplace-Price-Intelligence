"""Pinned archive and extracted-partition provenance for approved unseen WDC runs."""

from __future__ import annotations

import gzip
import hashlib
import json
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from product_resolution.download import archive_url
from product_resolution.loader import find_split_file
from product_resolution.schema import BenchmarkConfig, SplitName

APPROVED_ARCHIVES: dict[str, dict[str, Any]] = {
    "20pair": {
        "size_bytes": 20_500_888,
        "sha256": "7d23e706ed56d5e4ae53088251240725492a3b1e7425e3cee379c0edb1044d25",
    },
    "50pair": {
        "size_bytes": 22_112_083,
        "sha256": "57fca0c66bd1d7a09298dfb5df4ed6428251487517e9cfbce209aad99388359d",
    },
    "80pair": {
        "size_bytes": 21_985_075,
        "sha256": "b2044939cee5ea6f12148a2f3551508de3cb77660dfc91767c44daaf9d8a9c4a",
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _row_count(path: Path) -> int:
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return sum(1 for line in stream if line.strip())
    with path.open("r", encoding="utf-8") as stream:
        return sum(1 for line in stream if line.strip())


def _checked_retrieval_timestamp(value: Any, archive_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing retrieval timestamp for {archive_name}")
    try:
        timestamp = datetime.fromisoformat(value)
    except ValueError as error:
        raise ValueError(f"Invalid retrieval timestamp for {archive_name}") from error
    if timestamp.tzinfo is None:
        raise ValueError(f"Retrieval timestamp for {archive_name} must include a timezone")
    return value


def verify_approved_unseen_provenance(
    extracted_data_dir: Path,
    configs: list[BenchmarkConfig],
) -> dict[str, dict[str, Any]]:
    """Verify approved archives and all selected partitions before fitting."""
    expected_variants = {
        (corner, size, "unseen")
        for corner in (20, 50, 80)
        for size in ("small", "medium", "large")
    }
    actual_variants = {
        (config.corner_case_percent, config.development_size, config.evaluation)
        for config in configs
    }
    if len(configs) != 9 or actual_variants != expected_variants:
        raise ValueError(
            "Approved unseen provenance requires exactly the nine unseen pairwise "
            "configurations (20/50/80 × small/medium/large)"
        )
    if any(config.task != "pairwise" for config in configs):
        raise ValueError("Approved unseen provenance only supports pairwise configurations")

    data_root = extracted_data_dir.parent
    manifest_path = data_root / "download_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing WDC download manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    archives = manifest.get("archives")
    if not isinstance(archives, dict):
        raise ValueError("WDC download manifest must contain an archives object")

    verified_archives: dict[str, dict[str, Any]] = {}
    for archive_name, expected in APPROVED_ARCHIVES.items():
        archive_path = data_root / f"{archive_name}.zip"
        if not archive_path.is_file():
            raise FileNotFoundError(f"Missing approved WDC archive: {archive_path}")
        size_bytes = archive_path.stat().st_size
        digest = _sha256(archive_path)
        if size_bytes != expected["size_bytes"] or digest != expected["sha256"]:
            raise ValueError(
                f"Archive integrity mismatch for {archive_name}: "
                f"size={size_bytes}, sha256={digest}"
            )
        with zipfile.ZipFile(archive_path) as archive:
            broken_member = archive.testzip()
        if broken_member is not None:
            raise ValueError(f"ZIP CRC validation failed for {archive_name}: {broken_member}")

        record = archives.get(archive_name)
        if not isinstance(record, dict):
            raise ValueError(f"Missing download-manifest record for {archive_name}")
        expected_url = archive_url(archive_name)
        if (
            record.get("url") != expected_url
            or record.get("sha256") != digest
            or record.get("size_bytes") != size_bytes
            or record.get("integrity_check") != "zip_crc_and_local_sha256"
        ):
            raise ValueError(
                f"Download-manifest values do not match the approved {archive_name} archive"
            )
        retrieved_at = _checked_retrieval_timestamp(record.get("retrieved_at"), archive_name)

        marker = extracted_data_dir / archive_name / ".extracted.json"
        if not marker.is_file():
            raise FileNotFoundError(f"Missing extraction manifest: {marker}")
        extraction = json.loads(marker.read_text(encoding="utf-8"))
        if extraction.get("archive_sha256") != digest:
            raise ValueError(f"Extraction manifest for {archive_name} refers to another archive")
        extracted_files = extraction.get("file_sha256")
        if not isinstance(extracted_files, dict):
            raise ValueError(f"Extraction manifest lacks file hashes for {archive_name}")
        verified_archives[archive_name] = {
            "name": archive_name,
            "path": str(archive_path),
            "url": expected_url,
            "retrieved_at": retrieved_at,
            "size_bytes": size_bytes,
            "sha256": digest,
            "zip_crc": "passed",
            "download_manifest": str(manifest_path),
            "extraction_manifest": str(marker),
            "extracted_files": extracted_files,
        }

    provenance: dict[str, dict[str, Any]] = {}
    for config in configs:
        variant = f"{config.corner_case_percent}_{config.development_size}_{config.evaluation}"
        archive = verified_archives[config.archive_name]
        partitions: dict[str, dict[str, Any]] = {}
        for split in ("train", "validation", "test"):
            path = find_split_file(
                extracted_data_dir,
                config,
                cast(SplitName, split),
            )
            relative = path.relative_to(extracted_data_dir / config.archive_name).as_posix()
            digest = _sha256(path)
            if archive["extracted_files"].get(relative) != digest:
                raise ValueError(
                    f"Partition SHA-256 does not match extraction manifest: {path}"
                )
            partitions[split] = {
                "path": str(path),
                "archive_relative_path": relative,
                "rows": _row_count(path),
                "sha256": digest,
            }
        provenance[variant] = {
            "archive": {
                key: value for key, value in archive.items() if key != "extracted_files"
            },
            "partitions": partitions,
        }
    return provenance
