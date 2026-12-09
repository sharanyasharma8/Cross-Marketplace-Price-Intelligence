"""Download and safely extract official WDC Products benchmark archives."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

LOGGER = logging.getLogger(__name__)
BASE_URL = "https://data.dws.informatik.uni-mannheim.de/largescaleproductcorpus/data/wdc-products"
DATASET_NAMES = tuple(f"{percent}{task}" for percent in (20, 50, 80) for task in ("pair", "multi"))


def archive_url(dataset_name: str) -> str:
    """Return the official URL for a supported WDC archive."""

    if dataset_name not in DATASET_NAMES:
        raise ValueError(f"Unsupported dataset {dataset_name!r}; expected one of {DATASET_NAMES}")
    return f"{BASE_URL}/{dataset_name}.zip"


def sha256_file(path: Path) -> str:
    """Calculate a SHA-256 digest without reading the entire file into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _unique_manifest_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject duplicate JSON keys in the local provenance manifest."""

    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate manifest key: {key!r}")
        result[key] = value
    return result


def _reject_manifest_constant(value: str) -> None:
    """Reject non-standard NaN and Infinity values in the manifest."""

    raise ValueError(f"Non-standard manifest numeric constant: {value}")


def _manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"source": "WDC Products", "archives": {}}
    with path.open("r", encoding="utf-8") as file:
        value = json.load(
            file,
            object_pairs_hook=_unique_manifest_object,
            parse_constant=_reject_manifest_constant,
        )
    if not isinstance(value, dict) or not isinstance(value.get("archives"), dict):
        raise ValueError(f"Invalid dataset download manifest: {path}")
    return value


def _save_manifest(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2, sort_keys=True)
        file.write("\n")
    temporary.replace(path)


def _valid_zip(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as archive:
            return archive.testzip() is None
    except (OSError, zipfile.BadZipFile):
        return False


def download_archive(
    dataset_name: str, data_dir: Path, timeout: int = 60, retries: int = 3
) -> Path:
    """Download, validate and record provenance for one official archive.

    The WDC download page does not publish upstream checksums. The saved SHA-256
    records the exact downloaded bytes for local provenance and later verification.
    """

    url = archive_url(dataset_name)
    if retries < 1:
        raise ValueError("retries must be at least one")
    data_dir.mkdir(parents=True, exist_ok=True)
    destination = data_dir / f"{dataset_name}.zip"
    partial = data_dir / f"{dataset_name}.zip.part"
    manifest_path = data_dir / "download_manifest.json"
    manifest = _manifest(manifest_path)
    recorded_value = manifest["archives"].get(dataset_name, {})
    recorded = recorded_value if isinstance(recorded_value, dict) else {}

    if destination.exists() and _valid_zip(destination):
        digest = sha256_file(destination)
        size_bytes = destination.stat().st_size
        retrieved_at = recorded.get("retrieved_at")
        try:
            if not isinstance(retrieved_at, str):
                raise ValueError("Missing or invalid retrieval timestamp")
            timestamp = datetime.fromisoformat(retrieved_at)
            has_timezone = timestamp.tzinfo is not None
        except ValueError:
            has_timezone = False
        provenance_matches = (
            recorded.get("url") == url
            and recorded.get("sha256") == digest
            and recorded.get("size_bytes") == size_bytes
            and recorded.get("integrity_check") == "zip_crc_and_local_sha256"
            and has_timezone
        )
        if provenance_matches:
            return destination
        LOGGER.warning(
            "Existing %s archive has no matching download provenance; replacing it "
            "with a fresh download from the official source",
            dataset_name,
        )
        destination.unlink()

    if destination.exists():
        destination.unlink()

    last_error: Exception | None = None
    for attempt in range(retries):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": "cross-marketplace-price-intelligence/0.1"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                append = offset > 0 and getattr(response, "status", 200) == 206
                with partial.open("ab" if append else "wb") as file:
                    while chunk := response.read(1024 * 1024):
                        file.write(chunk)
                    file.flush()
                    os.fsync(file.fileno())
            if not _valid_zip(partial):
                raise ValueError(f"Downloaded file failed ZIP integrity validation: {url}")
            digest = sha256_file(partial)
            partial.replace(destination)
            manifest["archives"][dataset_name] = {
                "url": url,
                "retrieved_at": datetime.now(UTC).isoformat(),
                "sha256": digest,
                "size_bytes": destination.stat().st_size,
                "integrity_check": "zip_crc_and_local_sha256",
            }
            _save_manifest(manifest_path, manifest)
            LOGGER.info("Downloaded %s (%s bytes)", dataset_name, destination.stat().st_size)
            return destination
        except (OSError, urllib.error.URLError, ValueError, zipfile.BadZipFile) as error:
            last_error = error
            if isinstance(error, ValueError) or (
                isinstance(error, urllib.error.HTTPError) and error.code == 416
            ):
                partial.unlink(missing_ok=True)
            LOGGER.warning(
                "Download attempt %s/%s failed for %s: %s",
                attempt + 1,
                retries,
                url,
                error,
            )
            if attempt + 1 < retries:
                time.sleep(min(2**attempt, 10))
    if last_error is None:
        raise RuntimeError("Download did not start; retries must be positive")
    raise RuntimeError(f"Could not download {dataset_name} from {url}") from last_error


def extract_archive(archive_path: Path, output_dir: Path) -> list[Path]:
    """Extract an archive once, rejecting path traversal and checking CRC values."""

    digest = sha256_file(archive_path)
    target_dir = output_dir / archive_path.stem
    marker = target_dir / ".extracted.json"
    if marker.exists():
        try:
            with marker.open("r", encoding="utf-8") as file:
                state = json.load(file)
        except (OSError, json.JSONDecodeError):
            state = {}
        if state.get("archive_sha256") == digest:
            names = state.get("files", [])
            paths = [target_dir / name for name in names]
            hashes = state.get("file_sha256", {})
            files_match = all(
                path.is_file() and (name not in hashes or sha256_file(path) == hashes[name])
                for name, path in zip(names, paths, strict=True)
            )
            if files_match and len(paths) == len(names):
                return paths

    shutil.rmtree(target_dir, ignore_errors=True)
    target_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    try:
        with zipfile.ZipFile(archive_path) as archive:
            broken = archive.testzip()
            if broken:
                raise ValueError(f"Corrupt member {broken!r} in {archive_path}")
            seen_members: set[str] = set()
            for info in archive.infolist():
                member = PurePosixPath(info.filename)
                normalized_name = member.as_posix()
                if (
                    member.is_absolute()
                    or ".." in member.parts
                    or "\\" in info.filename
                    or (member.parts and member.parts[0].endswith(":"))
                ):
                    raise ValueError(f"Unsafe path in archive: {info.filename}")
                if normalized_name in seen_members:
                    raise ValueError(f"Duplicate member in archive: {info.filename}")
                seen_members.add(normalized_name)
                if normalized_name == ".extracted.json":
                    raise ValueError("Archive member uses the reserved extraction marker name")
                if info.is_dir():
                    continue
                destination = target_dir.joinpath(*member.parts)
                if not destination.resolve().is_relative_to(target_dir.resolve()):
                    raise ValueError(f"Unsafe path in archive: {info.filename}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as source, destination.open("wb") as output:
                    shutil.copyfileobj(source, output)
                extracted.append(info.filename)
        file_hashes = {name: sha256_file(target_dir / name) for name in extracted}
        with marker.open("w", encoding="utf-8") as file:
            json.dump(
                {
                    "archive_sha256": digest,
                    "files": extracted,
                    "file_sha256": file_hashes,
                },
                file,
                indent=2,
            )
            file.write("\n")
    except Exception:
        shutil.rmtree(target_dir, ignore_errors=True)
        raise
    return [target_dir / name for name in extracted]


def download_all(data_dir: Path, extract: bool = True) -> dict[str, list[Path] | Path]:
    """Download all supported archives and optionally extract each one."""

    result: dict[str, list[Path] | Path] = {}
    for name in DATASET_NAMES:
        archive = download_archive(name, data_dir)
        result[name] = extract_archive(archive, data_dir / "extracted") if extract else archive
    return result
