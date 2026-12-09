"""Download and safely extract official WDC Products benchmark archives."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import stat
import tempfile
import time
import unicodedata
import urllib.error
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path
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


def _validated_archive_member_name(filename: str) -> tuple[str, bool]:
    """Return a portable relative member name and reject unsafe path components."""

    if not filename or "\x00" in filename or "\\" in filename or filename.startswith("/"):
        raise ValueError(f"Unsafe path in archive: {filename!r}")

    is_directory = filename.endswith("/")
    raw_name = filename[:-1] if is_directory else filename
    if not raw_name:
        raise ValueError(f"Unsafe path in archive: {filename!r}")

    parts = raw_name.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"Unsafe path in archive: {filename!r}")

    reserved_devices = {"CON", "PRN", "AUX", "NUL"}
    invalid_windows_characters = set('<>:"|?*')
    for part in parts:
        if part.endswith((".", " ")) or any(
            ord(character) < 32 or character in invalid_windows_characters for character in part
        ):
            raise ValueError(f"Non-portable path in archive: {filename!r}")
        device_stem = part.split(".", maxsplit=1)[0].rstrip(" .").upper()
        if device_stem in reserved_devices or re.fullmatch(r"(?:COM|LPT)[1-9]", device_stem):
            raise ValueError(f"Reserved device name in archive: {filename!r}")

    return "/".join(parts), is_directory


def _validated_archive_members(
    archive: zipfile.ZipFile,
) -> list[tuple[zipfile.ZipInfo, str, bool]]:
    """Validate names, entry types and portable path collisions before reading members."""

    members: list[tuple[zipfile.ZipInfo, str, bool]] = []
    seen_names: dict[str, str] = {}
    path_kinds: dict[str, bool] = {}
    path_spellings: dict[str, str] = {}

    for info in archive.infolist():
        name, is_directory = _validated_archive_member_name(info.filename)
        if unicodedata.normalize("NFC", name).casefold() == ".extracted.json":
            raise ValueError("Archive member uses the reserved extraction marker name")

        unix_mode = (info.external_attr >> 16) & 0xFFFF
        file_type = stat.S_IFMT(unix_mode)
        if file_type not in {0, stat.S_IFREG, stat.S_IFDIR}:
            raise ValueError(f"Unsupported special file in archive: {info.filename!r}")
        if (is_directory and file_type == stat.S_IFREG) or (
            not is_directory and file_type == stat.S_IFDIR
        ):
            raise ValueError(f"Archive entry type disagrees with its name: {info.filename!r}")
        if info.flag_bits & 0x1:
            raise ValueError(f"Encrypted archive member is not supported: {info.filename!r}")

        portable_name = unicodedata.normalize("NFC", name).casefold()
        previous_member = seen_names.get(portable_name)
        if previous_member is not None:
            if previous_member == name:
                raise ValueError(f"Duplicate member in archive: {info.filename!r}")
            raise ValueError(f"Duplicate or colliding member in archive: {info.filename!r}")
        seen_names[portable_name] = name

        parts = name.split("/")
        for index in range(1, len(parts)):
            parent_name = "/".join(parts[:index])
            parent = unicodedata.normalize("NFC", parent_name).casefold()
            previous_spelling = path_spellings.get(parent)
            if previous_spelling is not None and previous_spelling != parent_name:
                raise ValueError(f"Portable path collision in archive: {info.filename!r}")
            path_spellings[parent] = parent_name
            if path_kinds.get(parent) is False:
                raise ValueError(f"File/directory path conflict in archive: {info.filename!r}")
            path_kinds[parent] = True

        previous_spelling = path_spellings.get(portable_name)
        if previous_spelling is not None and previous_spelling != name:
            raise ValueError(f"Portable path collision in archive: {info.filename!r}")
        path_spellings[portable_name] = name

        existing_kind = path_kinds.get(portable_name)
        if is_directory:
            if existing_kind is False:
                raise ValueError(f"File/directory path conflict in archive: {info.filename!r}")
            path_kinds[portable_name] = True
        else:
            if existing_kind is True:
                raise ValueError(f"File/directory path conflict in archive: {info.filename!r}")
            path_kinds[portable_name] = False

        members.append((info, name, is_directory))

    return members


def _expected_archive_directories(
    members: list[tuple[zipfile.ZipInfo, str, bool]],
) -> list[str]:
    """Return explicit and implicit directory names required by archive members."""

    directories = {name for _, name, is_directory in members if is_directory}
    for _, name, _ in members:
        parts = name.split("/")
        directories.update("/".join(parts[:index]) for index in range(1, len(parts)))
    return sorted(directories)


def _cached_extraction_matches(
    marker_path: Path,
    target_dir: Path,
    archive_sha256: str,
    expected_files: list[str],
    expected_directories: list[str],
) -> bool:
    """Check the marker, exact tree inventory and every cached file before reuse."""

    if target_dir.is_symlink() or marker_path.is_symlink() or not marker_path.is_file():
        return False

    try:
        with marker_path.open("r", encoding="utf-8") as file:
            state = json.load(
                file,
                object_pairs_hook=_unique_manifest_object,
                parse_constant=_reject_manifest_constant,
            )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return False

    required_keys = {
        "schema_version",
        "archive_sha256",
        "files",
        "directories",
        "file_sha256",
    }
    if (
        not isinstance(state, dict)
        or set(state) != required_keys
        or state.get("schema_version") != 2
        or state.get("archive_sha256") != archive_sha256
    ):
        return False

    names = state.get("files")
    directories = state.get("directories")
    hashes = state.get("file_sha256")
    if (
        not isinstance(names, list)
        or any(not isinstance(name, str) for name in names)
        or names != expected_files
        or not isinstance(directories, list)
        or any(not isinstance(name, str) for name in directories)
        or directories != expected_directories
        or not isinstance(hashes, dict)
        or set(hashes) != set(names)
    ):
        return False

    try:
        root = target_dir.resolve(strict=True)
        actual_files: set[str] = set()
        actual_directories: set[str] = set()
        for path in target_dir.rglob("*"):
            if path.is_symlink():
                return False
            relative_name = path.relative_to(target_dir).as_posix()
            if relative_name == ".extracted.json":
                continue
            if path.is_dir():
                actual_directories.add(relative_name)
            elif path.is_file():
                actual_files.add(relative_name)
            else:
                return False

        if actual_files != set(names) or actual_directories != set(directories):
            return False

        for name in names:
            normalized, is_directory = _validated_archive_member_name(name)
            expected_hash = hashes[name]
            if (
                is_directory
                or normalized != name
                or not isinstance(expected_hash, str)
                or re.fullmatch(r"[0-9a-f]{64}", expected_hash) is None
            ):
                return False

            candidate = target_dir
            for component in name.split("/"):
                candidate = candidate / component
                if candidate.is_symlink():
                    return False
            resolved = candidate.resolve(strict=True)
            if not resolved.is_relative_to(root) or not candidate.is_file():
                return False
            if sha256_file(candidate) != expected_hash:
                return False
    except (OSError, RuntimeError, ValueError):
        return False

    return True


def extract_archive(archive_path: Path, output_dir: Path) -> list[Path]:
    """Safely extract a ZIP and only reuse a complete, hash-verified cache.

    The marker is created atomically beside the extraction directory, never in
    the archive member namespace. Cache reuse requires an exact tree inventory
    and a SHA-256 digest for every extracted file.
    """

    digest = sha256_file(archive_path)
    target_dir = output_dir / archive_path.stem
    marker = target_dir / ".extracted.json"
    extraction_started = False
    temporary_marker: Path | None = None

    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = _validated_archive_members(archive)
            expected_files = [name for _, name, is_directory in members if not is_directory]
            expected_directories = _expected_archive_directories(members)

            if (
                not target_dir.is_symlink()
                and target_dir.is_dir()
                and not marker.is_symlink()
                and marker.is_file()
                and _cached_extraction_matches(
                    marker, target_dir, digest, expected_files, expected_directories
                )
            ):
                return [target_dir.joinpath(*name.split("/")) for name in expected_files]

            broken = archive.testzip()
            if broken:
                raise ValueError(f"Corrupt member {broken!r} in {archive_path}")

            output_dir.mkdir(parents=True, exist_ok=True)
            if target_dir.is_symlink() or (target_dir.exists() and not target_dir.is_dir()):
                target_dir.unlink()
            elif target_dir.exists():
                shutil.rmtree(target_dir)

            target_dir.mkdir(parents=True, exist_ok=True)
            extraction_started = True
            for info, name, is_directory in members:
                destination = target_dir.joinpath(*name.split("/"))
                if is_directory:
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as source, destination.open("wb") as output:
                    shutil.copyfileobj(source, output)

        file_hashes = {
            name: sha256_file(target_dir.joinpath(*name.split("/"))) for name in expected_files
        }
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{target_dir.name}.extracted-",
            suffix=".tmp",
            dir=output_dir,
        )
        temporary_marker = Path(temporary_name)
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(
                {
                    "schema_version": 2,
                    "archive_sha256": digest,
                    "files": expected_files,
                    "directories": expected_directories,
                    "file_sha256": file_hashes,
                },
                file,
                indent=2,
                sort_keys=True,
            )
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_marker, marker)
        temporary_marker = None
    except Exception:
        if extraction_started:
            if target_dir.is_symlink():
                target_dir.unlink(missing_ok=True)
            elif target_dir.exists():
                shutil.rmtree(target_dir, ignore_errors=True)
        raise
    finally:
        if temporary_marker is not None:
            temporary_marker.unlink(missing_ok=True)

    return [target_dir.joinpath(*name.split("/")) for name in expected_files]


def download_all(data_dir: Path, extract: bool = True) -> dict[str, list[Path] | Path]:
    """Download all supported archives and optionally extract each one."""

    result: dict[str, list[Path] | Path] = {}
    for name in DATASET_NAMES:
        archive = download_archive(name, data_dir)
        result[name] = extract_archive(archive, data_dir / "extracted") if extract else archive
    return result
