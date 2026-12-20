"""Load official WDC JSON records into the shared typed data contract."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from pathlib import Path
from typing import Any, TextIO

from product_resolution.schema import (
    BenchmarkConfig,
    BenchmarkSplitMetadata,
    MulticlassExample,
    Offer,
    PairwiseExample,
    SplitName,
)

OFFER_FIELDS = ("brand", "title", "description", "price", "priceCurrency", "cluster_id")
OPTIONAL_OFFER_METADATA_FIELDS = (
    "category",
    "category_name",
    "category_path",
    "product_type",
    "attributes",
    "specifications",
    "features",
    "product_attributes",
)


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of a source partition."""

    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject duplicate object keys instead of silently keeping the final value."""

    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    """Reject non-standard NaN and Infinity tokens accepted by Python's JSON parser."""

    raise ValueError(f"Non-standard JSON numeric constant: {value}")


def _read_rows(file: TextIO, path: Path) -> list[dict[str, Any]]:
    first = ""
    while not first:
        char = file.read(1)
        if not char:
            return []
        if not char.isspace():
            first = char
    file.seek(0)
    if first == "[":
        data = json.load(
            file, object_pairs_hook=_unique_json_object, parse_constant=_reject_json_constant
        )
        if not isinstance(data, list) or not all(isinstance(row, dict) for row in data):
            raise ValueError(f"Expected a JSON array of objects: {path}")
        return data
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(file, start=1):
        if line.strip():
            row = json.loads(
                line, object_pairs_hook=_unique_json_object, parse_constant=_reject_json_constant
            )
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object at {path}:{number}")
            rows.append(row)
    return rows


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSON Lines, gzip JSON Lines, or a JSON array."""

    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as file:
            return _read_rows(file, path)
    with path.open("r", encoding="utf-8") as file:
        return _read_rows(file, path)


def _required(row: dict[str, Any], fields: tuple[str, ...], path: Path, index: int) -> None:
    missing = [name for name in fields if name not in row]
    if missing:
        raise ValueError(f"Missing required fields in {path}, row {index}: {missing}")


def _as_text(value: Any) -> str | None:
    return None if value is None else str(value)


def _as_identifier(value: Any, name: str, path: Path, index: int) -> str:
    """Preserve string/integer identifiers while rejecting null, blank and boolean IDs."""

    if isinstance(value, bool) or not isinstance(value, (str, int)) or not str(value).strip():
        raise ValueError(f"{name} must be a non-empty string or integer in {path}, row {index}")
    return str(value)


def _offer(row: dict[str, Any], suffix: str, path: Path, index: int) -> Offer:
    names = tuple(f"{name}{suffix}" for name in ("id", *OFFER_FIELDS))
    _required(row, names, path, index)
    offer_id = _as_identifier(row[f"id{suffix}"], f"id{suffix}", path, index)
    entity_id = _as_identifier(row[f"cluster_id{suffix}"], f"cluster_id{suffix}", path, index)
    offer_keys = (f"id{suffix}", *(f"{name}{suffix}" for name in OFFER_FIELDS))
    optional_keys = tuple(
        f"{name}{suffix}"
        for name in OPTIONAL_OFFER_METADATA_FIELDS
        if f"{name}{suffix}" in row
    )
    raw = {
        key[: -len(suffix)] if suffix else key: row[key]
        for key in (*offer_keys, *optional_keys)
    }
    return Offer(
        offer_id=offer_id,
        brand=_as_text(row[f"brand{suffix}"]),
        title=_as_text(row[f"title{suffix}"]),
        description=_as_text(row[f"description{suffix}"]),
        price=_as_text(row[f"price{suffix}"]),
        price_currency=_as_text(row[f"priceCurrency{suffix}"]),
        product_entity_id=entity_id,
        source_fields=raw,
    )


def load_pairwise(path: Path, config: BenchmarkConfig, split: SplitName) -> list[PairwiseExample]:
    """Load one pairwise partition without changing the source rows or order."""

    if config.task != "pairwise":
        raise ValueError("load_pairwise requires a pairwise BenchmarkConfig")
    rows = read_jsonl(path)
    metadata = BenchmarkSplitMetadata(config, split, str(path), file_sha256(path))
    examples: list[PairwiseExample] = []
    for index, row in enumerate(rows, start=1):
        _required(row, ("pair_id", "label", "is_hard_negative"), path, index)
        pair_id = _as_identifier(row["pair_id"], "pair_id", path, index)
        left = _offer(row, "_left", path, index)
        right = _offer(row, "_right", path, index)
        label = row["label"]
        if isinstance(label, bool) or str(label) not in {"0", "1"}:
            raise ValueError(f"Invalid pairwise label at {path}, row {index}: {label!r}")
        hard = row["is_hard_negative"]
        if not isinstance(hard, bool):
            raise ValueError(f"is_hard_negative must be boolean at {path}, row {index}")
        examples.append(
            PairwiseExample(pair_id, left, right, int(label), hard, metadata, dict(row))
        )
    return examples


def load_multiclass(
    path: Path, config: BenchmarkConfig, split: SplitName
) -> list[MulticlassExample]:
    """Load one multiclass partition without changing the official partition."""

    if config.task != "multiclass":
        raise ValueError("load_multiclass requires a multiclass BenchmarkConfig")
    rows = read_jsonl(path)
    metadata = BenchmarkSplitMetadata(config, split, str(path), file_sha256(path))
    examples: list[MulticlassExample] = []
    for index, row in enumerate(rows, start=1):
        _required(row, ("label", "unseen"), path, index)
        offer = _offer(row, "", path, index)
        if row["label"] is None:
            raise ValueError(f"Multiclass label cannot be null at {path}, row {index}")
        if str(row["label"]) != offer.product_entity_id:
            raise ValueError(f"Multiclass label does not match cluster_id at {path}, row {index}")
        if not isinstance(row["unseen"], bool):
            raise ValueError(f"unseen must be boolean at {path}, row {index}")
        examples.append(
            MulticlassExample(offer, str(row["label"]), row["unseen"], metadata, dict(row))
        )
    return examples


def _normalized_name(value: str | Path) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def find_split_file(data_dir: Path, config: BenchmarkConfig, split: SplitName) -> Path:
    """Resolve official WDC partitions, refusing missing or ambiguous files.

    Training and validation use a development-size suffix. Test members use
    the gold-standard (gs) suffix and rnd000un/rnd050un/rnd100un evaluation tags.
    """

    root = data_dir / config.archive_name
    if not root.exists():
        root = data_dir
    suffixes = (".json", ".jsonl", ".json.gz", ".jsonl.gz")
    files = sorted(
        path for path in root.rglob("*") if path.is_file() and path.name.endswith(suffixes)
    )
    corner_marker = {20: "20cc80", 50: "50cc50", 80: "80cc20"}[config.corner_case_percent]
    evaluation_marker = {
        "seen": "rnd000un",
        "half-seen": "rnd050un",
        "unseen": "rnd100un",
    }[config.evaluation]
    matches: list[Path] = []
    for path in files:
        relative_name = str(path.relative_to(root))
        for suffix in suffixes:
            if relative_name.endswith(suffix):
                relative_name = relative_name[: -len(suffix)]
                break
        name = _normalized_name(relative_name)
        if any(marker in name for marker in ("20cc80", "50cc50", "80cc20")):
            if corner_marker not in name:
                continue
        if split == "train" and "train" not in name:
            continue
        if split == "validation" and not any(
            token in name for token in ("validation", "valid", "val", "dev")
        ):
            continue
        if split == "test" and not (
            "test" in name or "goldstandard" in name or name.endswith("gs")
        ):
            continue
        if split != "test" and config.development_size not in name:
            if any(size in name for size in ("small", "medium", "large")):
                continue
        if split == "test":
            markers = ("rnd000un", "rnd050un", "rnd100un")
            found_marker = next((marker for marker in markers if marker in name), None)
            if found_marker is not None:
                if found_marker != evaluation_marker:
                    continue
            else:
                half = "halfseen" in name or "50seen" in name
                unseen = "unseen" in name
                seen = "seen" in name and not half and not unseen
                if config.evaluation == "half-seen" and not half:
                    continue
                if config.evaluation == "unseen" and not unseen:
                    continue
                if config.evaluation == "seen" and not seen and len(files) > 1:
                    continue
        matches.append(path)
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one {split} file for {config}: {[str(path) for path in matches]}"
        )
    return matches[0]


def load_benchmark_split(
    data_dir: Path, config: BenchmarkConfig, split: SplitName
) -> list[PairwiseExample] | list[MulticlassExample]:
    """Resolve and load one official partition from the extracted archive."""

    path = find_split_file(data_dir, config, split)
    if config.task == "pairwise":
        return load_pairwise(path, config, split)
    return load_multiclass(path, config, split)
