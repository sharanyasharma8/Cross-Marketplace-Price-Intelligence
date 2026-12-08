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


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of a source partition."""

    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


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
        data = json.load(file)
        if not isinstance(data, list) or not all(isinstance(row, dict) for row in data):
            raise ValueError(f"Expected a JSON array of objects: {path}")
        return data
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(file, start=1):
        if line.strip():
            row = json.loads(line)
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


def _offer(row: dict[str, Any], suffix: str, path: Path, index: int) -> Offer:
    names = tuple(f"{name}{suffix}" for name in ("id", *OFFER_FIELDS))
    _required(row, names, path, index)
    offer_id = row[f"id{suffix}"]
    entity_id = row[f"cluster_id{suffix}"]
    if offer_id is None or entity_id is None:
        raise ValueError(f"Offer id and cluster_id cannot be null in {path}, row {index}")
    raw = {
        key[: -len(suffix)] if suffix else key: value
        for key, value in row.items()
        if not suffix or key.endswith(suffix)
    }
    return Offer(
        offer_id=str(offer_id),
        brand=_as_text(row[f"brand{suffix}"]),
        title=_as_text(row[f"title{suffix}"]),
        description=_as_text(row[f"description{suffix}"]),
        price=_as_text(row[f"price{suffix}"]),
        price_currency=_as_text(row[f"priceCurrency{suffix}"]),
        product_entity_id=str(entity_id),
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
        left = _offer(row, "_left", path, index)
        right = _offer(row, "_right", path, index)
        label = row["label"]
        if isinstance(label, bool) or str(label) not in {"0", "1"}:
            raise ValueError(f"Invalid pairwise label at {path}, row {index}: {label!r}")
        hard = row["is_hard_negative"]
        if not isinstance(hard, bool):
            raise ValueError(f"is_hard_negative must be boolean at {path}, row {index}")
        examples.append(
            PairwiseExample(str(row["pair_id"]), left, right, int(label), hard, metadata, dict(row))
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
        if not isinstance(row["unseen"], bool):
            raise ValueError(f"unseen must be boolean at {path}, row {index}")
        examples.append(
            MulticlassExample(offer, str(row["label"]), row["unseen"], metadata, dict(row))
        )
    return examples


def _normalized_name(value: str | Path) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def find_split_file(data_dir: Path, config: BenchmarkConfig, split: SplitName) -> Path:
    """Resolve one partition filename, refusing ambiguous and missing matches.

    The resolver accepts common train/training, val/validation/dev, and test names.
    Evaluation test variants must be distinguishable by seen/half-seen/unseen tokens.
    """

    root = data_dir / config.archive_name
    if not root.exists():
        root = data_dir
    suffixes = (".json", ".jsonl", ".json.gz", ".jsonl.gz")
    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.name.endswith(suffixes)
    )
    matches: list[Path] = []
    for path in files:
        name = _normalized_name(path.relative_to(root))
        if split == "train" and not any(token in name for token in ("train", "training")):
            continue
        if split == "validation" and not any(
            token in name for token in ("validation", "valid", "val", "dev")
        ):
            continue
        if split == "test" and "test" not in name:
            continue
        if split != "test" and config.development_size not in name:
            if any(size in name for size in ("small", "medium", "large")):
                continue
        if split == "test":
            half = "halfseen" in name or "50seen" in name
            unseen = "unseen" in name
            seen = "seen" in name and not half and not unseen
            expected = config.evaluation
            if expected == "half-seen" and not half:
                continue
            if expected == "unseen" and not unseen:
                continue
            if expected == "seen" and not seen and len(files) > 1:
                continue
        matches.append(path)
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one {split} file for {config}: {[str(p) for p in matches]}"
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
