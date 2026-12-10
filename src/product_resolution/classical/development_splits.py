"""Selective extraction for development-only empirical experiments."""

from __future__ import annotations

import re
import shutil
import zipfile
from pathlib import Path, PurePosixPath

from product_resolution.download import _validated_archive_members
from product_resolution.schema import BenchmarkConfig


def extract_development_members(
    archive: Path,
    data_root: Path,
    config: BenchmarkConfig,
) -> Path:
    """Extract only the uniquely identified train and validation ZIP members.

    Only ZIP directory metadata is inspected to identify the two development files.
    The archive downloader validates CRC integrity, but this function does not
    extract or deserialize held-out test rows. The isolated target directory cannot
    reuse a stale extraction containing held-out data.
    """
    suffixes = (".json", ".jsonl", ".json.gz", ".jsonl.gz")
    corner_marker = {20: "20cc80", 50: "50cc50", 80: "80cc20"}[
        config.corner_case_percent
    ]
    size_marker = config.development_size
    selected: dict[str, list[tuple[zipfile.ZipInfo, str]]] = {
        "train": [],
        "validation": [],
    }
    with zipfile.ZipFile(archive) as source:
        for info, member_name, is_directory in _validated_archive_members(source):
            if is_directory or not member_name.endswith(suffixes):
                continue
            relative_name = member_name
            for suffix in suffixes:
                if relative_name.endswith(suffix):
                    relative_name = relative_name[: -len(suffix)]
                    break
            normalized = re.sub(r"[^a-z0-9]+", "", relative_name.lower())
            known_corners = ("20cc80", "50cc50", "80cc20")
            if any(marker in normalized for marker in known_corners):
                if corner_marker not in normalized:
                    continue
            if size_marker not in normalized:
                continue
            if "test" in normalized or "goldstandard" in normalized:
                continue
            if "train" in normalized:
                selected["train"].append((info, member_name))
            elif any(
                token in normalized for token in ("validation", "valid", "val", "dev")
            ):
                selected["validation"].append((info, member_name))

        for split, matches in selected.items():
            if len(matches) != 1:
                raise FileNotFoundError(
                    f"Expected exactly one {split} member in {archive}: "
                    f"{[item[1] for item in matches]}"
                )

        extraction_root = data_root / "identity-ablation-extracted"
        target_dir = extraction_root / config.archive_name
        if target_dir.is_symlink():
            raise ValueError(f"Refusing to extract through a symlink: {target_dir}")
        if target_dir.exists():
            shutil.rmtree(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        for split in ("train", "validation"):
            info, member_name = selected[split][0]
            destination = target_dir.joinpath(*PurePosixPath(member_name).parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source.open(info, "r") as input_stream, destination.open("wb") as output_stream:
                shutil.copyfileobj(input_stream, output_stream)

    return extraction_root
