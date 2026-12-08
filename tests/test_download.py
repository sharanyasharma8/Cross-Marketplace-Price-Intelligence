from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from product_resolution.download import (
    DATASET_NAMES,
    archive_url,
    extract_archive,
    sha256_file,
)


def test_all_six_official_archive_names_are_supported() -> None:
    assert DATASET_NAMES == (
        "20pair", "20multi", "50pair", "50multi", "80pair", "80multi"
    )


@pytest.mark.parametrize("name", DATASET_NAMES)
def test_archive_url_uses_official_host(name: str) -> None:
    assert archive_url(name) == (
        "https://data.dws.informatik.uni-mannheim.de/largescaleproductcorpus/"
        f"data/wdc-products/{name}.zip"
    )


def test_unknown_archive_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported dataset"):
        archive_url("90pair")


def test_sha256_is_stable(tmp_path: Path) -> None:
    file = tmp_path / "tiny.bin"
    file.write_bytes(b"benchmark")
    assert sha256_file(file) == sha256_file(file)
    assert len(sha256_file(file)) == 64


def test_extract_archive_is_idempotent(tmp_path: Path) -> None:
    archive_path = tmp_path / "20pair.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("train.jsonl", '{"label": 1}\n')
    first = extract_archive(archive_path, tmp_path / "extract")
    second = extract_archive(archive_path, tmp_path / "extract")
    assert first == second
    assert first[0].read_text(encoding="utf-8") == '{"label": 1}\n'


def test_extract_archive_rejects_path_traversal(tmp_path: Path) -> None:
    archive_path = tmp_path / "20pair.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("../escape.txt", "unsafe")
    with pytest.raises(ValueError, match="Unsafe path"):
        extract_archive(archive_path, tmp_path / "extract")
    assert not (tmp_path / "escape.txt").exists()


def test_invalid_zip_is_not_extracted(tmp_path: Path) -> None:
    archive_path = tmp_path / "80multi.zip"
    archive_path.write_text("not a zip", encoding="utf-8")
    with pytest.raises(zipfile.BadZipFile):
        extract_archive(archive_path, tmp_path / "extract")
