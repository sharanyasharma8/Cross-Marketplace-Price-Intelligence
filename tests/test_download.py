from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

from product_resolution import download
from product_resolution.download import (
    DATASET_NAMES,
    archive_url,
    download_archive,
    extract_archive,
    sha256_file,
)


def test_all_six_official_archive_names_are_supported() -> None:
    assert DATASET_NAMES == ("20pair", "20multi", "50pair", "50multi", "80pair", "80multi")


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



class _Response(io.BytesIO):
    def __init__(self, data: bytes, status: int = 200) -> None:
        super().__init__(data)
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


class _InterruptedResponse:
    status = 200

    def __init__(self, first_chunk: bytes) -> None:
        self.first_chunk = first_chunk
        self.sent_chunk = False

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self, _size: int = -1) -> bytes:
        if not self.sent_chunk:
            self.sent_chunk = True
            return self.first_chunk
        raise ConnectionResetError("connection interrupted")


def _zip_bytes() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("train_small.json.gz", b"fixture")
    return buffer.getvalue()


def test_download_resumes_interrupted_partial_file(tmp_path: Path, monkeypatch) -> None:
    payload = _zip_bytes()
    first_chunk = payload[:30]
    ranges: list[str | None] = []

    def fake_urlopen(request, timeout):
        ranges.append(request.get_header("Range"))
        if len(ranges) == 1:
            return _InterruptedResponse(first_chunk)
        return _Response(payload[len(first_chunk):], status=206)

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(download.time, "sleep", lambda _seconds: None)

    result = download_archive("20pair", tmp_path, retries=2)

    assert result.read_bytes() == payload
    assert ranges == [None, f"bytes={len(first_chunk)}-"]
    assert not (tmp_path / "20pair.zip.part").exists()


def test_download_restarts_after_a_corrupt_completed_transfer(
    tmp_path: Path, monkeypatch
) -> None:
    payload = _zip_bytes()
    ranges: list[str | None] = []

    def fake_urlopen(request, timeout):
        ranges.append(request.get_header("Range"))
        return _Response(b"not a zip" if len(ranges) == 1 else payload)

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(download.time, "sleep", lambda _seconds: None)

    result = download_archive("50multi", tmp_path, retries=2)

    assert result.read_bytes() == payload
    assert ranges == [None, None]


def test_extract_archive_restores_a_modified_extracted_file(tmp_path: Path) -> None:
    archive_path = tmp_path / "80pair.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("train.json.gz", b"original")

    extracted = extract_archive(archive_path, tmp_path / "extract")
    extracted[0].write_bytes(b"changed")

    repeated = extract_archive(archive_path, tmp_path / "extract")

    assert repeated[0].read_bytes() == b"original"
