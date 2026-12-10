from __future__ import annotations

import io
import json
import stat
import zipfile
from datetime import UTC, datetime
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
        return _Response(payload[len(first_chunk) :], status=206)

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(download.time, "sleep", lambda _seconds: None)

    result = download_archive("20pair", tmp_path, retries=2)

    assert result.read_bytes() == payload
    assert ranges == [None, f"bytes={len(first_chunk)}-"]
    assert not (tmp_path / "20pair.zip.part").exists()


def test_download_restarts_after_a_corrupt_completed_transfer(tmp_path: Path, monkeypatch) -> None:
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


def test_existing_valid_archive_without_manifest_is_downloaded_again(
    tmp_path: Path, monkeypatch
) -> None:
    payload = _zip_bytes()
    destination = tmp_path / "20pair.zip"
    destination.write_bytes(payload)
    downloads: list[str] = []

    def fake_urlopen(request, timeout):
        downloads.append(request.full_url)
        return _Response(payload)

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)

    result = download_archive("20pair", tmp_path)

    assert downloads == [archive_url("20pair")]
    assert result.read_bytes() == payload
    manifest = json.loads((tmp_path / "download_manifest.json").read_text(encoding="utf-8"))
    assert manifest["archives"]["20pair"]["sha256"] == sha256_file(result)


def test_existing_archive_is_reused_only_with_matching_manifest(
    tmp_path: Path, monkeypatch
) -> None:
    payload = _zip_bytes()
    destination = tmp_path / "50pair.zip"
    destination.write_bytes(payload)
    manifest = {
        "source": "WDC Products",
        "archives": {
            "50pair": {
                "url": archive_url("50pair"),
                "retrieved_at": datetime.now(UTC).isoformat(),
                "sha256": sha256_file(destination),
                "size_bytes": destination.stat().st_size,
                "integrity_check": "zip_crc_and_local_sha256",
            }
        },
    }
    (tmp_path / "download_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def unexpected_download(_request, _timeout):
        raise AssertionError("A verified archive should be reused without a network request.")

    monkeypatch.setattr(download.urllib.request, "urlopen", unexpected_download)

    assert download_archive("50pair", tmp_path) == destination


def test_existing_archive_with_mismatched_manifest_is_replaced(tmp_path: Path, monkeypatch) -> None:
    payload = _zip_bytes()
    destination = tmp_path / "80multi.zip"
    destination.write_bytes(payload)
    manifest = {
        "archives": {
            "80multi": {
                "url": archive_url("80multi"),
                "retrieved_at": datetime.now(UTC).isoformat(),
                "sha256": "0" * 64,
                "size_bytes": destination.stat().st_size,
                "integrity_check": "zip_crc_and_local_sha256",
            }
        }
    }
    (tmp_path / "download_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    requested: list[str] = []

    def fake_urlopen(request, timeout):
        requested.append(request.full_url)
        return _Response(payload)

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)

    result = download_archive("80multi", tmp_path)

    assert requested == [archive_url("80multi")]
    assert result.read_bytes() == payload
    manifest_after = json.loads((tmp_path / "download_manifest.json").read_text(encoding="utf-8"))
    assert manifest_after["archives"]["80multi"]["sha256"] == sha256_file(result)


def test_manifest_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    path = tmp_path / "download_manifest.json"
    path.write_text('{"archives": {}, "archives": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate manifest key"):
        download._manifest(path)


def _write_archive(tmp_path: Path, members: list[tuple[str, bytes, int | None]]) -> Path:
    archive_path = tmp_path / "safe.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        for name, payload, unix_mode in members:
            info = zipfile.ZipInfo(name)
            if unix_mode is not None:
                info.create_system = 3
                info.external_attr = unix_mode << 16
            archive.writestr(info, payload)
    return archive_path


@pytest.mark.parametrize(
    "member_name",
    [
        "C:/outside.txt",
        "folder/file.txt:alternate-stream",
        "folder\\\\outside.txt",
        "./normalised-away.txt",
        "folder/../outside.txt",
        "CON.txt",
        "trailing-dot.",
    ],
)
def test_extract_archive_rejects_non_portable_or_unsafe_paths(
    tmp_path: Path, member_name: str
) -> None:
    archive_path = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(member_name, b"unsafe")

    with pytest.raises(ValueError, match="Unsafe path|Non-portable path|Reserved device"):
        extract_archive(archive_path, tmp_path / "extract")


def test_extract_archive_rejects_symlink_entries(tmp_path: Path) -> None:
    archive_path = _write_archive(
        tmp_path,
        [("link", b"outside-target", stat.S_IFLNK | 0o777)],
    )

    with pytest.raises(ValueError, match="Unsupported special file"):
        extract_archive(archive_path, tmp_path / "extract")


@pytest.mark.parametrize(
    "members",
    [
        [("A.txt", b"first", None), ("a.txt", b"second", None)],
        [("parent", b"file", None), ("parent/child.txt", b"child", None)],
        [("parent/child.txt", b"child", None), ("parent", b"file", None)],
        [("Parent/first.txt", b"first", None), ("parent/second.txt", b"second", None)],
    ],
)
def test_extract_archive_rejects_portable_name_collisions_and_file_directory_conflicts(
    tmp_path: Path, members: list[tuple[str, bytes, int | None]]
) -> None:
    archive_path = _write_archive(tmp_path, members)

    with pytest.raises(
        ValueError,
        match=("Duplicate or colliding|Portable path collision|File/directory path conflict"),
    ):
        extract_archive(archive_path, tmp_path / "extract")


def test_extract_archive_does_not_trust_tampered_marker_paths(tmp_path: Path) -> None:
    archive_path = tmp_path / "20pair.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("train.jsonl", b"original")

    extracted = extract_archive(archive_path, tmp_path / "extract")
    outside = tmp_path / "outside.jsonl"
    outside.write_bytes(b"outside")
    marker_path = extracted[0].parent / ".extracted.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["files"] = ["../outside.jsonl"]
    marker["file_sha256"] = {"../outside.jsonl": sha256_file(outside)}
    marker_path.write_text(json.dumps(marker), encoding="utf-8")

    restored = extract_archive(archive_path, tmp_path / "extract")

    assert restored == extracted
    assert restored[0].read_bytes() == b"original"
    assert outside.read_bytes() == b"outside"
    assert restored[0].resolve().is_relative_to((tmp_path / "extract" / "20pair").resolve())


def test_extract_archive_rebuilds_cache_when_manifest_hashes_are_incomplete(
    tmp_path: Path,
) -> None:
    archive_path = tmp_path / "20pair.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("train.jsonl", b"original")

    extracted = extract_archive(archive_path, tmp_path / "extract")
    extracted[0].write_bytes(b"modified")
    marker_path = extracted[0].parent / ".extracted.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["file_sha256"] = {}
    marker_path.write_text(json.dumps(marker), encoding="utf-8")

    restored = extract_archive(archive_path, tmp_path / "extract")

    assert restored[0].read_bytes() == b"original"


def test_extract_archive_rebuilds_cache_when_marker_omits_archive_members(
    tmp_path: Path,
) -> None:
    archive_path = tmp_path / "20pair.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("train.jsonl", b"train")
        archive.writestr("validation.jsonl", b"validation")

    extracted = extract_archive(archive_path, tmp_path / "extract")
    marker_path = extracted[0].parent / ".extracted.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["files"] = ["train.jsonl"]
    marker["file_sha256"] = {"train.jsonl": marker["file_sha256"]["train.jsonl"]}
    marker_path.write_text(json.dumps(marker), encoding="utf-8")

    restored = extract_archive(archive_path, tmp_path / "extract")

    assert [path.name for path in restored] == ["train.jsonl", "validation.jsonl"]
    assert [path.read_bytes() for path in restored] == [b"train", b"validation"]


def test_archive_member_named_extracted_tmp_is_preserved_and_cache_is_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive_path = tmp_path / "20pair.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(".extracted.tmp", b"legitimate archive data")

    output_dir = tmp_path / "extract"
    extracted = extract_archive(archive_path, output_dir)
    assert [path.name for path in extracted] == [".extracted.tmp"]
    assert extracted[0].read_bytes() == b"legitimate archive data"

    def unexpected_crc_check(_self) -> None:
        raise AssertionError("A complete verified extraction should be reused from cache.")

    monkeypatch.setattr(zipfile.ZipFile, "testzip", unexpected_crc_check)
    cached = extract_archive(archive_path, output_dir)

    assert cached == extracted
    assert cached[0].read_bytes() == b"legitimate archive data"
    assert (output_dir / "20pair" / ".extracted.json").is_file()
    assert list(output_dir.glob(".20pair.extracted-*.tmp")) == []


@pytest.mark.parametrize(
    "members",
    [
        [(".extracted.tmp/", b"", None), (".extracted.tmp", b"file", None)],
        [(".extracted.tmp", b"file", None), (".extracted.tmp/child.txt", b"child", None)],
        [(".extracted.tmp/child.txt", b"child", None), (".extracted.tmp", b"file", None)],
    ],
)
def test_archive_rejects_file_directory_collision_at_extracted_tmp(
    tmp_path: Path, members: list[tuple[str, bytes, int | None]]
) -> None:
    archive_path = _write_archive(tmp_path, members)

    with pytest.raises(ValueError, match="Duplicate member|File/directory path conflict"):
        extract_archive(archive_path, tmp_path / "extract")


@pytest.mark.parametrize(
    "members",
    [
        [(".extracted.tmp", b"first", None), (".EXTRACTED.TMP", b"second", None)],
        [("café/item.txt", b"first", None), ("cafe\u0301/item.txt", b"second", None)],
    ],
)
def test_archive_rejects_casefold_and_unicode_normalization_collisions(
    tmp_path: Path, members: list[tuple[str, bytes, int | None]]
) -> None:
    archive_path = _write_archive(tmp_path, members)

    with pytest.raises(ValueError, match="Duplicate or colliding|Portable path collision"):
        extract_archive(archive_path, tmp_path / "extract")


def test_cache_rebuilds_when_unexpected_file_is_present(tmp_path: Path) -> None:
    archive_path = tmp_path / "20pair.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("train.jsonl", b"expected")

    output_dir = tmp_path / "extract"
    extracted = extract_archive(archive_path, output_dir)
    unexpected = output_dir / "20pair" / "unexpected.txt"
    unexpected.write_bytes(b"not in archive")

    rebuilt = extract_archive(archive_path, output_dir)

    assert rebuilt == extracted
    assert rebuilt[0].read_bytes() == b"expected"
    assert not unexpected.exists()


def test_cache_rebuilds_when_marker_has_duplicate_json_keys(tmp_path: Path) -> None:
    archive_path = tmp_path / "20pair.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("train.jsonl", b"expected")

    extracted = extract_archive(archive_path, tmp_path / "extract")
    marker_path = extracted[0].parent / ".extracted.json"
    marker_path.write_text(
        '{"schema_version":2,"archive_sha256":"bad",'
        '"archive_sha256":"also-bad","files":[],"directories":[],'
        '"file_sha256":{}}',
        encoding="utf-8",
    )

    rebuilt = extract_archive(archive_path, tmp_path / "extract")

    assert rebuilt[0].read_bytes() == b"expected"


def test_cache_rebuilds_when_extraction_contains_symlink(tmp_path: Path) -> None:
    archive_path = tmp_path / "20pair.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("train.jsonl", b"expected")

    output_dir = tmp_path / "extract"
    extracted = extract_archive(archive_path, output_dir)
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"outside")
    link = extracted[0].parent / "unexpected-link"
    link.symlink_to(outside)

    rebuilt = extract_archive(archive_path, output_dir)

    assert rebuilt[0].read_bytes() == b"expected"
    assert outside.read_bytes() == b"outside"
    assert not link.exists()


def test_failed_partial_extraction_removes_incomplete_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive_path = tmp_path / "20pair.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("first.txt", b"first")
        archive.writestr("second.txt", b"second")

    output_dir = tmp_path / "extract"
    original_copy = download.shutil.copyfileobj
    calls = 0

    def fail_on_second_copy(source, destination, length=0):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("simulated interrupted extraction")
        return original_copy(source, destination, length)

    monkeypatch.setattr(download.shutil, "copyfileobj", fail_on_second_copy)

    with pytest.raises(OSError, match="simulated interrupted"):
        extract_archive(archive_path, output_dir)

    assert not (output_dir / "20pair").exists()
    assert list(output_dir.glob(".20pair.extracted-*.tmp")) == []
