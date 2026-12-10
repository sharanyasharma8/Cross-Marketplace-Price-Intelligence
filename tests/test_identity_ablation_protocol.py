from __future__ import annotations

import zipfile
from pathlib import Path

from product_resolution.classical.development_splits import extract_development_members
from product_resolution.schema import BenchmarkConfig


def test_development_ablation_extracts_only_train_and_validation_members(tmp_path: Path) -> None:
    archive = tmp_path / "50pair.zip"
    members = {
        "50cc50_small_train.jsonl.gz": b"train-payload",
        "50cc50_small_validation.jsonl.gz": b"validation-payload",
        "50cc50_small_unseen_test_validation.jsonl.gz": b"test-payload-must-not-be-extracted",
        "20cc80_small_train.jsonl.gz": b"wrong-corner-train",
        "50cc50_large_train.jsonl.gz": b"wrong-size-train",
    }
    with zipfile.ZipFile(archive, "w") as target:
        for name, payload in members.items():
            target.writestr(name, payload)

    extracted_root = extract_development_members(
        archive,
        tmp_path,
        BenchmarkConfig("pairwise", 50, "small", "unseen"),
    )
    extracted_files = sorted(
        path.name for path in (extracted_root / "50pair").rglob("*") if path.is_file()
    )

    assert extracted_files == [
        "50cc50_small_train.jsonl.gz",
        "50cc50_small_validation.jsonl.gz",
    ]
    assert (extracted_root / "50pair" / "50cc50_small_train.jsonl.gz").read_bytes() == members[
        "50cc50_small_train.jsonl.gz"
    ]
    assert (extracted_root / "50pair" / "50cc50_small_validation.jsonl.gz").read_bytes() == members[
        "50cc50_small_validation.jsonl.gz"
    ]


def test_development_ablation_rejects_ambiguous_matching_members(tmp_path: Path) -> None:
    archive = tmp_path / "50pair.zip"
    with zipfile.ZipFile(archive, "w") as target:
        target.writestr("50cc50_small_train_a.jsonl.gz", b"train-a")
        target.writestr("50cc50_small_train_b.jsonl.gz", b"train-b")
        target.writestr("50cc50_small_validation.jsonl.gz", b"validation")

    try:
        extract_development_members(
            archive,
            tmp_path,
            BenchmarkConfig("pairwise", 50, "small", "unseen"),
        )
    except FileNotFoundError as error:
        assert "exactly one train member" in str(error)
    else:
        raise AssertionError("Ambiguous train members must be rejected.")
