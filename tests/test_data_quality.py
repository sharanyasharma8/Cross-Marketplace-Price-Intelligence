from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from product_resolution.download import extract_archive
from product_resolution.loader import read_jsonl
from product_resolution.profile import (
    build_data_quality_report,
    profile_dataset,
    write_data_quality_report,
)
from product_resolution.schema import (
    BenchmarkConfig,
    BenchmarkSplitMetadata,
    Offer,
    PairwiseExample,
)
from product_resolution.validation import validate_splits


def _pair(
    split: str,
    pair_id: str,
    left_id: str,
    right_id: str,
    left_entity: str,
    right_entity: str,
    label: int,
    right_brand: str | None = "Acme",
    config: BenchmarkConfig | None = None,
    hard: bool = False,
) -> PairwiseExample:
    benchmark = config or BenchmarkConfig("pairwise", 80, "small", "seen")
    metadata = BenchmarkSplitMetadata(
        benchmark,
        split,  # type: ignore[arg-type]
        f"{split}.jsonl",
        "a" * 64,
    )
    left = Offer(left_id, "Acme", "Phone", "128 GB", "10", "USD", left_entity, {})
    right = Offer(right_id, right_brand, "Phone", "128 GB", "12", "USD", right_entity, {})
    return PairwiseExample(pair_id, left, right, label, hard, metadata, {})


def _valid_splits(
    config: BenchmarkConfig | None = None,
) -> dict[str, list[PairwiseExample]]:
    return {
        "train": [_pair("train", "a#b", "a", "b", "p1", "p2", 0, config=config)],
        "validation": [_pair("validation", "c#d", "c", "d", "p1", "p2", 0, config=config)],
        "test": [
            _pair(
                "test",
                "e#f",
                "e",
                "f",
                "p1",
                "p1",
                1,
                right_brand=None,
                config=config,
            )
        ],
    }


def test_loader_rejects_duplicate_json_object_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.jsonl"
    path.write_text('{"label": 0, "label": 1}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON object key"):
        read_jsonl(path)


def test_loader_rejects_nonstandard_json_numbers(tmp_path: Path) -> None:
    path = tmp_path / "nan.jsonl"
    path.write_text('{"price": NaN}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Non-standard JSON numeric constant"):
        read_jsonl(path)


def test_archive_extraction_rejects_duplicate_members(tmp_path: Path) -> None:
    archive_path = tmp_path / "duplicate.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("train.jsonl", "first")
        with pytest.warns(UserWarning, match="Duplicate name"):
            archive.writestr("train.jsonl", "second")
    with pytest.raises(ValueError, match="Duplicate member"):
        extract_archive(archive_path, tmp_path / "extracted")


def test_split_validation_rejects_row_task_inconsistent_with_type() -> None:
    config = BenchmarkConfig("multiclass", 80, "small", "seen")
    splits = {
        name: [
            _pair(
                name,
                f"{name}-left#{name}-right",
                f"{name}-left",
                f"{name}-right",
                "p1",
                "p1",
                1,
                config=config,
            )
        ]
        for name in ("train", "validation", "test")
    }
    errors = validate_splits(splits["train"], splits["validation"], splits["test"], "seen")
    assert any("configuration task is multiclass, expected pairwise" in error for error in errors)


def test_profile_separates_repeated_offer_mentions_from_duplicate_pairs() -> None:
    first = _pair("train", "a#b", "a", "b", "p1", "p1", 1)
    reversed_duplicate = _pair("train", "b#a", "b", "a", "p1", "p1", 0)
    profile = profile_dataset([first, reversed_duplicate])
    assert profile["duplicate_offer_id_occurrences"] == 2
    assert profile["duplicate_record_count"] == 1
    assert profile["conflicting_pair_label_count"] == 1
    assert profile["duplicate_pair_examples"] == [
        {
            "offer_ids": ["a", "b"],
            "pair_ids": ["a#b", "b#a"],
            "record_count": 2,
            "labels": [0, 1],
        }
    ]


def test_data_quality_report_contains_split_hashes_missingness_and_counts(tmp_path: Path) -> None:
    splits = _valid_splits()
    report = build_data_quality_report(
        splits,
        BenchmarkConfig("pairwise", 80, "small", "seen"),
        {"sha256": "b" * 64, "size_bytes": 1234, "zip_crc_ok": True},
        [],
    )
    assert report["integrity_checks"]["passed"] is True
    assert report["per_split"]["train"]["record_count"] == 1
    assert report["per_split"]["test"]["missingness"]["brand"] == {"count": 1, "rate": 0.5}
    assert report["aggregate"]["positive_count"] == 1
    assert report["aggregate"]["negative_count"] == 2
    assert report["aggregate"]["source_sha256"] == ["a" * 64]
    assert report["evaluation_membership"] == {
        "expected_mode": "seen",
        "development_entity_count": 2,
        "test_entity_count": 1,
        "seen_entity_count": 1,
        "unseen_entity_count": 0,
        "seen_entity_fraction": 1.0,
        "unseen_entity_fraction": 0.0,
        "unseen_flag_mismatch_count": 0,
        "membership_passed": True,
    }
    assert report["split_disjointness"]["offer_ids_disjoint"] is True
    assert report["split_disjointness"]["entity_id_overlap_is_expected_by_evaluation_mode"] is True
    assert report["split_disjointness"]["comparisons"]["train/test"][
        "entity_id_overlap_count"
    ] == 1
    assert report["split_disjointness"]["pair_ids_disjoint"] is True
    assert report["split_disjointness"]["unordered_pairs_disjoint"] is True
    json_path, markdown_path = write_data_quality_report(report, tmp_path)
    assert json.loads(json_path.read_text(encoding="utf-8")) == report
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "Archive SHA-256" in markdown
    assert "Aggregate missingness" in markdown
    assert "negative sampling" in markdown.lower()
    assert "Test entity membership" in markdown
    assert "train.jsonl" in markdown


def test_report_distinguishes_hard_and_random_negative_rows() -> None:
    splits = _valid_splits()
    splits["validation"] = [
        _pair(
            "validation",
            "c#d",
            "c",
            "d",
            "p1",
            "p2",
            0,
            hard=True,
        )
    ]
    report = build_data_quality_report(
        splits,
        BenchmarkConfig("pairwise", 80, "small", "seen"),
        {},
        [],
    )
    assert report["per_split"]["validation"]["negative_sampling_distribution"] == {
        "hard_negative": 1,
        "random_negative": 0,
    }
    assert report["aggregate"]["negative_sampling_distribution"] == {
        "hard_negative": 1,
        "random_negative": 1,
    }


@pytest.mark.parametrize(
    ("evaluation", "test_left_entity", "test_right_entity", "expected_seen_fraction"),
    [
        ("seen", "p1", "p1", 1.0),
        ("half-seen", "p1", "p3", 0.5),
        ("unseen", "p3", "p3", 0.0),
    ],
)
def test_report_checks_seen_half_seen_and_unseen_membership(
    evaluation: str,
    test_left_entity: str,
    test_right_entity: str,
    expected_seen_fraction: float,
) -> None:
    config = BenchmarkConfig("pairwise", 80, "small", evaluation)  # type: ignore[arg-type]
    splits = _valid_splits(config)
    splits["test"] = [
        _pair(
            "test",
            "e#f",
            "e",
            "f",
            test_left_entity,
            test_right_entity,
            int(test_left_entity == test_right_entity),
            config=config,
        )
    ]
    report = build_data_quality_report(splits, config, {}, [])
    membership = report["evaluation_membership"]
    assert membership["seen_entity_fraction"] == expected_seen_fraction
    assert membership["membership_passed"] is True


def test_profile_reports_offer_ids_with_conflicting_entity_identifiers() -> None:
    first = _pair("train", "a#b", "a", "b", "p1", "p1", 1)
    conflicting = _pair("train", "a#c", "a", "c", "different", "p2", 0)
    profile = profile_dataset([first, conflicting])
    assert profile["conflicting_offer_id_count"] == 1
    assert profile["conflicting_offer_ids"] == ["a"]


def test_data_quality_report_identifies_cross_split_offer_details() -> None:
    splits = _valid_splits()
    splits["test"] = [_pair("test", "a#z", "a", "z", "p1", "p3", 0)]
    report = build_data_quality_report(
        splits,
        BenchmarkConfig("pairwise", 80, "small", "seen"),
        {},
        ["train/test offer overlap: ['a']"],
    )
    assert report["split_disjointness"]["comparisons"]["train/test"]["offer_id_overlap_count"] == 1
    assert report["split_disjointness"]["offer_ids_disjoint"] is False
    assert report["split_overlap_details"] == [
        {
            "offer_id": "a",
            "splits": {
                "train": {
                    "product_entity_id": "p1",
                    "brand": "Acme",
                    "title": "Phone",
                    "source_file": "train.jsonl",
                    "pair_ids": ["a#b"],
                },
                "test": {
                    "product_entity_id": "p1",
                    "brand": "Acme",
                    "title": "Phone",
                    "source_file": "test.jsonl",
                    "pair_ids": ["a#z"],
                },
            },
        }
    ]


def test_split_disjointness_records_exact_reversed_pair_overlap() -> None:
    splits = _valid_splits()
    splits["test"] = [_pair("test", "b#a", "b", "a", "p1", "p2", 0)]
    report = build_data_quality_report(
        splits,
        BenchmarkConfig("pairwise", 80, "small", "seen"),
        {},
        [],
    )
    assert report["split_disjointness"]["comparisons"]["train/test"]["unordered_pairs"] == [
        ["a", "b"]
    ]


def test_data_quality_report_records_failed_integrity_checks(tmp_path: Path) -> None:
    report = build_data_quality_report(
        _valid_splits(),
        BenchmarkConfig("pairwise", 80, "small", "seen"),
        {},
        ["archive checksum mismatch", "train/test overlap"],
    )
    assert report["integrity_checks"] == {
        "passed": False,
        "error_count": 2,
        "errors": ["archive checksum mismatch", "train/test overlap"],
    }
    json_path, _ = write_data_quality_report(report, tmp_path)
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["integrity_checks"]["passed"] is False
