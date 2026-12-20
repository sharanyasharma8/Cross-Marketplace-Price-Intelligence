from __future__ import annotations

import json
from pathlib import Path

import pytest

from product_resolution.loader import (
    find_split_file,
    load_benchmark_split,
    load_multiclass,
    load_pairwise,
)
from product_resolution.schema import BenchmarkConfig

PAIR = {
    "id_left": "a",
    "brand_left": "Acme",
    "title_left": "Phone X",
    "description_left": "128 GB",
    "price_left": "10",
    "priceCurrency_left": "USD",
    "cluster_id_left": "p1",
    "id_right": "b",
    "brand_right": "Acme",
    "title_right": "Phone X",
    "description_right": "128 GB",
    "price_right": "11",
    "priceCurrency_right": "USD",
    "cluster_id_right": "p1",
    "pair_id": "a#b",
    "label": 1,
    "is_hard_negative": False,
}
MULTI = {
    "id": "a",
    "brand": "Acme",
    "title": "Phone X",
    "description": "128 GB",
    "price": "10",
    "priceCurrency": "USD",
    "cluster_id": "p1",
    "label": "p1",
    "unseen": False,
}


def test_load_pairwise_preserves_source_fields(tmp_path: Path, config: BenchmarkConfig) -> None:
    from tests.conftest import write_rows

    path = write_rows(tmp_path / "train.jsonl", [PAIR])
    rows = load_pairwise(path, config, "train")
    assert len(rows) == 1
    assert rows[0].left.offer_id == "a"
    assert rows[0].left.price_currency == "USD"
    assert rows[0].source_fields["pair_id"] == "a#b"
    assert len(rows[0].metadata.source_sha256 or "") == 64


def test_load_pairwise_rejects_invalid_label(tmp_path: Path, config: BenchmarkConfig) -> None:
    from tests.conftest import write_rows

    row = {**PAIR, "label": 2}
    with pytest.raises(ValueError, match="Invalid pairwise label"):
        load_pairwise(write_rows(tmp_path / "bad.jsonl", [row]), config, "train")


def test_load_pairwise_rejects_missing_offer_field(tmp_path: Path, config: BenchmarkConfig) -> None:
    from tests.conftest import write_rows

    row = dict(PAIR)
    del row["title_left"]
    with pytest.raises(ValueError, match="Missing required fields"):
        load_pairwise(write_rows(tmp_path / "bad.jsonl", [row]), config, "train")


def test_load_pairwise_reads_gzip(tmp_path: Path, config: BenchmarkConfig) -> None:
    from tests.conftest import write_rows

    path = write_rows(tmp_path / "train.jsonl.gz", [PAIR], compressed=True)
    assert load_pairwise(path, config, "train")[0].pair_id == "a#b"


def test_load_multiclass(tmp_path: Path) -> None:
    from tests.conftest import write_rows

    config = BenchmarkConfig("multiclass", 50)
    rows = load_multiclass(write_rows(tmp_path / "train.jsonl", [MULTI]), config, "train")
    assert rows[0].offer.offer_id == "a"
    assert rows[0].label == "p1"
    assert rows[0].unseen is False


def test_load_multiclass_rejects_non_boolean_unseen(tmp_path: Path) -> None:
    from tests.conftest import write_rows

    config = BenchmarkConfig("multiclass", 20)
    with pytest.raises(ValueError, match="unseen must be boolean"):
        load_multiclass(
            write_rows(tmp_path / "bad.jsonl", [{**MULTI, "unseen": "false"}]),
            config,
            "test",
        )


def test_loader_rejects_task_mismatch(tmp_path: Path, config: BenchmarkConfig) -> None:
    from tests.conftest import write_rows

    path = write_rows(tmp_path / "rows.jsonl", [PAIR])
    with pytest.raises(ValueError, match="multiclass BenchmarkConfig"):
        load_multiclass(path, config, "train")


def test_loader_accepts_json_array(tmp_path: Path, config: BenchmarkConfig) -> None:
    path = tmp_path / "rows.json"
    path.write_text(json.dumps([PAIR]), encoding="utf-8")
    assert len(load_pairwise(path, config, "train")) == 1


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("train_small.jsonl", "train"),
        ("val_small.jsonl", "validation"),
        ("test_unseen.jsonl", "test"),
    ],
)
def test_find_split_file(tmp_path: Path, config: BenchmarkConfig, name: str, expected: str) -> None:
    folder = tmp_path / config.archive_name
    folder.mkdir()
    (folder / name).write_text("", encoding="utf-8")
    assert find_split_file(tmp_path, config, expected).name == name  # type: ignore[arg-type]


def test_find_split_file_rejects_ambiguous_test(tmp_path: Path) -> None:
    config = BenchmarkConfig("pairwise", 80, evaluation="unseen")
    folder = tmp_path / config.archive_name
    folder.mkdir()
    for name in ("test_seen.jsonl", "test_unseen.jsonl"):
        (folder / name).write_text("", encoding="utf-8")
    assert find_split_file(tmp_path, config, "test").name == "test_unseen.jsonl"


def test_load_benchmark_split_resolves_partition(tmp_path: Path) -> None:
    from tests.conftest import write_rows

    config = BenchmarkConfig("pairwise", 80, "small", "unseen")
    folder = tmp_path / config.archive_name
    folder.mkdir()
    write_rows(folder / "train_small.jsonl", [PAIR])
    rows = load_benchmark_split(tmp_path, config, "train")
    assert rows[0].pair_id == "a#b"


def test_official_wdc_partition_names_are_resolved(tmp_path: Path) -> None:
    config = BenchmarkConfig("pairwise", 80, "small", "unseen")
    folder = tmp_path / config.archive_name
    folder.mkdir()
    (folder / "preprocessed_wdcproducts80cc20rnd000un_train_small.json.gz").touch()
    (folder / "preprocessed_wdcproducts80cc20rnd000un_valid_small.json.gz").touch()
    (folder / "preprocessed_wdcproducts80cc20rnd000un_gs.json.gz").touch()
    (folder / "preprocessed_wdcproducts80cc20rnd050un_gs.json.gz").touch()
    (folder / "preprocessed_wdcproducts80cc20rnd100un_gs.json.gz").touch()
    assert find_split_file(tmp_path, config, "train").name.endswith("train_small.json.gz")
    assert find_split_file(tmp_path, config, "validation").name.endswith("valid_small.json.gz")
    assert find_split_file(tmp_path, config, "test").name.endswith("rnd100un_gs.json.gz")


@pytest.mark.parametrize("field", ("id_left", "cluster_id_left"))
def test_loader_rejects_blank_offer_identifiers(
    tmp_path: Path, config: BenchmarkConfig, field: str
) -> None:
    from tests.conftest import write_rows

    row = {**PAIR, field: "  "}
    with pytest.raises(ValueError, match="non-empty string or integer"):
        load_pairwise(write_rows(tmp_path / "bad.jsonl", [row]), config, "train")


def test_loader_rejects_boolean_offer_identifier(tmp_path: Path, config: BenchmarkConfig) -> None:
    from tests.conftest import write_rows

    row = {**PAIR, "id_left": True}
    with pytest.raises(ValueError, match="non-empty string or integer"):
        load_pairwise(write_rows(tmp_path / "bad.jsonl", [row]), config, "train")


def test_loader_rejects_blank_pair_id(tmp_path: Path, config: BenchmarkConfig) -> None:
    from tests.conftest import write_rows

    row = {**PAIR, "pair_id": ""}
    with pytest.raises(ValueError, match="non-empty string or integer"):
        load_pairwise(write_rows(tmp_path / "bad.jsonl", [row]), config, "train")


def test_load_pairwise_preserves_optional_category_and_attribute_metadata(
    tmp_path: Path, config: BenchmarkConfig
) -> None:
    from tests.conftest import write_rows

    row = {
        **PAIR,
        "category_left": "audio",
        "attributes_left": {"connectivity": "wireless", "impedance": "32 ohm"},
        "category_right": "audio",
        "attributes_right": {"connectivity": "wireless", "impedance": "16 ohm"},
    }
    loaded = load_pairwise(write_rows(tmp_path / "train.jsonl", [row]), config, "train")[0]
    assert loaded.left.source_fields["category"] == "audio"
    assert loaded.left.source_fields["attributes"] == {
        "connectivity": "wireless",
        "impedance": "32 ohm",
    }
    assert loaded.right.source_fields["category"] == "audio"
