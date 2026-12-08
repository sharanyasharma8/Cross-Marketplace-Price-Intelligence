import zipfile
from pathlib import Path

import pandas as pd
import pytest

from product_resolution.data.wdc_block import load_wdc_block


def _frames():
    offer_columns = [
        "id",
        "cluster_id",
        "brand",
        "title",
        "description",
        "price",
        "priceCurrency",
    ]
    return {
        "tableA.csv": pd.DataFrame(
            [
                {
                    "id": 1,
                    "cluster_id": 10,
                    "brand": "Sony",
                    "title": "Headphones",
                    "description": "Wireless headphones",
                    "price": "99.00",
                    "priceCurrency": "USD",
                },
                {
                    "id": 4,
                    "cluster_id": 10,
                    "brand": "Sony",
                    "title": "Headphones second offer",
                    "description": "Wireless headphones",
                    "price": "89.00",
                    "priceCurrency": "USD",
                },
            ],
            columns=offer_columns,
        ),
        "tableB.csv": pd.DataFrame(
            [
                {
                    "id": 2,
                    "cluster_id": 10,
                    "brand": "Sony",
                    "title": "Headphones",
                    "description": "Wireless headphones",
                    "price": "99.00",
                    "priceCurrency": "USD",
                },
                {
                    "id": 3,
                    "cluster_id": 11,
                    "brand": "LG",
                    "title": "TV",
                    "description": "Television",
                    "price": "499.00",
                    "priceCurrency": "USD",
                },
            ],
            columns=offer_columns,
        ),
        "train.csv": pd.DataFrame(
            [{"ltable_id": 1, "rtable_id": 2, "label": 1}]
        ),
        "valid.csv": pd.DataFrame(
            [{"ltable_id": 1, "rtable_id": 3, "label": 0}]
        ),
        "test.csv": pd.DataFrame(
            [{"ltable_id": 4, "rtable_id": 2, "label": 1}]
        ),
    }


def test_load_wdc_block_normalises_offers_and_pairs(tmp_path: Path):
    archive = tmp_path / "sample.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for name, frame in _frames().items():
            zipped.writestr(name, frame.to_csv(index=False))

    data = load_wdc_block(archive)
    assert data.table_a.iloc[0]["offer_id"] == 1
    assert data.train.iloc[0]["left_id"] == 1
    assert data.train.iloc[0]["label"] == 1


def test_loader_rejects_duplicate_offer_ids(tmp_path: Path):
    archive = tmp_path / "sample.zip"
    frames = _frames()
    frames["tableA.csv"] = pd.DataFrame(
        [
            {
                "id": 1,
                "cluster_id": 10,
                "brand": "Sony",
                "title": "Headphones",
                "description": "Wireless headphones",
                "price": "99.00",
                "priceCurrency": "USD",
            },
            {
                "id": 1,
                "cluster_id": 10,
                "brand": "Sony",
                "title": "Headphones",
                "description": "Wireless headphones",
                "price": "99.00",
                "priceCurrency": "USD",
            },
        ]
    )
    with zipfile.ZipFile(archive, "w") as zipped:
        for name, frame in frames.items():
            zipped.writestr(name, frame.to_csv(index=False))

    with pytest.raises(ValueError, match="duplicate offer"):
        load_wdc_block(archive)


def test_loader_rejects_ambiguous_archive_members(tmp_path: Path):
    archive = tmp_path / "ambiguous.zip"
    frames = _frames()
    with zipfile.ZipFile(archive, "w") as zipped:
        for name, frame in frames.items():
            zipped.writestr(name, frame.to_csv(index=False))
        zipped.writestr("duplicate/tableA.csv", frames["tableA.csv"].to_csv(index=False))

    with pytest.raises(ValueError, match="multiple CSV members"):
        load_wdc_block(archive)


def test_loader_rejects_incomplete_documented_offer_schema(tmp_path: Path):
    archive = tmp_path / "missing-column.zip"
    frames = _frames()
    frames["tableA.csv"] = frames["tableA.csv"].drop(columns=["priceCurrency"])
    with zipfile.ZipFile(archive, "w") as zipped:
        for name, frame in frames.items():
            zipped.writestr(name, frame.to_csv(index=False))

    with pytest.raises(ValueError, match="priceCurrency"):
        load_wdc_block(archive)
