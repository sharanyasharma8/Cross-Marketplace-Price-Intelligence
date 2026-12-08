import zipfile
from pathlib import Path

import pandas as pd
import pytest

from product_resolution.data.wdc_block import load_wdc_block


def test_load_wdc_block_normalises_offers_and_pairs(tmp_path: Path):
    archive = tmp_path / "sample.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for name, frame in {
            "tableA.csv": pd.DataFrame(
                [
                    {"id": 1, "cluster_id": 10, "brand": "Sony", "title": "Headphones"},
                    {
                        "id": 4,
                        "cluster_id": 10,
                        "brand": "Sony",
                        "title": "Headphones second offer",
                    },
                ]
            ),
            "tableB.csv": pd.DataFrame(
                [
                    {"id": 2, "cluster_id": 10, "brand": "Sony", "title": "Headphones"},
                    {"id": 3, "cluster_id": 11, "brand": "LG", "title": "TV"},
                ]
            ),
            "train.csv": pd.DataFrame([{"ltable_id": 1, "rtable_id": 2, "label": 1}]),
            "valid.csv": pd.DataFrame([{"ltable_id": 1, "rtable_id": 3, "label": 0}]),
            "test.csv": pd.DataFrame([{"ltable_id": 4, "rtable_id": 2, "label": 1}]),
        }.items():
            zipped.writestr(name, frame.to_csv(index=False))
    data = load_wdc_block(archive)
    assert data.table_a.iloc[0]["offer_id"] == 1
    assert data.train.iloc[0]["left_id"] == 1
    assert data.train.iloc[0]["label"] == 1


def test_loader_rejects_duplicate_offer_ids(tmp_path: Path):
    archive = tmp_path / "sample.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        frames = {
            "tableA.csv": pd.DataFrame(
                [
                    {"id": 1, "cluster_id": 10, "brand": "Sony", "title": "Headphones"},
                    {"id": 1, "cluster_id": 10, "brand": "Sony", "title": "Headphones"},
                ]
            ),
            "tableB.csv": pd.DataFrame(
                [{"id": 2, "cluster_id": 10, "brand": "Sony", "title": "Headphones"}]
            ),
            "train.csv": pd.DataFrame([{"ltable_id": 1, "rtable_id": 2, "label": 1}]),
            "valid.csv": pd.DataFrame([{"ltable_id": 1, "rtable_id": 2, "label": 1}]),
            "test.csv": pd.DataFrame([{"ltable_id": 1, "rtable_id": 2, "label": 1}]),
        }
        for name, frame in frames.items():
            zipped.writestr(name, frame.to_csv(index=False))
    with pytest.raises(ValueError, match="duplicate offer"):
        load_wdc_block(archive)
