import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_wdc_block_small import run


def test_wdc_block_small_runner_writes_actual_synthetic_metrics(tmp_path):
    archive = tmp_path / "sample.zip"
    frames = {
        "tableA.csv": pd.DataFrame(
            [
                {
                    "id": 1,
                    "cluster_id": 10,
                    "brand": "Sony",
                    "title": "WH-1000XM5 headphones",
                    "description": "wireless noise cancelling",
                    "product_type": "headphones",
                },
                {
                    "id": 4,
                    "cluster_id": 10,
                    "brand": "Sony",
                    "title": "WH1000XM5 headphones",
                    "description": "wireless headset",
                    "product_type": "headphones",
                },
                {
                    "id": 5,
                    "cluster_id": 12,
                    "brand": "LG",
                    "title": "Television",
                    "description": "screen",
                    "product_type": "television",
                },
            ]
        ),
        "tableB.csv": pd.DataFrame(
            [
                {
                    "id": 2,
                    "cluster_id": 10,
                    "brand": "Sony",
                    "title": "Sony WH1000XM5 headphones",
                    "description": "noise cancelling",
                    "product_type": "headphones",
                },
                {
                    "id": 3,
                    "cluster_id": 11,
                    "brand": "Samsung",
                    "title": "Samsung television",
                    "description": "screen",
                    "product_type": "television",
                },
            ]
        ),
        "train.csv": pd.DataFrame([{"ltable_id": 5, "rtable_id": 3, "label": 0}]),
        "valid.csv": pd.DataFrame(
            [
                {"ltable_id": 1, "rtable_id": 2, "label": 1},
                {"ltable_id": 1, "rtable_id": 3, "label": 0},
            ]
        ),
        "test.csv": pd.DataFrame(
            [
                {"ltable_id": 4, "rtable_id": 2, "label": 1},
                {"ltable_id": 4, "rtable_id": 3, "label": 0},
            ]
        ),
    }
    with zipfile.ZipFile(archive, "w") as zipped:
        for name, frame in frames.items():
            zipped.writestr(name, frame.to_csv(index=False))

    output = tmp_path / "results.json"
    result = run(str(archive), str(output))
    assert output.exists()
    assert set(result["methods"]) == {
        "tfidf_word_char",
        "bm25",
        "bm25_char_trigram",
        "rule_blocking",
    }
    for value in result["methods"].values():
        assert value["selected_k"] >= 1
        assert "test_metrics" in value
        assert "process_rss_bytes_after_search" in value
