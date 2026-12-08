import json
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_wdc_block_small import run


def _synthetic_archive(path: Path, overlap_test_query: bool = False) -> None:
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
    if overlap_test_query:
        frames["tableB.csv"] = pd.concat(
            [
                frames["tableB.csv"],
                pd.DataFrame(
                    [
                        {
                            "id": 6,
                            "cluster_id": 12,
                            "brand": "LG",
                            "title": "LG television",
                            "description": "screen",
                            "product_type": "television",
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
        frames["test.csv"] = pd.concat(
            [
                frames["test.csv"],
                pd.DataFrame([{"ltable_id": 1, "rtable_id": 6, "label": 0}]),
            ],
            ignore_index=True,
        )

    with zipfile.ZipFile(path, "w") as zipped:
        for name, frame in frames.items():
            zipped.writestr(name, frame.to_csv(index=False))


def test_wdc_block_small_runner_writes_results_report_and_manifest(tmp_path):
    archive = tmp_path / "sample.zip"
    _synthetic_archive(archive)

    output = tmp_path / "results.json"
    manifest = tmp_path / "manifest.json"
    report = tmp_path / "report.md"
    result = run(
        str(archive),
        str(output),
        manifest_output=str(manifest),
        report_output=str(report),
    )

    assert output.exists()
    assert manifest.exists()
    assert report.exists()
    saved_results = json.loads(output.read_text(encoding="utf-8"))
    saved_manifest = json.loads(manifest.read_text(encoding="utf-8"))
    assert saved_results["dataset"]["source_verification"] == "unverified_local_archive"
    assert saved_manifest["source_verification"] == "unverified_local_archive"
    assert saved_manifest["outputs"]["results_json_sha256"]
    assert saved_manifest["outputs"]["report_markdown_sha256"]
    assert "origin has not been independently verified" in report.read_text(encoding="utf-8")

    assert set(result["methods"]) == {
        "tfidf_word_char",
        "bm25",
        "bm25_char_trigram",
        "rule_blocking",
    }
    for value in result["methods"].values():
        assert 1 <= value["selected_k"] <= 50
        assert value["test_search_depth"] >= max(20, value["selected_k"])
        assert "test_metrics" in value
        assert set(value["test_metrics"]["by_k"]) == {
            str(k) for k in {1, 5, 10, 20, value["selected_k"]}
        }
        assert value["index_build_seconds"] >= 0
        assert value["test_query_seconds"] >= 0
        assert value["index_memory_bytes"] >= 0
        assert value["process_rss_bytes_after_search"] >= 0



def test_wdc_runner_rejects_validation_test_query_overlap(tmp_path):
    archive = tmp_path / "overlapping-query-splits.zip"
    _synthetic_archive(archive, overlap_test_query=True)
    with pytest.raises(ValueError, match="query populations overlap"):
        run(str(archive), str(tmp_path / "should-not-exist.json"))
