import hashlib
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_wdc_block_small import _disjoint_query_ids, _namespace_offers, run


def _synthetic_archive(
    path: Path,
    overlap_test_query: bool = False,
    misleading_cluster_ids: bool = False,
) -> None:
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
    if misleading_cluster_ids:
        frames["tableB.csv"].loc[frames["tableB.csv"]["id"] == 2, "cluster_id"] = 999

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
        validation_target=0.9,
    )

    assert output.exists()
    assert manifest.exists()
    assert report.exists()
    saved_results = json.loads(output.read_text(encoding="utf-8"))
    saved_manifest = json.loads(manifest.read_text(encoding="utf-8"))
    assert saved_manifest["protocol"]["retrieval_features"] == [
        "brand",
        "title",
        "description",
    ]
    assert set(saved_manifest["protocol"]["excluded_retrieval_features"]) >= {
        "offer_id",
        "id",
        "product_entity_id",
        "cluster_id",
        "cluster_id_left",
        "cluster_id_right",
        "pair_label",
        "label",
        "pair_id",
        "ltable_id",
        "rtable_id",
        "price",
        "price_currency",
        "priceCurrency",
        "pricecurrency",
        "category",
        "product_type",
        "model_number",
        "specifications",
        "attributes",
        "is_hard_negative",
        "hard_negative",
    }
    assert saved_results["dataset"]["source_verification"] == "unverified_local_archive"
    assert saved_manifest["source_verification"] == "unverified_local_archive"
    assert saved_manifest["protocol"]["validation_target_pair_completeness"] == 0.9
    assert saved_manifest["source_file_sha256"]["scripts/run_wdc_block_small.py"]
    assert saved_manifest["source_file_sha256"]["src/product_resolution/data/wdc_block.py"]
    assert saved_results["dataset"]["validation_target_pair_completeness"] == 0.9
    assert saved_manifest["outputs"]["results_json_sha256"]
    assert saved_manifest["outputs"]["report_markdown_sha256"]
    expected_cutoffs = sorted(
        {1, 5, 10, 20} | {value["selected_k"] for value in saved_results["methods"].values()}
    )
    assert saved_manifest["protocol"]["test_cutoffs"] == expected_cutoffs
    assert (
        hashlib.sha256(output.read_bytes()).hexdigest()
        == saved_manifest["outputs"]["results_json_sha256"]
    )
    assert (
        hashlib.sha256(report.read_bytes()).hexdigest()
        == saved_manifest["outputs"]["report_markdown_sha256"]
    )
    member_audit = saved_results["dataset"]["archive_member_audit"]
    assert member_audit["zip_crc_verification"] == "passed_all_members"
    assert member_audit["csv_member_count"] == 5
    assert member_audit["members"]["table_a"]["row_count"] == 3
    assert member_audit["members"]["table_b"]["row_count"] == 2
    for member in member_audit["members"].values():
        assert len(member["sha256"]) == 64
        assert len(member["crc32"]) == 8
        assert member["columns"]
        assert member["dtypes"]
    assert saved_results["dataset"]["source_split_label_counts"]["train"]["negative_pairs"] == 1
    assert (
        saved_results["dataset"]["selected_query_split_label_counts"]["test"]["positive_pairs"] == 1
    )
    report_text = report.read_text(encoding="utf-8")
    assert "origin has not been independently verified" in report_text
    assert "Process RSS MiB" in report_text
    assert "cluster_id comparison is diagnostic only" not in report_text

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


def test_overlapping_wdc_queries_are_split_deterministically_without_labels():
    validation, test, overlap_count = _disjoint_query_ids(
        {"a", "b", "shared-1", "shared-2"},
        {"c", "d", "shared-1", "shared-2"},
    )
    assert overlap_count == 2
    assert validation.isdisjoint(test)
    assert validation | test == {"a", "b", "c", "d", "shared-1", "shared-2"}


def test_wdc_runner_records_query_level_holdout_partition(tmp_path):
    archive = tmp_path / "overlapping-query-splits.zip"
    _synthetic_archive(archive, overlap_test_query=True)
    result = run(str(archive), str(tmp_path / "results.json"))
    assert result["dataset"]["validation_test_query_overlap_before_partition"] == 1
    assert result["dataset"]["overlapping_query_assignment_policy"] == "sha256_sorted_alternation"
    assert result["dataset"]["validation_query_ids"] > 0
    assert result["dataset"]["test_query_ids"] > 0


def test_wdc_runner_rejects_invalid_validation_target(tmp_path):
    import pytest

    archive = tmp_path / "sample.zip"
    _synthetic_archive(archive)
    with pytest.raises(ValueError, match="validation_target"):
        run(str(archive), str(tmp_path / "results.json"), validation_target=float("nan"))


def test_wdc_table_id_namespaces_prevent_false_self_match_filtering():
    query = _namespace_offers(
        [{"offer_id": "65", "brand": "Acme", "title": "Model X headphones"}],
        "A",
    )[0]
    catalogue = _namespace_offers(
        [{"offer_id": "65", "brand": "Acme", "title": "Model X headphones"}],
        "B",
    )
    from product_resolution.retrieval.tfidf_index import TfidfIndex

    found = TfidfIndex().fit(catalogue).search(query, k=1)
    assert query["offer_id"] == "A:65"
    assert found[0]["offer_id"] == "B:65"


def test_wdc_benchmark_uses_explicit_pair_labels_not_cluster_id_equality(tmp_path):
    archive = tmp_path / "misleading-cluster-ids.zip"
    _synthetic_archive(archive, misleading_cluster_ids=True)
    result = run(
        str(archive),
        str(tmp_path / "results.json"),
        validation_target=1.0,
    )
    audit = result["dataset"]["pair_label_cluster_id_audit"]
    assert audit["retrieval_relevance_ground_truth"] == "official split pair labels"
    assert "table-local" in audit["table_cluster_id_policy"]
    assert audit["source_pair_labels_are_used_for_retrieval_fit"] is False
    assert result["dataset"]["validation_target_pair_completeness"] == 1.0
    assert all(
        item["validation_target_reached"] is True
        and item["validation_pair_completeness_at_selected_k"] == 1.0
        for item in result["methods"].values()
    )
