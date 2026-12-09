from __future__ import annotations

import hashlib

import pandas as pd
import pytest
from scripts.render_wdc_block_dense_hybrid_report import (
    _selection_max_k,
    render_report_file,
)
from scripts.run_wdc_block_dense_hybrid import (
    EXPECTED_ARCHIVE,
    EXPECTED_SOURCE_URL,
    _identity_records,
    _selected_k,
    _verify_official_archive,
    reciprocal_rank_fusion,
)


def test_identity_records_expose_only_allowed_text_and_lookup_id() -> None:
    frame = pd.DataFrame(
        [
            {
                "offer_id": "42",
                "brand": "Acme",
                "title": "Router X100",
                "description": "Wi-Fi 7",
                "price": "0.01",
                "priceCurrency": "JPY",
                "category": "leak",
                "cluster_id": "entity-leak",
                "model_number": "OTHER-999",
            }
        ]
    )
    rows = _identity_records(frame, "B")
    assert rows == [
        {
            "offer_id": "B:42",
            "brand": "Acme",
            "title": "Router X100",
            "description": "Wi-Fi 7",
        }
    ]


def test_rrf_is_deterministic_and_deduplicates_candidates() -> None:
    lexical = [
        {"offer_id": "B:z", "score": 0.9, "offer": {"id": "z"}},
        {"offer_id": "B:a", "score": 0.8, "offer": {"id": "a"}},
        {"offer_id": "B:z", "score": 0.7, "offer": {"id": "z"}},
    ]
    dense = [
        {"offer_id": "B:a", "score": 0.99, "offer": {"id": "a"}},
        {"offer_id": "B:b", "score": 0.98, "offer": {"id": "b"}},
    ]
    first = reciprocal_rank_fusion(
        lexical,
        dense,
        rrf_constant=30,
        lexical_weight=1.0,
        dense_weight=1.0,
        k=3,
    )
    second = reciprocal_rank_fusion(
        lexical,
        dense,
        rrf_constant=30,
        lexical_weight=1.0,
        dense_weight=1.0,
        k=3,
    )
    assert [row["offer_id"] for row in first] == ["B:a", "B:z", "B:b"]
    assert first == second
    assert len({row["offer_id"] for row in first}) == len(first)


def test_rrf_rejects_invalid_constants_weights_and_depth() -> None:
    rows = [{"offer_id": "B:a", "score": 1.0, "offer": {}}]
    with pytest.raises(ValueError, match="positive"):
        reciprocal_rank_fusion(rows, rows, rrf_constant=0, lexical_weight=1, dense_weight=1, k=1)
    with pytest.raises(ValueError, match="positive"):
        reciprocal_rank_fusion(rows, rows, rrf_constant=10, lexical_weight=0, dense_weight=1, k=1)
    with pytest.raises(ValueError, match="positive"):
        reciprocal_rank_fusion(rows, rows, rrf_constant=10, lexical_weight=1, dense_weight=1, k=0)


def test_validation_selects_smallest_k_meeting_target() -> None:
    metrics = {
        "by_k": {
            "1": {"pair_completeness_at_k": 0.80},
            "2": {"pair_completeness_at_k": 0.995},
            "3": {"pair_completeness_at_k": 1.00},
        }
    }
    assert _selected_k(metrics, 1.00, max_k=3) == (3, True)


def test_validation_preserves_maximum_when_no_cutoff_reaches_target() -> None:
    metrics = {
        "by_k": {
            "1": {"pair_completeness_at_k": 0.80},
            "2": {"pair_completeness_at_k": 0.995},
            "3": {"pair_completeness_at_k": 0.999},
        }
    }
    assert _selected_k(metrics, 1.00, max_k=3) == (3, False)


def _report_fixture() -> dict:
    def metric(found: int, total: int, labelled: int, mrr: float) -> dict:
        return {
            "positive_labelled_candidates_retrieved": found,
            "positive_labelled_pairs_denominator": total,
            "labelled_candidate_precision_denominator": labelled,
            "candidate_precision_labelled_at_k": found / labelled,
            "pair_completeness_at_k": found / total,
            "mrr_at_k": mrr,
            "mean_query_recall_at_k": found / total,
            "labelled_candidate_coverage_at_k": 0.01,
        }

    names = (
        "lexical_tfidf_word_char",
        "dense_numpy_exact",
        "dense_faiss_exact",
        "hybrid_rrf",
    )
    val = {
        "lexical_tfidf_word_char": metric(130, 131, 219, 0.0903),
        "dense_numpy_exact": metric(49, 131, 96, 0.0310),
        "dense_faiss_exact": metric(49, 131, 96, 0.0310),
        "hybrid_rrf": metric(130, 131, 217, 0.0825),
    }
    test = {
        "lexical_tfidf_word_char": metric(495, 497, 1905, 0.1389),
        "dense_numpy_exact": metric(244, 497, 982, 0.0447),
        "dense_faiss_exact": metric(244, 497, 982, 0.0447),
        "hybrid_rrf": metric(495, 497, 1899, 0.1240),
    }
    return {
        "dataset": {
            "github_actions_run_id": "48300822777",
            "git_commit_sha": "fixture-sha",
            "archive_name": "fixture.zip",
            "archive_sha256": "a" * 64,
            "table_a_records": 5000,
            "table_b_records": 5000,
            "validation_query_ids": 206,
            "test_query_ids": 993,
            "validation_test_query_overlap_before_partition": 13,
            "source_split_label_counts": {
                "test": {
                    "distinct_query_offers": 1000,
                    "pair_rows": 4500,
                    "positive_pairs": 500,
                    "negative_pairs": 4000,
                }
            },
            "selected_query_split_label_counts": {
                "validation": {"pair_rows": 326, "positive_pairs": 131, "negative_pairs": 195},
                "test": {"pair_rows": 4469, "positive_pairs": 497, "negative_pairs": 3972},
            },
            "archive_member_audit": {"zip_crc_verification": "passed_all_members"},
        },
        "selection": {
            "validation_target_pair_completeness": 0.995,
            "cutoffs_evaluated": [1, 2, 3],
            "rrf": {"rrf_constant": 10, "lexical_weight": 2.0, "dense_weight": 1.0},
            "method_selected_k": {name: {"k": 3, "target_reached": False} for name in names},
        },
        "validation_metrics": {name: {"by_k": {"3": val[name]}} for name in names},
        "methods": {name: {"test_metrics": {"by_k": {"3": test[name]}}} for name in names},
    }


def test_selected_k_can_meet_target_beyond_original_k50_cap() -> None:
    metrics = {
        "by_k": {
            str(k): {"pair_completeness_at_k": 0.994 if k < 87 else 0.995} for k in range(1, 201)
        }
    }
    assert _selected_k(metrics, 0.995, max_k=200) == (87, True)


def test_selected_k_preserves_k200_when_validation_target_is_unmet() -> None:
    metrics = {"by_k": {str(k): {"pair_completeness_at_k": 0.994} for k in range(1, 201)}}
    assert _selected_k(metrics, 0.995, max_k=200) == (200, False)


def test_report_renderer_derives_maximum_from_saved_cutoffs() -> None:
    assert _selection_max_k({"cutoffs_evaluated": list(range(1, 201))}) == 200


def test_report_renderer_rejects_inconsistent_explicit_maximum() -> None:
    with pytest.raises(ValueError, match="must equal"):
        _selection_max_k({"cutoffs_evaluated": [1, 2, 3], "max_k": 50})


def test_report_is_regenerated_from_saved_json_without_retrieval(tmp_path) -> None:
    import json

    result = _report_fixture()
    input_path = tmp_path / "saved-result.json"
    output_path = tmp_path / "supplementary-report.md"
    source_json = json.dumps(result, sort_keys=True)
    input_path.write_text(source_json, encoding="utf-8")

    report = render_report_file(input_path, output_path)

    assert output_path.read_text(encoding="utf-8") == report
    assert input_path.read_text(encoding="utf-8") == source_json
    assert "Validation metrics at K=3" in report
    assert "Derived-test results" in report
    assert "both remain below the 99.5% threshold" in report
    assert "## Original workflow recovery" in report
    assert "concluded with a failure during its inline Markdown-rendering step" in report
    assert "post-hoc" in report


def test_official_archive_verification_pins_source_and_bytes(tmp_path, monkeypatch) -> None:
    import scripts.run_wdc_block_dense_hybrid as benchmark

    archive = tmp_path / EXPECTED_ARCHIVE
    archive.write_bytes(b"verified official archive fixture")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    monkeypatch.setattr(benchmark, "EXPECTED_ARCHIVE_SHA256", digest)
    manifest = {
        "source_url": EXPECTED_SOURCE_URL,
        "sha256": digest,
        "archive_size_bytes": archive.stat().st_size,
    }

    _verify_official_archive(archive, manifest)

    archive.write_bytes(b"changed bytes")
    with pytest.raises(ValueError, match="pinned SHA-256"):
        _verify_official_archive(archive, manifest)

    archive.write_bytes(b"verified official archive fixture")
    wrong_source = {**manifest, "source_url": "https://example.invalid/archive.zip"}
    with pytest.raises(ValueError, match="canonical source"):
        _verify_official_archive(archive, wrong_source)
