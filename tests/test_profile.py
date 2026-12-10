from pathlib import Path

from product_resolution.profile import profile_dataset
from product_resolution.schema import (
    BenchmarkConfig,
    BenchmarkSplitMetadata,
    Offer,
    PairwiseExample,
)


def make_pair(left_id: str, right_id: str, label: int = 1, hard: bool = False) -> PairwiseExample:
    config = BenchmarkConfig("pairwise", 80)
    metadata = BenchmarkSplitMetadata(config, "train", "fixture.jsonl", "a" * 64)
    left = Offer(left_id, "Acme", "Phone", "128 GB", "10", "USD", f"entity-{left_id}", {})
    right = Offer(right_id, "Acme", "Phone", "128 GB", "11", "USD", f"entity-{right_id}", {})
    return PairwiseExample(f"{left_id}#{right_id}", left, right, label, hard, metadata, {})


def test_profile_reports_measured_pairwise_counts() -> None:
    rows = [make_pair("a", "b"), make_pair("c", "d", 0, True)]
    result = profile_dataset(rows)
    assert result["record_count"] == 2
    assert result["offer_occurrences"] == 4
    assert result["distinct_offer_count"] == 4
    assert result["positive_count"] == 1
    assert result["negative_count"] == 1
    assert result["hard_negative_distribution"] == {"false": 1, "true": 1}
    assert result["negative_sampling_distribution"] == {
        "hard_negative": 1,
        "random_negative": 0,
    }


def test_profile_writes_json_and_markdown(tmp_path: Path) -> None:
    from product_resolution.profile import write_profile

    json_path, markdown_path = write_profile(
        profile_dataset([make_pair("a", "b")]), tmp_path / "report"
    )
    assert json_path.exists()
    assert markdown_path.exists()
    report = markdown_path.read_text(encoding="utf-8")
    assert "Distinct offers: 2" in report
    assert "Benchmark configuration" in report
    assert "Hard-negative distribution" in report


def test_profile_reports_text_statistics() -> None:
    result = profile_dataset([make_pair("a", "b")])
    assert result["text_length_chars"]["count"] == 2
    assert result["text_length_words"]["max"] > 0


def test_multiclass_profile_reports_unseen_distribution() -> None:
    from product_resolution.schema import MulticlassExample

    config = BenchmarkConfig("multiclass", 80)
    metadata = BenchmarkSplitMetadata(config, "test", "test.jsonl", "b" * 64)
    rows = [
        MulticlassExample(
            Offer("a", "Acme", "Phone", "128 GB", "10", "USD", "p1", {}),
            "p1",
            False,
            metadata,
            {},
        ),
        MulticlassExample(
            Offer("b", "Acme", "Phone", "128 GB", "11", "USD", "p2", {}),
            "p2",
            True,
            metadata,
            {},
        ),
    ]
    profile = profile_dataset(rows)
    assert profile["class_distribution"] == {"p1": 1, "p2": 1}
    assert profile["unseen_distribution"] == {"false": 1, "true": 1}
    assert "hard_negative_distribution" not in profile
