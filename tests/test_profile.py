from pathlib import Path

from product_resolution.profile import profile_dataset, write_profile
from product_resolution.schema import PairwiseExample

from tests.test_validation import pair


def test_profile_reports_measured_pairwise_counts() -> None:
    rows = [pair("a#b", "a", "b"), pair("c#d", "c", "d", 0, True)]
    result = profile_dataset(rows)
    assert result["record_count"] == 2
    assert result["offer_occurrences"] == 4
    assert result["distinct_offer_count"] == 4
    assert result["positive_count"] == 1
    assert result["negative_count"] == 1
    assert result["hard_negative_or_unseen_distribution"] == {False: 1, True: 1}


def test_profile_writes_json_and_markdown(tmp_path: Path) -> None:
    from product_resolution.profile import write_profile

    rows = [pair("a#b", "a", "b")]
    json_path, markdown_path = write_profile(profile_dataset(rows), tmp_path / "report")
    assert json_path.exists()
    assert markdown_path.exists()
    assert "Distinct offers: 2" in markdown_path.read_text(encoding="utf-8")


def test_profile_reports_text_statistics() -> None:
    result = profile_dataset([pair("a#b", "a", "b")])
    assert result["text_length_chars"]["count"] == 2
    assert result["text_length_words"]["max"] > 0
