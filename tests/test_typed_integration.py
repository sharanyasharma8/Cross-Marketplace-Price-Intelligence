from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from product_resolution.experiments.pairwise import run_pairwise_experiment
from product_resolution.price_intelligence.aggregation import aggregate_prices
from product_resolution.retrieval.common import get_value, identity_features
from product_resolution.retrieval.tfidf_index import TfidfIndex
from product_resolution.schema import (
    BenchmarkConfig,
    BenchmarkSplitMetadata,
    Offer,
    OfferFeatures,
    PairwiseExample,
)


def _offer(
    offer_id: str,
    title: str,
    entity: str,
    price: str,
    currency: str,
) -> Offer:
    return Offer(
        offer_id=offer_id,
        brand="Acme",
        title=title,
        description="Wireless audio product",
        price=price,
        price_currency=currency,
        product_entity_id=entity,
        source_fields={"cluster_id": "metadata-only", "label": 1, "pair_id": "metadata-only"},
    )


def _pair(
    split: str,
    number: int,
    label: int,
    left_title: str,
    right_title: str,
    left_entity: str,
    right_entity: str,
) -> PairwiseExample:
    config = BenchmarkConfig("pairwise", 80, "small", "unseen")
    metadata = BenchmarkSplitMetadata(
        config=config,
        split=split,
        source_file=f"{split}.jsonl.gz",
        source_sha256=f"{split}-digest",
    )
    left = _offer(f"{split}-left-{number}", left_title, left_entity, "100", "USD")
    right = _offer(f"{split}-right-{number}", right_title, right_entity, "120", "USD")
    return PairwiseExample(
        pair_id=f"{left.offer_id}#{right.offer_id}",
        left=left,
        right=right,
        label=label,
        is_hard_negative=label == 0,
        metadata=metadata,
        source_fields={"label": label, "cluster_id": "not-a-feature"},
    )


def _splits() -> tuple[list[PairwiseExample], list[PairwiseExample], list[PairwiseExample]]:
    train = [
        _pair("train", 1, 1, "Acme X100 headphones", "Acme X100 headphones", "p1", "p1"),
        _pair("train", 2, 0, "Acme X100 headphones", "Acme X200 headphones", "p2", "p3"),
        _pair("train", 3, 1, "Acme Z300 speaker", "Acme Z300 speaker", "p4", "p4"),
        _pair("train", 4, 0, "Acme Z300 speaker", "Acme Z400 speaker", "p5", "p6"),
    ]
    validation = [
        _pair("validation", 1, 1, "Acme X500 headphones", "Acme X500 headphones", "v1", "v1"),
        _pair("validation", 2, 0, "Acme X500 headphones", "Acme X600 headphones", "v2", "v3"),
        _pair("validation", 3, 1, "Acme Z700 speaker", "Acme Z700 speaker", "v4", "v4"),
        _pair("validation", 4, 0, "Acme Z700 speaker", "Acme Z800 speaker", "v5", "v6"),
    ]
    test = [
        _pair("test", 1, 1, "Acme X900 headphones", "Acme X900 headphones", "t1", "t1"),
        _pair("test", 2, 0, "Acme X900 headphones", "Acme X910 headphones", "t2", "t3"),
    ]
    return train, validation, test


def test_typed_offer_fields_resolve_canonical_aliases() -> None:
    offer = _offer("typed-1", "Acme X100 headphones", "product-1", "99", "INR")
    assert get_value(offer, "id") == "typed-1"
    assert get_value(offer, "cluster_id") == "product-1"
    assert get_value(offer, "priceCurrency") == "INR"


def test_tfidf_retrieval_accepts_typed_offers() -> None:
    left = _offer("left", "Acme X100 headphones", "p1", "99", "INR")
    right = _offer("right", "Acme X100 wireless headphones", "p1", "100", "INR")
    other = _offer("other", "Acme X200 speaker", "p2", "150", "INR")
    index = TfidfIndex().fit([right, other])
    results = index.search(left, k=2)
    assert results
    assert results[0]["offer_id"] == "right"


def test_identity_features_exclude_all_non_identity_fields() -> None:
    offer = _offer("secret-id", "Acme X100 headphones", "secret-entity", "999", "USD")
    features = identity_features(offer)
    assert isinstance(features, OfferFeatures)
    assert features.brand == "Acme"
    assert getattr(features, "price", None) is None
    assert getattr(features, "price_currency", None) is None
    assert "secret-id" not in repr(features)
    assert "secret-entity" not in repr(features)
    assert "999" not in repr(features)
    assert "USD" not in repr(features)


def test_price_aggregation_reads_price_currency_and_keeps_currencies_separate() -> None:
    first = _offer("a", "Acme X100 headphones", "entity-1", "100", "USD")
    second = _offer("b", "Acme X100 headphones", "entity-1", "120", "USD")
    third = _offer("c", "Acme X100 headphones", "entity-1", "8300", "INR")
    rows = aggregate_prices(
        [first, second, third],
        entity_ids={"a": "resolved-1", "b": "resolved-1", "c": "resolved-1"},
    )
    assert len(rows) == 2
    assert {row["currency"] for row in rows} == {"USD", "INR"}


def test_pairwise_experiment_rejects_seen_evaluation_before_scoring(tmp_path: Path) -> None:
    import pytest

    train, validation, test = _splits()
    seen_config = BenchmarkConfig("pairwise", 80, "small", "seen")

    def mark_seen(rows):
        return [
            replace(row, metadata=replace(row.metadata, config=seen_config))
            for row in rows
        ]

    class NeverScore:
        def score_pairs(self, pairs):
            raise AssertionError("Unsafe seen evaluation must be rejected before scoring.")

    with pytest.raises(ValueError, match="requires evaluation='unseen'"):
        run_pairwise_experiment(
            mark_seen(train),
            mark_seen(validation),
            mark_seen(test),
            NeverScore(),
            artifact_dir=tmp_path / "artifacts",
            output_path=tmp_path / "unsafe.json",
        )


def test_pairwise_experiment_runs_calibration_clustering_and_price_outputs(
    tmp_path: Path,
) -> None:
    train, validation, test = _splits()

    class FeatureScorer:
        def score_pairs(self, pairs):
            assert all(isinstance(left, OfferFeatures) for left, _ in pairs)
            assert all(not hasattr(left, "offer_id") for left, _ in pairs)
            assert all(getattr(left, "price", None) is None for left, _ in pairs)
            assert all(getattr(left, "price_currency", None) is None for left, _ in pairs)
            return [5.0 if left.title == right.title else -5.0 for left, right in pairs]

    scorer = FeatureScorer()

    output_path = tmp_path / "pairwise-results.json"
    result = run_pairwise_experiment(
        train,
        validation,
        test,
        scorer,
        artifact_dir=tmp_path / "artifacts",
        output_path=output_path,
        seed=2026,
        calibration_method="temperature",
    )
    assert output_path.exists()
    loaded = json.loads(output_path.read_text(encoding="utf-8"))
    assert loaded["clustering"]["offer_count"] == 4
    assert loaded["observed_offer_price_summaries"]
    assert result["calibration"]["validation"]["brier_score"] >= 0
    assert (
        result["decision_policy"]["match_threshold"] > result["decision_policy"]["reject_threshold"]
    )
