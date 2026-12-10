from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from product_resolution.marketplace_eval.contracts import MarketplaceOffer, load_jsonl
from product_resolution.marketplace_eval.evaluation import (
    candidate_pairs,
    evaluate_locked_test,
)
from product_resolution.marketplace_eval.protocol import (
    create_test_lock,
    select_candidate_depth,
    sha256_file,
    verify_test_lock,
)
from product_resolution.marketplace_eval.splits import (
    assign_domain_splits,
    generate_pair_records,
    retrieve_cross_domain_candidates,
    retrieve_cross_domain_candidates_with_stats,
)
from product_resolution.retrieval.common import identity_features, offer_text


PRODUCTS = {
    "phone": (
        "Apple",
        "iPhone 15 128GB smartphone",
        "Apple iPhone 15 standard edition, 128GB storage",
    ),
    "phone_pro": (
        "Apple",
        "iPhone 15 Pro 256GB smartphone",
        "Apple iPhone 15 Pro premium edition, 256GB storage",
    ),
    "headphones": (
        "Sony",
        "WH-1000XM5 wireless headphones",
        "Sony noise cancelling over-ear headphones",
    ),
}


def synthetic_offers(*, currency_by_product: dict[str, str] | None = None) -> list[MarketplaceOffer]:
    rows = []
    for domain_index in range(15):
        domain = f"merchant{domain_index:02d}.example"
        for product_id, (brand, title, description) in PRODUCTS.items():
            rows.append(
                MarketplaceOffer(
                    source_dataset="synthetic-marketplace",
                    source_release="1.0",
                    offer_id=f"{domain_index}-{product_id}",
                    source_domain=domain,
                    brand=brand,
                    title=title,
                    description=description,
                    price=str(
                        {
                            "phone": 699 + domain_index,
                            "phone_pro": 899 + domain_index,
                            "headphones": 349 + domain_index,
                        }[product_id]
                    ),
                    currency=(currency_by_product or {}).get(product_id, "USD"),
                    observed_at="2026-01-01T00:00:00Z",
                    product_entity_id=product_id,
                    marketplace_id=None,
                    merchant_id=f"merchant-{domain_index}",
                    merchant_name=None,
                    record_sha256=None,
                )
            )
    return rows


def jsonl_payload(offer: MarketplaceOffer) -> dict[str, Any]:
    return {
        "identity": {
            "brand": offer.brand,
            "title": offer.title,
            "description": offer.description,
        },
        "provenance": {
            "source_dataset": offer.source_dataset,
            "source_release": offer.source_release,
            "offer_id": offer.offer_id,
            "source_domain": offer.source_domain,
            "marketplace_id": offer.marketplace_id,
            "merchant_id": offer.merchant_id,
            "merchant_name": offer.merchant_name,
        },
        "observed_price": {
            "price": offer.price,
            "currency": offer.currency,
            "observed_at": offer.observed_at,
        },
        "evaluation_label": {"product_entity_id": offer.product_entity_id},
    }


def test_external_contract_normalizes_domain_and_keeps_source_scoped_ids() -> None:
    one = MarketplaceOffer(
        source_dataset="catalogue",
        source_release="v1",
        offer_id="123",
        source_domain="SHOP.Example.",
        brand="Acme",
        title="Widget A",
        description=None,
        price="10.00",
        currency="USD",
        observed_at=None,
        product_entity_id="p1",
    )
    two = MarketplaceOffer(
        source_dataset="other-catalogue",
        source_release="v1",
        offer_id="123",
        source_domain="shop.example",
        brand="Acme",
        title="Widget A",
        description=None,
        price="10.00",
        currency="USD",
        observed_at=None,
        product_entity_id="p1",
    )
    assert one.source_domain == "shop.example"
    assert one.canonical_offer_id != two.canonical_offer_id
    with pytest.raises(ValueError, match="hostname"):
        MarketplaceOffer(
            source_dataset="catalogue",
            source_release="v1",
            offer_id="bad",
            source_domain="https://shop.example/product/1",
            brand=None,
            title="Widget",
            description=None,
            price=None,
            currency=None,
            observed_at=None,
        )


def test_label_blind_loader_omits_test_entity_labels(tmp_path: Path) -> None:
    offers = synthetic_offers()
    input_path = tmp_path / "offers.jsonl"
    input_path.write_text(
        "\n".join(json.dumps(jsonl_payload(item)) for item in offers) + "\n",
        encoding="utf-8",
    )
    label_blind = load_jsonl(str(input_path), include_labels_for_domains=set())
    assert all(item.product_entity_id is None for item in label_blind)
    split = assign_domain_splits(label_blind)
    development_domains = {
        domain for domain, name in split.assignments.items() if name != "test"
    }
    development = load_jsonl(
        str(input_path),
        include_labels_for_domains=development_domains,
    )
    assert all(
        (item.product_entity_id is not None) == (item.source_domain in development_domains)
        for item in development
    )


def test_domain_splits_are_disjoint_and_entity_identity_may_cross_splits() -> None:
    offers = synthetic_offers()
    first = assign_domain_splits(offers, seed=20261210)
    second = assign_domain_splits(offers, seed=20261210)
    assert first.assignments == second.assignments
    train = {domain for domain, split in first.assignments.items() if split == "train"}
    validation = {domain for domain, split in first.assignments.items() if split == "validation"}
    test = {domain for domain, split in first.assignments.items() if split == "test"}
    assert train and validation and test
    assert not (train & validation or train & test or validation & test)
    product_splits: dict[str, set[str]] = {}
    for offer in offers:
        product_splits.setdefault(offer.product_entity_id or "", set()).add(
            first.assignments[offer.source_domain]
        )
    assert all({"train", "validation", "test"}.issubset(values) for values in product_splits.values())


def test_candidate_retrieval_uses_one_index_and_preserves_minimum_directed_rank() -> None:
    offers = synthetic_offers()
    split = assign_domain_splits(offers)
    test_offers = split.offers_for(offers, "test")
    candidates, stats = retrieve_cross_domain_candidates_with_stats(test_offers, depth=50)
    assert stats["index_record_count"] == len(test_offers)
    assert stats["index_memory_bytes"] > 0
    assert stats["query_count"] == len(test_offers)
    assert candidates
    assert all(1 <= row.retrieval_rank <= 50 for row in candidates)
    assert all(row.query_domain != row.candidate_domain for row in candidates)

    # Gold labels cannot change candidate retrieval.
    label_blind = [
        MarketplaceOffer(
            source_dataset=item.source_dataset,
            source_release=item.source_release,
            offer_id=item.offer_id,
            source_domain=item.source_domain,
            brand=item.brand,
            title=item.title,
            description=item.description,
            price=item.price,
            currency=item.currency,
            observed_at=item.observed_at,
            product_entity_id=None,
        )
        for item in test_offers
    ]
    unlabelled_candidates = retrieve_cross_domain_candidates(label_blind, depth=50)
    assert [
        (row.query_id, row.candidate_id, row.retrieval_rank)
        for row in candidates
    ] == [
        (row.query_id, row.candidate_id, row.retrieval_rank)
        for row in unlabelled_candidates
    ]


def test_candidate_depth_is_selected_only_from_validation_recall() -> None:
    offers = synthetic_offers()
    split = assign_domain_splits(offers)
    validation_offers = split.offers_for(offers, "validation")
    selected, evidence = select_candidate_depth(
        validation_offers,
        depths=[1, 2, 3],
        target_recall=1.0,
    )
    assert selected == 2
    assert evidence["target_validation_candidate_recall"] == 1.0
    assert evidence["shared_index_retrieval_stats"]["query_count"] == len(validation_offers)
    assert all(row["candidate_recall"] is not None for row in evidence["validation_depth_results"])


def test_train_pair_generation_keeps_positive_hard_and_random_negative_strata() -> None:
    offers = synthetic_offers()
    split = assign_domain_splits(offers)
    train_offers = split.offers_for(offers, "train")
    pairs = generate_pair_records(
        train_offers,
        seed=77,
        candidate_depth=100,
        negatives_per_positive=2,
        max_pairs_per_product=100,
    )
    assert any(row.label == 1 for row in pairs)
    assert any(row.negative_stratum == "hard" for row in pairs)
    assert any(row.negative_stratum == "random" for row in pairs)
    assert all(row.query_domain != row.candidate_domain for row in pairs)
    assert len({row.pair_id for row in pairs}) == len(pairs)


def test_identity_features_exclude_price_source_and_gold_labels() -> None:
    offer = synthetic_offers()[0].to_model_offer()
    features = identity_features(offer)
    assert features.brand == offer.brand
    assert features.title == offer.title
    assert features.description == offer.description
    assert not hasattr(features, "offer_id")
    assert not hasattr(features, "price")
    assert not hasattr(features, "product_entity_id")
    assert "merchant" not in offer_text(offer).lower()
    assert "usd" not in offer_text(offer).lower()


class _DeterministicCalibrator:
    def predict_proba(self, scores: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(scores, dtype=float), -30, 30)
        return 1.0 / (1.0 + np.exp(-clipped))


def test_locked_test_evaluation_scores_clusters_and_currency_safe_prices() -> None:
    offers = synthetic_offers()
    split = assign_domain_splits(offers)
    test_offers = split.offers_for(offers, "test")
    candidates = retrieve_cross_domain_candidates(test_offers, depth=50)
    rows = candidate_pairs(test_offers, candidates)
    assert len({row.label for row in rows}) == 2

    def title_score(pair_rows: list[Any]) -> np.ndarray:
        return np.asarray(
            [
                7.0 if row.left.title == row.right.title else -7.0
                for row in pair_rows
            ],
            dtype=float,
        )

    result = evaluate_locked_test(
        test_offers,
        candidates,
        model_name="synthetic-text-rule",
        score_pairs=title_score,
        calibrator=_DeterministicCalibrator(),
        decision_policy={"match_threshold": 0.9, "reject_threshold": 0.1},
        bootstrap_replicates=100,
    )
    assert result["candidate_recall"]["candidate_recall"] == pytest.approx(1.0)
    assert result["cluster_quality"]["pairwise_f1"] == pytest.approx(1.0)
    assert result["same_currency_price_quality"]["precision"] == pytest.approx(1.0)
    assert result["same_currency_price_quality"]["recall"] == pytest.approx(1.0)
    assert result["same_currency_price_quality"]["fx_conversion_applied"] is False
    assert result["observed_price_aggregates"]
    assert all(row["currency"] == "USD" for row in result["observed_price_aggregates"])


def test_missing_merchant_ids_are_not_inferred_from_source_domains() -> None:
    offers = [replace(item, merchant_id=None) for item in synthetic_offers()]
    split = assign_domain_splits(offers)
    test_offers = split.offers_for(offers, "test")
    candidates = retrieve_cross_domain_candidates(test_offers, depth=50)

    def same_title(pair_rows: list[Any]) -> np.ndarray:
        return np.asarray(
            [8.0 if row.left.title == row.right.title else -8.0 for row in pair_rows]
        )

    result = evaluate_locked_test(
        test_offers,
        candidates,
        model_name="domain-only-synthetic",
        score_pairs=same_title,
        calibrator=_DeterministicCalibrator(),
        decision_policy={"match_threshold": 0.9, "reject_threshold": 0.1},
        bootstrap_replicates=100,
    )
    assert result["candidate_recall"]["candidate_recall"] == pytest.approx(1.0)
    assert result["same_currency_price_quality"]["f1"] == pytest.approx(1.0)
    assert result["cross_merchant_candidate_recall"]["status"] == (
        "not_estimable_verified_merchant_ids_missing"
    )
    assert result["cross_merchant_pairwise"]["status"] == (
        "not_estimable_verified_merchant_ids_missing"
    )
    assert result["cross_merchant_price_quality"]["status"] == (
        "not_estimable_verified_merchant_ids_or_cross_merchant_prices_missing"
    )


def test_price_quality_never_pairs_different_currencies() -> None:
    offers = synthetic_offers(currency_by_product={"phone": "USD", "phone_pro": "EUR", "headphones": "GBP"})
    split = assign_domain_splits(offers)
    test_offers = split.offers_for(offers, "test")
    candidates = retrieve_cross_domain_candidates(test_offers, depth=50)

    def same_title(pair_rows: list[Any]) -> np.ndarray:
        return np.asarray([8.0 if row.left.title == row.right.title else -8.0 for row in pair_rows])

    result = evaluate_locked_test(
        test_offers,
        candidates,
        model_name="synthetic-currency-test",
        score_pairs=same_title,
        calibrator=_DeterministicCalibrator(),
        decision_policy={"match_threshold": 0.9, "reject_threshold": 0.1},
        bootstrap_replicates=100,
    )
    assert result["same_currency_price_quality"]["gold_comparable_pairs"] == 9
    assert set(result["same_currency_price_quality"]["currency_breakdown"]) == {
        "USD",
        "EUR",
        "GBP",
    }
    assert result["cross_merchant_price_quality"]["gold_cross_merchant_pairs"] == 9
    assert set(result["cross_merchant_price_quality"]["currency_breakdown"]) == {
        "USD",
        "EUR",
        "GBP",
    }


def test_locked_test_population_is_bound_to_input_and_domain_split(tmp_path: Path) -> None:
    offers = synthetic_offers()
    input_path = tmp_path / "offers.jsonl"
    input_path.write_text(
        "\n".join(json.dumps(jsonl_payload(item)) for item in offers) + "\n",
        encoding="utf-8",
    )
    split = assign_domain_splits(offers)
    lock = create_test_lock(
        input_path=input_path,
        offers=offers,
        split=split,
        candidate_depth=50,
        split_seed=20261210,
    )
    verify_test_lock(lock, input_path=input_path, offers=offers, split=split)
    input_path.write_text(input_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert sha256_file(input_path) != lock["input_sha256"]
    with pytest.raises(ValueError, match="SHA-256"):
        verify_test_lock(lock, input_path=input_path, offers=offers, split=split)
