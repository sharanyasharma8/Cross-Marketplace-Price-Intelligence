from __future__ import annotations

import pytest

from scripts.evaluate_frozen_price_intelligence import price_comparison_metrics


def test_price_comparison_metrics_score_only_same_product_same_currency_pairs() -> None:
    offers = [
        {"id": "a", "price": "10", "priceCurrency": "USD"},
        {"id": "b", "price": "20", "price_currency": "USD"},
        {"id": "c", "price": "30", "priceCurrency": "USD"},
        {"id": "d", "price": "40", "priceCurrency": "EUR"},
        {"id": "e", "price": "50", "priceCurrency": "EUR"},
        {"id": "f", "price": "60", "priceCurrency": "INR"},
    ]
    true_entities = {
        "a": "product-1",
        "b": "product-1",
        "c": "product-2",
        "d": "product-3",
        "e": "product-3",
        "f": "product-1",
    }
    predicted_entities = {
        "a": "cluster-1",
        "b": "cluster-1",
        "c": "cluster-1",
        "d": "cluster-2",
        "e": "cluster-2",
        "f": "cluster-1",
    }

    result = price_comparison_metrics(offers, true_entities, predicted_entities)

    assert result["gold_comparable_price_pairs"] == 2
    assert result["predicted_comparable_price_pairs"] == 2
    assert result["correct_price_pairs"] == 2
    assert result["false_price_pairs"] == 0
    assert result["missed_price_pairs"] == 0
    assert result["price_pair_precision"] == 1.0
    assert result["price_pair_recall"] == 1.0
    assert result["price_pair_f1"] == 1.0


def test_price_comparison_metrics_counts_wrong_same_currency_merges() -> None:
    offers = [
        {"id": "a", "price": "10", "priceCurrency": "USD"},
        {"id": "b", "price": "20", "priceCurrency": "USD"},
        {"id": "c", "price": "30", "priceCurrency": "USD"},
        {"id": "d", "price": "40", "priceCurrency": "EUR"},
        {"id": "e", "price": "50", "priceCurrency": "EUR"},
    ]
    true_entities = {
        "a": "product-1",
        "b": "product-1",
        "c": "product-2",
        "d": "product-3",
        "e": "product-3",
    }
    predicted_entities = {
        "a": "cluster-1",
        "b": "cluster-1",
        "c": "cluster-1",
        "d": "cluster-2",
        "e": "cluster-2",
    }

    result = price_comparison_metrics(offers, true_entities, predicted_entities)

    assert result["gold_comparable_price_pairs"] == 2
    assert result["predicted_comparable_price_pairs"] == 4
    assert result["correct_price_pairs"] == 2
    assert result["false_price_pairs"] == 2
    assert result["missed_price_pairs"] == 0
    assert result["price_pair_precision"] == 0.5
    assert result["price_pair_recall"] == 1.0
    assert result["price_pair_f1"] == pytest.approx(2 / 3)


def test_price_comparison_metrics_excludes_unknown_currency_and_invalid_price() -> None:
    offers = [
        {"id": "a", "price": "10", "priceCurrency": "USD"},
        {"id": "b", "price": "20", "priceCurrency": "USD"},
        {"id": "c", "price": "30", "priceCurrency": "unknown"},
        {"id": "d", "price": "not-a-price", "priceCurrency": "USD"},
    ]
    true_entities = {identifier: "product-1" for identifier in ("a", "b", "c", "d")}
    predicted_entities = {identifier: "cluster-1" for identifier in true_entities}

    result = price_comparison_metrics(offers, true_entities, predicted_entities)

    assert result["price_eligible_offer_count"] == 2
    assert result["unknown_or_invalid_price_or_currency_offer_count"] == 2
    assert result["gold_comparable_price_pairs"] == 1
    assert result["predicted_comparable_price_pairs"] == 1
    assert result["price_pair_f1"] == 1.0
    assert result["fx_conversion_applied"] is False
    assert result["inferred_prices_used"] is False
