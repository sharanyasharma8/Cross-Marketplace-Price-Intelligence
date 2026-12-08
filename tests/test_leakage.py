from dataclasses import asdict

import pytest

from product_resolution.schema import Offer, offer_to_features


def test_predictive_feature_type_contains_only_identity_fields() -> None:
    offer = Offer(
        "offer-secret",
        "Acme",
        "Router X",
        "Wi-Fi 6, 128 MB",
        "999.00",
        "USD",
        "cluster-secret",
        {
            "pair_id": "pair-secret",
            "label": 1,
            "is_hard_negative": False,
            "unseen": True,
            "cluster_id": "cluster-secret",
        },
    )
    features = offer_to_features(offer)
    assert asdict(features) == {
        "brand": "Acme",
        "title": "Router X",
        "description": "Wi-Fi 6, 128 MB",
    }
    serialized = repr(features)
    for restricted in (
        "offer-secret",
        "cluster-secret",
        "pair-secret",
        "label",
        "is_hard_negative",
        "unseen",
        "999.00",
        "USD",
    ):
        assert restricted not in serialized


def test_non_identity_feature_profile_is_rejected() -> None:
    offer = Offer("offer-id", "Acme", "Phone", "128 GB", "10", "USD", "entity-id", {})
    with pytest.raises(ValueError, match="identity"):
        offer_to_features(offer, "official")  # type: ignore[arg-type]


def test_predictive_features_do_not_have_metadata_or_price_attributes() -> None:
    offer = Offer("o", "Acme", "Phone", None, "42", "GBP", "p", {})
    features = offer_to_features(offer)
    assert not hasattr(features, "offer_id")
    assert not hasattr(features, "product_entity_id")
    assert not hasattr(features, "source_fields")
    assert not hasattr(features, "price")
    assert not hasattr(features, "price_currency")


def test_empirical_pairwise_evaluation_rejects_source_overlapping_modes() -> None:
    from product_resolution.schema import (
        BenchmarkConfig,
        require_approved_empirical_evaluation,
    )

    require_approved_empirical_evaluation(
        BenchmarkConfig("pairwise", 80, "small", "unseen")
    )
    blocked_configs = (
        BenchmarkConfig("pairwise", 80, "small", "seen"),
        BenchmarkConfig("pairwise", 80, "small", "half-seen"),
    )
    for config in blocked_configs:
        with pytest.raises(ValueError, match="Only unseen WDC Products"):
            require_approved_empirical_evaluation(config)
