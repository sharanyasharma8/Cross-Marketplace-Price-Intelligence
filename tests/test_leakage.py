from dataclasses import asdict

from product_resolution.schema import Offer, offer_to_features


def test_identity_feature_allow_list_has_only_safe_fields() -> None:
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
    assert set(asdict(features)) == {"brand", "title", "description", "price", "price_currency"}
    assert features.price is None
    assert features.price_currency is None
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


def test_official_profile_adds_only_price_and_currency() -> None:
    offer = Offer(
        "offer-id-secret",
        "Acme",
        "Phone",
        "128 GB",
        "10",
        "USD",
        "cluster-secret",
        {},
    )
    features = offer_to_features(offer, "official")
    assert features.price == "10"
    assert features.price_currency == "USD"
    assert "offer-id-secret" not in repr(features)
    assert "cluster-secret" not in repr(features)


def test_invalid_profile_is_rejected() -> None:
    import pytest

    offer = Offer("o", "Acme", "Phone", None, None, None, "p", {})
    with pytest.raises(ValueError):
        offer_to_features(offer, "cluster_id")  # type: ignore[arg-type]


def test_predictive_features_do_not_have_identifier_attributes() -> None:
    offer = Offer("o", "Acme", "Phone", None, None, None, "p", {})
    features = offer_to_features(offer)
    assert not hasattr(features, "offer_id")
    assert not hasattr(features, "product_entity_id")
    assert not hasattr(features, "source_fields")


def test_identity_features_cannot_copy_pair_or_test_metadata() -> None:
    offer = Offer(
        "o",
        "Acme",
        "Phone",
        "details",
        None,
        None,
        "p",
        {"pair_id": "p1", "label": 1, "unseen": True, "is_hard_negative": True},
    )
    assert asdict(offer_to_features(offer)) == {
        "brand": "Acme",
        "title": "Phone",
        "description": "details",
        "price": None,
        "price_currency": None,
    }
