from __future__ import annotations

from product_resolution.external.contracts import (
    ExternalOffer,
    IdentityAttributes,
    ObservedPrice,
    SourceProvenance,
)


def test_external_contract_has_explicit_feature_and_non_feature_groups() -> None:
    offer = ExternalOffer(
        identity=IdentityAttributes("Acme", "Widget", "Blue widget"),
        provenance=SourceProvenance(
            source_dataset="dataset",
            source_release="release-1",
            offer_id="42",
            source_domain="shop.example",
            merchant_name="Example Shop",
        ),
        observed_price=ObservedPrice("12.50", "USD", "2026-01-02T03:04:05Z"),
    )
    assert offer.predictive_identity() == IdentityAttributes("Acme", "Widget", "Blue widget")
    assert set(offer.predictive_identity().__dataclass_fields__) == {
        "brand",
        "title",
        "description",
    }
    assert offer.provenance.source_domain == "shop.example"
    assert offer.observed_price.price == "12.50"
    assert offer.observed_price.currency == "USD"
    assert offer.evaluation_label is None
