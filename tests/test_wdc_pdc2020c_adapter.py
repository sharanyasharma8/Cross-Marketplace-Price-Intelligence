from __future__ import annotations

import pytest

from product_resolution.external.wdc_pdc2020c import pdc_record_to_external_offer


def test_pdc_record_adapter_separates_identity_provenance_price_and_label() -> None:
    record = {
        "id": 123,
        "cluster_id": "entity-7",
        "brand": "Acme",
        "title": "Widget",
        "description": "Green",
        "price": "1,234.50",
        "priceCurrency": "USD",
        "url": "https://Shop.Example/private/path?tracking=secret",
    }
    offer = pdc_record_to_external_offer(
        record,
        corpus_sha256="a" * 64,
        source_member="wdcproducts_corpus_with_url.json.gz",
        row_number=19,
    )
    assert offer.predictive_identity().brand == "Acme"
    assert offer.predictive_identity().title == "Widget"
    assert offer.provenance.offer_id == "123"
    assert offer.provenance.source_domain == "shop.example"
    assert offer.provenance.merchant_id is None
    assert offer.provenance.marketplace_id is None
    assert offer.observed_price.price == "1,234.50"
    assert offer.observed_price.currency == "USD"
    assert offer.observed_price.observed_at is None
    assert offer.evaluation_label is not None
    assert offer.evaluation_label.product_entity_id == "entity-7"
    assert "secret" not in repr(offer)
    assert "private/path" not in repr(offer)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"corpus_sha256": "BAD", "source_member": "corpus.gz", "row_number": 1}, "SHA-256"),
        (
            {"corpus_sha256": "a" * 64, "source_member": "../outside", "row_number": 1},
            "safe relative",
        ),
        (
            {"corpus_sha256": "a" * 64, "source_member": "corpus.gz", "row_number": 0},
            "positive integer",
        ),
        (
            {"corpus_sha256": "a" * 64, "source_member": "corpus.gz", "row_number": 1.5},
            "positive integer",
        ),
    ],
)
def test_pdc_record_adapter_rejects_bad_provenance(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        pdc_record_to_external_offer({"id": "42"}, **kwargs)  # type: ignore[arg-type]


def test_pdc_record_adapter_keeps_missing_optional_metadata_null() -> None:
    offer = pdc_record_to_external_offer(
        {"id": "42", "url": None},
        corpus_sha256="b" * 64,
        source_member="corpus.gz",
        row_number=1,
    )
    assert offer.identity.brand is None
    assert offer.provenance.source_domain is None
    assert offer.observed_price.price is None
    assert offer.observed_price.currency is None
    assert offer.evaluation_label is None
