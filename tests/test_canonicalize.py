from product_resolution.canonicalize import (
    canonicalize_offer,
    clean_text,
    serialize_features,
)
from product_resolution.schema import Offer, OfferFeatures, offer_to_features


def test_clean_text_removes_html_and_decodes_entities() -> None:
    assert clean_text("<b>Phone</b>&nbsp; &amp; tablet") == "Phone & tablet"


def test_clean_text_normalizes_whitespace_and_unicode() -> None:
    assert clean_text("Cafe\u0301\n\t  Phone") == "Café Phone"


def test_clean_text_drops_script_and_style_content() -> None:
    assert clean_text("A<script>bad()</script><style>.x{}</style>B") == "A B"


def test_clean_text_preserves_product_identifiers_and_specifications() -> None:
    value = "Model-X USB-C 2.4GHz 128 GB 10 x 20 mm, 2-pack"
    assert clean_text(value) == value


def test_clean_text_keeps_meaningful_punctuation() -> None:
    assert clean_text("Red / Blue, 2-pack; 128 GB!") == "Red / Blue, 2-pack; 128 GB!"


def test_canonicalize_offer_preserves_metadata() -> None:
    offer = Offer("o1", "<b>Acme</b>", "Phone&nbsp;X", None, "10", "USD", "p1", {"id": "o1"})
    result = canonicalize_offer(offer)
    assert result.brand == "Acme"
    assert result.title == "Phone X"
    assert result.offer_id == "o1"
    assert result.product_entity_id == "p1"
    assert result.source_fields == {"id": "o1"}


def test_identity_serialization_never_emits_price_or_currency() -> None:
    features = OfferFeatures("Acme", "Phone X", "128 GB", "123.45", "USD")
    text = serialize_features(features)
    assert "brand" in text and "title" in text and "description" in text
    assert "123.45" not in text and "USD" not in text


def test_official_serialization_can_include_price_and_currency() -> None:
    features = OfferFeatures("Acme", "Phone X", "128 GB", "123.45", "USD")
    text = serialize_features(features, "official")
    assert "123.45" in text and "USD" in text


def test_serialization_rejects_unknown_profile() -> None:
    import pytest

    with pytest.raises(ValueError, match="Unsupported feature profile"):
        serialize_features(OfferFeatures("Acme", "Phone", None), "debug")


def test_identity_offer_features_exclude_prices() -> None:
    offer = Offer("o1", "Acme", "Phone", None, "123", "USD", "p1", {})
    features = offer_to_features(offer)
    assert features.price is None and features.price_currency is None


def test_clean_text_does_not_leak_after_mismatched_hidden_tag() -> None:
    assert clean_text("<script>secret</style>must stay hidden</script>Visible") == "Visible"


def test_clean_text_preserves_markup_written_as_html_entities() -> None:
    assert clean_text("&lt;script&gt;literal product text") == "<script>literal product text"
