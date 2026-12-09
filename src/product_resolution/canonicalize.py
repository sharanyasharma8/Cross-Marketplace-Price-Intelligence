"""Conservative HTML and text canonicalization for product descriptions."""

from __future__ import annotations

import re
import unicodedata
from html.parser import HTMLParser

from product_resolution.schema import FeatureProfile, Offer, OfferFeatures

_SPACE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCTUATION = re.compile(r"\s+([,;:!?])")


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.hidden_tags: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        normalized_tag = tag.lower()
        if normalized_tag in {"script", "style", "noscript"}:
            self.hidden_tags.append(normalized_tag)

    def handle_endtag(self, tag: str) -> None:
        normalized_tag = tag.lower()
        for index in range(len(self.hidden_tags) - 1, -1, -1):
            if self.hidden_tags[index] == normalized_tag:
                del self.hidden_tags[index]
                break

    def handle_data(self, data: str) -> None:
        if not self.hidden_tags:
            self.parts.append(data)


def clean_text(value: str | None) -> str:
    """Remove markup, decode entities, normalize Unicode, and collapse whitespace."""
    if value is None:
        return ""
    parser = _TextExtractor()
    parser.feed(value)
    parser.close()
    text = unicodedata.normalize("NFC", " ".join(parser.parts))
    text = _SPACE_BEFORE_PUNCTUATION.sub(r"\1", text)
    return _SPACE.sub(" ", text).strip()


def canonicalize_offer(offer: Offer) -> Offer:
    """Return a cleaned offer while preserving identifiers and source metadata."""
    return Offer(
        offer_id=offer.offer_id,
        brand=clean_text(offer.brand) or None,
        title=clean_text(offer.title) or None,
        description=clean_text(offer.description) or None,
        price=clean_text(offer.price) or None,
        price_currency=clean_text(offer.price_currency) or None,
        product_entity_id=offer.product_entity_id,
        source_fields=offer.source_fields,
    )


def serialize_features(
    features: OfferFeatures,
    profile: FeatureProfile = "identity",
) -> str:
    """Serialize only the three identity fields; price/currency are unsupported."""
    if profile != "identity":
        raise ValueError("Only the identity feature profile is supported.")
    fields = (
        ("brand", features.brand),
        ("title", features.title),
        ("description", features.description),
    )
    serialized_fields: list[str] = []
    for name, value in fields:
        cleaned = clean_text(value)
        if cleaned:
            serialized_fields.append(f"[COL] {name} [VAL] {cleaned}")
    return " ".join(serialized_fields)


def serialize_pair(
    left: OfferFeatures,
    right: OfferFeatures,
    profile: FeatureProfile = "identity",
) -> str:
    """Serialize two identity-only offers for a pairwise matcher."""
    return f"{serialize_features(left, profile)} [SEP] {serialize_features(right, profile)}"
