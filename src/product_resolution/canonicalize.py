"""Conservative HTML and text canonicalization for product descriptions."""

from __future__ import annotations

import html
import re
import unicodedata
from html.parser import HTMLParser

from product_resolution.schema import Offer, OfferFeatures

_SPACE = re.compile(r"\\s+")
_SPACE_BEFORE_PUNCTUATION = re.compile(r"\\s+([,;:!?])")


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.hidden = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"script", "style", "noscript"}:
            self.hidden += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript"} and self.hidden:
            self.hidden -= 1

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            self.parts.append(data)


def clean_text(value: str | None) -> str:
    """Remove markup, decode entities, normalize Unicode, and collapse whitespace."""

    if value is None:
        return ""
    parser = _TextExtractor()
    parser.feed(html.unescape(value))
    text = unicodedata.normalize("NFC", " ".join(parser.parts))
    text = _SPACE_BEFORE_PUNCTUATION.sub(r"\\1", text)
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


def serialize_features(features: OfferFeatures, profile: str = "identity") -> str:
    """Serialize allow-listed fields; identity excludes price and currency."""

    if profile not in {"identity", "official"}:
        raise ValueError(f"Unsupported feature profile: {profile}")
    fields: list[tuple[str, str | None]] = [
        ("brand", features.brand),
        ("title", features.title),
        ("description", features.description),
    ]
    if profile == "official":
        fields.extend([("price", features.price), ("priceCurrency", features.price_currency)])
    return " ".join(
        f"[COL] {name} [VAL] {clean_text(value)}"
        for name, value in fields
        if clean_text(value)
    )


def serialize_pair(left: OfferFeatures, right: OfferFeatures, profile: str = "identity") -> str:
    """Serialize two feature-safe offers for a pairwise matcher."""

    return f"{serialize_features(left, profile)} [SEP] {serialize_features(right, profile)}"
