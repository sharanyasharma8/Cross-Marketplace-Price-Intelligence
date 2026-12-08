"""Shared helpers for retrieval and safe model feature construction."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from product_resolution.schema import Offer, OfferFeatures, offer_to_features

_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "offer_id": ("offer_id", "id"),
    "id": ("offer_id", "id"),
    "product_entity_id": ("product_entity_id", "cluster_id"),
    "cluster_id": ("product_entity_id", "cluster_id"),
    "price_currency": ("price_currency", "priceCurrency"),
    "priceCurrency": ("price_currency", "priceCurrency"),
}


def get_value(record: Any, name: str, default: Any = None) -> Any:
    """Read canonical or legacy field names from mappings and typed objects."""
    names = _FIELD_ALIASES.get(name, (name,))
    for candidate in names:
        if isinstance(record, Mapping):
            value = record.get(candidate)
        else:
            value = getattr(record, candidate, None)
        if value is not None:
            return value
    return default


def offer_id(record: Any) -> str:
    """Return a non-empty canonical offer identifier."""
    value = _feature_text(get_value(record, "offer_id"))
    if value is None:
        raise ValueError("Each offer must contain a non-empty 'offer_id' or 'id'.")
    return value


def _feature_text(value: Any) -> str | None:
    """Convert scalar feature values while treating common null sentinels as missing."""
    if value is None or isinstance(value, (Mapping, list, tuple, set)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "<na>", "nat"}:
        return None
    return text


def identity_features(record: Any) -> OfferFeatures:
    """Create a model-safe identity feature object with no IDs, labels or prices."""
    if isinstance(record, OfferFeatures):
        return OfferFeatures(
            brand=record.brand,
            title=record.title,
            description=record.description,
        )
    if isinstance(record, Offer):
        return offer_to_features(record, profile="identity")
    return OfferFeatures(
        brand=_feature_text(get_value(record, "brand")),
        title=_feature_text(get_value(record, "title")),
        description=_feature_text(get_value(record, "description")),
    )


def offer_text(record: Any, include_price: bool = False) -> str:
    """Build retrieval text from identity fields; prices are opt-in only."""
    fields = ("brand", "title", "description", "category", "product_type")
    parts = []
    for field in fields:
        value = get_value(record, field)
        if value is not None and str(value).strip():
            parts.append(f"{field}: {str(value).strip()}")
    if include_price:
        price = get_value(record, "price")
        currency = get_value(record, "price_currency")
        if price is not None and str(price).strip():
            parts.append(f"price: {price}")
        if currency is not None and str(currency).strip():
            parts.append(f"currency: {currency}")
    raw_text = " ".join(parts)
    model_codes = re.findall(r"\b[A-Za-z]{1,8}[-]?[A-Za-z0-9]*\d[A-Za-z0-9.-]*\b", raw_text)
    for code in model_codes:
        canonical = re.sub(r"[^a-z0-9]", "", code.lower())
        if canonical:
            parts.append(f"modelcode {canonical}")
    return " ".join(parts)


def normalise_text(value: Any) -> str:
    if value is None:
        return ""
    text_value = str(value).lower()
    text_value = re.sub(r"\s+", " ", text_value)
    return text_value.strip()


def unique_records(records: Sequence[Any]) -> tuple[list[Any], list[str]]:
    """Keep the first identical-ID record, rejecting conflicting identity payloads.

    Non-identity metadata (for example price observations) may differ between
    duplicate rows. Retrieval text may not: silently selecting one conflicting
    title or brand would make index contents dependent on input order.
    """
    seen: dict[str, str] = {}
    unique: list[Any] = []
    ids: list[str] = []
    for record in records:
        record_id = offer_id(record)
        signature = normalise_text(offer_text(record))
        previous = seen.get(record_id)
        if previous is not None:
            if previous != signature:
                raise ValueError(
                    f"Duplicate offer ID {record_id!r} has conflicting retrieval features."
                )
            continue
        seen[record_id] = signature
        unique.append(record)
        ids.append(record_id)
    return unique, ids


def make_result(record: Any, score: float) -> dict[str, Any]:
    return {"offer_id": offer_id(record), "score": float(score), "offer": record}
