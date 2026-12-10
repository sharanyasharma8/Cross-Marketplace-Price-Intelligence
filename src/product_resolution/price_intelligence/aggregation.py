"""Currency-safe aggregation of observed marketplace offer prices."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from statistics import median
from typing import Any

from product_resolution.retrieval.common import get_value, identity_features, offer_id


def parse_price(value: Any) -> float | None:
    """Parse an unambiguous positive decimal or comma-grouped price.

    Locale-ambiguous strings such as 1.234,56 are rejected rather than guessed.
    Currency symbols/codes around an otherwise valid number are acceptable.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            price = float(value)
        except (OverflowError, ValueError):
            return None
        return price if math.isfinite(price) and price > 0 else None
    raw = str(value).strip().replace(" ", "")
    if not raw or raw.lower() in {"nan", "none", "null", "<na>", "n/a", "na"}:
        return None
    numeric = re.sub(r"^[^0-9+.-]+|[^0-9,.-]+$", "", raw)
    if not re.fullmatch(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?", numeric):
        return None
    try:
        price = float(numeric.replace(",", ""))
    except ValueError:
        return None
    return price if math.isfinite(price) and price > 0 else None


def _snapshot_value(value: Any) -> Any:
    """Canonicalize metadata for duplicate-offer consistency checks, never for prediction."""
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return tuple(
            sorted(
                (str(key).strip().casefold(), _snapshot_value(item)) for key, item in value.items()
            )
        )
    if isinstance(value, (list, tuple, set)):
        values = (_snapshot_value(item) for item in value)
        return tuple(sorted(values, key=repr))
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "<na>", "nat", "n/a", "na"}:
        return None
    return text.casefold()


def _snapshot_alias_fields(
    offer: Any, fields: Sequence[str]
) -> tuple[tuple[str, tuple[Any, ...]], ...]:
    """Retain every populated alias independently for duplicate-ID consistency checks.

    Do not use get_value() here: it intentionally returns the first matching alias,
    which can hide a conflict in a lower-priority seller/currency field. Mapping-backed
    and typed offers can also retain source metadata in source_fields.
    """
    source_fields = (
        offer.get("source_fields")
        if isinstance(offer, Mapping)
        else getattr(offer, "source_fields", None)
    )
    output = []
    for field in fields:
        raw_values = []
        if isinstance(offer, Mapping):
            if field in offer:
                raw_values.append(offer[field])
        else:
            value = getattr(offer, field, None)
            if value is not None:
                raw_values.append(value)
        if isinstance(source_fields, Mapping) and field in source_fields:
            raw_values.append(source_fields[field])
        normalized = {
            value for raw in raw_values if (value := _snapshot_value(raw)) is not None
        }
        if normalized:
            output.append((field, tuple(sorted(normalized, key=repr))))
    return tuple(output)


def offer_snapshot_signature(offer: Any) -> tuple[Any, ...]:
    """Return identity, entity, price, currency and seller snapshot consistency keys.

    Structured identity attributes are included because the clustering compatibility
    gate reads them from source metadata even though they are excluded from predictive
    features. This signature is for fail-closed duplicate-ID validation only.
    """
    features = identity_features(offer)
    identity = tuple(
        _snapshot_value(getattr(features, name)) for name in ("brand", "title", "description")
    )
    structured_fields = (
        "model_number",
        "model",
        "capacity",
        "dimensions",
        "pack_quantity",
        "configuration",
        "generation",
        "product_type",
        "variant",
        "specifications",
        "attributes",
    )
    structured_identity = tuple(
        (name, _snapshot_value(get_value(offer, name))) for name in structured_fields
    )
    raw_price = get_value(offer, "price")
    parsed_price = parse_price(raw_price)
    price = (
        ("parsed", parsed_price)
        if parsed_price is not None
        else ("unparsed", _snapshot_value(raw_price))
    )
    currency = _snapshot_alias_fields(offer, ("price_currency", "priceCurrency"))
    seller = _snapshot_alias_fields(
        offer,
        (
            "seller",
            "seller_id",
            "merchant",
            "merchant_id",
            "store",
            "store_id",
            "vendor",
            "vendor_id",
        ),
    )
    return (
        identity,
        _snapshot_value(get_value(offer, "product_entity_id")),
        structured_identity,
        price,
        currency,
        seller,
    )


def _text_value(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "<na>", "nat", "n/a", "na"}:
        return None
    return text


def _currency_code(value: Any) -> str | None:
    """Accept explicit three-letter codes only; symbols and prose remain incomparable."""
    text = _text_value(value)
    if text is None:
        return None
    code = text.upper()
    if re.fullmatch(r"[A-Z]{3}", code) and code not in {"NAN", "NUL", "XXX"}:
        return code
    return None


def aggregate_prices(
    offers: Sequence[Any],
    entity_ids: Mapping[str, str] | None = None,
    entity_field: str = "resolved_entity_id",
) -> list[dict[str, Any]]:
    """Summarize observed prices without FX conversion or inferred estimates.

    Missing or malformed currencies are counted independently and never receive
    cross-offer price statistics.
    """
    groups: dict[tuple[str, str | None], list[float]] = defaultdict(list)
    offer_counts: dict[tuple[str, str | None], int] = defaultdict(int)
    seen_snapshots: dict[str, tuple[tuple[Any, ...], str]] = {}
    for offer in offers:
        item_id = offer_id(offer)
        entity = (
            entity_ids.get(item_id) if entity_ids is not None else get_value(offer, entity_field)
        )
        entity_key = _text_value(entity)
        if entity_key is None:
            raise ValueError(f"Offer {item_id} does not have a resolved entity identifier.")
        snapshot = (offer_snapshot_signature(offer), entity_key)
        previous = seen_snapshots.get(item_id)
        if previous is not None:
            if previous != snapshot:
                raise ValueError(
                    f"Duplicate offer ID {item_id!r} has inconsistent offer snapshots "
                    "or resolved entity assignments."
                )
            continue
        seen_snapshots[item_id] = snapshot

        currency = _currency_code(get_value(offer, "price_currency"))
        key = (entity_key, currency)
        offer_counts[key] += 1
        price_value = parse_price(get_value(offer, "price"))
        if price_value is not None:
            groups[key].append(price_value)

    output: list[dict[str, Any]] = []
    for key, offer_count in sorted(
        offer_counts.items(), key=lambda item: (item[0][0], item[0][1] or "")
    ):
        entity, currency = key
        rows = groups.get(key, [])
        prices = sorted(rows)
        comparable = currency is not None and bool(prices)
        minimum = float(prices[0]) if comparable else None
        maximum = float(prices[-1]) if comparable else None
        median_price = float(median(prices)) if comparable else None
        output.append(
            {
                "entity_id": entity,
                "currency": currency,
                "minimum_price": minimum,
                "maximum_price": maximum,
                "median_price": median_price,
                "offer_count": int(offer_count),
                "priced_offer_count": len(prices),
                "missing_or_invalid_price_count": int(offer_count - len(prices)),
                "relative_price_spread": (
                    float((prices[-1] - prices[0]) / median_price)
                    if comparable and median_price
                    else None
                ),
                "comparison_status": (
                    "observed_prices_comparable_within_currency"
                    if comparable
                    else "not_comparable_missing_or_unknown_currency"
                    if currency is None
                    else "no_valid_observed_prices"
                ),
                "price_basis": "observed_marketplace_offers_only",
                "inferred": False,
                "fx_conversion_applied": False,
            }
        )
    return output
