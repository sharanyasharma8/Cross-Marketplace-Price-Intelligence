"""Currency-safe aggregation of historical offer prices."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from statistics import median
from typing import Any

from product_resolution.retrieval.common import get_value, offer_id


def parse_price(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip().replace(",", "")
    text = re.sub(r"[^0-9eE.+-]", "", text)
    if not text:
        return None
    try:
        price = float(text)
    except ValueError:
        return None
    if not math.isfinite(price) or price <= 0:
        return None
    return price


def _text_value(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "<na>"}:
        return None
    return text


def _seller(record: Any) -> str | None:
    for field in ("seller", "merchant", "store", "source"):
        value = _text_value(get_value(record, field))
        if value:
            return value
    return None


def aggregate_prices(
    offers: Sequence[Any],
    entity_ids: Mapping[str, str] | None = None,
    entity_field: str = "resolved_entity_id",
) -> list[dict[str, Any]]:
    """Aggregate observed prices by resolved entity and currency, never across currencies."""
    groups: dict[tuple[str, str], list[tuple[float, str | None]]] = defaultdict(list)
    offer_counts: dict[tuple[str, str], int] = defaultdict(int)
    for offer in offers:
        item_id = offer_id(offer)
        entity = (
            entity_ids.get(item_id)
            if entity_ids is not None
            else get_value(offer, entity_field)
        )
        if entity is None or not str(entity).strip():
            raise ValueError(f"Offer {item_id} does not have a resolved entity identifier.")
        currency_value = _text_value(get_value(offer, "price_currency"))
        currency = currency_value.upper() if currency_value else "UNKNOWN"
        key = (str(entity), currency)
        offer_counts[key] += 1
        price = parse_price(get_value(offer, "price"))
        if price is not None:
            groups[key].append((price, _seller(offer)))

    output = []
    for (entity, currency), rows in sorted(groups.items()):
        if not rows:
            continue
        prices = sorted(row[0] for row in rows)
        median_price = float(median(prices))
        sellers = {seller for _, seller in rows if seller}
        output.append(
            {
                "entity_id": entity,
                "currency": currency,
                "minimum_price": float(prices[0]),
                "maximum_price": float(prices[-1]),
                "median_price": median_price,
                "offer_count": int(offer_counts[(entity, currency)]),
                "priced_offer_count": len(prices),
                "seller_count": len(sellers) if sellers else None,
                "relative_price_spread": (
                    float((prices[-1] - prices[0]) / median_price)
                    if median_price
                    else None
                ),
                "price_basis": "historical_observed_offer",
            }
        )
    return output
