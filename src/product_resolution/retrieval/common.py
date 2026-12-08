"""Shared helpers for candidate retrieval."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any


def get_value(record: Any, name: str, default: Any = None) -> Any:
    if isinstance(record, Mapping):
        return record.get(name, default)
    return getattr(record, name, default)


def offer_id(record: Any) -> str:
    value = get_value(record, "offer_id")
    if value is None:
        value = get_value(record, "id")
    if value is None:
        raise ValueError("Each offer must contain 'offer_id' or 'id'.")
    return str(value)


def offer_text(record: Any, include_price: bool = False) -> str:
    fields = ("brand", "title", "description", "category", "product_type")
    parts = []
    for field in fields:
        value = get_value(record, field)
        if value is not None and str(value).strip():
            parts.append(f"{field}: {str(value).strip()}")
    if include_price:
        price = get_value(record, "price")
        currency = get_value(record, "priceCurrency")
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
    value = str(value).lower()
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def unique_records(records: Sequence[Any]) -> tuple[list[Any], list[str]]:
    seen: set[str] = set()
    unique = []
    ids = []
    for record in records:
        record_id = offer_id(record)
        if record_id in seen:
            continue
        seen.add(record_id)
        unique.append(record)
        ids.append(record_id)
    return unique, ids


def make_result(record: Any, score: float) -> dict[str, Any]:
    return {"offer_id": offer_id(record), "score": float(score), "offer": record}
