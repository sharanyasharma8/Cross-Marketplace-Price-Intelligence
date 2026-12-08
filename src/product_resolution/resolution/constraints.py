"""Product-identity compatibility checks for conservative clustering."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

from product_resolution.retrieval.common import get_value, normalise_text

_MODEL_RE = re.compile(r"\b[A-Z]{1,8}[-]?[A-Z0-9]*\d[A-Z0-9.-]*\b", re.I)
_CAPACITY_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:tb|gb|mb|mah|ml|l|kg|g|w|v|hz)\b", re.I)
_DIMENSION_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mm|cm|inch|in)\s*[x×]\s*\d+(?:\.\d+)?\s*(?:mm|cm|inch|in)(?:\s*[x×]\s*\d+(?:\.\d+)?\s*(?:mm|cm|inch|in))?\b",
    re.I,
)
_PACK_RE = re.compile(r"\b(\d+)\s*(?:pack|packs|pieces|piece|pcs|count)\b", re.I)


def _normalise_optional(value: Any) -> str | None:
    if value is None or isinstance(value, (Mapping, list, tuple, set)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "<na>", "nat", "n/a", "na"}:
        return None
    return re.sub(r"[^a-z0-9]+", "", normalise_text(text))


def _text(record: Any) -> str:
    values = []
    for field in ("title", "description", "specifications", "attributes"):
        value = get_value(record, field)
        if isinstance(value, str) and value.strip():
            values.append(value.strip())
    return " ".join(values)


def _explicit(record: Any, name: str) -> set[str]:
    value = get_value(record, name)
    if value is None:
        return set()
    if isinstance(value, Mapping):
        values = [f"{key}:{item}" for key, item in value.items()]
    elif isinstance(value, (list, tuple, set)):
        values = list(value)
    else:
        values = [value]
    return {
        cleaned
        for item in values
        if (cleaned := _normalise_optional(item)) is not None
    }


def _values(record: Any, field: str, pattern: re.Pattern[str]) -> set[str]:
    values = _explicit(record, field)
    if values:
        return values
    return {
        re.sub(r"[^a-z0-9]+", "", normalise_text(value))
        for value in pattern.findall(_text(record))
    }


def compatibility_conflicts(left: Any, right: Any) -> list[str]:
    """Return hard identity contradictions supported by both records."""
    left_model = _values(left, "model_number", _MODEL_RE) or _explicit(left, "model")
    right_model = _values(right, "model_number", _MODEL_RE) or _explicit(right, "model")
    checks = [
        ("model_number", left_model, right_model),
        (
            "capacity",
            _values(left, "capacity", _CAPACITY_RE),
            _values(right, "capacity", _CAPACITY_RE),
        ),
        (
            "dimensions",
            _values(left, "dimensions", _DIMENSION_RE),
            _values(right, "dimensions", _DIMENSION_RE),
        ),
        (
            "pack_quantity",
            _values(left, "pack_quantity", _PACK_RE),
            _values(right, "pack_quantity", _PACK_RE),
        ),
        ("configuration", _explicit(left, "configuration"), _explicit(right, "configuration")),
        ("generation", _explicit(left, "generation"), _explicit(right, "generation")),
    ]
    conflicts = []
    for name, left_values, right_values in checks:
        if left_values and right_values and not left_values.intersection(right_values):
            conflicts.append(name)
    for name in ("product_type", "variant"):
        left_value = _normalise_optional(get_value(left, name)) or ""
        right_value = _normalise_optional(get_value(right, name)) or ""
        if left_value and right_value and left_value != right_value:
            conflicts.append(name)
    return conflicts


def are_compatible(left: Any, right: Any) -> bool:
    return not compatibility_conflicts(left, right)
