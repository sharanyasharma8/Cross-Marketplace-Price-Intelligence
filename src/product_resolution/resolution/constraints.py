"""Hard identity compatibility checks derived only from title and description."""

from __future__ import annotations

import re
from typing import Any

from product_resolution.retrieval.common import get_value, normalise_text

_MODEL_RE = re.compile(r"\b[A-Z]{1,8}[-]?[A-Z0-9]*\d[A-Z0-9.-]*\b", re.I)
_CAPACITY_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:tb|gb|mb|mah|ml|l|kg|g|w|v|hz)\b", re.I)
_DIMENSION_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mm|cm|inch|in)\s*[x×]\s*\d+(?:\.\d+)?\s*(?:mm|cm|inch|in)(?:\s*[x×]\s*\d+(?:\.\d+)?\s*(?:mm|cm|inch|in))?\b",
    re.I,
)
_PACK_RE = re.compile(r"\b(\d+)\s*(?:pack|packs|pieces|piece|pcs|count)\b", re.I)


def _identity_text(record: Any) -> str:
    return " ".join(
        str(get_value(record, field, "") or "") for field in ("title", "description")
    )


def _values(record: Any, pattern: re.Pattern[str]) -> set[str]:
    return {
        re.sub(r"[^a-z0-9]+", "", normalise_text(value))
        for value in pattern.findall(_identity_text(record))
    }


def compatibility_conflicts(left: Any, right: Any) -> list[str]:
    """Return text-supported model/spec contradictions; metadata is never consulted."""
    checks = [
        ("model_number", _values(left, _MODEL_RE), _values(right, _MODEL_RE)),
        ("capacity", _values(left, _CAPACITY_RE), _values(right, _CAPACITY_RE)),
        ("dimensions", _values(left, _DIMENSION_RE), _values(right, _DIMENSION_RE)),
        ("pack_quantity", _values(left, _PACK_RE), _values(right, _PACK_RE)),
    ]
    conflicts = []
    for name, left_values, right_values in checks:
        if left_values and right_values and not left_values.intersection(right_values):
            conflicts.append(name)
    return conflicts


def are_compatible(left: Any, right: Any) -> bool:
    return not compatibility_conflicts(left, right)
