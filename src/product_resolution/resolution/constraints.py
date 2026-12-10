"""Text-only, confidence-aware product-identity compatibility for clustering."""

from __future__ import annotations

from typing import Any

from product_resolution.classical.identity_attributes import (
    HARD_CONTRADICTION_ATTRIBUTES,
    ComparisonState,
    compare_attribute,
    extract_identity_attributes,
)


def compatibility_conflicts(left: Any, right: Any) -> list[str]:
    """Return only high-confidence contradictions parsed from brand/title/description.

    Structured source metadata is deliberately ignored. Missing, multi-valued,
    weakly extracted and ambiguous attributes do not veto cluster merges.
    """
    left_attributes = extract_identity_attributes(left)
    right_attributes = extract_identity_attributes(right)
    conflicts = []
    for name in HARD_CONTRADICTION_ATTRIBUTES:
        comparison = compare_attribute(left_attributes, right_attributes, name)
        if comparison.state == ComparisonState.CONTRADICTION:
            conflicts.append(name)
    return conflicts


def are_compatible(left: Any, right: Any) -> bool:
    return not compatibility_conflicts(left, right)
