"""Leakage-safe input-field ablations for product pair matching."""

# ruff: noqa: I001
from __future__ import annotations

from dataclasses import replace
from collections.abc import Iterable

from product_resolution.schema import Offer, PairwiseExample


REPRESENTATION_ABLATIONS: dict[str, frozenset[str]] = {
    "all_fields": frozenset({"brand", "title", "description"}),
    "brand_title": frozenset({"brand", "title"}),
    "title_only": frozenset({"title"}),
    "brand_only": frozenset({"brand"}),
    "description_only": frozenset({"description"}),
}


def ablate_offer(offer: Offer, fields: Iterable[str]) -> Offer:
    """Return a copy exposing only selected identity fields to the model encoder."""
    selected = frozenset(fields)
    allowed = {"brand", "title", "description"}
    if not selected or not selected.issubset(allowed):
        raise ValueError(f"fields must be a non-empty subset of {sorted(allowed)}")
    return replace(
        offer,
        brand=offer.brand if "brand" in selected else None,
        title=offer.title if "title" in selected else None,
        description=offer.description if "description" in selected else None,
    )


def ablate_pairwise_examples(
    examples: list[PairwiseExample],
    fields: Iterable[str],
) -> list[PairwiseExample]:
    """Create an immutable field-ablation view without changing labels or source metadata."""
    selected = frozenset(fields)
    if not examples:
        raise ValueError("examples must not be empty.")
    return [
        replace(
            row,
            left=ablate_offer(row.left, selected),
            right=ablate_offer(row.right, selected),
        )
        for row in examples
    ]
