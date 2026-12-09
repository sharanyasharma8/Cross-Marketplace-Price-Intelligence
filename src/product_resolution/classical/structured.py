"""Interpretable identity-only pairwise features for Random Forest and XGBoost."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from product_resolution.classical.normalization import (
    character_jaccard,
    model_numbers,
    normalize_text,
    normalized_edit_similarity,
    numeric_specs,
    token_jaccard,
)
from product_resolution.schema import Offer, PairwiseExample, offer_to_features

# Price, currency, source metadata, labels, entity IDs and pair IDs are
# intentionally excluded from every predictive feature representation.
FEATURE_NAMES = (
    "brand_exact",
    "brand_token_similarity",
    "title_token_similarity",
    "title_edit_similarity",
    "description_token_similarity",
    "description_edit_similarity",
    "character_similarity",
    "numeric_spec_agreement",
    "numeric_spec_exact",
    "model_number_agreement",
    "model_number_missing_left",
    "model_number_missing_right",
    "brand_missing_left",
    "brand_missing_right",
    "title_missing_left",
    "title_missing_right",
    "description_missing_left",
    "description_missing_right",
)


def _agreement(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def pair_features(pair: PairwiseExample) -> dict[str, float]:
    """Build deterministic features solely from brand/title/description text."""
    left = offer_to_features(pair.left, profile="identity")
    right = offer_to_features(pair.right, profile="identity")
    left_brand, right_brand = normalize_text(left.brand), normalize_text(right.brand)
    left_title, right_title = normalize_text(left.title), normalize_text(right.title)
    left_description = normalize_text(left.description)
    right_description = normalize_text(right.description)
    left_model = model_numbers(" ".join(filter(None, [left.title, left.description])))
    right_model = model_numbers(" ".join(filter(None, [right.title, right.description])))
    left_specs = numeric_specs(" ".join(filter(None, [left.title, left.description])))
    right_specs = numeric_specs(" ".join(filter(None, [right.title, right.description])))

    return {
        "brand_exact": float(bool(left_brand) and left_brand == right_brand),
        "brand_token_similarity": token_jaccard(left.brand, right.brand),
        "title_token_similarity": token_jaccard(left.title, right.title),
        "title_edit_similarity": normalized_edit_similarity(left.title, right.title),
        "description_token_similarity": token_jaccard(left.description, right.description),
        "description_edit_similarity": normalized_edit_similarity(
            left.description, right.description
        ),
        "character_similarity": character_jaccard(
            " ".join(filter(None, [left.brand, left.title, left.description])),
            " ".join(filter(None, [right.brand, right.title, right.description])),
        ),
        "numeric_spec_agreement": _agreement(left_specs, right_specs),
        "numeric_spec_exact": float(bool(left_specs) and left_specs == right_specs),
        "model_number_agreement": float(bool(left_model) and left_model == right_model),
        "model_number_missing_left": float(not left_model),
        "model_number_missing_right": float(not right_model),
        "brand_missing_left": float(not left_brand),
        "brand_missing_right": float(not right_brand),
        "title_missing_left": float(not left_title),
        "title_missing_right": float(not right_title),
        "description_missing_left": float(not left_description),
        "description_missing_right": float(not right_description),
    }


def build_structured_features(examples: Iterable[PairwiseExample]) -> np.ndarray:
    rows = [pair_features(item) for item in examples]
    return np.asarray([[row[name] for name in FEATURE_NAMES] for row in rows], dtype=np.float64)


def original_values(pair: PairwiseExample) -> dict[str, dict[str, str | None]]:
    """Return identity text for diagnostics; do not echo price/source metadata."""

    def values(offer: Offer) -> dict[str, str | None]:
        return {
            "brand": offer.brand,
            "title": offer.title,
            "description": offer.description,
        }

    return {"left": values(pair.left), "right": values(pair.right)}
