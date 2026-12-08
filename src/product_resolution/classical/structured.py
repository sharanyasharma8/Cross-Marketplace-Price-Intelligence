"""Identity-only pair features and a separately isolated price-aware ablation."""

from __future__ import annotations

import re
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

IDENTITY_FEATURE_NAMES = (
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

PRICE_AWARE_FEATURE_NAMES = IDENTITY_FEATURE_NAMES + (
    "price_missing_left",
    "price_missing_right",
    "currency_missing_left",
    "currency_missing_right",
    "price_currency_compatible",
    "price_absolute_difference",
    "price_relative_difference",
)

# Backwards-compatible alias: the primary feature list is always identity-only.
FEATURE_NAMES = IDENTITY_FEATURE_NAMES


def _price(value: str | None) -> float | None:
    if value is None:
        return None
    cleaned = re.sub(r"[^0-9.\\-]", "", str(value).replace(",", ""))
    if not cleaned or cleaned in {".", "-", "-."}:
        return None
    try:
        number = float(cleaned)
    except ValueError:
        return None
    return number if np.isfinite(number) else None


def _agreement(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _identity_values(pair: PairwiseExample) -> dict[str, float]:
    # Explicit allowlist. Do not replace with the "official" profile.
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


def pair_features(pair: PairwiseExample) -> dict[str, float]:
    """Return the primary, strict identity-only pair feature vector."""
    return _identity_values(pair)


def pair_features_price_aware(pair: PairwiseExample) -> dict[str, float]:
    """Return the supplementary ablation vector (identity + price/currency)."""
    identity = _identity_values(pair)
    # Price and currency are read only in this explicitly named ablation.
    left = offer_to_features(pair.left, profile="official")
    right = offer_to_features(pair.right, profile="official")
    left_price, right_price = _price(left.price), _price(right.price)
    compatible_currency = bool(
        left_price is not None
        and right_price is not None
        and left.price_currency
        and right.price_currency
        and normalize_text(left.price_currency) == normalize_text(right.price_currency)
    )
    if compatible_currency and left_price is not None and right_price is not None:
        price_abs = abs(left_price - right_price)
        price_rel = price_abs / max(abs(left_price), abs(right_price), 1.0)
    else:
        price_abs = 0.0
        price_rel = 0.0
    return {
        **identity,
        "price_missing_left": float(left_price is None),
        "price_missing_right": float(right_price is None),
        "currency_missing_left": float(not left.price_currency),
        "currency_missing_right": float(not right.price_currency),
        "price_currency_compatible": float(compatible_currency),
        "price_absolute_difference": price_abs,
        "price_relative_difference": price_rel,
    }


def build_structured_features(examples: Iterable[PairwiseExample]) -> np.ndarray:
    """Build the primary identity-only matrix; price/currency cannot enter it."""
    rows = [pair_features(item) for item in examples]
    return np.asarray(
        [[row[name] for name in IDENTITY_FEATURE_NAMES] for row in rows],
        dtype=np.float64,
    )


def build_price_aware_structured_features(examples: Iterable[PairwiseExample]) -> np.ndarray:
    """Build the supplementary price-aware ablation matrix only."""
    rows = [pair_features_price_aware(item) for item in examples]
    return np.asarray(
        [[row[name] for name in PRICE_AWARE_FEATURE_NAMES] for row in rows],
        dtype=np.float64,
    )


def original_values(pair: PairwiseExample) -> dict[str, dict[str, str | None]]:
    """Return only primary identity text for model-error review."""

    def values(offer: Offer) -> dict[str, str | None]:
        features = offer_to_features(offer, profile="identity")
        return {
            "brand": features.brand,
            "title": features.title,
            "description": features.description,
        }

    return {"left": values(pair.left), "right": values(pair.right)}


def price_aware_original_values(pair: PairwiseExample) -> dict[str, dict[str, str | None]]:
    """Return original text plus price/currency for supplementary ablation review."""

    def values(offer: Offer) -> dict[str, str | None]:
        features = offer_to_features(offer, profile="official")
        return {
            "brand": features.brand,
            "title": features.title,
            "description": features.description,
            "price": features.price,
            "price_currency": features.price_currency,
        }

    return {"left": values(pair.left), "right": values(pair.right)}
