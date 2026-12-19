"""Interpretable pairwise features from the identity-only text contract."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from product_resolution.classical.identity_attributes import (
    COMPARISON_STATES,
    FEATURE_GROUPS,
    ComparisonState,
    compare_attribute,
    extract_identity_attributes,
)
from product_resolution.classical.normalization import (
    character_jaccard,
    model_numbers,
    normalize_text,
    normalized_edit_similarity,
    numeric_specs,
    token_jaccard,
)
from product_resolution.schema import Offer, PairwiseExample, offer_to_features

# Original feature set, retained byte-for-byte as the baseline ablation.
BASELINE_FEATURE_NAMES = (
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

# Backwards-compatible alias: historical callers and baseline artifacts continue
# to see precisely the original 18 columns unless a typed profile is requested.
FEATURE_NAMES = BASELINE_FEATURE_NAMES

_PROFILE_GROUPS: dict[str, tuple[str, ...]] = {
    "typed_model": FEATURE_GROUPS["model"],
    "typed_specs": FEATURE_GROUPS["specs"],
    "typed_pack": FEATURE_GROUPS["pack"],
    "typed_variants": FEATURE_GROUPS["variants"],
}
_ALL_TYPED = tuple(name for group in FEATURE_GROUPS.values() for name in group)
_PROFILE_ATTRIBUTES: dict[str, tuple[str, ...]] = {
    **_PROFILE_GROUPS,
    "typed_all": _ALL_TYPED,
    "typed_without_model": tuple(
        name for name in _ALL_TYPED if name not in FEATURE_GROUPS["model"]
    ),
    "typed_without_specs": tuple(
        name for name in _ALL_TYPED if name not in FEATURE_GROUPS["specs"]
    ),
    "typed_without_pack": tuple(name for name in _ALL_TYPED if name not in FEATURE_GROUPS["pack"]),
    "typed_without_variants": tuple(
        name for name in _ALL_TYPED if name not in FEATURE_GROUPS["variants"]
    ),
    "typed_without_product_type": tuple(name for name in _ALL_TYPED if name != "product_type"),
}
_PROFILE_ATTRIBUTES.update(
    {
        f"typed_without_{attribute}": tuple(name for name in _ALL_TYPED if name != attribute)
        for attribute in _ALL_TYPED
    }
)
_PROFILE_ATTRIBUTES.update({f"typed_only_{attribute}": (attribute,) for attribute in _ALL_TYPED})
_PROFILE_ATTRIBUTES["typed_without_brand"] = _ALL_TYPED
_TYPED_STATES = tuple(state.value for state in COMPARISON_STATES)


def structured_feature_names(profile: str = "baseline") -> tuple[str, ...]:
    """Return stable column names for a baseline, typed group or leave-one-group-out profile."""
    if profile == "baseline":
        return BASELINE_FEATURE_NAMES
    if profile not in _PROFILE_ATTRIBUTES:
        raise ValueError(f"Unsupported structured feature profile: {profile}")
    names = list(BASELINE_FEATURE_NAMES)
    include_brand_state = (
        profile != "typed_without_brand"
        and profile not in _PROFILE_GROUPS
        and not profile.startswith("typed_only_")
    )
    if include_brand_state:
        names.extend(
            (
                "brand_canonical_exact",
                "brand_canonical_normalized",
                "brand_canonical_partial",
                "brand_canonical_missing",
                "brand_canonical_contradiction",
                "brand_canonical_ambiguous",
            )
        )
    attributes = _PROFILE_ATTRIBUTES[profile]
    for attribute in attributes:
        names.extend(f"{attribute}_{state}" for state in _TYPED_STATES)
        names.append(f"{attribute}_comparison_confidence")
    names.extend(
        (
            "typed_contradiction_count",
            "typed_ambiguous_count",
            "typed_agreement_count",
            "typed_comparable_count",
        )
    )
    return tuple(names)


def _agreement(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def pair_features(pair: PairwiseExample, profile: str = "baseline") -> dict[str, float]:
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
    features = {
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
    if profile == "baseline":
        return features

    left_attributes = extract_identity_attributes(pair.left)
    right_attributes = extract_identity_attributes(pair.right)
    include_brand_state = (
        profile != "typed_without_brand"
        and profile not in _PROFILE_GROUPS
        and not profile.startswith("typed_only_")
    )
    if include_brand_state:
        brand_comparison = compare_attribute(left_attributes, right_attributes, "brand")
        brand_state_names = {
            ComparisonState.EXACT_AGREEMENT: "exact",
            ComparisonState.NORMALIZED_AGREEMENT: "normalized",
            ComparisonState.PARTIAL_AGREEMENT: "partial",
            ComparisonState.MISSING: "missing",
            ComparisonState.CONTRADICTION: "contradiction",
            ComparisonState.AMBIGUOUS: "ambiguous",
        }
        features.update(
            {
                f"brand_canonical_{brand_state_names[state]}": float(
                    brand_comparison.state == state
                )
                for state in COMPARISON_STATES
            }
        )
    contradiction_count = 0
    ambiguous_count = 0
    agreement_count = 0
    comparable_count = 0
    for attribute in _PROFILE_ATTRIBUTES[profile]:
        comparison = compare_attribute(left_attributes, right_attributes, attribute)
        for state in COMPARISON_STATES:
            features[f"{attribute}_{state.value}"] = float(comparison.state == state)
        features[f"{attribute}_comparison_confidence"] = comparison.confidence
        contradiction_count += int(comparison.state == ComparisonState.CONTRADICTION)
        ambiguous_count += int(comparison.state == ComparisonState.AMBIGUOUS)
        agreement_count += int(
            comparison.state
            in {ComparisonState.EXACT_AGREEMENT, ComparisonState.NORMALIZED_AGREEMENT}
        )
        comparable_count += int(comparison.state != ComparisonState.MISSING)
    features.update(
        {
            "typed_contradiction_count": float(contradiction_count),
            "typed_ambiguous_count": float(ambiguous_count),
            "typed_agreement_count": float(agreement_count),
            "typed_comparable_count": float(comparable_count),
        }
    )
    return features


def build_structured_features(
    examples: Iterable[PairwiseExample], profile: str = "baseline"
) -> np.ndarray:
    rows = [pair_features(item, profile=profile) for item in examples]
    names = structured_feature_names(profile)
    return np.asarray([[row[name] for name in names] for row in rows], dtype=np.float64)


def original_values(pair: PairwiseExample) -> dict[str, dict[str, str | None]]:
    """Return identity text for diagnostics; do not echo price/source metadata."""

    def values(offer: Offer) -> dict[str, str | None]:
        return {
            "brand": offer.brand,
            "title": offer.title,
            "description": offer.description,
        }

    return {"left": values(pair.left), "right": values(pair.right)}
