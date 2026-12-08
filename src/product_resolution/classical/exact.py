"""Deterministic, interpretable pairwise matching rules."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from product_resolution.classical.normalization import model_numbers, normalize_text
from product_resolution.schema import PairwiseExample, offer_to_features

RULE_NAMES = ("brand", "model_number", "title", "brand_and_title")


def exact_match_predictions(examples: Iterable[PairwiseExample]) -> dict[str, np.ndarray]:
    """Predict each exact-match rule independently; missing values never match."""
    rows = list(examples)
    predictions = {name: np.zeros(len(rows), dtype=np.int8) for name in RULE_NAMES}
    for index, pair in enumerate(rows):
        left = offer_to_features(pair.left, profile="identity")
        right = offer_to_features(pair.right, profile="identity")
        left_brand = normalize_text(left.brand)
        right_brand = normalize_text(right.brand)
        left_title = normalize_text(left.title)
        right_title = normalize_text(right.title)
        left_models = model_numbers(" ".join(filter(None, [left.title, left.description])))
        right_models = model_numbers(" ".join(filter(None, [right.title, right.description])))
        predictions["brand"][index] = int(bool(left_brand) and left_brand == right_brand)
        predictions["model_number"][index] = int(bool(left_models) and left_models == right_models)
        predictions["title"][index] = int(bool(left_title) and left_title == right_title)
        predictions["brand_and_title"][index] = int(
            bool(left_brand and left_title)
            and left_brand == right_brand
            and left_title == right_title
        )
    return predictions
