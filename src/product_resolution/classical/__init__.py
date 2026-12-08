"""Classical pairwise product-matching baselines."""

from product_resolution.classical.evaluation import (
    binary_metrics,
    representative_errors,
    select_threshold,
)
from product_resolution.classical.exact import exact_match_predictions
from product_resolution.classical.models import (
    fit_feature_logistic,
    fit_random_forest,
    fit_xgboost,
)
from product_resolution.classical.runner import benchmark_configs, run_benchmark_matrix, run_variant
from product_resolution.classical.structured import (
    FEATURE_NAMES,
    IDENTITY_FEATURE_NAMES,
    PRICE_AWARE_FEATURE_NAMES,
    build_price_aware_structured_features,
    build_structured_features,
    pair_features_price_aware,
)
from product_resolution.classical.tfidf import (
    TfidfFeatureBuilder,
    fit_tfidf_model,
)

__all__ = [
    "FEATURE_NAMES",
    "IDENTITY_FEATURE_NAMES",
    "PRICE_AWARE_FEATURE_NAMES",
    "TfidfFeatureBuilder",
    "benchmark_configs",
    "binary_metrics",
    "build_price_aware_structured_features",
    "build_structured_features",
    "exact_match_predictions",
    "fit_feature_logistic",
    "fit_random_forest",
    "fit_tfidf_model",
    "fit_xgboost",
    "pair_features_price_aware",
    "representative_errors",
    "run_benchmark_matrix",
    "run_variant",
    "select_threshold",
]
