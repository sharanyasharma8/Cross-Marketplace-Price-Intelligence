"""Classical pairwise product-matching baselines."""

from product_resolution.classical.evaluation import binary_metrics, select_threshold
from product_resolution.classical.exact import exact_match_predictions
from product_resolution.classical.models import fit_random_forest, fit_xgboost
from product_resolution.classical.runner import (
    benchmark_configs,
    run_benchmark_matrix,
    run_variant,
    select_benchmark_configs,
)
from product_resolution.classical.structured import FEATURE_NAMES, build_structured_features
from product_resolution.classical.tfidf import TfidfFeatureBuilder, fit_tfidf_model

__all__ = [
    "FEATURE_NAMES",
    "TfidfFeatureBuilder",
    "benchmark_configs",
    "binary_metrics",
    "build_structured_features",
    "exact_match_predictions",
    "fit_random_forest",
    "fit_tfidf_model",
    "fit_xgboost",
    "run_benchmark_matrix",
    "run_variant",
    "select_benchmark_configs",
    "select_threshold",
]
