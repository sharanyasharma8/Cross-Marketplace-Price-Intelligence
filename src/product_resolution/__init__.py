"""WDC Products data foundation for product entity resolution."""

from product_resolution.schema import (
    BenchmarkConfig,
    BenchmarkSplitMetadata,
    MulticlassExample,
    Offer,
    OfferFeatures,
    PairwiseExample,
    offer_to_features,
)

__all__ = [
    "BenchmarkConfig",
    "BenchmarkSplitMetadata",
    "MulticlassExample",
    "Offer",
    "OfferFeatures",
    "PairwiseExample",
    "offer_to_features",
]
