"""Typed data contract for WDC Products records and predictive features."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

TaskType = Literal["pairwise", "multiclass"]
SplitName = Literal["train", "validation", "test"]
EvaluationConfig = Literal["seen", "half-seen", "unseen"]
DevelopmentSize = Literal["small", "medium", "large"]
FeatureProfile = Literal["identity", "official"]


@dataclass(frozen=True)
class BenchmarkConfig:
    """One official WDC task, difficulty, development size, and test variant."""

    task: TaskType
    corner_case_percent: Literal[20, 50, 80]
    development_size: DevelopmentSize = "small"
    evaluation: EvaluationConfig = "seen"

    def __post_init__(self) -> None:
        if self.task not in {"pairwise", "multiclass"}:
            raise ValueError(f"Unsupported benchmark task: {self.task}")
        if self.corner_case_percent not in {20, 50, 80}:
            raise ValueError(f"Unsupported corner-case percentage: {self.corner_case_percent}")
        if self.development_size not in {"small", "medium", "large"}:
            raise ValueError(f"Unsupported development size: {self.development_size}")
        if self.evaluation not in {"seen", "half-seen", "unseen"}:
            raise ValueError(f"Unsupported evaluation configuration: {self.evaluation}")

    @property
    def archive_name(self) -> str:
        suffix = "pair" if self.task == "pairwise" else "multi"
        return f"{self.corner_case_percent}{suffix}"


@dataclass(frozen=True)
class BenchmarkSplitMetadata:
    """Provenance attached to each loaded split."""

    config: BenchmarkConfig
    split: SplitName
    source_file: str
    source_sha256: str | None = None


@dataclass(frozen=True)
class Offer:
    """A single marketplace offer; entity IDs are metadata, never features."""

    offer_id: str
    brand: str | None
    title: str | None
    description: str | None
    price: str | None
    price_currency: str | None
    product_entity_id: str | None
    source_fields: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PairwiseExample:
    """A labeled pair of offers from an official pairwise split."""

    pair_id: str
    left: Offer
    right: Offer
    label: int
    is_hard_negative: bool
    metadata: BenchmarkSplitMetadata
    source_fields: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MulticlassExample:
    """A labeled offer from an official multiclass split."""

    offer: Offer
    label: str
    unseen: bool
    metadata: BenchmarkSplitMetadata
    source_fields: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OfferFeatures:
    """Only these fields may enter a predictive offer representation."""

    brand: str | None
    title: str | None
    description: str | None
    price: str | None = None
    price_currency: str | None = None


def offer_to_features(offer: Offer, profile: FeatureProfile = "identity") -> OfferFeatures:
    """Return an explicit allow-list of model features for the selected profile.

    The identity profile excludes price and currency by construction. IDs, labels,
    cluster IDs, split metadata, and hard-negative metadata are never copied.
    """

    if profile == "identity":
        return OfferFeatures(
            brand=offer.brand,
            title=offer.title,
            description=offer.description,
        )
    if profile == "official":
        return OfferFeatures(
            brand=offer.brand,
            title=offer.title,
            description=offer.description,
            price=offer.price,
            price_currency=offer.price_currency,
        )
    raise ValueError(f"Unsupported feature profile: {profile}")
