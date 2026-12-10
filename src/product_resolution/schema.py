"""Typed data contract for WDC records and identity-only predictive features."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

TaskType = Literal["pairwise", "multiclass"]
SplitName = Literal["train", "validation", "test"]
EvaluationConfig = Literal["seen", "half-seen", "unseen"]
DevelopmentSize = Literal["small", "medium", "large"]
FeatureProfile = Literal["identity"]


@dataclass(frozen=True)
class BenchmarkConfig:
    """One official WDC task, difficulty, development size, and test variant."""

    task: TaskType
    corner_case_percent: Literal[20, 50, 80]
    development_size: DevelopmentSize = "small"
    evaluation: EvaluationConfig = "unseen"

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


def require_approved_empirical_evaluation(config: BenchmarkConfig) -> None:
    """Reject WDC Products modes with documented source-level split overlap."""
    if config.task == "pairwise" and config.evaluation != "unseen":
        raise ValueError(
            "Only unseen WDC Products configurations are approved for empirical scoring; "
            "seen and half-seen partitions contain source-level offer/pair overlap."
        )


@dataclass(frozen=True)
class BenchmarkSplitMetadata:
    """Provenance attached to each loaded split."""

    config: BenchmarkConfig
    split: SplitName
    source_file: str
    source_sha256: str | None = None


@dataclass(frozen=True)
class Offer:
    """A marketplace offer; price and identifiers are metadata, never model inputs."""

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
    """The only predictive offer representation: brand, title and description."""

    brand: str | None
    title: str | None
    description: str | None


def offer_to_features(offer: Offer, profile: FeatureProfile = "identity") -> OfferFeatures:
    """Return the strict identity allow-list; no other feature profile is supported."""
    if profile != "identity":
        raise ValueError("Only the identity feature profile is supported.")
    return OfferFeatures(
        brand=offer.brand,
        title=offer.title,
        description=offer.description,
    )
