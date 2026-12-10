"""Shared configuration and identity-safe text formatting for Transformer models."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from dataclasses import asdict, dataclass
from typing import Any

from product_resolution.schema import Offer, OfferFeatures, offer_to_features


@dataclass(frozen=True)
class TransformerModelConfig:
    """Architecture and inference settings persisted with each checkpoint."""

    model_checkpoint: str = "distilbert-base-uncased"
    revision: str | None = None
    max_length: int = 128
    embedding_dim: int = 256
    batch_size: int = 16
    temperature: float = 0.07
    pooling: str = "mean"

    def __post_init__(self) -> None:
        if not self.model_checkpoint.strip():
            raise ValueError("model_checkpoint must be a non-empty local path or model identifier")
        if self.revision is not None and not self.revision.strip():
            raise ValueError("revision must be a non-empty identifier when provided")
        if self.max_length < 8:
            raise ValueError("max_length must be at least 8")
        if self.embedding_dim < 1:
            raise ValueError("embedding_dim must be positive")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if self.pooling != "mean":
            raise ValueError("Only masked mean pooling is currently supported")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> TransformerModelConfig:
        allowed = set(cls.__dataclass_fields__)
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(f"Unknown Transformer configuration fields: {sorted(unknown)}")
        return cls(**value)


WDC_PRODUCTS_DISTILBERT_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"


def validate_backbone_revision(checkpoint: str, revision: str | None) -> None:
    """Require immutable revisions for Hub models while allowing local checkpoint loads."""
    if revision is not None and re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("Transformer Hub revisions must be immutable 40-character commit SHAs.")
    if revision is None and not Path(checkpoint).is_dir():
        raise ValueError(
            "Loading a remote Transformer backbone requires an immutable commit revision."
        )


def validate_reusable_checkpoint_configuration(
    *,
    saved_model_config: Mapping[str, Any],
    requested_model_config: Mapping[str, Any],
    checkpoint_metadata: Mapping[str, Any],
    saved_training_config: Mapping[str, Any],
    expected_training_config: Mapping[str, Any],
) -> str:
    """Validate exact checkpoint settings with one proven legacy revision exception."""
    requested = dict(requested_model_config)
    saved = dict(saved_model_config)
    expected_revision = requested.get("revision")
    if (
        not isinstance(expected_revision, str)
        or re.fullmatch(r"[0-9a-f]{40}", expected_revision) is None
        or expected_revision != WDC_PRODUCTS_DISTILBERT_REVISION
    ):
        raise ValueError(
            "Reusable WDC Transformer checkpoints require the approved immutable commit revision."
        )

    required_metadata = {"model_checkpoint", "requested_revision", "resolved_revision"}
    missing_metadata = sorted(required_metadata - set(checkpoint_metadata))
    if missing_metadata:
        raise ValueError(f"Checkpoint revision metadata is incomplete; missing {missing_metadata}.")
    if checkpoint_metadata["model_checkpoint"] != requested.get("model_checkpoint"):
        raise ValueError("Checkpoint metadata names a different pretrained model.")
    if checkpoint_metadata["resolved_revision"] != expected_revision:
        raise ValueError(
            "Checkpoint resolved_revision does not match the requested immutable commit."
        )

    metadata_requested_revision = checkpoint_metadata["requested_revision"]
    if metadata_requested_revision == expected_revision:
        if saved != requested:
            raise ValueError(
                "Saved Transformer architecture configuration does not exactly match "
                "the pinned configuration."
            )
        compatibility = "exact_pinned_configuration"
    elif metadata_requested_revision is None:
        legacy_requested = dict(requested)
        legacy_requested["revision"] = None
        if saved != legacy_requested:
            raise ValueError(
                "Legacy null-revision checkpoint differs from the requested "
                "architecture configuration."
            )
        compatibility = "legacy_null_revision_verified_by_resolved_commit"
    else:
        raise ValueError(
            "Checkpoint requested_revision is neither the pinned commit nor the "
            "approved legacy null value."
        )

    if dict(saved_training_config) != dict(expected_training_config):
        raise ValueError(
            "Saved Transformer training configuration does not exactly match this run."
        )
    return compatibility


def offer_identity_text(offer: Offer | OfferFeatures) -> str:
    """Build model text only from the typed identity allow-list.

    This function deliberately never reads offer IDs, entity IDs, price, currency,
    source fields, or benchmark metadata.
    """
    features = offer_to_features(offer, profile="identity") if isinstance(offer, Offer) else offer
    fields = (
        ("brand", features.brand),
        ("title", features.title),
        ("description", features.description),
    )
    parts = [
        f"{name}: {value.strip()}" for name, value in fields if value is not None and value.strip()
    ]
    return " ".join(parts) if parts else "product: [missing identity attributes]"


def pair_identity_text(
    left: Offer | OfferFeatures, right: Offer | OfferFeatures
) -> tuple[str, str]:
    """Return the two identity-only texts for a cross-encoder pair."""
    return offer_identity_text(left), offer_identity_text(right)


def load_huggingface_components(
    checkpoint: str,
    revision: str | None = None,
) -> tuple[Any, Any]:
    """Load a tokenizer and encoder backbone from a local path or model hub."""
    validate_backbone_revision(checkpoint, revision)
    try:
        from transformers import AutoModel, AutoTokenizer  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "Transformer models require the pinned dependencies in requirements-transformer.lock"
        ) from exc
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            checkpoint,
            revision=revision,
            use_fast=True,
        )
        backbone = AutoModel.from_pretrained(checkpoint, revision=revision)
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"Could not load checkpoint {checkpoint!r} at revision {revision!r}. "
            "Verify the model identifier, revision and network/cache access."
        ) from exc
    return backbone, tokenizer
