"""Shared configuration and identity-safe text formatting for Transformer models."""

from __future__ import annotations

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
