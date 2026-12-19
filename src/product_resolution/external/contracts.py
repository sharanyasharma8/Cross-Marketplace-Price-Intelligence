"""Separated offer, provenance, observed-price, and evaluation-label contracts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import quote


@dataclass(frozen=True, slots=True)
class IdentityAttributes:
    """Only attributes permitted to enter an identity matcher."""

    brand: str | None
    title: str | None
    description: str | None


@dataclass(frozen=True, slots=True)
class SourceProvenance:
    """Dataset identity and record/source attribution; never a model feature."""

    source_dataset: str
    source_release: str
    offer_id: str
    source_domain: str | None = None
    marketplace_id: str | None = None
    merchant_id: str | None = None
    merchant_name: str | None = None
    record_provenance: Mapping[str, str] | None = None

    @property
    def canonical_offer_key(self) -> str:
        """Return a deterministic key scoped by dataset and release."""
        parts = (self.source_dataset, self.source_release, self.offer_id)
        return "external-offer:" + "/".join(quote(part, safe="") for part in parts)


@dataclass(frozen=True, slots=True)
class ObservedPrice:
    """A time-stamped observation, preserving supplied price and currency verbatim."""

    price: str | None
    currency: str | None
    observed_at: str | None


@dataclass(frozen=True, slots=True)
class EvaluationLabel:
    """Ground-truth entity label, for evaluation only."""

    product_entity_id: str


@dataclass(frozen=True, slots=True)
class ExternalOffer:
    """External offer record with explicit non-feature metadata boundaries."""

    identity: IdentityAttributes
    provenance: SourceProvenance
    observed_price: ObservedPrice
    evaluation_label: EvaluationLabel | None = None

    def predictive_identity(self) -> IdentityAttributes:
        """Return the identity-only fields; metadata groups cannot leak implicitly."""

        return self.identity
