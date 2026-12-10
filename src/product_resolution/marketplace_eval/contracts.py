"""Independent external marketplace-offer contract adapter.

The evaluator accepts Account 3's nested ExternalOffer payload or its equivalent
JSON object without importing or changing the shared ingestion contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

from product_resolution.schema import Offer


def _text(value: Any, field: str, *, required: bool = False) -> str | None:
    if value is None:
        if required:
            raise ValueError(f"{field} is required")
        return None
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError(f"{field} must be scalar text or null")
    result = str(value).strip()
    if not result and required:
        raise ValueError(f"{field} must be non-empty")
    return result or None


@dataclass(frozen=True, slots=True)
class MarketplaceOffer:
    """One source-scoped observed offer with an evaluation-only product label."""

    source_dataset: str
    source_release: str
    offer_id: str
    source_domain: str
    brand: str | None
    title: str | None
    description: str | None
    price: str | None
    currency: str | None
    observed_at: str | None
    product_entity_id: str | None = None
    marketplace_id: str | None = None
    merchant_id: str | None = None
    merchant_name: str | None = None
    record_sha256: str | None = None

    def __post_init__(self) -> None:
        for name in ("source_dataset", "source_release", "offer_id", "source_domain"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty")
            object.__setattr__(self, name, value.strip())
        domain = self.source_domain.strip().rstrip(".").casefold()
        if any(char in domain for char in "/?#@:\\"):
            raise ValueError("source_domain must be a hostname, not a URL or host:port")
        try:
            domain = domain.encode("idna").decode("ascii")
        except UnicodeError as exc:
            raise ValueError("source_domain must be a valid IDNA hostname") from exc
        if not domain or any(not part or len(part) > 63 for part in domain.split(".")):
            raise ValueError("source_domain must contain valid hostname labels")
        object.__setattr__(self, "source_domain", domain)
        if self.record_sha256 is not None and (
            len(self.record_sha256) != 64
            or any(char not in "0123456789abcdef" for char in self.record_sha256)
        ):
            raise ValueError("record_sha256 must be a lowercase SHA-256 digest")

    @property
    def canonical_offer_id(self) -> str:
        """Return a globally unambiguous source-scoped offer key."""
        parts = (self.source_dataset, self.source_release, self.offer_id)
        return "external-offer:" + "/".join(quote(part, safe="") for part in parts)

    def to_model_offer(self) -> Offer:
        """Create the existing core Offer while keeping metadata out of features."""
        return Offer(
            offer_id=self.canonical_offer_id,
            brand=self.brand,
            title=self.title,
            description=self.description,
            price=self.price,
            price_currency=self.currency,
            product_entity_id=self.product_entity_id,
            source_fields={
                "source_domain": self.source_domain,
                "source_dataset": self.source_dataset,
                "source_release": self.source_release,
                "marketplace_id": self.marketplace_id,
                "merchant_id": self.merchant_id,
                "merchant_name": self.merchant_name,
                "observed_at": self.observed_at,
            },
        )

    @classmethod
    def from_record(
        cls, row: dict[str, Any], *, include_label: bool = True
    ) -> MarketplaceOffer:
        """Parse the external-offer contract; optionally leave gold labels unread."""
        if not isinstance(row, dict):
            raise ValueError("Each input JSONL row must be an object")
        identity = row.get("identity", row)
        provenance = row.get("provenance", row)
        price_data = row.get("observed_price", row)
        label_data = row.get("evaluation_label") if include_label else None
        if not isinstance(identity, dict) or not isinstance(provenance, dict):
            raise ValueError("identity and provenance groups must be objects")
        if not isinstance(price_data, dict):
            raise ValueError("observed_price must be an object")
        if label_data is not None and not isinstance(label_data, dict):
            raise ValueError("evaluation_label must be an object or null")

        return cls(
            source_dataset=_text(provenance.get("source_dataset"), "source_dataset", required=True) or "",
            source_release=_text(provenance.get("source_release"), "source_release", required=True) or "",
            offer_id=_text(provenance.get("offer_id"), "offer_id", required=True) or "",
            source_domain=_text(provenance.get("source_domain"), "source_domain", required=True) or "",
            brand=_text(identity.get("brand"), "brand"),
            title=_text(identity.get("title"), "title"),
            description=_text(identity.get("description"), "description"),
            price=_text(price_data.get("price"), "price"),
            currency=_text(price_data.get("currency"), "currency"),
            observed_at=_text(price_data.get("observed_at"), "observed_at"),
            product_entity_id=_text(
                (
                    label_data.get("product_entity_id")
                    if label_data is not None
                    else row.get("product_entity_id") if include_label else None
                ),
                "product_entity_id",
            ),
            marketplace_id=_text(provenance.get("marketplace_id"), "marketplace_id"),
            merchant_id=_text(provenance.get("merchant_id"), "merchant_id"),
            merchant_name=_text(provenance.get("merchant_name"), "merchant_name"),
            record_sha256=_text(
                (provenance.get("record_provenance") or {}).get("record_sha256")
                if isinstance(provenance.get("record_provenance"), dict)
                else row.get("record_sha256"),
                "record_sha256",
            ),
        )


def load_jsonl(
    path: str, *, include_labels_for_domains: set[str] | None = None
) -> list[MarketplaceOffer]:
    """Load UTF-8 JSONL; omit labels on domains not explicitly authorized for this phase."""
    import json
    from pathlib import Path

    offers: list[MarketplaceOffer] = []
    seen: dict[str, tuple[str | None, str | None, str | None, str | None, str | None]] = {}
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}") from exc
            provenance = row.get("provenance", row)
            domain = provenance.get("source_domain") if isinstance(provenance, dict) else None
            include_label = (
                include_labels_for_domains is None or domain in include_labels_for_domains
            )
            offer = MarketplaceOffer.from_record(row, include_label=include_label)
            signature = (
                offer.source_domain,
                offer.brand,
                offer.title,
                offer.description,
                offer.price,
                offer.currency,
                offer.observed_at,
                offer.marketplace_id,
                offer.merchant_id,
                offer.merchant_name,
                offer.product_entity_id,
            )
            key = offer.canonical_offer_id
            previous = seen.get(key)
            if previous is not None:
                if previous != signature:
                    raise ValueError(f"Conflicting duplicate source offer {key!r}")
                raise ValueError(f"Duplicate source offer {key!r}")
            seen[key] = signature
            offers.append(offer)
    if not offers:
        raise ValueError("Input JSONL contains no offers")
    return offers
