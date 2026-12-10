"""External source acquisition and provenance contracts."""

from product_resolution.external.wdc_pdc2020c import pdc_record_to_external_offer
from product_resolution.external.contracts import (
    EvaluationLabel,
    ExternalOffer,
    IdentityAttributes,
    ObservedPrice,
    SourceProvenance,
)

__all__ = [
    "EvaluationLabel",
    "ExternalOffer",
    "IdentityAttributes",
    "ObservedPrice",
    "SourceProvenance",
    "pdc_record_to_external_offer",
]
