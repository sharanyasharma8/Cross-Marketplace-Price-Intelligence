"""Independent evaluation framework for source-domain generalisation."""

from product_resolution.marketplace_eval.contracts import MarketplaceOffer
from product_resolution.marketplace_eval.splits import (
    CandidateRecord,
    DomainSplit,
    PairRecord,
    assign_domain_splits,
    generate_pair_records,
    retrieve_cross_domain_candidates,
)

__all__ = [
    "CandidateRecord",
    "DomainSplit",
    "MarketplaceOffer",
    "PairRecord",
    "assign_domain_splits",
    "generate_pair_records",
    "retrieve_cross_domain_candidates",
]
