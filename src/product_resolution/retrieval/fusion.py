"""Deterministic reciprocal-rank fusion for candidate-generation results."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from product_resolution.retrieval.common import offer_id, offer_text


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[Mapping[str, Any]]],
    constant: int = 60,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Combine ranked candidate lists using RRF with stable identifier tie-breaking.

    Candidate IDs are deduplicated within each input list. A candidate present in
    multiple lists accumulates one reciprocal-rank contribution per list. Conflicting
    identity snapshots for one ID fail closed rather than depending on list order.
    """
    if isinstance(constant, bool) or not isinstance(constant, int) or constant < 1:
        raise ValueError("RRF constant must be a positive integer.")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("RRF limit must be a positive integer.")

    scores: dict[str, float] = {}
    records: dict[str, Any] = {}
    signatures: dict[str, str] = {}
    for rows in ranked_lists:
        seen: set[str] = set()
        rank = 0
        for row in rows:
            offer = row.get("offer")
            if offer is None:
                raise ValueError("Each ranked candidate must include its offer record.")
            candidate_id = offer_id(offer)
            if candidate_id in seen:
                continue
            seen.add(candidate_id)
            rank += 1
            signature = offer_text(offer)
            previous = signatures.get(candidate_id)
            if previous is not None and previous != signature:
                raise ValueError(
                    f"Candidate ID {candidate_id!r} has conflicting identity snapshots."
                )
            signatures[candidate_id] = signature
            records[candidate_id] = offer
            scores[candidate_id] = scores.get(candidate_id, 0.0) + 1.0 / (constant + rank)

    ordered = sorted(scores, key=lambda item: (-scores[item], item))
    return [
        {"offer_id": candidate_id, "score": float(scores[candidate_id]), "offer": records[candidate_id]}
        for candidate_id in ordered[:limit]
    ]
