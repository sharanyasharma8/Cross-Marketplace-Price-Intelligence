"""Build weighted offer graphs from pairwise matching predictions."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from product_resolution.retrieval.common import offer_id


def build_match_graph(
    offers: Sequence[Any],
    edges: Iterable[Mapping[str, Any]],
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Build a deterministic undirected graph from finite match probabilities."""
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be finite and between 0 and 1.")
    nodes: dict[str, Any] = {}
    for offer in offers:
        item_id = offer_id(offer)
        if item_id in nodes:
            raise ValueError(f"Duplicate offer ID in graph nodes: {item_id!r}.")
        nodes[item_id] = offer
    strongest: dict[tuple[str, str], float] = {}
    for edge in edges:
        left_value = edge.get("left_id", edge.get("query_id"))
        right_value = edge.get("right_id", edge.get("offer_id"))
        if left_value is None or right_value is None:
            continue
        left = str(left_value).strip()
        right = str(right_value).strip()
        if not left or not right or left == right or left not in nodes or right not in nodes:
            continue
        score_value = edge.get("score", edge.get("probability", 0.0))
        if isinstance(score_value, bool) or not isinstance(score_value, (int, float, str)):
            raise ValueError("Match edge scores must be numeric probabilities.")
        try:
            score = float(score_value)
        except ValueError as exc:
            raise ValueError("Match edge scores must be numeric probabilities.") from exc
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Match edge scores must be finite probabilities between 0 and 1.")
        if score < threshold:
            continue
        key = (min(left, right), max(left, right))
        strongest[key] = max(score, strongest.get(key, -math.inf))
    ranked_edges = sorted(
        (
            (left, right, score)
            for (left, right), score in strongest.items()
        ),
        key=lambda row: (-row[2], row[0], row[1]),
    )
    output = [
        {"left_id": left, "right_id": right, "score": score}
        for left, right, score in ranked_edges
    ]
    return {"nodes": nodes, "edges": output}
