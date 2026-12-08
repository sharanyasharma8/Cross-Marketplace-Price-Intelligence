"""Build weighted offer graphs from pairwise matching predictions."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from product_resolution.retrieval.common import offer_id


def build_match_graph(
    offers: Sequence[Any],
    edges: Iterable[Mapping[str, Any]],
    threshold: float = 0.5,
) -> dict[str, Any]:
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")
    nodes = {offer_id(offer): offer for offer in offers}
    output: list[dict[str, str | float]] = []
    seen: set[tuple[str, str]] = set()
    for edge in edges:
        left = str(edge.get("left_id", edge.get("query_id", "")))
        right = str(edge.get("right_id", edge.get("offer_id", "")))
        score = float(edge.get("score", edge.get("probability", 0.0)))
        if not left or not right or left == right or left not in nodes or right not in nodes:
            continue
        if score < threshold:
            continue
        key = (min(left, right), max(left, right))
        if key in seen:
            continue
        seen.add(key)
        output.append({"left_id": key[0], "right_id": key[1], "score": score})
    output.sort(
        key=lambda row: (
            -float(row["score"]),
            str(row["left_id"]),
            str(row["right_id"]),
        )
    )
    return {"nodes": nodes, "edges": output}
