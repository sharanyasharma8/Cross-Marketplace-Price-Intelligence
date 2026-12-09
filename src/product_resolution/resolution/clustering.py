"""Offer clustering methods based on weighted matching edges."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from product_resolution.resolution.constraints import are_compatible
from product_resolution.retrieval.common import offer_id


def _edge_rows(
    edges: Iterable[Mapping[str, Any]], threshold: float
) -> list[tuple[str, str, float]]:
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be finite and between 0 and 1.")
    strongest: dict[tuple[str, str], float] = {}
    for edge in edges:
        left_value = edge.get("left_id", edge.get("query_id"))
        right_value = edge.get("right_id", edge.get("offer_id"))
        if left_value is None or right_value is None:
            continue
        left = str(left_value).strip()
        right = str(right_value).strip()
        if not left or not right or left == right:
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
    rows = [(left, right, score) for (left, right), score in strongest.items()]
    rows.sort(key=lambda row: (-row[2], row[0], row[1]))
    return rows


def _label_groups(ids: Sequence[str], groups: Mapping[str, str]) -> dict[str, str]:
    members: dict[str, list[str]] = defaultdict(list)
    for item_id in ids:
        members[groups[item_id]].append(item_id)
    ordered = sorted(members.values(), key=lambda values: min(values))
    output = {}
    for index, values in enumerate(ordered, start=1):
        label = f"entity_{index:05d}"
        for item_id in values:
            output[item_id] = label
    return output


class _UnionFind:
    def __init__(self, ids: Sequence[str]) -> None:
        self.parent = {item_id: item_id for item_id in ids}
        self.members = {item_id: {item_id} for item_id in ids}

    def find(self, item_id: str) -> str:
        while self.parent[item_id] != item_id:
            self.parent[item_id] = self.parent[self.parent[item_id]]
            item_id = self.parent[item_id]
        return item_id

    def merge(self, left: str, right: str) -> str:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return left_root
        if (len(self.members[left_root]), left_root) < (len(self.members[right_root]), right_root):
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        self.members[left_root].update(self.members.pop(right_root))
        return left_root


def connected_components(
    offers: Sequence[Any], edges: Iterable[Mapping[str, Any]], threshold: float = 0.5
) -> dict[str, str]:
    ids = [offer_id(offer) for offer in offers]
    if len(ids) != len(set(ids)):
        raise ValueError("Offers must have unique IDs before clustering.")
    union = _UnionFind(ids)
    for left, right, _ in _edge_rows(edges, threshold):
        if left in union.parent and right in union.parent:
            union.merge(left, right)
    groups = {item_id: union.find(item_id) for item_id in ids}
    return _label_groups(ids, groups)


def constrained_union_find(
    offers: Sequence[Any], edges: Iterable[Mapping[str, Any]], threshold: float = 0.5
) -> dict[str, str]:
    records = {offer_id(offer): offer for offer in offers}
    ids = list(records)
    if len(ids) != len(offers):
        raise ValueError("Offers must have unique IDs before clustering.")
    union = _UnionFind(ids)
    for left, right, _ in _edge_rows(edges, threshold):
        if left not in records or right not in records:
            continue
        left_root = union.find(left)
        right_root = union.find(right)
        if left_root == right_root:
            continue
        left_members = union.members[left_root]
        right_members = union.members[right_root]
        compatible = all(
            are_compatible(records[a], records[b]) for a in left_members for b in right_members
        )
        if compatible:
            union.merge(left_root, right_root)
    groups = {item_id: union.find(item_id) for item_id in ids}
    return _label_groups(ids, groups)


def complete_linkage(
    offers: Sequence[Any], edges: Iterable[Mapping[str, Any]], threshold: float = 0.5
) -> dict[str, str]:
    """Greedily merge only when every cross-cluster pair has a strong edge."""
    records = {offer_id(offer): offer for offer in offers}
    ids = list(records)
    if len(ids) != len(offers):
        raise ValueError("Offers must have unique IDs before clustering.")
    union = _UnionFind(ids)
    all_scores: dict[tuple[str, str], float] = {}
    rows = _edge_rows(edges, threshold)
    for left, right, score in rows:
        all_scores[(min(left, right), max(left, right))] = score
    for left, right, _ in rows:
        if left not in records or right not in records:
            continue
        left_root = union.find(left)
        right_root = union.find(right)
        if left_root == right_root:
            continue
        left_members = union.members[left_root]
        right_members = union.members[right_root]
        valid = True
        for a in left_members:
            for b in right_members:
                pair = (min(a, b), max(a, b))
                if all_scores.get(pair, 0.0) < threshold or not are_compatible(
                    records[a], records[b]
                ):
                    valid = False
                    break
            if not valid:
                break
        if valid:
            union.merge(left_root, right_root)
    groups = {item_id: union.find(item_id) for item_id in ids}
    return _label_groups(ids, groups)
