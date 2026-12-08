"""Deterministic candidate blocking using product identity attributes."""

from __future__ import annotations

import re
import sys
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from product_resolution.retrieval.common import (
    get_value,
    make_result,
    normalise_text,
    offer_id,
    unique_records,
)

_MODEL_RE = re.compile(r"\b(?=[a-z0-9-]*\d)[a-z]{1,8}[-]?[a-z0-9]{2,}(?:[-][a-z0-9]+)*\b", re.I)
_SPEC_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:tb|gb|mb|kg|g|mg|ml|l|mm|cm|m|inch|in|w|v|mah|hz)\b",
    re.I,
)


def _clean(value: Any) -> str:
    if value is None:
        return ""
    raw = str(value).strip()
    if not raw or raw.lower() in {"nan", "none", "null", "<na>", "nat"}:
        return ""
    return re.sub(r"[^a-z0-9]+", " ", normalise_text(raw)).strip()


def _brand(record: Any) -> str:
    return _clean(get_value(record, "brand"))


def _models(record: Any) -> set[str]:
    explicit = get_value(record, "model_number")
    if explicit:
        values = [str(explicit)]
    else:
        values = [str(get_value(record, "title", "")), str(get_value(record, "description", ""))]
    found: set[str] = set()
    for value in values:
        found.update(_clean(item) for item in _MODEL_RE.findall(value))
    return {re.sub(r"[^a-z0-9]", "", item.lower()) for item in found if item}


def _specs(record: Any) -> set[str]:
    text = " ".join(
        str(get_value(record, field, "") or "")
        for field in ("title", "description", "specifications", "attributes")
    )
    return {_clean(item) for item in _SPEC_RE.findall(text)}


def _category(record: Any) -> str:
    return _clean(get_value(record, "category") or get_value(record, "product_type"))


class RuleBlocker:
    def __init__(self) -> None:
        self.records: list[Any] = []
        self.ids: list[str] = []
        self.blocks: dict[str, dict[str, list[int]]] = {}
        self.memory_bytes = 0

    def fit(self, records: Sequence[Any]) -> RuleBlocker:
        self.records, self.ids = unique_records(records)
        if not self.records:
            raise ValueError("Cannot build rule blocks from an empty catalogue.")
        self.blocks = {
            name: defaultdict(list)
            for name in ("brand_model", "model", "brand_category", "brand_spec")
        }
        for index, record in enumerate(self.records):
            brand = _brand(record)
            category = _category(record)
            models = _models(record)
            specs = _specs(record)
            for model in models:
                self.blocks["model"][model].append(index)
                if brand:
                    self.blocks["brand_model"][f"{brand}|{model}"].append(index)
            if brand and category:
                self.blocks["brand_category"][f"{brand}|{category}"].append(index)
            if brand:
                for spec in specs:
                    self.blocks["brand_spec"][f"{brand}|{spec}"].append(index)
        self.memory_bytes = sys.getsizeof(self.blocks)
        for block in self.blocks.values():
            self.memory_bytes += sys.getsizeof(block)
            for key, values in block.items():
                self.memory_bytes += sys.getsizeof(key) + sys.getsizeof(values)
        return self

    def search(
        self,
        query: Any,
        k: int = 10,
        exclude_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        if not self.records:
            raise RuntimeError("Call fit() before search().")
        if k < 1:
            raise ValueError("k must be at least 1.")
        brand = _brand(query)
        category = _category(query)
        models = _models(query)
        specs = _specs(query)
        hits: dict[int, float] = defaultdict(float)
        for model in models:
            for index in self.blocks["model"].get(model, []):
                hits[index] += 3.0
            if brand:
                for index in self.blocks["brand_model"].get(f"{brand}|{model}", []):
                    hits[index] += 4.0
        if brand and category:
            for index in self.blocks["brand_category"].get(f"{brand}|{category}", []):
                hits[index] += 1.0
        if brand:
            for spec in specs:
                for index in self.blocks["brand_spec"].get(f"{brand}|{spec}", []):
                    hits[index] += 0.5
        blocked = set(exclude_ids or ())
        try:
            blocked.add(offer_id(query))
        except ValueError:
            pass
        ranked = [(index, score) for index, score in hits.items() if self.ids[index] not in blocked]
        ranked.sort(key=lambda item: (-item[1], self.ids[item[0]]))
        return [make_result(self.records[i], score) for i, score in ranked[:k]]
