"""Shared synthetic fixture builders."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from product_resolution.schema import BenchmarkConfig, BenchmarkSplitMetadata, Offer


@pytest.fixture
def config() -> BenchmarkConfig:
    return BenchmarkConfig("pairwise", 80, "small", "unseen")


@pytest.fixture
def metadata(config: BenchmarkConfig) -> BenchmarkSplitMetadata:
    return BenchmarkSplitMetadata(config, "train", "fixture.jsonl", "0" * 64)


def make_offer(offer_id: str, entity: str, title: str | None = "Phone") -> Offer:
    return Offer(
        offer_id=offer_id,
        brand="Acme",
        title=title,
        description="Model X 128 GB, black",
        price="10.00",
        price_currency="USD",
        product_entity_id=entity,
        source_fields={},
    )


def write_rows(path: Path, rows: list[dict[str, Any]], compressed: bool = False) -> Path:
    content = "".join(json.dumps(row) + "\n" for row in rows)
    if compressed:
        with gzip.open(path, "wt", encoding="utf-8") as file:
            file.write(content)
    else:
        path.write_text(content, encoding="utf-8")
    return path
