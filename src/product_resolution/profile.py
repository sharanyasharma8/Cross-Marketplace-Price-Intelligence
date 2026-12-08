"""Generate measured dataset profiles and concise Markdown reports."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from statistics import mean, median
from typing import Any

from product_resolution.schema import MulticlassExample, Offer, PairwiseExample


def _rows_offers(
    rows: Sequence[PairwiseExample] | Sequence[MulticlassExample],
) -> tuple[list[Offer], list[str | int], list[bool]]:
    offers: list[Offer] = []
    labels: list[str | int] = []
    flags: list[bool] = []
    for row in rows:
        if isinstance(row, PairwiseExample):
            offers.extend((row.left, row.right))
            labels.append(row.label)
            flags.append(row.is_hard_negative)
        else:
            offers.append(row.offer)
            labels.append(row.label)
            flags.append(row.unseen)
    return offers, labels, flags


def profile_dataset(
    rows: Sequence[PairwiseExample] | Sequence[MulticlassExample],
) -> dict[str, Any]:
    """Calculate record counts, coverage, duplicate rows, class balance, and text lengths."""

    offers, labels, flags = _rows_offers(rows)
    unique_offers = {offer.offer_id for offer in offers}
    entities = {offer.product_entity_id for offer in offers if offer.product_entity_id}
    signatures = Counter(
        (offer.brand, offer.title, offer.description, offer.price, offer.price_currency)
        for offer in offers
    )
    text_values = [
        " ".join(value for value in (offer.brand, offer.title, offer.description) if value)
        for offer in offers
    ]
    char_lengths = [len(value) for value in text_values]
    word_lengths = [len(value.split()) for value in text_values]
    result: dict[str, Any] = {
        "record_count": len(rows),
        "offer_occurrences": len(offers),
        "distinct_offer_count": len(unique_offers),
        "distinct_product_entity_count": len(entities),
        "duplicate_record_count": sum(count - 1 for count in signatures.values() if count > 1),
        "missingness": {
            name: sum(
                getattr(offer, name) is None or getattr(offer, name) == "" for offer in offers
            )
            for name in ("brand", "title", "description", "price", "price_currency")
        },
        "brand_coverage": (
            sum(bool(offer.brand) for offer in offers) / len(offers) if offers else 0.0
        ),
        "description_coverage": (
            sum(bool(offer.description) for offer in offers) / len(offers) if offers else 0.0
        ),
        "class_distribution": dict(Counter(labels)),
        "text_length_chars": {
            "count": len(char_lengths),
            "mean": mean(char_lengths) if char_lengths else 0.0,
            "median": median(char_lengths) if char_lengths else 0.0,
            "max": max(char_lengths, default=0),
        },
        "text_length_words": {
            "count": len(word_lengths),
            "mean": mean(word_lengths) if word_lengths else 0.0,
            "median": median(word_lengths) if word_lengths else 0.0,
            "max": max(word_lengths, default=0),
        },
        "benchmark_configurations": sorted(
            {
                f"{row.metadata.config.archive_name}/"
                f"{row.metadata.config.development_size}/{row.metadata.config.evaluation}"
                for row in rows
            }
        ),
        "split": sorted({row.metadata.split for row in rows}),
        "source_files": sorted({row.metadata.source_file for row in rows}),
        "source_sha256": sorted(
            {row.metadata.source_sha256 for row in rows if row.metadata.source_sha256 is not None}
        ),
    }
    if rows and isinstance(rows[0], PairwiseExample):
        result["pair_count"] = len(rows)
        result["positive_count"] = sum(label == 1 for label in labels)
        result["negative_count"] = sum(label == 0 for label in labels)
        result["hard_negative_distribution"] = dict(Counter(flags))
    elif rows:
        result["unseen_distribution"] = dict(Counter(flags))
    return result


def write_profile(profile: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    """Write a JSON profile and a concise Markdown summary."""

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "profile.json"
    markdown_path = output_dir / "profile.md"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(profile, file, indent=2, sort_keys=True)
        file.write("\n")
    lines = [
        "# WDC dataset profile",
        "",
        f"- Records: {profile['record_count']}",
        f"- Offer occurrences: {profile['offer_occurrences']}",
        f"- Distinct offers: {profile['distinct_offer_count']}",
        f"- Distinct product entities: {profile['distinct_product_entity_count']}",
        f"- Duplicate records: {profile['duplicate_record_count']}",
        f"- Brand coverage: {profile['brand_coverage']:.1%}",
        f"- Description coverage: {profile['description_coverage']:.1%}",
        "",
        "## Class distribution",
        "",
    ]
    lines.extend(f"- {key}: {value}" for key, value in profile["class_distribution"].items())
    lines.extend(["", "## Missing values", ""])
    lines.extend(f"- {key}: {value}" for key, value in profile["missingness"].items())
    lines.extend(["", "## Benchmark configuration", ""])
    lines.extend(f"- {value}" for value in profile["benchmark_configurations"])
    lines.extend(["", "## Split", ""])
    lines.extend(f"- {value}" for value in profile["split"])
    if "hard_negative_distribution" in profile:
        lines.extend(["", "## Hard-negative distribution", ""])
        lines.extend(
            f"- {key}: {value}"
            for key, value in profile["hard_negative_distribution"].items()
        )
    if "unseen_distribution" in profile:
        lines.extend(["", "## Unseen distribution", ""])
        lines.extend(f"- {key}: {value}" for key, value in profile["unseen_distribution"].items())
    lines.extend(["", "## Text lengths", ""])
    lines.append(f"- Characters (mean / median / max): {profile['text_length_chars']}")
    lines.append(f"- Words (mean / median / max): {profile['text_length_words']}")
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, markdown_path
