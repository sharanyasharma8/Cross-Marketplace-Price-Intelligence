"""Generate measured dataset profiles and concise Markdown reports."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean, median
from typing import Any

from product_resolution.schema import (
    BenchmarkConfig,
    MulticlassExample,
    Offer,
    PairwiseExample,
)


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
    """Profile rows without mistaking repeated pair references for duplicate offers."""

    offers, labels, flags = _rows_offers(rows)
    unique_offers: dict[str, Offer] = {}
    offer_signatures: dict[str, tuple[str | None, ...]] = {}
    conflicting_offer_ids: set[str] = set()
    for offer in offers:
        signature = (
            offer.brand,
            offer.title,
            offer.description,
            offer.price,
            offer.price_currency,
            offer.product_entity_id,
        )
        if offer.offer_id in offer_signatures and offer_signatures[offer.offer_id] != signature:
            conflicting_offer_ids.add(offer.offer_id)
        else:
            offer_signatures[offer.offer_id] = signature
            unique_offers.setdefault(offer.offer_id, offer)

    content_entities: dict[tuple[str | None, ...], set[str | None]] = {}
    for offer in unique_offers.values():
        content_signature = (
            offer.brand,
            offer.title,
            offer.description,
            offer.price,
            offer.price_currency,
        )
        content_entities.setdefault(content_signature, set()).add(offer.product_entity_id)
    duplicate_content_count = sum(len(values) - 1 for values in content_entities.values())
    duplicate_content_entity_conflicts = sum(
        1 for values in content_entities.values() if len(values) > 1
    )

    unique_offer_rows = list(unique_offers.values())

    def _missingness(source: Sequence[Offer]) -> dict[str, dict[str, float | int]]:
        result: dict[str, dict[str, float | int]] = {}
        for name in ("brand", "title", "description", "price", "price_currency"):
            missing_count = sum(
                getattr(offer, name) is None or getattr(offer, name) == "" for offer in source
            )
            result[name] = {
                "count": missing_count,
                "rate": missing_count / len(source) if source else 0.0,
            }
        return result

    missingness = _missingness(unique_offer_rows)
    occurrence_missingness = _missingness(offers)

    text_values = [
        " ".join(value for value in (offer.brand, offer.title, offer.description) if value)
        for offer in unique_offer_rows
    ]
    char_lengths = [len(value) for value in text_values]
    word_lengths = [len(value.split()) for value in text_values]
    result: dict[str, Any] = {
        "record_count": len(rows),
        "offer_occurrences": len(offers),
        "distinct_offer_count": len(unique_offers),
        "distinct_product_entity_count": len(
            {offer.product_entity_id for offer in unique_offers.values() if offer.product_entity_id}
        ),
        "duplicate_offer_id_occurrences": len(offers) - len(unique_offers),
        "conflicting_offer_id_count": len(conflicting_offer_ids),
        "duplicate_content_signature_count": duplicate_content_count,
        "duplicate_content_entity_conflict_count": duplicate_content_entity_conflicts,
        "duplicate_record_count": 0,
        "missingness_basis": "distinct_offer_ids",
        "missingness": missingness,
        "offer_occurrence_missingness": occurrence_missingness,
        "brand_coverage": (
            sum(bool(offer.brand) for offer in unique_offer_rows) / len(unique_offer_rows)
            if unique_offer_rows
            else 0.0
        ),
        "description_coverage": (
            sum(bool(offer.description) for offer in unique_offer_rows) / len(unique_offer_rows)
            if unique_offer_rows
            else 0.0
        ),
        "class_distribution": {str(label): count for label, count in Counter(labels).items()},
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
        pair_rows = [row for row in rows if isinstance(row, PairwiseExample)]
        pair_keys: list[tuple[str, str]] = []
        for row in pair_rows:
            left_id, right_id = row.left.offer_id, row.right.offer_id
            pair_keys.append((left_id, right_id) if left_id <= right_id else (right_id, left_id))
        pair_counts = Counter(pair_keys)
        pair_id_counts = Counter(row.pair_id for row in pair_rows)
        labels_by_pair: dict[tuple[str, str], set[int]] = {}
        for row, key in zip(pair_rows, pair_keys, strict=True):
            labels_by_pair.setdefault(key, set()).add(row.label)
        result["duplicate_record_count"] = sum(count - 1 for count in pair_counts.values())
        result["duplicate_pair_id_occurrences"] = sum(
            count - 1 for count in pair_id_counts.values()
        )
        result["conflicting_pair_label_count"] = sum(
            1 for pair_labels in labels_by_pair.values() if len(pair_labels) > 1
        )
        result["pair_count"] = len(rows)
        result["positive_count"] = sum(label == 1 for label in labels)
        result["negative_count"] = sum(label == 0 for label in labels)
        result["hard_negative_distribution"] = {
            str(flag).lower(): count for flag, count in Counter(flags).items()
        }
    elif rows:
        offer_id_counts = Counter(
            row.offer.offer_id for row in rows if isinstance(row, MulticlassExample)
        )
        result["duplicate_record_count"] = sum(count - 1 for count in offer_id_counts.values())
        result["unseen_distribution"] = {
            str(flag).lower(): count for flag, count in Counter(flags).items()
        }
    return result


def _split_overlap_details(
    splits: Mapping[str, Sequence[PairwiseExample] | Sequence[MulticlassExample]],
) -> list[dict[str, Any]]:
    """Return exact offer-level evidence for IDs repeated across benchmark splits."""

    occurrences: dict[str, dict[str, dict[str, Any]]] = {}
    for split_name in ("train", "validation", "test"):
        occurrences[split_name] = {}
        for row in splits[split_name]:
            row_offers: tuple[tuple[Offer, str | None], ...]
            if isinstance(row, PairwiseExample):
                row_offers = ((row.left, row.pair_id), (row.right, row.pair_id))
            else:
                row_offers = ((row.offer, None),)
            for offer, pair_id in row_offers:
                entry = occurrences[split_name].setdefault(
                    offer.offer_id,
                    {
                        "product_entity_id": offer.product_entity_id,
                        "brand": offer.brand,
                        "title": offer.title,
                        "source_file": row.metadata.source_file,
                        "pair_ids": set(),
                    },
                )
                if pair_id is not None:
                    entry["pair_ids"].add(pair_id)

    details: list[dict[str, Any]] = []
    split_names = ("train", "validation", "test")
    for left_index, left_name in enumerate(split_names):
        for right_name in split_names[left_index + 1 :]:
            shared_ids = sorted(occurrences[left_name].keys() & occurrences[right_name].keys())
            for offer_id in shared_ids:
                splits_detail: dict[str, Any] = {}
                for split_name in (left_name, right_name):
                    entry = occurrences[split_name][offer_id]
                    splits_detail[split_name] = {
                        **entry,
                        "pair_ids": sorted(entry["pair_ids"]),
                    }
                details.append({"offer_id": offer_id, "splits": splits_detail})
    return details


def build_data_quality_report(
    splits: Mapping[str, Sequence[PairwiseExample] | Sequence[MulticlassExample]],
    config: BenchmarkConfig,
    archive_provenance: Mapping[str, Any],
    integrity_errors: Sequence[str],
) -> dict[str, Any]:
    """Build a deterministic all-splits report from measured records and provenance."""

    ordered_splits = {name: splits[name] for name in ("train", "validation", "test")}
    per_split = {name: profile_dataset(rows) for name, rows in ordered_splits.items()}
    all_rows = [row for rows in ordered_splits.values() for row in rows]
    aggregate_rows: list[PairwiseExample] | list[MulticlassExample]
    if config.task == "pairwise":
        aggregate_rows = [row for row in all_rows if isinstance(row, PairwiseExample)]
    else:
        aggregate_rows = [row for row in all_rows if isinstance(row, MulticlassExample)]
    partition_sources: dict[str, dict[str, str | None]] = {}
    for name, rows in ordered_splits.items():
        partition_sources[name] = {}
        for row in rows:
            partition_sources[name][row.metadata.source_file] = row.metadata.source_sha256
    return {
        "report_schema_version": 1,
        "benchmark": {
            "task": config.task,
            "archive_name": config.archive_name,
            "corner_case_percent": config.corner_case_percent,
            "development_size": config.development_size,
            "evaluation": config.evaluation,
        },
        "per_split": per_split,
        "aggregate": profile_dataset(aggregate_rows),
        "split_overlap_details": _split_overlap_details(ordered_splits),
        "partition_provenance": partition_sources,
        "archive_provenance": dict(archive_provenance),
        "integrity_checks": {
            "passed": not integrity_errors,
            "error_count": len(integrity_errors),
            "errors": list(integrity_errors),
        },
    }


def write_data_quality_report(report: Mapping[str, Any], output_dir: Path) -> tuple[Path, Path]:
    """Write the deterministic JSON and Markdown all-splits data-quality report."""

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "data_quality_report.json"
    markdown_path = output_dir / "data_quality_report.md"
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    integrity = report["integrity_checks"]
    archive = report["archive_provenance"]
    lines = [
        "# WDC data-quality report",
        "",
        f"- Task: {report['benchmark']['task']}",
        f"- Archive: {report['benchmark']['archive_name']}",
        f"- Development size: {report['benchmark']['development_size']}",
        f"- Evaluation: {report['benchmark']['evaluation']}",
        f"- Integrity status: {'PASS' if integrity['passed'] else 'FAIL'}",
        f"- Archive SHA-256: {archive.get('sha256') or 'not available'}",
        f"- Archive size (bytes): {archive.get('size_bytes') or 'not available'}",
        "",
        "## Split summary",
        "",
        "| Split | Rows | Offer occurrences | Distinct offers | Duplicated rows |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ("train", "validation", "test"):
        profile = report["per_split"][name]
        lines.append(
            f"| {name} | {profile['record_count']} | {profile['offer_occurrences']} | "
            f"{profile['distinct_offer_count']} | {profile['duplicate_record_count']} |"
        )
    lines.extend(["", "## Aggregate label distribution", ""])
    lines.extend(
        f"- {label}: {count}" for label, count in report["aggregate"]["class_distribution"].items()
    )
    lines.extend(
        [
            "",
            "## Aggregate missingness",
            "",
            f"Basis: {report['aggregate']['missingness_basis']}. "
            "Pairwise offer-occurrence missingness is retained in the JSON report.",
            "",
            "| Field | Missing | Rate |",
            "|---|---:|---:|",
        ]
    )
    for field_name, value in report["aggregate"]["missingness"].items():
        lines.append(f"| {field_name} | {value['count']} | {value['rate']:.2%} |")
    lines.extend(["", "## Duplicate and conflict diagnostics", ""])
    aggregate = report["aggregate"]
    for key in (
        "duplicate_offer_id_occurrences",
        "conflicting_offer_id_count",
        "duplicate_content_signature_count",
        "duplicate_content_entity_conflict_count",
        "duplicate_record_count",
        "duplicate_pair_id_occurrences",
        "conflicting_pair_label_count",
    ):
        if key in aggregate:
            lines.append(f"- {key}: {aggregate[key]}")
    lines.extend(["", "## Cross-split offer overlap details", ""])
    overlap_details = report["split_overlap_details"]
    if not overlap_details:
        lines.append("- No offer IDs were found in more than one split.")
    else:
        for detail in overlap_details:
            lines.append(f"- Offer ID `{detail['offer_id']}`")
            for split_name, evidence in detail["splits"].items():
                pair_ids = ", ".join(evidence["pair_ids"]) or "not applicable"
                lines.append(
                    f"  - {split_name}: entity={evidence['product_entity_id']}, "
                    f"source={evidence['source_file']}, pair_ids={pair_ids}, "
                    f"title={evidence['title']!r}"
                )
    lines.extend(["", "## Integrity checks", ""])
    if integrity["errors"]:
        lines.extend(f"- FAIL: {error}" for error in integrity["errors"])
    else:
        lines.append("- All recorded archive, source hash, and split-validation checks passed.")
    lines.extend(["", "## Source partitions", ""])
    for split in ("train", "validation", "test"):
        for source_file, digest in report["partition_provenance"][split].items():
            lines.append(f"- {split}: {source_file} (SHA-256 {digest or 'not available'})")
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, markdown_path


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
    lines.extend(
        f"- {key}: {value['count']} ({value['rate']:.1%})"
        for key, value in profile["missingness"].items()
    )
    lines.extend(["", "## Benchmark configuration", ""])
    lines.extend(f"- {value}" for value in profile["benchmark_configurations"])
    lines.extend(["", "## Split", ""])
    lines.extend(f"- {value}" for value in profile["split"])
    if "hard_negative_distribution" in profile:
        lines.extend(["", "## Hard-negative distribution", ""])
        lines.extend(
            f"- {key}: {value}" for key, value in profile["hard_negative_distribution"].items()
        )
    if "unseen_distribution" in profile:
        lines.extend(["", "## Unseen distribution", ""])
        lines.extend(f"- {key}: {value}" for key, value in profile["unseen_distribution"].items())
    lines.extend(["", "## Text lengths", ""])
    lines.append(f"- Characters (mean / median / max): {profile['text_length_chars']}")
    lines.append(f"- Words (mean / median / max): {profile['text_length_words']}")
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, markdown_path
