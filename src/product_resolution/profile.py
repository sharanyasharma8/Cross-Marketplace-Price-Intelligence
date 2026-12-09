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
        "conflicting_offer_ids": sorted(conflicting_offer_ids),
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
        pair_ids_by_pair: dict[tuple[str, str], set[str]] = {}
        for row, key in zip(pair_rows, pair_keys, strict=True):
            labels_by_pair.setdefault(key, set()).add(row.label)
            pair_ids_by_pair.setdefault(key, set()).add(row.pair_id)
        duplicate_pair_ids = sorted(
            pair_id for pair_id, count in pair_id_counts.items() if count > 1
        )
        conflicting_pair_labels = [
            {"offer_ids": list(key), "labels": sorted(pair_labels)}
            for key, pair_labels in sorted(labels_by_pair.items())
            if len(pair_labels) > 1
        ]
        duplicate_pair_examples = [
            {
                "offer_ids": list(key),
                "pair_ids": sorted(pair_ids_by_pair[key]),
                "record_count": pair_counts[key],
                "labels": sorted(labels_by_pair[key]),
            }
            for key in sorted(pair_counts)
            if pair_counts[key] > 1
        ]
        negative_sampling_distribution = {
            "hard_negative": sum(row.label == 0 and row.is_hard_negative for row in pair_rows),
            "random_negative": sum(
                row.label == 0 and not row.is_hard_negative for row in pair_rows
            ),
        }
        result["duplicate_record_count"] = sum(count - 1 for count in pair_counts.values())
        result["duplicate_pair_id_count"] = len(duplicate_pair_ids)
        result["duplicate_pair_id_ids"] = duplicate_pair_ids
        result["duplicate_pair_id_occurrences"] = sum(
            count - 1 for count in pair_id_counts.values()
        )
        result["duplicate_pair_examples"] = duplicate_pair_examples
        result["conflicting_pair_label_count"] = len(conflicting_pair_labels)
        result["conflicting_pair_labels"] = conflicting_pair_labels
        result["pair_count"] = len(rows)
        result["positive_count"] = sum(label == 1 for label in labels)
        result["negative_count"] = sum(label == 0 for label in labels)
        result["hard_negative_distribution"] = {
            str(flag).lower(): count for flag, count in Counter(flags).items()
        }
        result["negative_sampling_distribution"] = negative_sampling_distribution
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


def _evaluation_membership(
    splits: Mapping[str, Sequence[PairwiseExample] | Sequence[MulticlassExample]],
    config: BenchmarkConfig,
) -> dict[str, Any]:
    """Measure test-entity membership against train plus validation."""
    development_offers = _rows_offers(splits["train"])[0] + _rows_offers(splits["validation"])[0]
    test_rows = splits["test"]
    test_offers = _rows_offers(test_rows)[0]
    development_entities = {
        offer.product_entity_id for offer in development_offers if offer.product_entity_id
    }
    test_entities = {offer.product_entity_id for offer in test_offers if offer.product_entity_id}
    seen_entities = development_entities & test_entities
    unseen_entities = test_entities - development_entities
    seen_fraction = len(seen_entities) / len(test_entities) if test_entities else 0.0
    if config.evaluation == "seen":
        membership_passed = bool(test_entities) and seen_fraction == 1.0
    elif config.evaluation == "unseen":
        membership_passed = bool(test_entities) and seen_fraction == 0.0
    else:
        membership_passed = bool(test_entities) and 0.45 <= seen_fraction <= 0.55
    unseen_flag_mismatch_count = sum(
        row.unseen != (row.offer.product_entity_id not in development_entities)
        for row in test_rows
        if isinstance(row, MulticlassExample)
    )
    return {
        "expected_mode": config.evaluation,
        "development_entity_count": len(development_entities),
        "test_entity_count": len(test_entities),
        "seen_entity_count": len(seen_entities),
        "unseen_entity_count": len(unseen_entities),
        "seen_entity_fraction": seen_fraction,
        "unseen_entity_fraction": (
            len(unseen_entities) / len(test_entities) if test_entities else 0.0
        ),
        "unseen_flag_mismatch_count": unseen_flag_mismatch_count,
        "membership_passed": membership_passed and unseen_flag_mismatch_count == 0,
    }


def _split_disjointness(
    splits: Mapping[str, Sequence[PairwiseExample] | Sequence[MulticlassExample]],
) -> dict[str, Any]:
    """Summarise offer, pair-ID and unordered-pair overlaps between partitions."""
    overlap_summary: dict[str, Any] = {}
    for left_name, right_name in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):
        left_rows = splits[left_name]
        right_rows = splits[right_name]
        left_offer_rows = _rows_offers(left_rows)[0]
        right_offer_rows = _rows_offers(right_rows)[0]
        left_offers = {offer.offer_id for offer in left_offer_rows}
        right_offers = {offer.offer_id for offer in right_offer_rows}
        offer_overlap = left_offers & right_offers
        left_entities = {
            offer.product_entity_id
            for offer in left_offer_rows
            if offer.product_entity_id is not None
        }
        right_entities = {
            offer.product_entity_id
            for offer in right_offer_rows
            if offer.product_entity_id is not None
        }
        entity_overlap = left_entities & right_entities
        pair_id_overlap: set[str] = set()
        unordered_pair_overlap: set[tuple[str, str]] = set()
        if (not left_rows or isinstance(left_rows[0], PairwiseExample)) and (
            not right_rows or isinstance(right_rows[0], PairwiseExample)
        ):
            left_pairs = [row for row in left_rows if isinstance(row, PairwiseExample)]
            right_pairs = [row for row in right_rows if isinstance(row, PairwiseExample)]
            pair_id_overlap = {row.pair_id for row in left_pairs} & {
                row.pair_id for row in right_pairs
            }
            left_keys = {
                (row.left.offer_id, row.right.offer_id)
                if row.left.offer_id <= row.right.offer_id
                else (row.right.offer_id, row.left.offer_id)
                for row in left_pairs
            }
            right_keys = {
                (row.left.offer_id, row.right.offer_id)
                if row.left.offer_id <= row.right.offer_id
                else (row.right.offer_id, row.left.offer_id)
                for row in right_pairs
            }
            unordered_pair_overlap = left_keys & right_keys
        overlap_summary[f"{left_name}/{right_name}"] = {
            "offer_id_overlap_count": len(offer_overlap),
            "entity_id_overlap_count": len(entity_overlap),
            "entity_ids": sorted(entity_overlap),
            "pair_id_overlap_count": len(pair_id_overlap),
            "unordered_pair_overlap_count": len(unordered_pair_overlap),
            "offer_ids": sorted(offer_overlap),
            "pair_ids": sorted(pair_id_overlap),
            "unordered_pairs": [list(pair) for pair in sorted(unordered_pair_overlap)],
        }
    offer_disjoint = all(item["offer_id_overlap_count"] == 0 for item in overlap_summary.values())
    pair_disjoint = all(item["pair_id_overlap_count"] == 0 for item in overlap_summary.values())
    unordered_pair_disjoint = all(
        item["unordered_pair_overlap_count"] == 0 for item in overlap_summary.values()
    )
    return {
        "offer_ids_disjoint": offer_disjoint,
        "entity_id_overlap_is_expected_by_evaluation_mode": True,
        "pair_ids_disjoint": pair_disjoint,
        "unordered_pairs_disjoint": unordered_pair_disjoint,
        "comparisons": overlap_summary,
    }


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
        "evaluation_membership": _evaluation_membership(ordered_splits, config),
        "split_disjointness": _split_disjointness(ordered_splits),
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
        "| Split | Rows | Labels | Occ. | Offers | Refs | Hard | Random |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("train", "validation", "test"):
        profile = report["per_split"][name]
        label_summary = ", ".join(
            f"{label}: {count}" for label, count in sorted(profile["class_distribution"].items())
        )
        negative_summary = profile.get("negative_sampling_distribution", {})
        lines.append(
            f"| {name} | {profile['record_count']} | {label_summary} | "
            f"{profile['offer_occurrences']} | {profile['distinct_offer_count']} | "
            f"{profile['duplicate_offer_id_occurrences']} | "
            f"{negative_summary.get('hard_negative', 0)} | "
            f"{negative_summary.get('random_negative', 0)} |"
        )
    lines.extend(["", "## Aggregate label distribution", ""])
    lines.extend(
        f"- {label}: {count}" for label, count in report["aggregate"]["class_distribution"].items()
    )
    negative_summary = report["aggregate"].get("negative_sampling_distribution", {})
    lines.extend(["", "## Aggregate negative sampling", ""])
    lines.extend(f"- {name}: {count}" for name, count in negative_summary.items())
    membership = report["evaluation_membership"]
    lines.extend(
        [
            "",
            "## Test entity membership",
            "",
            f"- Expected mode: {membership['expected_mode']}",
            f"- Development/test entities: {membership['development_entity_count']} / "
            f"{membership['test_entity_count']}",
            f"- Seen/unseen test entities: {membership['seen_entity_count']} / "
            f"{membership['unseen_entity_count']}",
            f"- Seen entity fraction: {membership['seen_entity_fraction']:.2%}",
            f"- Membership check: {'PASS' if membership['membership_passed'] else 'FAIL'}",
            "",
            "## Cross-split disjointness",
            "",
            f"- Offer IDs disjoint: {report['split_disjointness']['offer_ids_disjoint']}",
            f"- Pair IDs disjoint: {report['split_disjointness']['pair_ids_disjoint']}",
            "- Unordered pairs disjoint: "
            f"{report['split_disjointness']['unordered_pairs_disjoint']}",
            "- Shared product entities are expected for seen/half-seen modes; "
            "entity overlap is not an offer-leakage failure.",
            "",
            "| Boundary | Shared entity IDs | Count |",
            "|---|---|---:|",
            *[
                f"| {boundary} | {', '.join(values['entity_ids']) or 'none'} | "
                f"{values['entity_id_overlap_count']} |"
                for boundary, values in report["split_disjointness"]["comparisons"].items()
            ],
        ]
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
        "duplicate_pair_id_count",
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
        lines.extend(["", "## Negative sampling distribution", ""])
        lines.extend(
            f"- {key}: {value}" for key, value in profile["negative_sampling_distribution"].items()
        )
    if "unseen_distribution" in profile:
        lines.extend(["", "## Unseen distribution", ""])
        lines.extend(f"- {key}: {value}" for key, value in profile["unseen_distribution"].items())
    lines.extend(["", "## Text lengths", ""])
    lines.append(f"- Characters (mean / median / max): {profile['text_length_chars']}")
    lines.append(f"- Words (mean / median / max): {profile['text_length_words']}")
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, markdown_path
