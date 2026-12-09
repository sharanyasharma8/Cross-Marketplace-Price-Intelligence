"""Trace cross-partition offer and pair overlaps to exact WDC source rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import zipfile
from collections import defaultdict
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from typing import Any

from product_resolution.download import (
    DATASET_NAMES,
    archive_url,
    download_archive,
    extract_archive,
    sha256_file,
)
from product_resolution.loader import find_split_file, load_pairwise, read_jsonl
from product_resolution.reproducibility import setup_logging
from product_resolution.schema import BenchmarkConfig
from product_resolution.validation import validate_splits
from profile_wdc import _verify_archive, _verify_partition_hashes

CORNER_CASE_PERCENTS = (20, 50, 80)
DEVELOPMENT_SIZES = ("small", "medium", "large")
EVALUATIONS = ("seen", "half-seen", "unseen")
ARCHIVE_NAMES = tuple(f"{percent}pair" for percent in CORNER_CASE_PERCENTS)
EVALUATION_MARKERS = {
    "seen": "rnd000un",
    "half-seen": "rnd050un",
    "unseen": "rnd100un",
}
OFFER_SOURCE_FIELDS = (
    "brand",
    "title",
    "description",
    "price",
    "priceCurrency",
    "cluster_id",
)


def _digest_record(row: dict[str, Any]) -> str:
    encoded = json.dumps(
        row,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _source_offer(row: dict[str, Any], suffix: str) -> dict[str, Any]:
    return {
        "offer_id": str(row[f"id{suffix}"]),
        "product_entity_id": str(row[f"cluster_id{suffix}"]),
        **{
            field: row.get(f"{field}{suffix}")
            for field in OFFER_SOURCE_FIELDS
            if field != "cluster_id"
        },
    }


def _row_reference(split: str, row_number: int) -> str:
    return f"{split}:{row_number}"


def _selection_errors(
    config: BenchmarkConfig,
    split_name: str,
    source_path: Path,
    archive_member_names: set[str],
) -> list[str]:
    """Check the selected source member against the official filename contract."""
    source_name = source_path.name.lower()
    source_stem = source_name
    for suffix in (".jsonl.gz", ".json.gz", ".jsonl", ".json"):
        if source_stem.endswith(suffix):
            source_stem = source_stem[: -len(suffix)]
            break
    normalized = re.sub(r"[^a-z0-9]+", "", source_stem)
    expected_corner = {20: "20cc80", 50: "50cc50", 80: "80cc20"}[config.corner_case_percent]
    expected_evaluation = "rnd000un"
    if split_name == "test":
        expected_evaluation = EVALUATION_MARKERS[config.evaluation]
    errors: list[str] = []
    if expected_corner not in normalized:
        errors.append(
            f"{split_name} selected file has wrong corner-case marker: {source_path.name}"
        )
    if expected_evaluation not in normalized:
        errors.append(
            f"{split_name} selected file has wrong evaluation marker "
            f"(expected {expected_evaluation}): {source_path.name}"
        )
    if split_name == "train" and "train" not in normalized:
        errors.append(f"Selected file is not a training member: {source_path.name}")
    if split_name == "validation" and not any(
        token in normalized for token in ("validation", "valid", "val", "dev")
    ):
        errors.append(f"Selected file is not a validation member: {source_path.name}")
    if split_name == "test" and not normalized.endswith("gs"):
        errors.append(f"Selected test file is not a gold-standard member: {source_path.name}")
    if split_name != "test" and config.development_size not in normalized:
        errors.append(
            f"{split_name} selected file does not match development size "
            f"{config.development_size}: {source_path.name}"
        )
    if source_path.name not in archive_member_names:
        errors.append(
            f"Selected source is not a top-level member of the configured archive: "
            f"{source_path.name}"
        )
    return errors


def _cross_split_groups(
    occurrences: dict[str, list[dict[str, str]]],
) -> dict[str, list[dict[str, str]]]:
    return {
        key: sorted(values, key=lambda item: (item["split"], item["row_reference"]))
        for key, values in sorted(occurrences.items())
        if len({item["split"] for item in values}) > 1
    }


def _partition_evidence(
    config: BenchmarkConfig,
    paths: dict[str, Path],
) -> dict[str, Any]:
    """Inspect raw rows and compare the canonical loader projection to source IDs."""
    row_evidence: dict[str, dict[str, Any]] = {}
    partition_summary: dict[str, dict[str, Any]] = {}
    offer_occurrences: dict[str, list[dict[str, str]]] = defaultdict(list)
    pair_id_occurrences: dict[str, list[dict[str, str]]] = defaultdict(list)
    unordered_pair_occurrences: dict[str, list[dict[str, str]]] = defaultdict(list)
    loader_identifier_mismatches: list[dict[str, Any]] = []
    pair_id_construction_mismatches: list[dict[str, Any]] = []
    splits: dict[str, list[Any]] = {}

    for split_name in ("train", "validation", "test"):
        source_path = paths[split_name]
        source_hash = sha256_file(source_path)
        source_rows = read_jsonl(source_path)
        loaded_rows = load_pairwise(source_path, config, split_name)
        splits[split_name] = loaded_rows
        positive_count = sum(row.get("label") == 1 for row in source_rows)
        negative_count = sum(row.get("label") == 0 for row in source_rows)
        hard_negative_rows = [
            row
            for row in source_rows
            if row.get("label") == 0 and row.get("is_hard_negative") is True
        ]
        random_negative_rows = [
            row
            for row in source_rows
            if row.get("label") == 0 and row.get("is_hard_negative") is False
        ]
        hard_negative_count = len(hard_negative_rows)
        random_negative_count = len(random_negative_rows)
        unique_offers = {str(row[key]) for row in source_rows for key in ("id_left", "id_right")}
        partition_summary[split_name] = {
            "source_file": str(source_path),
            "source_file_name": source_path.name,
            "source_sha256": source_hash,
            "row_count": len(source_rows),
            "loaded_row_count": len(loaded_rows),
            "positive_count": positive_count,
            "negative_count": negative_count,
            "hard_negative_count": hard_negative_count,
            "random_negative_count": random_negative_count,
            "offer_endpoint_occurrences": 2 * len(source_rows),
            "distinct_offer_count": len(unique_offers),
        }

        if len(source_rows) != len(loaded_rows):
            loader_identifier_mismatches.append(
                {
                    "split": split_name,
                    "source_row_count": len(source_rows),
                    "loaded_row_count": len(loaded_rows),
                }
            )

        for row_number, source_row in enumerate(source_rows, start=1):
            row_ref = _row_reference(split_name, row_number)
            pair_id = str(source_row["pair_id"])
            left_offer = _source_offer(source_row, "_left")
            right_offer = _source_offer(source_row, "_right")
            row_record = {
                "split": split_name,
                "source_file": str(source_path),
                "source_file_name": source_path.name,
                "source_file_sha256": source_hash,
                "row_number_1_based": row_number,
                "row_reference": row_ref,
                "source_row_sha256": _digest_record(source_row),
                "pair_id": pair_id,
                "label": source_row.get("label"),
                "is_hard_negative": source_row.get("is_hard_negative"),
                "left_offer": left_offer,
                "right_offer": right_offer,
                "source_row": source_row,
                "overlap_reasons": [],
            }
            row_evidence[row_ref] = row_record

            for endpoint, offer in (("left", left_offer), ("right", right_offer)):
                offer_occurrences[offer["offer_id"]].append(
                    {
                        "split": split_name,
                        "row_reference": row_ref,
                        "endpoint": endpoint,
                    }
                )
            pair_id_occurrences[pair_id].append(
                {"split": split_name, "row_reference": row_ref, "endpoint": "pair"}
            )
            left_id = left_offer["offer_id"]
            right_id = right_offer["offer_id"]
            pair_key = (left_id, right_id) if left_id <= right_id else (right_id, left_id)
            unordered_pair_occurrences[f"{pair_key[0]}#{pair_key[1]}"].append(
                {"split": split_name, "row_reference": row_ref, "endpoint": "pair"}
            )

            if pair_id != f"{left_id}#{right_id}":
                pair_id_construction_mismatches.append(
                    {
                        "split": split_name,
                        "row_reference": row_ref,
                        "source_pair_id": pair_id,
                        "id_left": left_id,
                        "id_right": right_id,
                        "expected_pair_id_from_source_ids": f"{left_id}#{right_id}",
                    }
                )

            if row_number <= len(loaded_rows):
                loaded = loaded_rows[row_number - 1]
                mismatches = []
                if loaded.pair_id != pair_id:
                    mismatches.append("pair_id")
                if loaded.left.offer_id != left_id:
                    mismatches.append("id_left")
                if loaded.right.offer_id != right_id:
                    mismatches.append("id_right")
                if loaded.left.product_entity_id != left_offer["product_entity_id"]:
                    mismatches.append("cluster_id_left")
                if loaded.right.product_entity_id != right_offer["product_entity_id"]:
                    mismatches.append("cluster_id_right")
                if loaded.metadata.source_file != str(source_path):
                    mismatches.append("source_file")
                if loaded.metadata.source_sha256 != source_hash:
                    mismatches.append("source_sha256")
                if mismatches:
                    loader_identifier_mismatches.append(
                        {
                            "split": split_name,
                            "row_reference": row_ref,
                            "fields": mismatches,
                        }
                    )

    offer_overlaps = _cross_split_groups(dict(offer_occurrences))
    pair_id_overlaps = _cross_split_groups(dict(pair_id_occurrences))
    unordered_pair_overlaps = _cross_split_groups(dict(unordered_pair_occurrences))

    for offer_id, records in offer_overlaps.items():
        for record in records:
            row_evidence[record["row_reference"]]["overlap_reasons"].append(f"offer_id:{offer_id}")
    for pair_id, records in pair_id_overlaps.items():
        for record in records:
            row_evidence[record["row_reference"]]["overlap_reasons"].append(f"pair_id:{pair_id}")
    for pair_key, records in unordered_pair_overlaps.items():
        for record in records:
            row_evidence[record["row_reference"]]["overlap_reasons"].append(
                f"unordered_pair:{pair_key}"
            )

    affected_rows: dict[str, dict[str, Any]] = {}
    for key, row in sorted(row_evidence.items()):
        if row["overlap_reasons"]:
            affected_rows[key] = row
    overlap_boundary_summary: dict[str, dict[str, Any]] = {}
    for left_name, right_name in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):
        left = [offer for row in splits[left_name] for offer in (row.left, row.right)]
        right = [offer for row in splits[right_name] for offer in (row.left, row.right)]
        left_offer_ids = {offer.offer_id for offer in left}
        right_offer_ids = {offer.offer_id for offer in right}
        left_entities = {offer.product_entity_id for offer in left}
        right_entities = {offer.product_entity_id for offer in right}
        left_entities.discard(None)
        right_entities.discard(None)
        overlap_boundary_summary[f"{left_name}/{right_name}"] = {
            "shared_offer_id_count": len(left_offer_ids & right_offer_ids),
            "shared_product_entity_id_count": len(left_entities & right_entities),
            "shared_product_entity_ids": sorted(left_entities & right_entities),
            "entity_overlap_is_allowed_for_seen_modes": True,
        }

    validation_errors = validate_splits(
        splits["train"],
        splits["validation"],
        splits["test"],
        config.evaluation,
    )
    partition_hash_errors = _verify_partition_hashes(splits)
    selected_partitions: dict[str, dict[str, str]] = {}
    for split_name, path in paths.items():
        expected_marker = "rnd000un"
        if split_name == "test":
            expected_marker = EVALUATION_MARKERS[config.evaluation]
        selected_partitions[split_name] = {
            "file_name": path.name,
            "relative_path": str(path),
            "sha256": partition_summary[split_name]["source_sha256"],
            "evaluation_marker": expected_marker,
        }

    return {
        "configuration": {
            "corner_case_percent": config.corner_case_percent,
            "development_size": config.development_size,
            "evaluation": config.evaluation,
            "archive_name": config.archive_name,
        },
        "selected_partitions": selected_partitions,
        "partition_summary": partition_summary,
        "split_boundary_entity_diagnostics": overlap_boundary_summary,
        "offer_overlap_groups": offer_overlaps,
        "pair_id_overlap_groups": pair_id_overlaps,
        "unordered_pair_overlap_groups": unordered_pair_overlaps,
        "affected_source_rows": affected_rows,
        "counts": {
            "offer_ids_shared_across_splits": len(offer_overlaps),
            "pair_ids_shared_across_splits": len(pair_id_overlaps),
            "unordered_pairs_shared_across_splits": len(unordered_pair_overlaps),
            "source_rows_with_overlap_evidence": len(affected_rows),
            "source_to_loader_identifier_mismatch_count": len(loader_identifier_mismatches),
            "pair_id_construction_mismatch_count": len(pair_id_construction_mismatches),
            "validation_error_count": len(validation_errors),
        },
        "source_to_loader_identifier_mismatches": loader_identifier_mismatches,
        "pair_id_construction_mismatches": pair_id_construction_mismatches,
        "validation_errors": validation_errors,
        "partition_hash_errors": partition_hash_errors,
    }


def _archive_state(data_dir: Path, archive_name: str) -> dict[str, Any]:
    archive_path = download_archive(archive_name, data_dir)
    extracted = extract_archive(archive_path, data_dir / "extracted")
    provenance, errors = _verify_archive(
        archive_path,
        data_dir / "download_manifest.json",
        archive_name,
    )
    with zipfile.ZipFile(archive_path) as archive:
        members = [
            {
                "name": item.filename,
                "uncompressed_size_bytes": item.file_size,
                "compressed_size_bytes": item.compress_size,
                "crc32": f"{item.CRC:08x}",
                "is_directory": item.is_dir(),
            }
            for item in archive.infolist()
        ]
        crc_ok = archive.testzip() is None
    return {
        "archive_name": archive_name,
        "url": archive_url(archive_name),
        "provenance": provenance,
        "manifest_verified": not errors,
        "integrity_errors": errors,
        "zip_crc_ok": crc_ok,
        "extracted_file_count": len(extracted),
        "archive_members": members,
    }


def _write_reports(output_dir: Path, report: dict[str, Any]) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "wdc_partition_integrity_investigation.json"
    markdown_path = output_dir / "wdc_partition_integrity_investigation.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# WDC Products pairwise partition-integrity investigation",
        "",
        f"- Overall conclusion: **{report['root_cause_attribution']['conclusion']}**",
        f"- Configurations inspected: {report['configuration_count']}",
        f"- Source revision: `{report['source_revision'] or 'not supplied'}`",
        f"- Source-to-loader identifier mismatches: "
        f"{report['root_cause_attribution']['source_to_loader_identifier_mismatch_count']}",
        f"- Pair ID construction mismatches: "
        f"{report['root_cause_attribution']['pair_id_construction_mismatch_count']}",
        "",
        "## Official archive and member provenance",
        "",
        "| Archive | Bytes | SHA-256 | ZIP CRC | Manifest | Members |",
        "|---|---:|---|---|---|---:|",
    ]
    for name, state in report["archives"].items():
        provenance = state["provenance"]
        lines.append(
            f"| {name} | {provenance.get('size_bytes')} | "
            f"{provenance.get('sha256')} | {state['zip_crc_ok']} | "
            f"{state['manifest_verified']} | {len(state['archive_members'])} |"
        )
    lines.extend(
        [
            "",
            "## Root-cause findings",
            "",
            "- Evaluation mode controls product-entity membership in the test set.",
            (
                "- Product-entity IDs may appear in development and test for seen and "
                "half-seen modes."
            ),
            (
                "- The leakage boundary is offer-ID disjointness. Pair IDs and unordered "
                "pair identities are checked separately."
            ),
            (
                "- Test members are checked against the expected rnd000un, rnd050un, "
                "or rnd100un marker."
            ),
            "- Raw source identifiers are compared field-by-field with canonical loader output.",
            (
                "- Canonical text processing is not involved in ID projection; IDs are "
                "not normalized or regenerated."
            ),
            "",
            "## Results by configuration",
            "",
            (
                "| Corner | Size | Mode | Shared offers | Shared pairs | "
                "Shared unordered pairs | Shared entities | Evidence rows | Errors |"
            ),
            "|---:|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for item in report["configurations"]:
        config = item["configuration"]
        boundary = item["split_boundary_entity_diagnostics"]
        train_test = boundary["train/test"]
        lines.append(
            f"| {config['corner_case_percent']}% | {config['development_size']} | "
            f"{config['evaluation']} | {item['counts']['offer_ids_shared_across_splits']} | "
            f"{item['counts']['pair_ids_shared_across_splits']} | "
            f"{item['counts']['unordered_pairs_shared_across_splits']} | "
            f"{train_test['shared_product_entity_id_count']} | "
            f"{item['counts']['source_rows_with_overlap_evidence']} | "
            f"{item['counts']['validation_error_count']} |"
        )
    baseline = report["matrix_comparison"]["baseline"]
    current = report["matrix_comparison"]["current"]
    lines.extend(
        [
            "",
            "## Baseline comparison",
            "",
            "| Run | Profiled | Passed | Integrity failed | Incomplete |",
            "|---|---:|---:|---:|---:|",
            f"| Baseline run {baseline['matrix_workflow_run_id']} | "
            f"{baseline['configuration_count']} | {baseline['passed_count']} | "
            f"{baseline['integrity_failed_count']} | {baseline['incomplete_count']} |",
        ]
    )
    if current is not None:
        lines.append(
            f"| Current matrix | {current['profiled_configuration_count']} | "
            f"{current['passed_count']} | {current['integrity_failed_count']} | "
            f"{current['incomplete_count']} |"
        )
    lines.extend(["", "## Exact source-row references", ""])
    for item in report["configurations"]:
        if not item.get("affected_source_row_keys"):
            continue
        config = item["configuration"]
        lines.append(
            f"### {config['corner_case_percent']}% / {config['development_size']} / "
            f"{config['evaluation']}"
        )
        lines.append("")
        for ref, evidence_key in item["affected_source_row_keys"].items():
            row = report["affected_source_rows"][evidence_key]
            reasons = item["affected_source_row_reasons"][ref]
            lines.append(
                f"- {ref}: `{row['source_file_name']}`, source row "
                f"{row['row_number_1_based']}, pair `{row['pair_id']}`, "
                f"label {row['label']}; left offer/entity "
                f"`{row['left_offer']['offer_id']}/"
                f"{row['left_offer']['product_entity_id']}`, right offer/entity "
                f"`{row['right_offer']['offer_id']}/"
                f"{row['right_offer']['product_entity_id']}`; overlaps: "
                f"{', '.join(reasons)}"
            )
        lines.append("")
    lines.extend(
        [
            "## Implementation attribution",
            "",
            (
                "- Member selection errors: "
                f"{report['root_cause_attribution']['partition_selection_error_count']}"
            ),
            (
                "- Source-to-loader ID mismatches: "
                f"{report['root_cause_attribution']['source_to_loader_identifier_mismatch_count']}"
            ),
            (
                "- Pair-ID construction mismatches: "
                f"{report['root_cause_attribution']['pair_id_construction_mismatch_count']}"
            ),
            (
                "- Distinct affected source rows stored once: "
                f"{report['distinct_affected_source_row_count']}."
            ),
            (
                "- Original source row payloads and hashes are in the JSON "
                "report's deduplicated evidence index."
            ),
            (
                "- Entity overlaps are reported as evaluation diagnostics and "
                "do not independently fail integrity."
            ),
            "- No source rows are deleted, reassigned, rewritten, or suppressed.",
        ]
    )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, markdown_path


def _sum_configuration_counts(configurations: list[dict[str, Any]], field: str) -> int:
    """Sum one integer diagnostic across completed matrix configurations."""
    return sum(item["counts"][field] or 0 for item in configurations)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/wdc-products"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/data-quality/wdc-integrity-investigation"),
    )
    parser.add_argument(
        "--matrix-summary",
        type=Path,
        default=Path("reports/data-quality/wdc-pairwise-matrix/matrix_summary.json"),
        help="Current 27-configuration matrix summary for the baseline comparison",
    )
    args = parser.parse_args()
    setup_logging()

    archive_states: dict[str, dict[str, Any]] = {}
    for name in ARCHIVE_NAMES:
        if name in DATASET_NAMES:
            archive_states[name] = _archive_state(args.data_dir, name)
    configurations: list[dict[str, Any]] = []
    partition_selection_errors: list[dict[str, str]] = []
    for corner, development_size, evaluation in product(
        CORNER_CASE_PERCENTS,
        DEVELOPMENT_SIZES,
        EVALUATIONS,
    ):
        config = BenchmarkConfig("pairwise", corner, development_size, evaluation)
        paths: dict[str, Path] = {}
        archive_member_names = {
            Path(member["name"]).name
            for member in archive_states[config.archive_name]["archive_members"]
            if not member["is_directory"]
        }
        try:
            for split_name in ("train", "validation", "test"):
                source_path = find_split_file(
                    args.data_dir / "extracted",
                    config,
                    split_name,
                )
                paths[split_name] = source_path
                for error in _selection_errors(
                    config,
                    split_name,
                    source_path,
                    archive_member_names,
                ):
                    partition_selection_errors.append(
                        {
                            "configuration": (f"{corner}%/{development_size}/{evaluation}"),
                            "split": split_name,
                            "selected_file": source_path.name,
                            "error": error,
                        }
                    )
            configurations.append(_partition_evidence(config, paths))
        except Exception as error:
            configurations.append(
                {
                    "configuration": {
                        "corner_case_percent": corner,
                        "development_size": development_size,
                        "evaluation": evaluation,
                        "archive_name": config.archive_name,
                    },
                    "status": "incomplete",
                    "selection_or_read_error": (f"{type(error).__name__}: {error}"),
                    "selected_partitions": {key: str(value) for key, value in paths.items()},
                    "counts": {
                        "offer_ids_shared_across_splits": None,
                        "pair_ids_shared_across_splits": None,
                        "unordered_pairs_shared_across_splits": None,
                        "source_rows_with_overlap_evidence": None,
                        "source_to_loader_identifier_mismatch_count": None,
                        "pair_id_construction_mismatch_count": None,
                        "validation_error_count": None,
                    },
                    "affected_source_rows": {},
                }
            )

    complete = [item for item in configurations if item.get("status") != "incomplete"]
    incomplete = [item for item in configurations if item.get("status") == "incomplete"]
    source_loader_mismatches = _sum_configuration_counts(
        complete, "source_to_loader_identifier_mismatch_count"
    )
    pair_construction_mismatches = _sum_configuration_counts(
        complete, "pair_id_construction_mismatch_count"
    )
    offer_overlap_configurations = 0
    for item in complete:
        if item["counts"]["offer_ids_shared_across_splits"] > 0:
            offer_overlap_configurations += 1
    archive_errors = {
        name: state["integrity_errors"]
        for name, state in archive_states.items()
        if state["integrity_errors"]
    }
    source_overlaps_present = offer_overlap_configurations > 0
    selection_errors = len(partition_selection_errors)

    # Each source partition is reused by multiple evaluation/size configurations.
    # Store each original source row once and let configurations reference it.
    global_source_rows: dict[str, dict[str, Any]] = {}
    for item in complete:
        row_keys: dict[str, str] = {}
        row_reasons: dict[str, list[str]] = {}
        for row_reference, row in item.pop("affected_source_rows").items():
            evidence_key = (
                f"{item['configuration']['archive_name']}/"
                f"{row['source_file_name']}#{row['row_number_1_based']}"
            )
            row_keys[row_reference] = evidence_key
            row_reasons[row_reference] = list(row["overlap_reasons"])
            if evidence_key not in global_source_rows:
                global_source_rows[evidence_key] = {
                    **row,
                    "overlap_reasons_across_configurations": [],
                    "configurations": [],
                }
            global_row = global_source_rows[evidence_key]
            global_row["configurations"].append(
                f"{item['configuration']['corner_case_percent']}%/"
                f"{item['configuration']['development_size']}/"
                f"{item['configuration']['evaluation']}"
            )
            global_row["overlap_reasons_across_configurations"] = sorted(
                set(global_row["overlap_reasons_across_configurations"])
                | set(row["overlap_reasons"])
            )
        item["affected_source_row_keys"] = row_keys
        item["affected_source_row_reasons"] = row_reasons
    partition_hash_errors = 0
    for item in complete:
        partition_hash_errors += len(item.get("partition_hash_errors", []))
    if incomplete or archive_errors:
        conclusion = "investigation incomplete because source inputs could not be verified"
    elif source_loader_mismatches or selection_errors or pair_construction_mismatches:
        conclusion = "processing or partition-selection defect requires correction"
    elif partition_hash_errors:
        conclusion = "partition content changed after loader provenance was recorded"
    elif source_overlaps_present:
        conclusion = "official source archives contain cross-partition offer reuse"
    else:
        conclusion = "no cross-partition offer reuse found in the inspected source rows"

    try:
        matrix_summary_text = args.matrix_summary.read_text(encoding="utf-8")
        current_matrix_summary = json.loads(matrix_summary_text)
    except (OSError, json.JSONDecodeError):
        current_matrix_summary = None

    baseline = {
        "branch_head": "a7d99fcd54df00231912d46b73e0ffe4ef7a04f5",
        "matrix_workflow_run_id": 48131520703,
        "matrix_artifact_id": 16197569805,
        "configuration_count": 27,
        "passed_count": 9,
        "integrity_failed_count": 18,
        "incomplete_count": 0,
        "matrix_artifact_path": "wdc-pairwise-data-quality-matrix-16",
    }
    current_matrix = None
    if isinstance(current_matrix_summary, dict):
        configuration_count = current_matrix_summary.get("expected_configuration_count")
        profiled_count = current_matrix_summary.get("profiled_configuration_count")
        passed_count = current_matrix_summary.get("passed_configuration_count")
        failed_count = current_matrix_summary.get("integrity_failed_configuration_count")
        incomplete_count = current_matrix_summary.get("incomplete_configuration_count")
        current_matrix = {
            "branch_head": os.environ.get("GITHUB_SHA"),
            "configuration_count": configuration_count,
            "profiled_configuration_count": profiled_count,
            "passed_count": passed_count,
            "integrity_failed_count": failed_count,
            "incomplete_count": incomplete_count,
            "matrix_status": current_matrix_summary.get("status"),
        }
    matrix_comparison = {
        "baseline": baseline,
        "current": current_matrix,
        "summary_path": str(args.matrix_summary),
    }

    report = {
        "report_schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "source_revision": os.environ.get("GITHUB_SHA"),
        "matrix_comparison": matrix_comparison,
        "baseline": {
            "branch_head": "a7d99fcd54df00231912d46b73e0ffe4ef7a04f5",
            "matrix_workflow_run_id": 48131520703,
            "matrix_artifact_id": 16197569805,
            "configuration_count": 27,
            "passed_count": 9,
            "integrity_failed_count": 18,
            "incomplete_count": 0,
            "matrix_artifact_path": "wdc-pairwise-data-quality-matrix-16",
        },
        "configuration_count": len(complete),
        "incomplete_configuration_count": len(incomplete),
        "archives": archive_states,
        "partition_selection_errors": partition_selection_errors,
        "configurations": configurations,
        "affected_source_rows": global_source_rows,
        "distinct_affected_source_row_count": len(global_source_rows),
        "root_cause_attribution": {
            "conclusion": conclusion,
            "cross_partition_offer_overlap_configuration_count": offer_overlap_configurations,
            "source_to_loader_identifier_mismatch_count": source_loader_mismatches,
            "pair_id_construction_mismatch_count": pair_construction_mismatches,
            "partition_source_hash_error_count": partition_hash_errors,
            "partition_selection_error_count": selection_errors,
            "archive_integrity_errors": archive_errors,
            "canonicalization_used_for_identifiers": False,
            "entity_overlap_is_a_separate_non_blocking_evaluation_dimension": True,
            "source_overlaps_present_in_raw_json_before_loader": source_overlaps_present,
            "no_records_modified": True,
        },
    }
    json_path, markdown_path = _write_reports(args.output_dir, report)
    print(f"Wrote {json_path} and {markdown_path}")
    print(
        f"Inspected {len(complete)}/27 configurations; "
        f"source-overlap configurations: {offer_overlap_configurations}; "
        f"selection errors: {selection_errors}; loader mismatches: "
        f"{source_loader_mismatches}; incomplete: {len(incomplete)}."
    )
    if (
        incomplete
        or archive_errors
        or selection_errors
        or source_loader_mismatches
        or pair_construction_mismatches
        or partition_hash_errors
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
