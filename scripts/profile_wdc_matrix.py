"""Acquire and profile every official WDC pairwise benchmark configuration."""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from typing import Any

from product_resolution.download import (
    DATASET_NAMES,
    archive_url,
    download_archive,
    extract_archive,
)
from product_resolution.loader import load_benchmark_split
from product_resolution.profile import build_data_quality_report, write_data_quality_report
from product_resolution.reproducibility import setup_logging
from product_resolution.schema import BenchmarkConfig
from product_resolution.validation import validate_splits
from profile_wdc import _verify_archive, _verify_partition_hashes

CORNER_CASE_PERCENTS = (20, 50, 80)
DEVELOPMENT_SIZES = ("small", "medium", "large")
EVALUATIONS = ("seen", "half-seen", "unseen")
PAIRWISE_ARCHIVES = tuple(f"{percent}pair" for percent in CORNER_CASE_PERCENTS)


def _configuration_key(config: BenchmarkConfig) -> str:
    return f"{config.corner_case_percent}pair-{config.development_size}-{config.evaluation}"


def _archive_state(data_dir: Path, archive_name: str) -> dict[str, Any]:
    """Download, extract and verify one official archive, preserving exact errors."""
    archive_path = data_dir / f"{archive_name}.zip"
    manifest_path = data_dir / "download_manifest.json"
    state: dict[str, Any] = {
        "archive_name": archive_name,
        "url": archive_url(archive_name),
        "downloaded_and_extracted": False,
        "provenance": {
            "path": str(archive_path),
            "manifest_path": str(manifest_path),
            "url": archive_url(archive_name),
            "sha256": None,
            "size_bytes": None,
            "zip_crc_ok": False,
        },
        "errors": [],
    }
    try:
        archive_path = download_archive(archive_name, data_dir)
        extract_archive(archive_path, data_dir / "extracted")
        provenance, errors = _verify_archive(archive_path, manifest_path, archive_name)
        state["provenance"] = provenance
        state["errors"] = errors
        state["downloaded_and_extracted"] = True
    except Exception as error:
        state["errors"] = [f"{type(error).__name__}: {error}"]
        if archive_path.is_file():
            state["provenance"]["sha256"] = None
            state["provenance"]["size_bytes"] = archive_path.stat().st_size
    return state


def _profile_configuration(
    data_dir: Path,
    output_dir: Path,
    config: BenchmarkConfig,
    archive_state: dict[str, Any],
) -> dict[str, Any]:
    """Profile one configuration and write its report before returning status."""
    config_key = _configuration_key(config)
    splits: dict[str, Any] = {}
    load_errors: list[str] = []
    extracted_dir = data_dir / "extracted"

    if not archive_state["downloaded_and_extracted"]:
        load_errors.extend(
            f"Archive {config.archive_name} is unavailable: {error}"
            for error in archive_state["errors"]
        )
    else:
        for split_name in ("train", "validation", "test"):
            try:
                rows = load_benchmark_split(extracted_dir, config, split_name)
                splits[split_name] = rows
                if not rows:
                    load_errors.append(f"{split_name} partition is empty for {config_key}")
            except Exception as error:
                load_errors.append(
                    f"{split_name} partition could not be loaded for {config_key}: "
                    f"{type(error).__name__}: {error}"
                )

    partition_row_counts = {
        split_name: len(splits[split_name]) if split_name in splits else None
        for split_name in ("train", "validation", "test")
    }
    if load_errors:
        return {
            "configuration": {
                "corner_case_percent": config.corner_case_percent,
                "development_size": config.development_size,
                "evaluation": config.evaluation,
                "archive_name": config.archive_name,
            },
            "status": "incomplete",
            "partition_row_counts": partition_row_counts,
            "integrity_error_count": len(load_errors) + len(archive_state["errors"]),
            "integrity_errors": [*load_errors, *archive_state["errors"]],
            "report_directory": None,
        }

    integrity_errors = list(archive_state["errors"])
    integrity_errors.extend(
        validate_splits(
            splits["train"],
            splits["validation"],
            splits["test"],
            config.evaluation,
        )
    )
    integrity_errors.extend(_verify_partition_hashes(splits))

    report = build_data_quality_report(
        splits,
        config,
        archive_state["provenance"],
        integrity_errors,
    )
    report_dir = output_dir / config_key
    json_path, markdown_path = write_data_quality_report(report, report_dir)
    passed = report["integrity_checks"]["passed"]

    return {
        "configuration": {
            "corner_case_percent": config.corner_case_percent,
            "development_size": config.development_size,
            "evaluation": config.evaluation,
            "archive_name": config.archive_name,
        },
        "status": "passed" if passed else "integrity_failed",
        "partition_row_counts": partition_row_counts,
        "label_distributions": {
            name: report["per_split"][name]["class_distribution"]
            for name in ("train", "validation", "test")
        },
        "evaluation_membership": report["evaluation_membership"],
        "split_disjointness": report["split_disjointness"],
        "split_overlap_offer_count": len(report["split_overlap_details"]),
        "integrity_error_count": report["integrity_checks"]["error_count"],
        "integrity_errors": report["integrity_checks"]["errors"],
        "report_files": {
            "json": str(json_path),
            "markdown": str(markdown_path),
        },
        "report_directory": str(report_dir),
    }


def _write_matrix_summary(
    output_dir: Path,
    archive_states: dict[str, dict[str, Any]],
    configurations: list[dict[str, Any]],
) -> tuple[Path, Path, dict[str, Any]]:
    """Write the overall 27-configuration provenance and completion report."""
    profiled = [item for item in configurations if item["status"] != "incomplete"]
    incomplete = [item for item in configurations if item["status"] == "incomplete"]
    integrity_failed = [item for item in configurations if item["status"] == "integrity_failed"]
    passed = [item for item in configurations if item["status"] == "passed"]
    summary: dict[str, Any] = {
        "report_schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "source_revision": os.environ.get("GITHUB_SHA"),
        "benchmark_task": "pairwise",
        "expected_configuration_count": 27,
        "profiled_configuration_count": len(profiled),
        "passed_configuration_count": len(passed),
        "integrity_failed_configuration_count": len(integrity_failed),
        "incomplete_configuration_count": len(incomplete),
        "all_configurations_profiled": len(profiled) == 27,
        "status": (
            "passed"
            if len(passed) == 27
            else "integrity_failed"
            if not incomplete
            else "incomplete"
        ),
        "archive_provenance": archive_states,
        "configurations": configurations,
        "raw_archives_in_report_artifact": False,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "matrix_summary.json"
    markdown_path = output_dir / "matrix_summary.md"
    json_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# WDC Products pairwise data-quality matrix",
        "",
        f"- Status: **{summary['status']}**",
        f"- Source revision: `{summary['source_revision'] or 'not supplied'}`",
        "- Expected configurations: 27",
        "  (3 corner-case proportions × 3 development sizes × 3 test modes)",
        f"- Fully profiled configurations: {len(profiled)} / 27",
        f"- Integrity-passed configurations: {len(passed)} / 27",
        f"- Integrity-failed configurations: {len(integrity_failed)}",
        f"- Incomplete configurations: {len(incomplete)}",
        "",
        "## Official archive provenance",
        "",
        "| Archive | Download and extraction | Size (bytes) | SHA-256 | ZIP CRC | Errors |",
        "|---|---|---:|---|---|---:|",
    ]
    for name, state in archive_states.items():
        provenance = state["provenance"]
        lines.append(
            f"| {name} | {state['downloaded_and_extracted']} | "
            f"{provenance.get('size_bytes') or 'not available'} | "
            f"{provenance.get('sha256') or 'not available'} | "
            f"{provenance.get('zip_crc_ok', False)} | {len(state['errors'])} |"
        )
    lines.extend(
        [
            "",
            "## Configuration results",
            "",
            (
                "| Corner | Size | Mode | Status | Train | Valid | Test | "
                "Seen | Offer overlap | Errors |"
            ),
            "|---:|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for item in configurations:
        config = item["configuration"]
        counts = item["partition_row_counts"]
        membership = item.get("evaluation_membership", {})
        overlap = item.get("split_disjointness", {}).get("comparisons", {})
        offer_overlaps = sum(value["offer_id_overlap_count"] for value in overlap.values())
        seen_fraction = membership.get("seen_entity_fraction")
        seen_text = f"{seen_fraction:.2%}" if seen_fraction is not None else "not available"
        lines.append(
            f"| {config['corner_case_percent']}% | {config['development_size']} | "
            f"{config['evaluation']} | {item['status']} | {counts['train']} | "
            f"{counts['validation']} | {counts['test']} | {seen_text} | "
            f"{offer_overlaps} | {item['integrity_error_count']} |"
        )
    if incomplete or integrity_failed:
        category_counts: dict[str, int] = {}
        for item in [*incomplete, *integrity_failed]:
            for error in item["integrity_errors"]:
                category = error.split(":", maxsplit=1)[0]
                category_counts[category] = category_counts.get(category, 0) + 1
        lines.extend(["", "## Failure categories", ""])
        lines.extend(
            f"- {category}: {count} configuration occurrences"
            for category, count in sorted(category_counts.items())
        )
        lines.extend(["", "## Configurations requiring review", ""])
        lines.extend(
            f"- {item['configuration']['corner_case_percent']}% / "
            f"{item['configuration']['development_size']} / "
            f"{item['configuration']['evaluation']}: {item['status']} "
            f"({item['integrity_error_count']} errors)"
            for item in [*incomplete, *integrity_failed]
        )
        lines.append(
            "- Exact IDs and row-level evidence are retained in each configuration report."
        )
    lines.extend(
        [
            "",
            "## Provenance notes",
            "",
            "- Configuration reports contain measured split counts, labels and source provenance.",
            "- Reports include archive and partition hashes, CRC, split overlap and membership.",
            "- Manifest checks cover URL, timestamp, size, local hash and ZIP integrity marker.",
            "- Raw archives and extracted partitions are not uploaded or committed.",
            "- Integrity failures are recorded before the runner returns a non-zero exit code.",
        ]
    )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, markdown_path, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw/wdc-products"),
        help="Directory for the three official pairwise archives and download manifest",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/data-quality/wdc-pairwise-matrix"),
        help="Output directory for 27 per-configuration reports and the matrix summary",
    )
    args = parser.parse_args()
    setup_logging()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    archive_states = {
        name: _archive_state(args.data_dir, name)
        for name in PAIRWISE_ARCHIVES
        if name in DATASET_NAMES
    }
    configurations = [
        BenchmarkConfig("pairwise", corner_percent, development_size, evaluation)
        for corner_percent, development_size, evaluation in product(
            CORNER_CASE_PERCENTS,
            DEVELOPMENT_SIZES,
            EVALUATIONS,
        )
    ]
    results: list[dict[str, Any]] = []
    for config in configurations:
        try:
            results.append(
                _profile_configuration(
                    args.data_dir,
                    args.output_dir,
                    config,
                    archive_states[config.archive_name],
                )
            )
        except Exception as error:
            results.append(
                {
                    "configuration": {
                        "corner_case_percent": config.corner_case_percent,
                        "development_size": config.development_size,
                        "evaluation": config.evaluation,
                        "archive_name": config.archive_name,
                    },
                    "status": "incomplete",
                    "partition_row_counts": {
                        "train": None,
                        "validation": None,
                        "test": None,
                    },
                    "integrity_error_count": 1,
                    "integrity_errors": [
                        f"Profile generation failed: {type(error).__name__}: {error}"
                    ],
                    "report_directory": None,
                }
            )

    json_path, markdown_path, summary = _write_matrix_summary(
        args.output_dir,
        archive_states,
        results,
    )
    print(f"Wrote {json_path} and {markdown_path}")
    print(
        f"Profiled {summary['profiled_configuration_count']}/27 configurations; "
        f"integrity passed for {summary['passed_configuration_count']}; "
        f"incomplete: {summary['incomplete_configuration_count']}."
    )
    if summary["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
