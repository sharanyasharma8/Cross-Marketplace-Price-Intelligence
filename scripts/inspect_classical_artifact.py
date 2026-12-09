"""Audit downloaded empirical artifacts without inferring completion from ZIP size."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from product_resolution.classical.exact import RULE_NAMES
from product_resolution.classical.shards import (
    _metric_errors,
    EXPECTED_ARCHIVES,
    verify_cell_directory,
)


LEGACY_MODELS = {"tfidf", "magellan_random_forest", "xgboost"}


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected object: {path}")
    return value


def _legacy_cell_audit(result_path: Path, matrix_manifest: dict[str, Any] | None) -> dict[str, Any]:
    cell_dir = result_path.parent
    result = _read(result_path)
    reasons: list[str] = []
    evidence_reasons: list[str] = []
    variant = cell_dir.name
    benchmark = result.get("benchmark", {})
    try:
        variant = (
            f"{benchmark['corner_case_percent']}_{benchmark['development_size']}_"
            f"{benchmark['evaluation']}"
        )
    except (KeyError, TypeError):
        reasons.append("benchmark configuration is incomplete")

    if result.get("status") != "complete":
        reasons.append("variant_results.json is not marked complete")
    if result.get("seeds") != [42, 123, 2026]:
        reasons.append("the variant does not record exactly seeds 42, 123, 2026")
    if benchmark.get("evaluation") != "unseen":
        reasons.append("the variant is not an approved unseen configuration")

    progress_path = cell_dir / "variant_progress.json"
    if not progress_path.is_file():
        reasons.append("variant_progress.json is missing")
    else:
        progress = _read(progress_path)
        if progress.get("status") != "complete":
            reasons.append("variant progress is not complete")
        if progress.get("run_signature") != result.get("run_signature"):
            reasons.append("variant progress/result signatures differ")

    provenance = result.get("dataset_provenance", {})
    archive = provenance.get("archive", {})
    archive_name = str(archive.get("name", ""))
    if archive_name not in EXPECTED_ARCHIVES:
        reasons.append(f"unrecognised archive identity {archive_name!r}")
    elif archive.get("sha256") != EXPECTED_ARCHIVES[archive_name]:
        reasons.append(f"{archive_name} archive hash differs from the approved pin")

    partitions = provenance.get("partitions", {})
    splits = provenance.get("splits", {})
    for split_name in ("train", "validation", "test"):
        partition = partitions.get(split_name, {})
        source = splits.get(split_name, {})
        if not partition.get("sha256") or partition.get("sha256") not in source.get(
            "source_sha256", []
        ):
            reasons.append(f"{split_name} partition SHA-256 is missing or inconsistent")
        if not partition.get("path") or partition.get("path") not in source.get(
            "source_files", []
        ):
            reasons.append(f"{split_name} partition path is missing or inconsistent")
        if int(partition.get("rows", -1)) != int(source.get("rows", -2)):
            reasons.append(f"{split_name} partition row count is inconsistent")

    exact = result.get("exact_match", {})
    if set(exact) != set(RULE_NAMES):
        reasons.append("exact-match result set is incomplete")
    for rule, entry in exact.items():
        reasons.extend(
            _metric_errors(
                entry.get("validation"), f"{variant} exact:{rule} validation"
            )
        )
        reasons.extend(
            _metric_errors(entry.get("test"), f"{variant} exact:{rule} test")
        )
        for filename in (
            "predictions.jsonl",
            "metrics.json",
            "validation_metrics.json",
            "error_examples.json",
            "negative_diagnostics.json",
            "precision_recall_curve.json",
            "precision_recall_curve.png",
            "confusion_matrix.json",
            "confusion_matrix.png",
        ):
            if not (cell_dir / "exact_match" / rule / filename).is_file():
                evidence_reasons.append(f"exact:{rule} missing {filename}")
        error_file = cell_dir / "exact_match" / rule / "error_examples.json"
        if error_file.is_file() and json.loads(error_file.read_text(encoding="utf-8")) != entry.get(
            "error_examples"
        ):
            reasons.append(f"exact:{rule} inline/file error examples differ")

    models = result.get("models", {})
    if set(models) != LEGACY_MODELS:
        reasons.append("legacy learned model set is incomplete or unexpected")
    for model_name in sorted(LEGACY_MODELS & set(models)):
        runs = models[model_name].get("runs", [])
        if [run.get("seed") for run in runs] != [42, 123, 2026]:
            reasons.append(f"{model_name} does not have exactly three required seed runs")
        for run in runs:
            seed = run.get("seed")
            reasons.extend(
                _metric_errors(
                    run.get("validation"),
                    f"{variant} {model_name} seed {seed} validation",
                )
            )
            reasons.extend(
                _metric_errors(
                    run.get("test"), f"{variant} {model_name} seed {seed} test"
                )
            )
            if not isinstance(run.get("error_examples"), list):
                reasons.append(f"{model_name} seed {seed} error examples are missing")
            model_dir = cell_dir / model_name / f"seed_{seed}"
            for filename in (
                "model.joblib",
                "predictions.jsonl",
                "metrics.json",
                "validation_metrics.json",
                "precision_recall_curve.json",
                "precision_recall_curve.png",
                "confusion_matrix.json",
                "confusion_matrix.png",
                "error_examples.json",
                "negative_diagnostics.json",
                "model_config.json",
            ):
                if not (model_dir / filename).is_file():
                    evidence_reasons.append(f"{model_name} seed {seed} missing {filename}")
            errors_file = model_dir / "error_examples.json"
            if errors_file.is_file() and json.loads(
                errors_file.read_text(encoding="utf-8")
            ) != run.get("error_examples"):
                reasons.append(f"{model_name} seed {seed} inline/file error examples differ")

    manifest_listed = False
    if matrix_manifest is not None:
        manifest_listed = variant in matrix_manifest.get("completed_variants", [])
    all_reasons = reasons + evidence_reasons
    result_json_complete = not reasons
    return {
        "variant": variant,
        "status": (
            "verified_legacy_cell"
            if not all_reasons
            else "result_complete_evidence_incomplete"
            if result_json_complete
            else "rejected"
        ),
        "result_json_complete": result_json_complete,
        "verified": not all_reasons,
        "manifest_listed_as_completed": manifest_listed,
        "run_signature": result.get("run_signature"),
        "seeds": result.get("seeds"),
        "models": sorted(models),
        "archive_name": archive_name,
        "archive_sha256": archive.get("sha256"),
        "partition_sha256": {
            name: partitions.get(name, {}).get("sha256")
            for name in ("train", "validation", "test")
        },
        "error_example_counts": {
            name: {
                "false_positive": sum(
                    error.get("error_type") == "false_positive"
                    for error in model_result.get("runs", [{}])[0].get("error_examples", [])
                ),
                "false_negative": sum(
                    error.get("error_type") == "false_negative"
                    for error in model_result.get("runs", [{}])[0].get("error_examples", [])
                ),
            }
            for name, model_result in models.items()
        },
        "result_contract_reasons": reasons,
        "evidence_reasons": evidence_reasons,
        "reasons": all_reasons,
        "limitations": [
            (
                "Legacy results predate independent word-only/character-only "
                "baselines and runtime telemetry."
            ),
            (
                "Legacy variant outputs do not include a per-file SHA-256 manifest. "
                "File presence and the enclosing Actions ZIP digest can be checked, "
                "but individual output bytes have no stored expected digest."
            ),
        ],
    }


def inspect_artifact(root: Path, run_id: str) -> dict[str, Any]:
    """Inspect all legacy or sharded cell outputs found in a downloaded workflow artifact."""
    matrix_manifests = list(root.rglob("matrix_manifest.json"))
    matrix_manifest = None
    for path in matrix_manifests:
        try:
            candidate = _read(path)
        except (OSError, json.JSONDecodeError, ValueError):
            continue
        if candidate.get("expected_variant_count") == 9:
            matrix_manifest = candidate
            break

    cells: dict[str, dict[str, Any]] = {}
    cell_manifest_paths = sorted(root.rglob("cell_manifest.json"))
    for manifest_path in cell_manifest_paths:
        cell_dir = manifest_path.parent
        try:
            manifest = _read(manifest_path)
            variant = str(manifest.get("variant", cell_dir.name))
        except (OSError, json.JSONDecodeError, ValueError):
            variant = cell_dir.name
        valid, reasons, result = verify_cell_directory(cell_dir, variant)
        cells[variant] = {
            "variant": variant,
            "status": "verified_sharded_cell" if valid else "rejected",
            "verified": valid,
            "run_signature": result.get("run_signature") if result else None,
            "models": sorted(result.get("models", {})) if result else [],
            "seeds": result.get("seeds") if result else [],
            "reasons": reasons,
        }

    for result_path in sorted(root.rglob("variant_results.json")):
        if result_path.parent / "cell_manifest.json" in cell_manifest_paths:
            continue
        try:
            audit = _legacy_cell_audit(result_path, matrix_manifest)
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as error:
            audit = {
                "variant": result_path.parent.name,
                "status": "rejected",
                "verified": False,
                "reasons": [f"result inspection raised {type(error).__name__}: {error}"],
            }
        prior = cells.get(audit["variant"])
        if prior is not None:
            cells[audit["variant"]] = {
                "variant": audit["variant"],
                "status": "rejected",
                "verified": False,
                "reasons": ["duplicate legacy/sharded cell outputs for the same variant"],
            }
        else:
            cells[audit["variant"]] = audit

    completed = sorted(name for name, item in cells.items() if item.get("verified"))
    result_json_complete = sorted(
        name for name, item in cells.items() if item.get("result_json_complete")
    )
    expected = sorted(
        f"{corner}_{size}_unseen"
        for corner in (20, 50, 80)
        for size in ("small", "medium", "large")
    )
    missing = sorted(set(expected) - set(completed))
    return {
        "source_workflow_run_id": str(run_id),
        "artifact_root": str(root),
        "matrix_manifest_found": matrix_manifest is not None,
        "matrix_manifest_status": matrix_manifest.get("status") if matrix_manifest else None,
        "matrix_manifest_completed_variants": (
            matrix_manifest.get("completed_variants", []) if matrix_manifest else []
        ),
        "expected_variant_count": 9,
        "verified_completed_variants": completed,
        "verified_completed_count": len(completed),
        "result_json_complete_variants": result_json_complete,
        "result_json_complete_count": len(result_json_complete),
        "missing_or_unverified_variants": missing,
        "cells": cells,
        "full_matrix_expected_variant_count": 27,
        "full_matrix_complete": False,
        "legacy_artifact_limitations": [
            (
                "The prior hybrid TF-IDF implementation is not comparable to the "
                "new independent word/character models."
            ),
            (
                "A cell is not promoted if result/progress signatures, archive/partition "
                "lineage, seed set, metric denominators, errors, or required outputs "
                "fail verification."
            ),
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("classical-artifact-audit.json"),
    )
    args = parser.parse_args()
    audit = inspect_artifact(args.artifact_root, args.run_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(audit, indent=2, sort_keys=True))
    print(
        f"ARTIFACT AUDIT: {audit['verified_completed_count']}/9 fully verifiable cells; "
        f"{audit['result_json_complete_count']}/9 result JSONs internally complete; "
        f"unverified: {', '.join(audit['missing_or_unverified_variants'])}"
    )


if __name__ == "__main__":
    main()
