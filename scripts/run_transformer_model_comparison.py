"""Run the matched WDC 80pair-small-unseen DistilBERT/RoBERTa comparison."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers

from product_resolution.experiments.comparison_report import render_comparison_report
from product_resolution.experiments.transformer_comparison import (
    checkpoint_cost_profile,
    evaluate_frozen_policy,
    fit_validation_policy,
    paired_bootstrap_comparison,
)
from product_resolution.loader import load_pairwise
from product_resolution.models.common import (
    TransformerModelConfig,
    validate_reusable_checkpoint_configuration,
)
from product_resolution.models.legacy_checkpoint import (
    LEGACY_WDC_CHECKPOINT_FILE_SHA256,
    LEGACY_WDC_TRAINING_SUMMARY_SHA256,
)
from product_resolution.models.pairwise_scorer import TransformerPairwiseScorer
from product_resolution.models.training import (
    TrainingConfig,
    train_pairwise_cross_encoder,
)
from product_resolution.schema import BenchmarkConfig, PairwiseExample
from product_resolution.validation import (
    raise_for_errors,
    validate_pairwise,
    validate_split_overlap,
    validate_splits,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object at {path}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _verify_data_sources(
    config: dict[str, Any],
    archive_path: Path,
    data_dir: Path,
) -> dict[str, Any]:
    dataset = config["dataset"]
    archive_evidence = dataset["archive"]
    actual_archive_sha = _sha256(archive_path)
    if actual_archive_sha != archive_evidence["sha256"]:
        raise ValueError(
            f"WDC archive SHA-256 mismatch: {actual_archive_sha} != {archive_evidence['sha256']}"
        )
    if archive_path.stat().st_size != int(archive_evidence["size_bytes"]):
        raise ValueError("WDC archive byte size does not match approved source evidence.")
    with zipfile.ZipFile(archive_path) as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"WDC archive CRC failure in member {bad_member!r}.")

    download_manifest = _read_json(archive_path.parent / "download_manifest.json")
    recorded = download_manifest["archives"]["80pair"]
    if recorded["sha256"] != actual_archive_sha:
        raise ValueError("Downloader manifest does not match the verified archive bytes.")
    if int(recorded["size_bytes"]) != archive_path.stat().st_size:
        raise ValueError("Downloader manifest byte size differs from the archive.")

    partition_hashes: dict[str, str] = {}
    for split in ("train", "validation", "test"):
        expected = dataset["partitions"][split]
        source_path = data_dir / expected["path"]
        actual = _sha256(source_path)
        if actual != expected["sha256"]:
            raise ValueError(
                f"{split} partition SHA-256 mismatch: {actual} != {expected['sha256']}"
            )
        partition_hashes[split] = actual
    return {
        "archive": {
            "path": str(archive_path),
            "sha256": actual_archive_sha,
            "size_bytes": archive_path.stat().st_size,
            "zip_crc_ok": True,
            "official_url": archive_evidence["url"],
        },
        "partitions": partition_hashes,
        "approved_matrix": dataset["approved_matrix"],
    }


def _load_split(
    data_dir: Path,
    benchmark: BenchmarkConfig,
    filename: str,
    split: str,
) -> list[PairwiseExample]:
    rows = load_pairwise(data_dir / filename, benchmark, split=split)
    if not all(isinstance(row, PairwiseExample) for row in rows):
        raise TypeError(f"The {split} partition did not contain pairwise examples.")
    return rows


def _verify_distilbert_legacy_file_hashes(source_dir: Path) -> dict[str, str]:
    """Verify every historical checkpoint/provenance file before parsing its contents."""
    verified: dict[str, str] = {}
    expected_files = LEGACY_WDC_CHECKPOINT_FILE_SHA256["pairwise_scorer"]
    for relative_path, expected_digest in expected_files.items():
        file_path = source_dir / relative_path
        if not file_path.is_file():
            raise FileNotFoundError(f"Historical DistilBERT checkpoint is missing {relative_path}.")
        actual_digest = _sha256(file_path)
        if actual_digest != expected_digest:
            raise ValueError(f"Historical DistilBERT checkpoint hash mismatch: {relative_path}")
        verified[relative_path] = actual_digest

    summary_path = source_dir.parent / "training_run_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError("Historical DistilBERT training summary is missing.")
    summary_digest = _sha256(summary_path)
    if summary_digest != LEGACY_WDC_TRAINING_SUMMARY_SHA256:
        raise ValueError("Historical DistilBERT training summary hash mismatch.")
    verified["training_run_summary.json"] = summary_digest
    return verified


def _verify_validation_selection_evidence(
    history: dict[str, Any],
    summary_model: dict[str, Any],
) -> None:
    """Require validation-PR-AUC history to agree with the persisted model summary."""
    if (
        history.get("selection_metric") != "validation_pr_auc"
        or history.get("best_epoch") != summary_model.get("best_epoch")
        or history.get("best_validation_metrics") != summary_model.get("best_validation_metrics")
    ):
        raise ValueError("DistilBERT checkpoint selection is not proven validation PR-AUC-only.")


def _verify_distilbert_legacy_revision(
    metadata: dict[str, Any],
    saved_model_config: dict[str, Any],
    summary_model: dict[str, Any],
    expected_revision: str,
) -> None:
    """Accept the legacy form only when the saved/requested fields are null and resolve exactly."""
    if (
        metadata.get("requested_revision") is not None
        or saved_model_config.get("revision") is not None
    ):
        raise ValueError(
            "The historical DistilBERT revision exception requires both original "
            "revision fields to be null."
        )
    if (
        metadata.get("resolved_revision") != expected_revision
        or summary_model.get("checkpoint_revision") != expected_revision
    ):
        raise ValueError("DistilBERT resolved revision differs from pinned evidence.")


def _verify_distilbert_training_provenance(
    provenance: dict[str, Any],
    run_summary: dict[str, Any],
    dataset: dict[str, Any],
) -> None:
    """Cross-check train/validation source hashes and prove test exclusion in both records."""
    summary_provenance = run_summary.get("dataset_provenance", {})
    if provenance.get("test_loaded") is not False:
        raise ValueError("DistilBERT training provenance does not prove test was unopened.")
    if (
        run_summary.get("test_split_loaded") is not False
        or summary_provenance.get("test_loaded") is not False
    ):
        raise ValueError("DistilBERT training summary does not prove test was unopened.")
    for split in ("train", "validation"):
        expected_hash = dataset["partitions"][split]["sha256"]
        source_split = provenance.get(split, {})
        summary_split = summary_provenance.get(split, {})
        if sorted(source_split.get("source_sha256", [])) != [expected_hash]:
            raise ValueError(
                f"DistilBERT {split} provenance differs from approved unseen evidence."
            )
        if (
            sorted(summary_split.get("source_sha256", [])) != [expected_hash]
            or summary_split.get("split") != split
        ):
            raise ValueError(
                f"DistilBERT summary {split} source hashes differ from approved unseen evidence."
            )


def _verify_distilbert_artifact(
    source_dir: Path,
    destination_dir: Path,
    model_evidence: dict[str, Any],
    dataset: dict[str, Any],
    training_config: TrainingConfig,
    shared_model_config: dict[str, Any],
) -> dict[str, Any]:
    verified_file_hashes = _verify_distilbert_legacy_file_hashes(source_dir)
    metadata = _read_json(source_dir / "checkpoint_metadata.json")
    provenance = _read_json(source_dir / "dataset_provenance.json")
    original_config = _read_json(source_dir / "transformer_config.json")
    original_training = _read_json(source_dir / "training_config.json")
    history = _read_json(source_dir / "training_history.json")
    source_root = source_dir.parent
    run_summary = _read_json(source_root / "training_run_summary.json")
    backbone_config = _read_json(source_dir / "backbone_config" / "config.json")

    expected_revision = str(model_evidence["revision"])
    if metadata.get("model_checkpoint") != model_evidence["model_checkpoint"]:
        raise ValueError("DistilBERT checkpoint identifier differs from approved evidence.")
    summary_model = run_summary["models"]["pairwise_scorer"]
    _verify_distilbert_legacy_revision(
        metadata,
        original_config,
        summary_model,
        expected_revision,
    )
    if backbone_config.get("model_type") != "distilbert":
        raise ValueError("DistilBERT checkpoint contains an unexpected backbone architecture.")

    expected_model_config = TransformerModelConfig(
        model_checkpoint=str(model_evidence["model_checkpoint"]),
        revision=expected_revision,
        max_length=int(model_evidence["max_length"]),
        embedding_dim=int(shared_model_config["embedding_dim"]),
        batch_size=int(model_evidence["batch_size"]),
        temperature=float(shared_model_config["temperature"]),
        pooling=str(shared_model_config["pooling"]),
    ).to_dict()
    configuration_compatibility = validate_reusable_checkpoint_configuration(
        saved_model_config=original_config,
        requested_model_config=expected_model_config,
        checkpoint_metadata=metadata,
        saved_training_config=original_training,
        expected_training_config=training_config.__dict__,
    )
    if configuration_compatibility != "legacy_null_revision_verified_by_resolved_commit":
        raise ValueError(
            "Historical DistilBERT checkpoint did not use the approved legacy exception."
        )

    _verify_distilbert_training_provenance(provenance, run_summary, dataset)
    if TrainingConfig(**original_training) != training_config:
        raise ValueError("DistilBERT training settings do not match controlled settings.")
    _verify_validation_selection_evidence(history, summary_model)

    state_hash = _sha256(source_dir / "model_state.pt")
    if state_hash != model_evidence["model_state_sha256"]:
        raise ValueError("DistilBERT model weights SHA-256 differs from verified evidence.")
    tokenizer_config = _read_json(source_dir / "tokenizer" / "tokenizer_config.json")
    if tokenizer_config.get("tokenizer_class") != model_evidence["tokenizer_class"]:
        raise ValueError("DistilBERT tokenizer class differs from verified evidence.")

    tokenizer_hashes: dict[str, str] = {}
    for relative_path, expected_hash in model_evidence["tokenizer_files_sha256"].items():
        actual_hash = _sha256(source_dir / "tokenizer" / relative_path)
        if actual_hash != expected_hash:
            raise ValueError(f"DistilBERT tokenizer file hash mismatch: {relative_path}")
        tokenizer_hashes[relative_path] = actual_hash

    if int(history.get("best_epoch", 0)) < 1 or float(history.get("runtime_seconds", 0)) <= 0:
        raise ValueError("DistilBERT training history is incomplete.")
    if int(history.get("epochs_completed", 0)) != training_config.epochs:
        raise ValueError("DistilBERT training did not complete the controlled epoch budget.")

    if destination_dir.exists():
        shutil.rmtree(destination_dir)
    shutil.copytree(source_dir, destination_dir)
    current_config = dict(original_config)
    current_config["revision"] = expected_revision
    _write_json(destination_dir / "transformer_config.json", current_config)

    reuse_record = {
        "verified_legacy_file_sha256": verified_file_hashes,
        "reused": True,
        "original_workflow_run_id": model_evidence["workflow_run_id"],
        "original_training_commit": model_evidence["training_commit"],
        "original_artifact_id": model_evidence["artifact_id"],
        "original_artifact_sha256": model_evidence["artifact_sha256"],
        "original_artifact_size_bytes": model_evidence["artifact_size_bytes"],
        "original_checkpoint_manifest_present": (source_dir / "checkpoint_manifest.json").is_file(),
        "model_checkpoint": model_evidence["model_checkpoint"],
        "resolved_backbone_revision": expected_revision,
        "original_requested_revision": metadata.get("requested_revision"),
        "backbone_config_sha256": _sha256(source_dir / "backbone_config" / "config.json"),
        "tokenizer_class": tokenizer_config["tokenizer_class"],
        "tokenizer_files_sha256": tokenizer_hashes,
        "model_state_sha256": state_hash,
        "training_config": original_training,
        "training_seconds": float(history["runtime_seconds"]),
        "best_epoch": int(history["best_epoch"]),
        "validation_metrics": history["best_validation_metrics"],
        "benchmark_label_in_original_run": provenance["benchmark_config"],
        "train_validation_hashes_match_approved_unseen": True,
        "test_data_used_during_training": False,
        "reuse_rationale": (
            "The original job was labeled seen, but it opened train and validation only. "
            "Their exact source hashes match the approved unseen-mode development partitions. "
            "The run summary explicitly records test_split_loaded=false. The unseen test member "
            "is opened only after both validation policies are fitted and frozen."
        ),
        "source_code_compatibility": (
            "Strict local checkpoint reconstruction and state-dictionary loading succeeded "
            "using the current branch implementation."
        ),
    }
    _write_json(destination_dir / "reuse_verification.json", reuse_record)

    # The original artifact did not contain its referenced per-file manifest.
    # Reconstruct locally, write a manifest, then reload again to verify every digest.
    scorer = TransformerPairwiseScorer.load_pretrained(destination_dir)
    scorer.write_checkpoint_manifest(destination_dir)
    del scorer
    gc.collect()
    scorer = TransformerPairwiseScorer.load_pretrained(destination_dir)
    manifest_hash = _sha256(destination_dir / "checkpoint_manifest.json")
    return {
        "scorer": scorer,
        "history": history,
        "training_seconds": float(history["runtime_seconds"]),
        "revision": expected_revision,
        "tokenizer_class": tokenizer_config["tokenizer_class"],
        "tokenizer_files_sha256": tokenizer_hashes,
        "model_state_sha256": state_hash,
        "checkpoint_manifest_sha256": manifest_hash,
        "local_reload_and_manifest_verification_passed": True,
        "original_validation_metrics": history["best_validation_metrics"],
        "original_summary_validation_metrics": summary_model["best_validation_metrics"],
        "original_checkpoint_manifest_was_missing": not reuse_record[
            "original_checkpoint_manifest_present"
        ],
    }


def _metric_rows(test: dict[str, Any]) -> dict[str, Any]:
    calibration = test["calibration_metrics"]
    matrix = test["confusion_matrix"]
    distribution = test["decision_distribution"]
    return {
        "precision": test["precision"],
        "recall": test["recall"],
        "f1": test["f1"],
        "pr_auc": test["pr_auc"],
        "roc_auc": test["roc_auc"],
        "brier_score": calibration["brier_score"],
        "log_loss": calibration["log_loss"],
        "expected_calibration_error": calibration["expected_calibration_error"],
        "confusion_matrix": matrix,
        "decision_distribution": distribution,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--distilbert-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("docs/TRANSFORMER_MODEL_COMPARISON.md"),
    )
    args = parser.parse_args()
    config = _read_json(args.config)
    dataset = config["dataset"]
    expected_dataset = {
        "task": "pairwise",
        "corner_case_percent": 80,
        "development_size": "small",
        "evaluation": "unseen",
    }
    if any(dataset.get(key) != value for key, value in expected_dataset.items()):
        raise ValueError("Only the approved 80pair-small-unseen configuration is allowed.")
    source_evidence = _verify_data_sources(config, args.archive, args.data_dir)

    benchmark = BenchmarkConfig(
        task="pairwise",
        corner_case_percent=80,
        development_size="small",
        evaluation="unseen",
    )
    train = _load_split(args.data_dir, benchmark, dataset["partitions"]["train"]["path"], "train")
    validation = _load_split(
        args.data_dir, benchmark, dataset["partitions"]["validation"]["path"], "validation"
    )
    errors = validate_pairwise(train)
    errors.extend(validate_pairwise(validation))
    errors.extend(validate_split_overlap(train, validation, "validation"))
    raise_for_errors(errors)

    training_config = TrainingConfig(**config["training"])
    shared_model = config["shared_model_config"]
    if training_config.seed != 42:
        raise ValueError("The primary matched experiment must use seed 42.")
    if training_config.batch_size != int(shared_model["batch_size"]):
        raise ValueError("Model and training batch sizes must match.")
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1: reuse DistilBERT checkpoint and fit its calibration/policy on validation.
    distilbert_dir = output_dir / "distilbert_cross_encoder"
    distilbert_reuse = _verify_distilbert_artifact(
        args.distilbert_checkpoint,
        distilbert_dir,
        config["models"]["distilbert"],
        dataset,
        training_config,
        shared_model,
    )
    distilbert_scorer = distilbert_reuse["scorer"]
    distilbert_calibrator, distilbert_policy, distilbert_validation = fit_validation_policy(
        distilbert_scorer,
        validation,
        **config["decision_costs"],
    )
    distilbert_calibrator.save(
        distilbert_dir / "calibrator.json",
        provenance={"fit_split": "validation", "method": "temperature_scaling"},
    )
    _write_json(distilbert_dir / "decision_policy.json", distilbert_policy)
    distilbert_scorer.write_checkpoint_manifest(distilbert_dir)
    distilbert_manifest_hash = _sha256(distilbert_dir / "checkpoint_manifest.json")
    distilbert_parameters = int(
        sum(parameter.numel() for parameter in distilbert_scorer.parameters())
    )
    del distilbert_scorer
    gc.collect()

    # Phase 2: fine-tune only the RoBERTa cross-encoder with the same train/validation rows.
    roberta_evidence = config["models"]["roberta"]
    roberta_config = TransformerModelConfig(**roberta_evidence)
    roberta_root = output_dir / "roberta_cross_encoder"
    roberta_summary = train_pairwise_cross_encoder(
        train,
        validation,
        output_dir=roberta_root,
        transformer_config=roberta_config,
        training_config=training_config,
    )
    roberta_history = _read_json(roberta_root / "pairwise_scorer" / "training_history.json")
    roberta_training = roberta_summary["models"]["pairwise_scorer"]
    if roberta_training["checkpoint_revision"] != roberta_evidence["revision"]:
        raise ValueError("Resolved RoBERTa revision differs from pinned comparison revision.")
    roberta_dir = roberta_root / "pairwise_scorer"
    roberta_scorer = TransformerPairwiseScorer.load_pretrained(roberta_dir)
    roberta_tokenizer_class = type(roberta_scorer.tokenizer).__name__
    roberta_tokenizer_hashes = {
        file.relative_to(roberta_dir / "tokenizer").as_posix(): _sha256(file)
        for file in sorted((roberta_dir / "tokenizer").rglob("*"))
        if file.is_file()
    }
    roberta_metadata_path = roberta_dir / "checkpoint_metadata.json"
    roberta_metadata = _read_json(roberta_metadata_path)
    roberta_metadata["tokenizer_class"] = roberta_tokenizer_class
    roberta_metadata["tokenizer_files_sha256"] = roberta_tokenizer_hashes
    _write_json(roberta_metadata_path, roberta_metadata)
    roberta_calibrator, roberta_policy, roberta_validation = fit_validation_policy(
        roberta_scorer,
        validation,
        **config["decision_costs"],
    )
    roberta_calibrator.save(
        roberta_dir / "calibrator.json",
        provenance={"fit_split": "validation", "method": "temperature_scaling"},
    )
    _write_json(roberta_dir / "decision_policy.json", roberta_policy)
    roberta_scorer.write_checkpoint_manifest(roberta_dir)
    roberta_manifest_hash = _sha256(roberta_dir / "checkpoint_manifest.json")
    roberta_parameters = int(sum(parameter.numel() for parameter in roberta_scorer.parameters()))
    del roberta_scorer
    gc.collect()

    # Both independently fitted calibration/decision policies are frozen before test is opened.
    test = _load_split(args.data_dir, benchmark, dataset["partitions"]["test"]["path"], "test")
    split_errors = validate_splits(train, validation, test, "unseen")
    raise_for_errors(split_errors)
    if len(test) != int(dataset["expected_test_pair_count"]):
        raise ValueError("Unseen test row count differs from approved data-quality evidence.")

    model_specs = {
        "distilbert": {
            "checkpoint_dir": distilbert_dir,
            "evidence": config["models"]["distilbert"],
            "calibrator": distilbert_calibrator,
            "policy": distilbert_policy,
            "validation": distilbert_validation,
            "training_seconds": distilbert_reuse["training_seconds"],
            "history": distilbert_reuse["history"],
            "parameters": distilbert_parameters,
            "manifest_sha256": distilbert_manifest_hash,
            "model_state_sha256": distilbert_reuse["model_state_sha256"],
        },
        "roberta": {
            "checkpoint_dir": roberta_dir,
            "evidence": roberta_evidence,
            "calibrator": roberta_calibrator,
            "policy": roberta_policy,
            "validation": roberta_validation,
            "training_seconds": roberta_training["runtime_seconds"],
            "history": roberta_history,
            "parameters": roberta_parameters,
            "manifest_sha256": roberta_manifest_hash,
            "model_state_sha256": _sha256(roberta_dir / "model_state.pt"),
        },
    }

    models: dict[str, Any] = {}
    probabilities: dict[str, list[float]] = {}
    for name, spec in model_specs.items():
        scorer = TransformerPairwiseScorer.load_pretrained(spec["checkpoint_dir"])
        test_report = evaluate_frozen_policy(
            scorer,
            test,
            spec["calibrator"],
            spec["policy"],
            max_error_examples=int(config["error_analysis"]["max_examples"]),
        )
        probabilities[name] = test_report.pop("test_probabilities")
        test_report.pop("test_logits")
        cost = checkpoint_cost_profile(
            scorer,
            spec["checkpoint_dir"],
            float(spec["training_seconds"]),
            test_report["inference"],
        )
        cost["parameter_count"] = spec["parameters"]
        models[name] = {
            "model_checkpoint": spec["evidence"]["model_checkpoint"],
            "revision": spec["evidence"]["revision"],
            "tokenizer_class": (
                distilbert_reuse["tokenizer_class"]
                if name == "distilbert"
                else roberta_tokenizer_class
            ),
            "tokenizer_files_sha256": (
                distilbert_reuse["tokenizer_files_sha256"]
                if name == "distilbert"
                else roberta_tokenizer_hashes
            ),
            "training_history": spec["history"],
            "validation": spec["validation"],
            "test": test_report,
            "engineering": cost,
            "checkpoint_manifest_sha256": spec["manifest_sha256"],
            "model_state_sha256": spec["model_state_sha256"],
            "local_checkpoint_reload_passed": True,
            "test_metrics_summary": _metric_rows(test_report),
        }
        del scorer
        gc.collect()

    labels = [row.label for row in test]
    paired_bootstrap = paired_bootstrap_comparison(
        labels,
        probabilities["distilbert"],
        probabilities["roberta"],
        float(distilbert_policy["match_threshold"]),
        float(roberta_policy["match_threshold"]),
        repetitions=int(config["bootstrap"]["repetitions"]),
        seed=int(config["bootstrap"]["seed"]),
    )
    test_predictions = [
        {
            "pair_id": row.pair_id,
            "label": row.label,
            "is_hard_negative": row.is_hard_negative,
            "distilbert_probability": probabilities["distilbert"][index],
            "roberta_probability": probabilities["roberta"][index],
        }
        for index, row in enumerate(test)
    ]
    run_summary = {
        "status": "completed",
        "workflow": {
            "run_id": __import__("os").environ.get("GITHUB_RUN_ID", "local"),
            "source_commit": subprocess.run(
                ["git", "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip(),
            "source_branch": __import__("os").environ.get("GITHUB_REF_NAME", "local"),
            "distilbert_reuse_workflow_run_id": config["models"]["distilbert"]["workflow_run_id"],
        },
        "comparison_config_sha256": _sha256(args.config),
        "dataset": {
            "configuration": expected_dataset,
            "archive": source_evidence["archive"],
            "partitions": source_evidence["partitions"],
            "approved_matrix": source_evidence["approved_matrix"],
            "observed_counts": {
                "train": len(train),
                "validation": len(validation),
                "test": len(test),
                "test_positive": int(sum(labels)),
                "test_negative": int(len(labels) - sum(labels)),
            },
            "integrity_validation_passed": True,
        },
        "shared_model_config": shared_model,
        "training_config": config["training"],
        "optimizer": "AdamW",
        "learning_rate_schedule": "constant learning rate; no scheduler in the shared trainer",
        "loss": "BCEWithLogitsLoss with training-derived positive-class weight",
        "checkpoint_selection_metric": "validation PR-AUC",
        "decision_costs": config["decision_costs"],
        "models": models,
        "paired_bootstrap": paired_bootstrap,
        "test_pair_predictions": test_predictions,
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "numpy_version": np.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "torch_num_threads": torch.get_num_threads(),
            "peak_memory_bytes": None,
            "peak_memory_note": (
                "Comparable per-model peak memory was not captured by the historical DistilBERT "
                "run; no per-model peak-memory claim is made."
            ),
        },
        "scope": (
            "WDC Products pairwise cross-encoder matching. The preserved bi-encoder remains "
            "available for dense retrieval, but no hybrid architecture or WDC Block result is "
            "evaluated by this experiment."
        ),
    }
    prediction_path = output_dir / "test_pair_predictions.json"
    _write_json(prediction_path, {"rows": test_predictions})
    run_summary["test_pair_predictions_sha256"] = _sha256(prediction_path)
    _write_json(output_dir / "comparison_summary.json", run_summary)

    report_path = args.report
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        render_comparison_report(run_summary, config),
        encoding="utf-8",
    )
    print(json.dumps(run_summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
