"""Run controlled identity-field ablations and evaluate the winner once on test.

The script compares predeclared brand/title/description combinations using training
and validation only. It chooses one variant on validation, fits calibration and
decision thresholds on validation, and opens the test partition only for the final
frozen evaluation of that selected variant.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from product_resolution.experiments.representation_ablation import (
    REPRESENTATION_ABLATIONS,
    ablate_pairwise_examples,
)
from product_resolution.experiments.transformer_comparison import (
    evaluate_frozen_policy,
    fit_validation_policy,
    score_examples,
)
from product_resolution.loader import load_pairwise
from product_resolution.models.common import TransformerModelConfig
from product_resolution.models.pairwise_scorer import TransformerPairwiseScorer
from product_resolution.models.training import (
    TrainingConfig,
    _metrics,
    train_pairwise_cross_encoder,
)
from product_resolution.schema import BenchmarkConfig, PairwiseExample


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _expected_hash(manifest: dict[str, Any], split: str) -> str:
    direct = manifest.get("source_sha256", {}).get(split)
    if isinstance(direct, str):
        return direct
    partition = manifest.get("partitions", {}).get(split, {})
    value = partition.get("sha256")
    if not isinstance(value, str):
        raise ValueError(f"Manifest is missing the {split} SHA-256.")
    return value


def _load_verified_split(
    manifest: dict[str, Any],
    split: str,
    benchmark: BenchmarkConfig,
) -> list[PairwiseExample]:
    path = Path(manifest[split])
    expected = _expected_hash(manifest, split)
    actual = _sha256(path)
    if actual != expected:
        raise ValueError(f"{split} source SHA-256 mismatch: {actual} != {expected}")
    rows = load_pairwise(path, benchmark, split=split)
    if not all(isinstance(row, PairwiseExample) for row in rows):
        raise TypeError(f"{split} partition contains a non-pairwise record.")
    return rows


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_ablation(
    manifest: dict[str, Any],
    model_settings: TransformerModelConfig,
    training_settings: TrainingConfig,
    benchmark: BenchmarkConfig,
    output_dir: Path,
) -> dict[str, Any]:
    # Test is intentionally not opened until a validation-selected variant is fixed.
    train = _load_verified_split(manifest, "train", benchmark)
    validation = _load_verified_split(manifest, "validation", benchmark)
    variants: dict[str, dict[str, Any]] = {}
    best_variant: str | None = None
    best_score = float("-inf")
    best_scorer: TransformerPairwiseScorer | None = None
    best_validation: list[PairwiseExample] | None = None

    for name, fields in REPRESENTATION_ABLATIONS.items():
        variant_train = ablate_pairwise_examples(train, fields)
        variant_validation = ablate_pairwise_examples(validation, fields)
        variant_dir = output_dir / "variants" / name
        train_pairwise_cross_encoder(
            variant_train,
            variant_validation,
            variant_dir,
            transformer_config=model_settings,
            training_config=training_settings,
        )
        checkpoint = variant_dir / "pairwise_scorer"
        scorer = TransformerPairwiseScorer.load_pretrained(checkpoint)
        logits, inference = score_examples(scorer, variant_validation)
        labels = np.asarray([row.label for row in variant_validation], dtype=np.int64)
        metrics = _metrics(labels, logits)
        variants[name] = {
            "fields": sorted(fields),
            "validation_metrics": metrics,
            "validation_inference": inference,
            "checkpoint": str(checkpoint),
        }
        score = float(metrics["pr_auc"])
        if score > best_score:
            best_score = score
            best_variant = name
            best_scorer = scorer
            best_validation = variant_validation

    if best_variant is None or best_scorer is None or best_validation is None:
        raise RuntimeError("No representation ablation produced a validation model.")

    calibrator, policy, calibration_report = fit_validation_policy(best_scorer, best_validation)
    # The test partition is loaded for the first time only after variant selection
    # and validation-only calibration/decision-policy fitting.
    test = _load_verified_split(manifest, "test", benchmark)
    selected_test = ablate_pairwise_examples(test, REPRESENTATION_ABLATIONS[best_variant])
    test_report = evaluate_frozen_policy(best_scorer, selected_test, calibrator, policy)
    report = {
        "benchmark": {
            "task": benchmark.task,
            "corner_case_percent": benchmark.corner_case_percent,
            "development_size": benchmark.development_size,
            "evaluation": benchmark.evaluation,
        },
        "selection": {
            "split": "validation",
            "metric": "pr_auc",
            "selected_variant": best_variant,
            "selected_fields": sorted(REPRESENTATION_ABLATIONS[best_variant]),
            "selected_validation_pr_auc": best_score,
        },
        "variants": variants,
        "validation_calibration_and_policy": calibration_report,
        "final_test": test_report,
        "test_loaded_after_variant_selection": True,
        "test_scored_for_selected_variant_only": True,
        "source_sha256": {
            split: _expected_hash(manifest, split) for split in ("train", "validation", "test")
        },
        "limitations": [
            "Ablation selection uses validation PR-AUC; no variant is selected using test metrics.",
            "The final test report applies only to the validation-selected representation.",
            "This controlled experiment does not establish performance on other WDC "
            "configurations.",
        ],
    }
    _write_json(output_dir / "representation_ablation_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--model-config",
        type=Path,
        default=Path("configs/models/transformer_wdc_80_small.json"),
    )
    parser.add_argument("--corner-case-percent", type=int, choices=(20, 50, 80), default=80)
    parser.add_argument(
        "--development-size",
        choices=("small", "medium", "large"),
        default="small",
    )
    parser.add_argument("--evaluation", choices=("unseen",), default="unseen")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/representation_ablations"),
    )
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    config_data = json.loads(args.model_config.read_text(encoding="utf-8"))
    benchmark = BenchmarkConfig(
        task="pairwise",
        corner_case_percent=args.corner_case_percent,
        development_size=args.development_size,
        evaluation=args.evaluation,
    )
    dataset = config_data["dataset"]
    expected = {
        "task": benchmark.task,
        "corner_case_percent": benchmark.corner_case_percent,
        "development_size": benchmark.development_size,
        "evaluation": benchmark.evaluation,
    }
    if any(dataset.get(key) != value for key, value in expected.items()):
        parser.error("Model config dataset settings do not match the selected benchmark.")
    report = run_ablation(
        manifest,
        TransformerModelConfig.from_dict(config_data["model"]),
        TrainingConfig(**config_data["training"]),
        benchmark,
        args.output_dir,
    )
    print(
        json.dumps(
            {
                "selected_variant": report["selection"]["selected_variant"],
                "selected_validation_pr_auc": report["selection"]["selected_validation_pr_auc"],
                "test_f1": report["final_test"]["f1"],
                "test_precision": report["final_test"]["precision"],
                "test_recall": report["final_test"]["recall"],
                "test_loaded_after_variant_selection": report[
                    "test_loaded_after_variant_selection"
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
