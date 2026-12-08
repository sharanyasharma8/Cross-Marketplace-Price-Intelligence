"""Train the Transformer models, calibrate on validation and evaluate the test split."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from product_resolution.experiments.pairwise import run_pairwise_experiment
from product_resolution.loader import load_pairwise
from product_resolution.models.bi_encoder import TransformerBiEncoder
from product_resolution.models.common import TransformerModelConfig
from product_resolution.models.pairwise_scorer import TransformerPairwiseScorer
from product_resolution.models.training import TrainingConfig, train_transformer_models
from product_resolution.reproducibility import setup_logging
from product_resolution.schema import BenchmarkConfig, PairwiseExample
from product_resolution.validation import (
    raise_for_errors,
    validate_pairwise,
    validate_split_overlap,
    validate_splits,
)


def _load_split(path: Path, config: BenchmarkConfig, split: str) -> list[PairwiseExample]:
    rows = load_pairwise(path, config, split=split)
    if not all(isinstance(row, PairwiseExample) for row in rows):
        raise TypeError(f"The {split} partition did not contain pairwise examples.")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--model-config",
        type=Path,
        default=Path("configs/models/transformer_wdc_80_small.json"),
    )
    parser.add_argument("--corner-case-percent", type=int, choices=(20, 50, 80), default=80)
    parser.add_argument("--development-size", choices=("small", "medium", "large"), default="small")
    parser.add_argument("--evaluation", choices=("seen", "half-seen", "unseen"), default="seen")
    parser.add_argument("--calibration", choices=("temperature", "isotonic"), default="temperature")
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=50,
        help="Fixed dense retrieval depth, selected before held-out test evaluation.",
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=Path("artifacts/transformer/wdc_80_small"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/metrics/pairwise_resolution.json"),
    )
    args = parser.parse_args()
    setup_logging()

    manifest: dict[str, Any] = json.loads(args.manifest.read_text(encoding="utf-8"))
    for split in ("train", "validation", "test"):
        if split not in manifest:
            parser.error(f"Manifest is missing the {split!r} file path.")

    benchmark = BenchmarkConfig(
        task="pairwise",
        corner_case_percent=args.corner_case_percent,
        development_size=args.development_size,
        evaluation=args.evaluation,
    )
    model_settings = json.loads(args.model_config.read_text(encoding="utf-8"))
    dataset_settings = model_settings["dataset"]
    expected_dataset = {
        "task": benchmark.task,
        "corner_case_percent": benchmark.corner_case_percent,
        "development_size": benchmark.development_size,
        "evaluation": benchmark.evaluation,
    }
    if any(dataset_settings.get(key) != value for key, value in expected_dataset.items()):
        raise ValueError(
            "The model configuration dataset settings must match the selected benchmark."
        )

    # Training sees only the official train and validation partitions.
    train = _load_split(Path(manifest["train"]), benchmark, "train")
    validation = _load_split(Path(manifest["validation"]), benchmark, "validation")
    training_errors = validate_pairwise(train)
    training_errors.extend(validate_pairwise(validation))
    training_errors.extend(validate_split_overlap(train, validation, "validation"))
    raise_for_errors(training_errors)

    transformer_config = TransformerModelConfig(**model_settings["model"])
    training_config = TrainingConfig(**model_settings["training"])
    if args.seed is not None:
        training_config = replace(training_config, seed=args.seed)
    if transformer_config.batch_size != training_config.batch_size:
        transformer_config = replace(transformer_config, batch_size=training_config.batch_size)

    training_summary = train_transformer_models(
        train,
        validation,
        output_dir=args.artifact_dir,
        transformer_config=transformer_config,
        training_config=training_config,
    )
    # Both checkpoints are reloaded from local files before the held-out test split is opened.
    encoder = TransformerBiEncoder.load_pretrained(args.artifact_dir / "bi_encoder")
    scorer = TransformerPairwiseScorer.load_pretrained(args.artifact_dir / "pairwise_scorer")

    # The test partition is opened only after model fitting and checkpoint selection finish.
    test = _load_split(Path(manifest["test"]), benchmark, "test")
    raise_for_errors(validate_splits(train, validation, test, args.evaluation))

    result = run_pairwise_experiment(
        train,
        validation,
        test,
        scorer,
        artifact_dir=args.artifact_dir / "evaluation",
        output_path=args.output,
        seed=training_config.seed,
        calibration_method=args.calibration,
        bi_encoder=encoder,
        candidate_k=args.candidate_k,
        checkpoint_dirs={
            "bi_encoder": args.artifact_dir / "bi_encoder",
            "pairwise_scorer": args.artifact_dir / "pairwise_scorer",
        },
        training_summary=training_summary,
    )
    print(
        json.dumps(
            {
                "training_summary": training_summary,
                "output": str(args.output),
                "benchmark": result["benchmark"],
                "decision_policy": result["decision_policy"],
                "test_pairwise": result["test_pairwise"]["selective_metrics"],
                "clustering": result["clustering"],
                "retrieval_resolution": result["retrieval_resolution"],
                "reproducibility_manifest": result["reproducibility_manifest"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
