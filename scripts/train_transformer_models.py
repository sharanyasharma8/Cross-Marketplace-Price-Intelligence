"""Train both Transformer models on the official WDC 80-pair small development split."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import cast

from product_resolution.loader import load_benchmark_split
from product_resolution.models.common import TransformerModelConfig
from product_resolution.models.training import TrainingConfig, train_transformer_models
from product_resolution.schema import BenchmarkConfig, PairwiseExample


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/models/transformer_wdc_80_small.json"),
    )
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model-checkpoint")
    parser.add_argument("--revision")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--patience", type=int)
    args = parser.parse_args()

    settings = json.loads(args.config.read_text(encoding="utf-8"))
    dataset_settings = settings["dataset"]
    model_settings = settings["model"]
    training_settings = settings["training"]
    paths = settings.get("paths", {})
    evaluation = dataset_settings.get("evaluation")
    if evaluation != "unseen":
        raise ValueError(
            "This WDC Products training entry point requires evaluation='unseen'."
        )
    config = BenchmarkConfig(
        task="pairwise",
        corner_case_percent=int(dataset_settings["corner_case_percent"]),
        development_size=dataset_settings["development_size"],
        evaluation=evaluation,
    )
    if config.corner_case_percent != 80 or config.development_size != "small":
        raise ValueError("This training entry point is configured for WDC 80pair / small")

    data_dir = args.data_dir or Path(paths.get("data_dir", "data/raw/wdc-products/extracted"))
    output_dir = args.output_dir or Path(
        paths.get("output_dir", "artifacts/transformer/wdc_80_small")
    )
    model_config = TransformerModelConfig(**model_settings)
    training_config = TrainingConfig(**training_settings)
    overrides = {
        "model_checkpoint": args.model_checkpoint,
        "revision": args.revision,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
    }
    model_config = replace(
        model_config,
        **{key: value for key, value in overrides.items() if value is not None},
    )
    train_overrides = {
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "epochs": args.epochs,
        "seed": args.seed,
        "patience": args.patience,
    }
    training_config = replace(
        training_config,
        **{key: value for key, value in train_overrides.items() if value is not None},
    )
    if model_config.batch_size != training_config.batch_size:
        model_config = replace(model_config, batch_size=training_config.batch_size)

    # Only train and validation are loaded. The official test member is never opened.
    train_rows = load_benchmark_split(data_dir, config, "train")
    validation_rows = load_benchmark_split(data_dir, config, "validation")
    if not all(isinstance(row, PairwiseExample) for row in train_rows):
        raise TypeError("The WDC train partition did not contain pairwise examples")
    if not all(isinstance(row, PairwiseExample) for row in validation_rows):
        raise TypeError("The WDC validation partition did not contain pairwise examples")
    train = cast(list[PairwiseExample], train_rows)
    validation = cast(list[PairwiseExample], validation_rows)

    result = train_transformer_models(
        train,
        validation,
        output_dir=output_dir,
        transformer_config=model_config,
        training_config=training_config,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
