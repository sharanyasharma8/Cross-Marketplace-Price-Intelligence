"""Train the Transformer models, calibrate on validation and evaluate the test split."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from product_resolution.experiments.pairwise import (
    run_pairwise_experiment,
    verify_report_manifest,
)
from product_resolution.loader import load_pairwise
from product_resolution.models.bi_encoder import TransformerBiEncoder
from product_resolution.models.common import (
    WDC_PRODUCTS_DISTILBERT_REVISION,
    TransformerModelConfig,
    validate_reusable_checkpoint_configuration,
)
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


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_reusable_checkpoint(
    checkpoint_root: Path,
    train: list[PairwiseExample],
    validation: list[PairwiseExample],
    transformer_config: TransformerModelConfig,
    training_config: TrainingConfig,
) -> dict[str, Any]:
    """Verify a previously trained checkpoint used only approved train/validation bytes."""
    expected_train = sorted(
        {row.metadata.source_sha256 for row in train if row.metadata.source_sha256}
    )
    expected_validation = sorted(
        {row.metadata.source_sha256 for row in validation if row.metadata.source_sha256}
    )
    expected_weights = {
        "bi_encoder": "d09abe00d07fd67d16f7003c9a2e562f8cef16b60d55a562f319e958af0a54c7",
        "pairwise_scorer": "a5bfa628e8dc289dfd668bd91c555307d792e901fcc653c4d46ea998dde01beb",
    }
    summary_path = checkpoint_root / "training_run_summary.json"
    if not summary_path.is_file():
        raise ValueError(f"Reusable checkpoint summary is missing: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    provenance = summary.get("dataset_provenance", {})
    if summary.get("test_split_loaded") is not False or provenance.get("test_loaded") is not False:
        raise ValueError("Checkpoint provenance does not prove that test data was never loaded.")
    config = provenance.get("benchmark_config", {})
    if (
        config.get("task") != "pairwise"
        or config.get("corner_case_percent") != 80
        or config.get("development_size") != "small"
    ):
        raise ValueError("Checkpoint was trained under a different WDC Products configuration.")
    for split_name, expected_hashes in (
        ("train", expected_train),
        ("validation", expected_validation),
    ):
        split = provenance.get(split_name, {})
        if split.get("source_sha256") != expected_hashes or split.get("split") != split_name:
            raise ValueError(
                f"Reusable checkpoint {split_name} source hashes do not match the approved "
                "unseen train/validation partitions."
            )
    if len(expected_train) != 1 or len(expected_validation) != 1:
        raise ValueError("Expected exactly one source file for each approved development split.")

    verified_models: dict[str, Any] = {}
    for model_name, expected_hash in expected_weights.items():
        model_dir = checkpoint_root / model_name
        summary_model = summary.get("models", {}).get(model_name, {})
        model_provenance = json.loads(
            (model_dir / "dataset_provenance.json").read_text(encoding="utf-8")
        )
        if model_provenance.get("test_loaded") is not False:
            raise ValueError(f"{model_name} provenance does not prove test exclusion.")
        for split_name, expected_hashes in (
            ("train", expected_train),
            ("validation", expected_validation),
        ):
            split = model_provenance.get(split_name, {})
            if split.get("source_sha256") != expected_hashes:
                raise ValueError(
                    f"{model_name} {split_name} hashes do not match the approved split."
                )
        saved_config = json.loads(
            (model_dir / "transformer_config.json").read_text(encoding="utf-8")
        )
        saved_training = json.loads(
            (model_dir / "training_config.json").read_text(encoding="utf-8")
        )
        checkpoint_metadata = json.loads(
            (model_dir / "checkpoint_metadata.json").read_text(encoding="utf-8")
        )
        configuration_compatibility = validate_reusable_checkpoint_configuration(
            saved_model_config=saved_config,
            requested_model_config=transformer_config.to_dict(),
            checkpoint_metadata=checkpoint_metadata,
            saved_training_config=saved_training,
            expected_training_config=training_config.__dict__,
        )
        expected_component_hashes = {
            "backbone_config/config.json": (
                "8e8e447fb44aa155c0a2e51d25d85eceb95900cbf885a91897242a382c1745f6"
            ),
            "tokenizer/special_tokens_map.json": (
                "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3"
            ),
            "tokenizer/tokenizer.json": (
                "2fc687b11de0bc1b3d8348f92e3b49ef1089a621506c7661fbf3248fcd54947e"
            ),
            "tokenizer/tokenizer_config.json": (
                "a3c9410f27554c6e26af779fd147e536c6c5f9e5cb0e6b8f38ddaa25e1b0f6af"
            ),
            "tokenizer/vocab.txt": (
                "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"
            ),
        }
        for relative_path, expected_component_hash in expected_component_hashes.items():
            component_path = model_dir / relative_path
            if not component_path.is_file():
                raise FileNotFoundError(
                    f"{model_name} reusable checkpoint is missing required component: "
                    f"{component_path}"
                )
            if _file_sha256(component_path) != expected_component_hash:
                raise ValueError(
                    f"{model_name} checkpoint component hash mismatch: {relative_path}"
                )
        if summary_model.get("checkpoint_revision") != WDC_PRODUCTS_DISTILBERT_REVISION:
            raise ValueError(f"{model_name} run summary records a different resolved revision.")
        history = json.loads((model_dir / "training_history.json").read_text(encoding="utf-8"))
        if history.get("selection_metric") != "validation_pr_auc" or history.get(
            "best_epoch"
        ) != summary_model.get("best_epoch"):
            raise ValueError(f"{model_name} checkpoint was not selected on validation PR-AUC.")
        weights_path = model_dir / "model_state.pt"
        actual_hash = _file_sha256(weights_path)
        if actual_hash != expected_hash:
            raise ValueError(f"{model_name} checkpoint weights do not match the approved artifact.")
        verified_models[model_name] = {
            "weights_sha256": actual_hash,
            "best_epoch": history.get("best_epoch"),
            "selection_metric": history.get("selection_metric"),
            "configuration_compatibility": configuration_compatibility,
            "backbone_and_tokenizer_sha256": expected_component_hashes,
            "train_sha256": expected_train,
            "validation_sha256": expected_validation,
            "test_loaded": False,
        }
    return {
        "reused": True,
        "source_workflow_run_id": 48116085488,
        "source_artifact_id": 16198399535,
        "historical_training_evaluation_label": config.get("evaluation"),
        "approved_evaluation_for_this_run": "unseen",
        "train_sha256": expected_train,
        "validation_sha256": expected_validation,
        "test_loaded_during_training": False,
        "models": verified_models,
    }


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
    parser.add_argument("--evaluation", choices=("unseen",), default="unseen")
    parser.add_argument("--calibration", choices=("temperature", "isotonic"), default="temperature")
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=50,
        help="Fixed dense retrieval depth selected before held-out test evaluation.",
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=Path("artifacts/transformer/wdc_80_small"),
    )
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        help="Verified train/validation-only Transformer checkpoint root to reuse.",
    )
    parser.add_argument(
        "--run-provenance",
        type=Path,
        help="Preassembled workflow provenance JSON included before report finalization.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/metrics/pairwise_resolution.json"),
    )
    args = parser.parse_args()
    setup_logging()

    run_provenance: dict[str, Any] | None = None
    if args.run_provenance is not None:
        loaded_run_provenance = json.loads(args.run_provenance.read_text(encoding="utf-8"))
        if not isinstance(loaded_run_provenance, dict):
            parser.error("--run-provenance must contain a JSON object.")
        run_provenance = loaded_run_provenance

    manifest: dict[str, Any] = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("evaluation") != "unseen":
        parser.error("Pairwise resolution manifests must explicitly declare evaluation='unseen'.")
    for split in ("train", "validation", "test"):
        if split not in manifest:
            parser.error(f"Manifest is missing the {split!r} file path.")
    if "rnd100un" not in Path(str(manifest["test"])).name.lower():
        parser.error("The unseen-only workflow requires the official rnd100un test partition.")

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
    for split_name, rows in (("train", train), ("validation", validation)):
        expected_sha = manifest.get("source_sha256", {}).get(split_name)
        source_hashes: set[str] = set()
        for row in rows:
            source_hash = row.metadata.source_sha256
            if source_hash:
                source_hashes.add(source_hash)
        observed = sorted(source_hashes)
        if expected_sha is not None and observed != [expected_sha]:
            raise ValueError(f"{split_name} partition SHA-256 differs from the manifest.")

    transformer_config = TransformerModelConfig(**model_settings["model"])
    training_config = TrainingConfig(**model_settings["training"])
    if args.seed is not None:
        training_config = replace(training_config, seed=args.seed)
    if transformer_config.batch_size != training_config.batch_size:
        transformer_config = replace(transformer_config, batch_size=training_config.batch_size)

    if args.checkpoint_root is not None:
        checkpoint_reuse = _verify_reusable_checkpoint(
            args.checkpoint_root, train, validation, transformer_config, training_config
        )
        training_summary = {
            "reused_checkpoint": True,
            "checkpoint_reuse_evidence": checkpoint_reuse,
            "test_split_loaded": False,
        }
        encoder = TransformerBiEncoder.load_pretrained(args.checkpoint_root / "bi_encoder")
        scorer = TransformerPairwiseScorer.load_pretrained(args.checkpoint_root / "pairwise_scorer")
        checkpoint_base = args.checkpoint_root
    else:
        training_summary = train_transformer_models(
            train,
            validation,
            output_dir=args.artifact_dir,
            transformer_config=transformer_config,
            training_config=training_config,
        )
        checkpoint_reuse = {"reused": False, "reason": "No reusable checkpoint root supplied."}
        encoder = TransformerBiEncoder.load_pretrained(args.artifact_dir / "bi_encoder")
        scorer = TransformerPairwiseScorer.load_pretrained(args.artifact_dir / "pairwise_scorer")
        checkpoint_base = args.artifact_dir

    # Attach checkpoint evidence to preassembled run metadata before report finalization.
    if run_provenance is not None:
        run_provenance = {
            **run_provenance,
            "checkpoint_reuse_evidence": checkpoint_reuse,
        }

    # The test partition is opened only after model fitting and checkpoint selection finish.
    test = _load_split(Path(manifest["test"]), benchmark, "test")
    expected_test_sha = manifest.get("source_sha256", {}).get("test")
    observed_test = sorted(
        {row.metadata.source_sha256 for row in test if row.metadata.source_sha256}
    )
    if expected_test_sha is not None and observed_test != [expected_test_sha]:
        raise ValueError("test partition SHA-256 does not match the generated unseen manifest.")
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
            "bi_encoder": checkpoint_base / "bi_encoder",
            "pairwise_scorer": checkpoint_base / "pairwise_scorer",
        },
        training_summary=training_summary,
        training_provenance=training_summary,
        checkpoint_reuse_evidence=checkpoint_reuse,
        run_provenance=run_provenance,
    )
    manifest_path = Path(result["reproducibility_manifest"])
    reproducibility_manifest = verify_report_manifest(args.output, manifest_path)
    manifest_sha256 = _file_sha256(manifest_path)
    index_path = args.artifact_dir / "evaluation" / "reproducibility_index.json"
    integrity_index = json.loads(index_path.read_text(encoding="utf-8"))
    if (
        integrity_index.get("report_sha256") != reproducibility_manifest["report_sha256"]
        or integrity_index.get("manifest_sha256") != manifest_sha256
    ):
        raise ValueError("Detached reproducibility index does not match report and manifest bytes.")
    print(
        json.dumps(
            {
                "training_summary": training_summary,
                "checkpoint_reuse_evidence": checkpoint_reuse,
                "output": str(args.output),
                "benchmark": result["benchmark"],
                "decision_policy": result["decision_policy"],
                "test_pairwise": result["test_pairwise"]["selective_metrics"],
                "clustering": result["clustering"],
                "retrieval_resolution": result["retrieval_resolution"],
                "reproducibility_manifest": result["reproducibility_manifest"],
                "report_sha256": reproducibility_manifest["report_sha256"],
                "manifest_sha256": manifest_sha256,
                "reproducibility_index": str(index_path),
                "integrity_index_sha256": _file_sha256(index_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
