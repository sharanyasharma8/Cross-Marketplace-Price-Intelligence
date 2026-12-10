"""Train the Transformer models, calibrate on validation and evaluate the test split."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

from product_resolution.experiments.pairwise import (
    run_pairwise_experiment,
    verify_reproducibility_index,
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


def validate_unseen_pairwise_manifest(
    manifest: dict[str, Any],
    benchmark: BenchmarkConfig,
) -> dict[str, str]:
    """Require matching official source members and complete hashes for one unseen cell."""
    if benchmark.task != "pairwise" or benchmark.evaluation != "unseen":
        raise ValueError("Only unseen WDC Products pairwise manifests are approved.")
    if manifest.get("evaluation") != "unseen":
        raise ValueError("Pairwise resolution manifests must explicitly declare evaluation='unseen'.")

    corner_marker = {20: "20cc80", 50: "50cc50", 80: "80cc20"}[
        benchmark.corner_case_percent
    ]
    development_size = benchmark.development_size
    expected_hashes = manifest.get("source_sha256")
    if not isinstance(expected_hashes, dict) or set(expected_hashes) != {
        "train",
        "validation",
        "test",
    }:
        raise ValueError("Manifest must contain SHA-256 values for train, validation and test.")

    verified: dict[str, str] = {}
    for split in ("train", "validation", "test"):
        raw_path = manifest.get(split)
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError(f"Manifest is missing a valid {split} file path.")
        filename = Path(raw_path).name.lower()
        if "wdcproducts" not in filename or corner_marker not in filename:
            raise ValueError(
                f"{split} partition does not match the selected WDC Products archive family."
            )
        if split == "train":
            split_matches = "train" in filename
        elif split == "validation":
            split_matches = any(token in filename for token in ("validation", "valid", "val"))
        else:
            split_matches = "rnd100un" in filename and (
                "_gs" in filename or "goldstandard" in filename
            )
        if not split_matches:
            raise ValueError(
                f"{split} partition filename does not identify the official unseen split."
            )
        if split != "test" and f"_{development_size}." not in filename and (
            f"_{development_size}_" not in filename
        ):
            raise ValueError(
                f"{split} partition filename does not match development size {development_size!r}."
            )
        digest = expected_hashes[split]
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(f"Manifest {split} source SHA-256 must be a 64-character lowercase hex digest.")
        verified[split] = digest
    return verified


LEGACY_WDC_TRAINING_SUMMARY_SHA256 = (
    "2d09cca1510cb34a5c273638755cf0e5b5b6867bb6c447f763c246bda5be7007"
)
LEGACY_WDC_CHECKPOINT_FILE_SHA256 = {
    "bi_encoder": {
        "backbone_config/config.json": (
            "8e8e447fb44aa155c0a2e51d25d85eceb95900cbf885a91897242a382c1745f6"
        ),
        "checkpoint_metadata.json": (
            "bb912e62019f4fb20f67d75203562205d38bc32667bdb26cc9040abf07856e9d"
        ),
        "dataset_provenance.json": (
            "ae72a8c4233d5266342a4254d156448a1e6787d3c8dc0f13666e3f76898d4034"
        ),
        "model_state.pt": "d09abe00d07fd67d16f7003c9a2e562f8cef16b60d55a562f319e958af0a54c7",
        "tokenizer/special_tokens_map.json": (
            "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3"
        ),
        "tokenizer/tokenizer.json": (
            "2fc687b11de0bc1b3d8348f92e3b49ef1089a621506c7661fbf3248fcd54947e"
        ),
        "tokenizer/tokenizer_config.json": (
            "a3c9410f27554c6e26af779fd147e536c6c5f9e5cb0e6b8f38ddaa25e1b0f6af"
        ),
        "tokenizer/vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
        "training_config.json": (
            "f41129ca22d70f2bdc455fd1f2657709281cdb4c1aa401b58c821d96159597e6"
        ),
        "training_history.json": "4dce0f902b58c0867645b2b6bc9ae7f6f01c98251815c5a9a0656e06c598f3ce",
        "transformer_config.json": (
            "0b8278af218e63ebbd268d1951774879f46ac210c525e08a561a3371eed940ba"
        ),
    },
    "pairwise_scorer": {
        "backbone_config/config.json": (
            "8e8e447fb44aa155c0a2e51d25d85eceb95900cbf885a91897242a382c1745f6"
        ),
        "checkpoint_metadata.json": (
            "43e3a8f73c60561ce06e912ca512ce63c60e4c36518df5fedb83ad59da241c91"
        ),
        "dataset_provenance.json": (
            "ae72a8c4233d5266342a4254d156448a1e6787d3c8dc0f13666e3f76898d4034"
        ),
        "model_state.pt": "a5bfa628e8dc289dfd668bd91c555307d792e901fcc653c4d46ea998dde01beb",
        "tokenizer/special_tokens_map.json": (
            "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3"
        ),
        "tokenizer/tokenizer.json": (
            "2fc687b11de0bc1b3d8348f92e3b49ef1089a621506c7661fbf3248fcd54947e"
        ),
        "tokenizer/tokenizer_config.json": (
            "a3c9410f27554c6e26af779fd147e536c6c5f9e5cb0e6b8f38ddaa25e1b0f6af"
        ),
        "tokenizer/vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
        "training_config.json": (
            "f41129ca22d70f2bdc455fd1f2657709281cdb4c1aa401b58c821d96159597e6"
        ),
        "training_history.json": (
            "8846da5558d4aac6746ae7beac61020f8a9ae5edd2ce9d2e7d1f541b44a85bfb"
        ),
        "transformer_config.json": (
            "0b8278af218e63ebbd268d1951774879f46ac210c525e08a561a3371eed940ba"
        ),
    },
}


def _verify_legacy_checkpoint_files(model_dir: Path, model_name: str) -> dict[str, str]:
    """Verify exact historical checkpoint bytes before trusting their provenance."""
    if model_name not in LEGACY_WDC_CHECKPOINT_FILE_SHA256:
        raise ValueError(f"Unknown legacy checkpoint model: {model_name}")
    expected_files = LEGACY_WDC_CHECKPOINT_FILE_SHA256[model_name]
    verified: dict[str, str] = {}
    for relative_path, expected_digest in expected_files.items():
        path = model_dir / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"{model_name} checkpoint is missing {relative_path}")
        actual_digest = _file_sha256(path)
        if actual_digest != expected_digest:
            raise ValueError(f"{model_name} checkpoint file hash mismatch: {relative_path}")
        verified[relative_path] = actual_digest
    return verified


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
    if _file_sha256(summary_path) != LEGACY_WDC_TRAINING_SUMMARY_SHA256:
        raise ValueError(
            "Reusable checkpoint training summary hash does not match the verified artifact."
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    provenance = summary.get("dataset_provenance", {})
    if summary.get("test_split_loaded") is not False or provenance.get("test_loaded") is not False:
        raise ValueError("Checkpoint provenance does not prove that test data was never loaded.")
    config = provenance.get("benchmark_config", {})
    if (
        config.get("task") != "pairwise"
        or config.get("corner_case_percent") != 80
        or config.get("development_size") != "small"
        or config.get("evaluation") != "seen"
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
        verified_file_hashes = _verify_legacy_checkpoint_files(model_dir, model_name)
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
            "backbone_and_tokenizer_sha256": {
                path: digest
                for path, digest in verified_file_hashes.items()
                if path.startswith("tokenizer/") or path.startswith("backbone_config/")
            },
            "verified_file_sha256": verified_file_hashes,
            "train_sha256": expected_train,
            "validation_sha256": expected_validation,
            "test_loaded": False,
        }
    return {
        "reused": True,
        "source_workflow_run_id": 48116085488,
        "source_artifact_id": 16198399535,
        "source_training_commit": "6c36b41d5f6e62c409ef3a6bd89b3b194c92a0ef",
        "training_run_summary_sha256": _file_sha256(summary_path),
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
    benchmark = BenchmarkConfig(
        task="pairwise",
        corner_case_percent=args.corner_case_percent,
        development_size=args.development_size,
        evaluation=args.evaluation,
    )
    manifest_source_hashes = validate_unseen_pairwise_manifest(manifest, benchmark)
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
        observed = sorted(
            {row.metadata.source_sha256 for row in rows if row.metadata.source_sha256}
        )
        if observed != [manifest_source_hashes[split_name]]:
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

    # The test loader is deferred until run_pairwise_experiment has fitted and persisted
    # the validation-only calibrator and thresholds.
    def load_test_after_policy_freeze() -> list[PairwiseExample]:
        test_rows = _load_split(Path(manifest["test"]), benchmark, "test")
        observed_test = sorted(
            {row.metadata.source_sha256 for row in test_rows if row.metadata.source_sha256}
        )
        if observed_test != [manifest_source_hashes["test"]]:
            raise ValueError("test partition SHA-256 does not match the unseen manifest.")
        raise_for_errors(validate_splits(train, validation, test_rows, args.evaluation))
        return test_rows

    result = run_pairwise_experiment(
        train,
        validation,
        load_test_after_policy_freeze,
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
    index_path = args.artifact_dir / "evaluation" / "reproducibility_index.json"
    verify_reproducibility_index(index_path, args.output, manifest_path)
    reproducibility_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha256 = _file_sha256(manifest_path)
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
