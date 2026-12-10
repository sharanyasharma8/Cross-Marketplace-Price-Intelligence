from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scripts import run_pairwise_experiment as runner

import product_resolution.experiments.pairwise as pairwise_experiments
from product_resolution.experiments.pairwise import (
    verify_report_manifest,
    verify_reproducibility_index,
)
from product_resolution.models.common import TransformerModelConfig
from product_resolution.models.training import TrainingConfig
from product_resolution.schema import (
    BenchmarkConfig,
    BenchmarkSplitMetadata,
    Offer,
    PairwiseExample,
)


class _DeterministicEncoder:
    def encode_offers(self, offers: list[Offer]) -> np.ndarray:
        return np.asarray(
            [[float(index + 1), float((index % 3) + 1)] for index, _ in enumerate(offers)],
            dtype=float,
        )


class _DeterministicScorer:
    def score_pairs(self, pairs: list[tuple[object, object]]) -> list[float]:
        return [5.0 if left.title == right.title else -5.0 for left, right in pairs]


def _rows(split: str) -> list[PairwiseExample]:
    config = BenchmarkConfig("pairwise", 80, "small", "unseen")
    source_hashes = {"train": "a" * 64, "validation": "b" * 64, "test": "c" * 64}
    metadata = BenchmarkSplitMetadata(
        config,
        split,
        f"wdcproducts80cc20rnd000un_{'valid' if split == 'validation' else split}_small.json.gz"
        if split != "test"
        else "wdcproducts80cc20rnd100un_gs.json.gz",
        source_hashes[split],
    )
    rows = []
    for index in range(4):
        label = index % 2
        left = Offer(
            offer_id=f"{split}-left-{index}",
            brand="Acme",
            title=f"Acme Model {index}",
            description="Wireless product",
            price="100.00",
            price_currency="USD",
            product_entity_id=f"{split}-entity-{index}",
        )
        right = Offer(
            offer_id=f"{split}-right-{index}",
            brand="Acme",
            title=f"Acme Model {index}" if label else f"Different Model {index}",
            description="Wireless product",
            price="101.00",
            price_currency="USD",
            product_entity_id=(f"{split}-entity-{index}" if label else f"{split}-negative-{index}"),
        )
        rows.append(
            PairwiseExample(
                pair_id=f"{left.offer_id}#{right.offer_id}",
                left=left,
                right=right,
                label=label,
                is_hard_negative=label == 0,
                metadata=metadata,
            )
        )
    return rows


@pytest.mark.parametrize(
    ("split", "filename"),
    (
        ("train", "wdcproducts20cc80rnd000un_train_small.json.gz"),
        ("train", "wdcproducts80cc20rnd000un_train_large.json.gz"),
        ("validation", "wdcproducts80cc20rnd100un_gs.json.gz"),
        ("test", "wdcproducts80cc20rnd000un_gs.json.gz"),
        ("test", "wdcproducts50cc50rnd100un_gs.json.gz"),
    ),
)
def test_unseen_manifest_rejects_mismatched_partition_identity(
    split: str,
    filename: str,
) -> None:
    manifest = {
        "evaluation": "unseen",
        "train": "wdcproducts80cc20rnd000un_train_small.json.gz",
        "validation": "wdcproducts80cc20rnd000un_valid_small.json.gz",
        "test": "wdcproducts80cc20rnd100un_gs.json.gz",
        "source_sha256": {
            "train": "a" * 64,
            "validation": "b" * 64,
            "test": "c" * 64,
        },
    }
    manifest[split] = filename
    benchmark = BenchmarkConfig("pairwise", 80, "small", "unseen")
    with pytest.raises(ValueError):
        runner.validate_unseen_pairwise_manifest(manifest, benchmark)


def test_unseen_manifest_requires_complete_valid_source_hashes() -> None:
    manifest = {
        "evaluation": "unseen",
        "train": "wdcproducts80cc20rnd000un_train_small.json.gz",
        "validation": "wdcproducts80cc20rnd000un_valid_small.json.gz",
        "test": "wdcproducts80cc20rnd100un_gs.json.gz",
        "source_sha256": {
            "train": "a" * 64,
            "validation": "b" * 64,
        },
    }
    benchmark = BenchmarkConfig("pairwise", 80, "small", "unseen")
    with pytest.raises(ValueError, match="train, validation and test"):
        runner.validate_unseen_pairwise_manifest(manifest, benchmark)

    manifest["source_sha256"]["test"] = "NOT-A-SHA256"
    with pytest.raises(ValueError, match="64-character"):
        runner.validate_unseen_pairwise_manifest(manifest, benchmark)


def test_pairwise_runner_finalizes_report_before_detached_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train, validation, test = (_rows(name) for name in ("train", "validation", "test"))
    input_manifest_path = tmp_path / "inputs.json"
    input_manifest_path.write_text(
        json.dumps(
            {
                "evaluation": "unseen",
                "train": "wdcproducts80cc20rnd000un_train_small.json.gz",
                "validation": "wdcproducts80cc20rnd000un_valid_small.json.gz",
                "test": "wdcproducts80cc20rnd100un_gs.json.gz",
                "source_sha256": {
                    "train": "a" * 64,
                    "validation": "b" * 64,
                    "test": "c" * 64,
                },
            }
        ),
        encoding="utf-8",
    )
    model_config_path = tmp_path / "model.json"
    model_config = TransformerModelConfig(
        model_checkpoint="offline-test-backbone",
        max_length=32,
        embedding_dim=2,
        batch_size=2,
        temperature=0.5,
    )
    training_config = TrainingConfig(
        epochs=1,
        batch_size=2,
        learning_rate=1e-3,
        patience=1,
        seed=23,
    )
    model_config_path.write_text(
        json.dumps(
            {
                "dataset": {
                    "task": "pairwise",
                    "corner_case_percent": 80,
                    "development_size": "small",
                    "evaluation": "unseen",
                },
                "model": model_config.to_dict(),
                "training": training_config.__dict__,
            }
        ),
        encoding="utf-8",
    )
    run_provenance_path = tmp_path / "run-provenance.json"
    run_provenance_path.write_text(
        json.dumps(
            {
                "git_commit_sha": "synthetic-commit",
                "github_actions_run_id": "12345",
                "evaluation": "unseen",
                "checkpoint_reuse_evidence": "must-be-injected",
            }
        ),
        encoding="utf-8",
    )

    checkpoint_root = tmp_path / "reused-checkpoints"
    for model_name in ("bi_encoder", "pairwise_scorer"):
        model_dir = checkpoint_root / model_name
        model_dir.mkdir(parents=True)
        (model_dir / "approved-checkpoint.bin").write_bytes(model_name.encode("utf-8"))

    checkpoint_evidence = {
        "reused": True,
        "test_loaded_during_training": False,
        "train_sha256": ["approved-train-source-sha256"],
        "validation_sha256": ["approved-validation-source-sha256"],
        "models": {
            "bi_encoder": {"weights_sha256": "a" * 64, "test_loaded": False},
            "pairwise_scorer": {"weights_sha256": "b" * 64, "test_loaded": False},
        },
    }
    encoder = _DeterministicEncoder()
    scorer = _DeterministicScorer()

    events: list[str] = []
    original_temperature_fit = pairwise_experiments.TemperatureScaler.fit
    original_select_thresholds = pairwise_experiments.select_thresholds

    def track_temperature_fit(
        calibrator: pairwise_experiments.TemperatureScaler,
        logits: np.ndarray,
        labels: np.ndarray,
    ) -> pairwise_experiments.TemperatureScaler:
        events.append("calibration_fit")
        return original_temperature_fit(calibrator, logits, labels)

    def track_threshold_selection(*args: Any, **kwargs: Any) -> dict[str, Any]:
        selected = original_select_thresholds(*args, **kwargs)
        events.append("thresholds_frozen")
        return selected

    def load_split(_path: Path, _config: BenchmarkConfig, split: str) -> list[PairwiseExample]:
        if split == "test":
            assert events == ["calibration_fit", "thresholds_frozen"]
            evaluation_dir = tmp_path / "evaluation-artifacts" / "evaluation"
            assert (evaluation_dir / "calibrator.json").is_file()
            assert (evaluation_dir / "decision_policy.json").is_file()
            events.append("test_opened")
        return {"train": train, "validation": validation, "test": test}[split]

    monkeypatch.setattr(pairwise_experiments.TemperatureScaler, "fit", track_temperature_fit)
    monkeypatch.setattr(pairwise_experiments, "select_thresholds", track_threshold_selection)
    monkeypatch.setattr(runner, "setup_logging", lambda: None)
    monkeypatch.setattr(runner, "_load_split", load_split)
    monkeypatch.setattr(
        runner,
        "_verify_reusable_checkpoint",
        lambda *_args: checkpoint_evidence,
    )
    monkeypatch.setattr(
        runner.TransformerBiEncoder,
        "load_pretrained",
        staticmethod(lambda _path: encoder),
    )
    monkeypatch.setattr(
        runner.TransformerPairwiseScorer,
        "load_pretrained",
        staticmethod(lambda _path: scorer),
    )

    output_path = tmp_path / "reports" / "pairwise-report.json"
    artifact_dir = tmp_path / "evaluation-artifacts"
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_pairwise_experiment.py",
            "--manifest",
            str(input_manifest_path),
            "--model-config",
            str(model_config_path),
            "--checkpoint-root",
            str(checkpoint_root),
            "--run-provenance",
            str(run_provenance_path),
            "--artifact-dir",
            str(artifact_dir),
            "--output",
            str(output_path),
        ],
    )

    runner.main()
    assert events == ["calibration_fit", "thresholds_frozen", "test_opened"]

    saved_report_bytes = output_path.read_bytes()
    report = json.loads(saved_report_bytes)
    detached_manifest_path = Path(report["reproducibility_manifest"])
    detached_manifest = verify_report_manifest(output_path, detached_manifest_path)
    integrity_index_path = artifact_dir / "evaluation" / "reproducibility_index.json"
    integrity_index = verify_reproducibility_index(
        integrity_index_path,
        output_path,
        detached_manifest_path,
    )
    calibration_path = artifact_dir / "evaluation" / "calibrator.json"
    policy_path = artifact_dir / "evaluation" / "decision_policy.json"

    assert hashlib.sha256(saved_report_bytes).hexdigest() == detached_manifest["report_sha256"]
    assert integrity_index["report_sha256"] == detached_manifest["report_sha256"]
    assert (
        integrity_index["manifest_sha256"]
        == hashlib.sha256(detached_manifest_path.read_bytes()).hexdigest()
    )
    assert integrity_index["report_path"] == str(output_path)
    assert integrity_index["manifest_path"] == str(detached_manifest_path)
    assert (
        detached_manifest["calibrator_sha256"]
        == hashlib.sha256(calibration_path.read_bytes()).hexdigest()
    )
    assert (
        detached_manifest["decision_policy_sha256"]
        == hashlib.sha256(policy_path.read_bytes()).hexdigest()
    )
    assert report["training_provenance"] == report["training_summary"]
    assert report["checkpoint_reuse_evidence"] == checkpoint_evidence
    assert detached_manifest["training_provenance"] == report["training_provenance"]
    assert detached_manifest["checkpoint_reuse_evidence"] == checkpoint_evidence
    assert report["run_provenance"]["git_commit_sha"] == "synthetic-commit"
    assert report["run_provenance"]["checkpoint_reuse_evidence"] == checkpoint_evidence
    assert detached_manifest["run_provenance"] == report["run_provenance"]
    assert detached_manifest["source_sha256"] == {
        "train": ["a" * 64],
        "validation": ["b" * 64],
        "test": ["c" * 64],
    }
    assert set(detached_manifest["checkpoint_hashes"]) == {"bi_encoder", "pairwise_scorer"}
    for model_name in ("bi_encoder", "pairwise_scorer"):
        assert detached_manifest["checkpoint_hashes"][model_name]["files_sha256"] == {
            "approved-checkpoint.bin": hashlib.sha256(model_name.encode("utf-8")).hexdigest()
        }
    assert report["calibration"]["fit_split"] == "validation"
    assert report["decision_policy"]["fit_split"] == "validation"
    assert detached_manifest["calibration_fit_split"] == "validation"
    assert detached_manifest["threshold_selection_split"] == "validation"
    assert detached_manifest["test_used_for_selection"] is False

    # The runner must not rewrite the report after pairwise.py has hashed it.
    assert output_path.read_bytes() == saved_report_bytes


def test_detached_manifest_rejects_report_bytes_changed_after_finalization(tmp_path: Path) -> None:
    report_path = tmp_path / "report.json"
    report_bytes = b'{"final": true}\n'
    report_path.write_bytes(report_bytes)
    manifest_path = tmp_path / "reproducibility_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "hash_algorithm": "sha256",
                "report_sha256": hashlib.sha256(report_bytes).hexdigest(),
            }
        ),
        encoding="utf-8",
    )

    assert verify_report_manifest(report_path, manifest_path)["report_sha256"]
    report_path.write_bytes(report_bytes + b" ")
    with pytest.raises(ValueError, match="does not match"):
        verify_report_manifest(report_path, manifest_path)


def test_detached_manifest_rejects_incorrect_recorded_report_digest(
    tmp_path: Path,
) -> None:
    report_path = tmp_path / "report.json"
    report_bytes = b'{"immutable": true}\\n'
    report_path.write_bytes(report_bytes)
    manifest_path = tmp_path / "manifest.json"
    manifest = {
        "hash_algorithm": "sha256",
        "report_sha256": hashlib.sha256(report_bytes).hexdigest(),
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert verify_report_manifest(report_path, manifest_path)["report_sha256"]
    manifest["report_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        verify_report_manifest(report_path, manifest_path)


def test_integrity_index_rejects_manifest_bytes_changed_after_indexing(
    tmp_path: Path,
) -> None:
    report_path = tmp_path / "report.json"
    report_path.write_bytes(b"immutable report bytes\\n")
    manifest_path = tmp_path / "manifest.json"
    manifest = {
        "hash_algorithm": "sha256",
        "report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    index_path = tmp_path / "index.json"
    index = {
        "index_format_version": 1,
        "hash_algorithm": "sha256",
        "report_path": str(report_path),
        "report_sha256": manifest["report_sha256"],
        "manifest_path": str(manifest_path),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    }
    index_path.write_text(json.dumps(index), encoding="utf-8")

    manifest["post_finalization_mutation"] = True
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid manifest_sha256"):
        verify_reproducibility_index(index_path, report_path, manifest_path)


@pytest.mark.parametrize("corrupt_field", ("report_sha256", "manifest_sha256", "report_path"))
def test_integrity_index_rejects_incorrect_digest_or_path(
    tmp_path: Path,
    corrupt_field: str,
) -> None:
    report_path = tmp_path / "report.json"
    report_path.write_bytes(b"stable report bytes\n")
    manifest_path = tmp_path / "manifest.json"
    manifest = {
        "hash_algorithm": "sha256",
        "report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    index_path = tmp_path / "index.json"
    index = {
        "index_format_version": 1,
        "hash_algorithm": "sha256",
        "report_path": str(report_path),
        "report_sha256": manifest["report_sha256"],
        "manifest_path": str(manifest_path),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    }
    index_path.write_text(json.dumps(index), encoding="utf-8")

    assert verify_reproducibility_index(index_path, report_path, manifest_path) == index
    index[corrupt_field] = "0" * 64 if corrupt_field.endswith("sha256") else "wrong-report.json"
    index_path.write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid"):
        verify_reproducibility_index(index_path, report_path, manifest_path)


def test_wdc_workflow_provenance_precedes_report_and_no_later_write() -> None:
    workflow_path = (
        Path(__file__).resolve().parents[1]
        / ".github"
        / "workflows"
        / "wdc-products-pairwise-resolution.yml"
    )
    workflow = workflow_path.read_text(encoding="utf-8")

    provenance_step = workflow.index(
        "Assemble run, archive, configuration and source provenance before report finalization"
    )
    runner_step = workflow.index(
        "Verify checkpoint provenance and run unseen-only calibration and evaluation"
    )
    assert provenance_step < runner_step
    assert "--run-provenance data/wdc_products_80_small_run_provenance.json" in workflow
    assert '"test": "258f9b408e715410f07480bf4ad39788a10d5cee1512e322091de43dafae1297"' in workflow
    assert 'file_sha256(Path(manifest["test"]))' not in workflow
    assert "report_path.write_text(" not in workflow
    assert 'report["run_provenance"]' not in workflow
