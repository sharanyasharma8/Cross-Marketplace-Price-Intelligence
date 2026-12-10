from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from scripts import run_transformer_model_comparison as comparison_runner
from torch import nn

from product_resolution.experiments.transformer_comparison import (
    evaluate_frozen_policy,
    fit_validation_policy,
    paired_bootstrap_comparison,
)
from product_resolution.models.common import TransformerModelConfig
from product_resolution.models.pairwise_scorer import TransformerPairwiseScorer
from product_resolution.models.training import (
    TrainingConfig,
    train_pairwise_cross_encoder,
)
from product_resolution.schema import (
    BenchmarkConfig,
    BenchmarkSplitMetadata,
    Offer,
    PairwiseExample,
)


class PairTokenizer:
    def __init__(self) -> None:
        self.pair_calls = 0

    def __call__(
        self,
        texts: list[str],
        second_texts: list[str] | None = None,
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 32,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        del padding, truncation, return_tensors
        rows: list[list[int]] = []
        for index, text in enumerate(texts):
            values = [101, *self._ids(text), 102]
            if second_texts is not None:
                self.pair_calls += 1
                values.extend([102, *self._ids(second_texts[index]), 102])
            rows.append(values[:max_length])
        width = max(len(row) for row in rows)
        input_ids = torch.zeros((len(rows), width), dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for index, row in enumerate(rows):
            input_ids[index, : len(row)] = torch.tensor(row)
            mask[index, : len(row)] = 1
        return {"input_ids": input_ids, "attention_mask": mask}

    @staticmethod
    def _ids(text: str) -> list[int]:
        return [2 + sum(ord(char) for char in token) % 97 for token in text.split()]

    def save_pretrained(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "tokenizer.json").write_text("{}", encoding="utf-8")


class TinyBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=8)
        self.embedding = nn.Embedding(128, 8)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Any:
        del attention_mask
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


def model_config() -> TransformerModelConfig:
    return TransformerModelConfig(
        model_checkpoint="offline-cross-encoder-fixture",
        max_length=32,
        embedding_dim=8,
        batch_size=2,
        temperature=0.5,
    )


def example(
    split: str,
    index: int,
    label: int,
    hard_negative: bool | None = None,
) -> PairwiseExample:
    benchmark = BenchmarkConfig("pairwise", 80, "small", "unseen")
    metadata = BenchmarkSplitMetadata(
        config=benchmark,
        split=split,
        source_file=f"{split}.jsonl",
        source_sha256=f"{split}-sha",
    )
    left = Offer(
        offer_id=f"{split}-left-{index}",
        brand="Acme",
        title=f"Wireless headphones model {index}",
        description="Bluetooth noise cancellation",
        price="99.00",
        price_currency="INR",
        product_entity_id=f"entity-{split}-{index}",
    )
    right = Offer(
        offer_id=f"{split}-right-{index}",
        brand="Acme",
        title=f"Wireless headphones model {index if label else index + 100}",
        description="Bluetooth headphones",
        price="1.00",
        price_currency="USD",
        product_entity_id=f"entity-{split}-{index}" if label else f"other-{split}-{index}",
    )
    return PairwiseExample(
        pair_id=f"{left.offer_id}#{right.offer_id}",
        left=left,
        right=right,
        label=label,
        is_hard_negative=(bool(index % 2) if label == 0 else False)
        if hard_negative is None
        else hard_negative,
        metadata=metadata,
    )


@pytest.mark.parametrize(
    "tampered_path",
    (
        "checkpoint_metadata.json",
        "transformer_config.json",
        "training_config.json",
        "dataset_provenance.json",
        "training_history.json",
        "backbone_config/config.json",
        "model_state.pt",
        "tokenizer/special_tokens_map.json",
        "tokenizer/tokenizer.json",
        "training_run_summary.json",
    ),
)
def test_distilbert_comparison_reuse_requires_pinned_original_file_hashes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tampered_path: str,
) -> None:
    source_dir = tmp_path / "pairwise_scorer"
    expected_files = {
        relative_path: hashlib.sha256(f"verified:{relative_path}".encode()).hexdigest()
        for relative_path in comparison_runner.LEGACY_WDC_CHECKPOINT_FILE_SHA256["pairwise_scorer"]
    }
    for relative_path in expected_files:
        path = source_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"verified:{relative_path}".encode())
    summary_path = source_dir.parent / "training_run_summary.json"
    summary_path.write_bytes(b"verified historical summary")
    expected_summary_hash = hashlib.sha256(summary_path.read_bytes()).hexdigest()

    monkeypatch.setattr(
        comparison_runner,
        "LEGACY_WDC_CHECKPOINT_FILE_SHA256",
        {"pairwise_scorer": expected_files},
    )
    monkeypatch.setattr(
        comparison_runner,
        "LEGACY_WDC_TRAINING_SUMMARY_SHA256",
        expected_summary_hash,
    )

    verified = comparison_runner._verify_distilbert_legacy_file_hashes(source_dir)
    assert verified["training_run_summary.json"] == expected_summary_hash
    assert {
        name: value for name, value in verified.items() if name != "training_run_summary.json"
    } == expected_files

    tampered_file = (
        summary_path if tampered_path == "training_run_summary.json" else source_dir / tampered_path
    )
    tampered_file.write_bytes(b"modified after provenance verification")
    with pytest.raises(ValueError, match="hash mismatch"):
        comparison_runner._verify_distilbert_legacy_file_hashes(source_dir)


def test_distilbert_comparison_requires_validation_selection_evidence() -> None:
    history = {
        "selection_metric": "validation_pr_auc",
        "best_epoch": 2,
        "best_validation_metrics": {"pr_auc": 0.61},
    }
    summary = {
        "best_epoch": 2,
        "best_validation_metrics": {"pr_auc": 0.61},
    }
    comparison_runner._verify_validation_selection_evidence(history, summary)

    invalid_cases = (
        ({**history, "selection_metric": "test_pr_auc"}, summary),
        ({**history, "best_epoch": 1}, summary),
        (history, {**summary, "best_epoch": 1}),
        (history, {**summary, "best_validation_metrics": {"pr_auc": 0.59}}),
    )
    for invalid_history, invalid_summary in invalid_cases:
        with pytest.raises(ValueError, match="validation PR-AUC-only"):
            comparison_runner._verify_validation_selection_evidence(
                invalid_history,
                invalid_summary,
            )


def test_distilbert_legacy_revision_exception_requires_independent_resolution() -> None:
    revision = "12040accade4e8a0f71eabdb258fecc2e7e948be"
    metadata = {
        "requested_revision": None,
        "resolved_revision": revision,
    }
    saved_config = {"revision": None}
    summary_model = {"checkpoint_revision": revision}
    comparison_runner._verify_distilbert_legacy_revision(
        metadata,
        saved_config,
        summary_model,
        revision,
    )

    invalid_cases = (
        ({**metadata, "requested_revision": "main"}, saved_config, summary_model),
        (metadata, {"revision": revision}, summary_model),
        (metadata, saved_config, {"checkpoint_revision": "0" * 40}),
    )
    for invalid_metadata, invalid_config, invalid_summary in invalid_cases:
        with pytest.raises(ValueError):
            comparison_runner._verify_distilbert_legacy_revision(
                invalid_metadata,
                invalid_config,
                invalid_summary,
                revision,
            )


def test_distilbert_reuse_requires_matching_train_validation_hashes_and_test_exclusion() -> None:
    dataset = {
        "partitions": {
            "train": {"sha256": "a" * 64},
            "validation": {"sha256": "b" * 64},
        }
    }
    provenance = {
        "train": {"source_sha256": ["a" * 64]},
        "validation": {"source_sha256": ["b" * 64]},
        "test_loaded": False,
    }
    run_summary = {
        "test_split_loaded": False,
        "dataset_provenance": {
            "train": {"source_sha256": ["a" * 64], "split": "train"},
            "validation": {"source_sha256": ["b" * 64], "split": "validation"},
            "test_loaded": False,
        },
    }
    comparison_runner._verify_distilbert_training_provenance(
        provenance,
        run_summary,
        dataset,
    )

    bad_source = {
        **provenance,
        "validation": {"source_sha256": ["c" * 64]},
    }
    with pytest.raises(ValueError, match="validation provenance"):
        comparison_runner._verify_distilbert_training_provenance(
            bad_source,
            run_summary,
            dataset,
        )

    bad_summary = {
        **run_summary,
        "dataset_provenance": {
            **run_summary["dataset_provenance"],
            "test_loaded": True,
        },
    }
    with pytest.raises(ValueError, match="test was unopened"):
        comparison_runner._verify_distilbert_training_provenance(
            provenance,
            bad_summary,
            dataset,
        )


def test_shared_scorer_runs_on_local_roberta_backbone() -> None:
    transformers = pytest.importorskip("transformers")
    config = transformers.RobertaConfig(
        vocab_size=128,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=130,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
    )
    tokenizer = PairTokenizer()
    scorer = TransformerPairwiseScorer(
        transformers.RobertaModel(config),
        tokenizer,
        model_config(),
    )
    left = Offer("left", "Acme", "Wireless model", "Bluetooth", None, None, None)
    right = Offer("right", "Acme", "Wireless model", "Headphones", None, None, None)
    from product_resolution.retrieval.common import identity_features

    logits = scorer.score_pairs([(identity_features(left), identity_features(right))])
    assert len(logits) == 1
    assert np.isfinite(logits).all()
    assert tokenizer.pair_calls > 0


def test_pairwise_only_training_does_not_create_a_bi_encoder(tmp_path: Path) -> None:
    torch.manual_seed(42)
    train = [example("train", index, index % 2) for index in range(8)]
    validation = [example("validation", index, index % 2) for index in range(6)]
    scorer = TransformerPairwiseScorer(TinyBackbone(), PairTokenizer(), model_config())
    result = train_pairwise_cross_encoder(
        train,
        validation,
        tmp_path,
        transformer_config=model_config(),
        training_config=TrainingConfig(
            epochs=1,
            batch_size=2,
            learning_rate=1e-3,
            patience=1,
            seed=42,
        ),
        pairwise_scorer=scorer,
    )
    assert result["test_split_loaded"] is False
    assert set(result["models"]) == {"pairwise_scorer"}
    assert (tmp_path / "pairwise_scorer" / "checkpoint_manifest.json").is_file()
    assert not (tmp_path / "bi_encoder").exists()


def test_validation_calibration_and_test_metrics_report_negative_strata() -> None:
    torch.manual_seed(123)
    scorer = TransformerPairwiseScorer(TinyBackbone(), PairTokenizer(), model_config())
    validation = [example("validation", index, index % 2) for index in range(12)]
    test = [
        example("test", index, index % 2, hard_negative=(index % 4 == 0)) for index in range(20)
    ]
    calibrator, policy, validation_report = fit_validation_policy(scorer, validation)
    assert validation_report["fit_split"] == "validation"
    report = evaluate_frozen_policy(scorer, test, calibrator, policy)
    assert set(report["negative_strata"]) == {"hard_negative", "random_negative"}
    assert report["negative_strata"]["hard_negative"]["negative_count"] > 0
    assert report["negative_strata"]["random_negative"]["negative_count"] > 0
    assert set(report["confusion_matrix"]) == {
        "true_negative",
        "false_positive",
        "false_negative",
        "true_positive",
    }
    assert set(report["calibration_metrics"]) >= {
        "brier_score",
        "log_loss",
        "expected_calibration_error",
    }
    assert len(report["risk_coverage"]) == len(test)
    for row in report["error_analysis"]["difficult_product_pairs"]:
        assert set(row["left"]) == {"brand", "title", "description"}
        assert set(row["right"]) == {"brand", "title", "description"}
        assert row["error_type"] in {"false_positive", "false_negative"}


def test_paired_bootstrap_reports_test_sample_uncertainty_only() -> None:
    labels = [0, 1] * 20
    left = [0.15, 0.75] * 20
    right = [0.20, 0.85] * 20
    result = paired_bootstrap_comparison(
        labels,
        left,
        right,
        0.5,
        0.5,
        repetitions=100,
        seed=7,
    )
    assert result["valid_repetitions"] == 100
    assert result["comparison_direction"] == "RoBERTa minus DistilBERT"
    assert "not training-seed variability" in result["uncertainty_scope"]
    assert "pr_auc" in result["metrics"]
    assert "ci95_low" in result["metrics"]["pr_auc"]
