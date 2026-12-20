from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn

from product_resolution.models.advanced_training import (
    distill_bi_encoder_from_cross_encoder,
    train_contrastive_bi_encoder,
)
from product_resolution.models.bi_encoder import TransformerBiEncoder
from product_resolution.models.common import TransformerModelConfig
from product_resolution.models.pairwise_scorer import TransformerPairwiseScorer
from product_resolution.models.training import TrainingConfig, _provenance
from product_resolution.schema import (
    BenchmarkConfig,
    BenchmarkSplitMetadata,
    Offer,
    PairwiseExample,
)


class TinyTokenizer:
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
            tokens = [101, *self._ids(text), 102]
            if second_texts is not None:
                tokens.extend([102, *self._ids(second_texts[index]), 102])
            rows.append(tokens[:max_length])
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


def _config() -> TransformerModelConfig:
    return TransformerModelConfig(
        model_checkpoint="offline-fixture",
        max_length=32,
        embedding_dim=8,
        batch_size=2,
        temperature=0.5,
    )


def _pair(split: str, index: int, label: int) -> PairwiseExample:
    metadata = BenchmarkSplitMetadata(
        BenchmarkConfig("pairwise", 80, "small", "unseen"),
        split,
        f"{split}.jsonl",
        ("a" if split == "train" else "b") * 64,
    )
    entity = f"entity-{split}-{index}"
    left = Offer(
        f"{split}-left-{index}",
        "Acme",
        f"headphones model {index}",
        "Bluetooth audio",
        None,
        None,
        entity,
    )
    right = Offer(
        f"{split}-right-{index}",
        "Acme",
        f"headphones model {index if label else index + 100}",
        "Bluetooth audio",
        None,
        None,
        entity if label else f"other-{split}-{index}",
    )
    return PairwiseExample(
        f"{split}-left-{index}#{split}-right-{index}",
        left,
        right,
        label,
        bool(index % 2) if label == 0 else False,
        metadata,
    )


def test_contrastive_training_selects_and_persists_validation_checkpoint(tmp_path: Path) -> None:
    torch.manual_seed(42)
    train = [_pair("train", index, index % 2) for index in range(8)]
    validation = [_pair("validation", index, index % 2) for index in range(6)]
    encoder = TransformerBiEncoder(TinyBackbone(), TinyTokenizer(), _config())
    result = train_contrastive_bi_encoder(
        train,
        validation,
        encoder,
        tmp_path,
        training_config=TrainingConfig(
            epochs=1,
            batch_size=2,
            learning_rate=1e-3,
            patience=1,
            seed=42,
        ),
    )
    assert result["objective"] == "supervised_contrastive"
    assert result["test_split_loaded"] is False
    assert result["dataset_provenance"]["test_loaded"] is False
    assert (tmp_path / "bi_encoder" / "checkpoint_manifest.json").is_file()


def test_cross_encoder_distillation_requires_matching_provenance_and_saves_student(
    tmp_path: Path,
) -> None:
    torch.manual_seed(17)
    train = [_pair("train", index, index % 2) for index in range(8)]
    validation = [_pair("validation", index, index % 2) for index in range(6)]
    teacher = TransformerPairwiseScorer(TinyBackbone(), TinyTokenizer(), _config())
    student = TransformerBiEncoder(TinyBackbone(), TinyTokenizer(), _config())
    provenance = _provenance(train, validation)
    result = distill_bi_encoder_from_cross_encoder(
        train,
        validation,
        teacher,
        student,
        tmp_path,
        teacher_checkpoint_sha256="a" * 64,
        teacher_provenance=provenance,
        training_config=TrainingConfig(
            epochs=1,
            batch_size=2,
            learning_rate=1e-3,
            patience=1,
            seed=17,
        ),
    )
    assert result["objective"] == "cross_encoder_knowledge_distillation"
    assert result["test_split_loaded"] is False
    assert all(not parameter.requires_grad for parameter in teacher.parameters())
    assert (tmp_path / "bi_encoder" / "checkpoint_manifest.json").is_file()
