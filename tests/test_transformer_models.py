from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from product_resolution.models.bi_encoder import TransformerBiEncoder
from product_resolution.models.common import (
    TransformerModelConfig,
    offer_identity_text,
)
from product_resolution.models.pairwise_scorer import TransformerPairwiseScorer
from product_resolution.models.training import (
    TrainingConfig,
    _validate_training_data,
    train_transformer_models,
)
from product_resolution.retrieval.common import identity_features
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
        rows = []
        for index, text in enumerate(texts):
            tokens = [101, *self._ids(text), 102]
            if second_texts is not None:
                tokens.extend([*self._ids(second_texts[index]), 102])
            rows.append(tokens[:max_length])
        width = max((len(row) for row in rows), default=0)
        input_ids = torch.zeros((len(rows), width), dtype=torch.long)
        attention_mask = torch.zeros((len(rows), width), dtype=torch.long)
        for index, row in enumerate(rows):
            input_ids[index, : len(row)] = torch.tensor(row, dtype=torch.long)
            attention_mask[index, : len(row)] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    @staticmethod
    def _ids(text: str) -> list[int]:
        return [2 + sum(ord(char) for char in token) % 97 for token in text.split()]

    def save_pretrained(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "tiny-tokenizer.json").write_text("{}", encoding="utf-8")


class TinyBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=8)
        self.embedding = nn.Embedding(128, 8)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> SimpleNamespace:
        del attention_mask
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


def _offer(
    offer_id: str,
    title: str | None = "Model X100 wireless headphones",
    brand: str | None = "Acme",
    description: str | None = "Bluetooth noise cancelling",
    price: str | None = "999.00",
    currency: str | None = "INR",
    entity: str | None = "private-entity-id",
    source_fields: dict[str, object] | None = None,
) -> Offer:
    return Offer(
        offer_id=offer_id,
        brand=brand,
        title=title,
        description=description,
        price=price,
        price_currency=currency,
        product_entity_id=entity,
        source_fields=source_fields or {"cluster_id": "hidden-cluster", "label": 0},
    )


def _model_config(batch_size: int = 2) -> TransformerModelConfig:
    return TransformerModelConfig(
        model_checkpoint="offline-tiny-backbone",
        max_length=32,
        embedding_dim=8,
        batch_size=batch_size,
        temperature=0.5,
    )


def _pair(split: str, index: int, label: int) -> PairwiseExample:
    config = BenchmarkConfig("pairwise", 80, "small", "unseen")
    metadata = BenchmarkSplitMetadata(config, split, f"{split}.jsonl", f"{split}-digest")
    left = _offer(
        f"{split}-left-{index}",
        title=f"Acme Model {index} headphones",
        entity=f"entity-{split}-{index}",
    )
    right = _offer(
        f"{split}-right-{index}",
        title=f"Acme Model {index} headphones" if label else f"Acme Model {index + 100} headphones",
        entity=f"entity-{split}-{index}" if label else f"negative-{split}-{index}",
    )
    return PairwiseExample(
        pair_id=f"{left.offer_id}#{right.offer_id}",
        left=left,
        right=right,
        label=label,
        is_hard_negative=label == 0,
        metadata=metadata,
        source_fields={"label": "must-not-be-model-input"},
    )


@pytest.fixture
def offers() -> list[Offer]:
    return [
        _offer("offer-a"),
        _offer("offer-b", title="Model X200 portable speaker"),
        _offer("offer-c", title=None, brand=None, description=None),
    ]


def test_transformer_training_rejects_seen_pairwise_partitions() -> None:
    train = [_pair("train", 1, 1)]
    validation = [_pair("validation", 1, 1)]
    seen_config = BenchmarkConfig("pairwise", 80, "small", "seen")

    def with_seen_config(rows: list[PairwiseExample]) -> list[PairwiseExample]:
        return [
            replace(row, metadata=replace(row.metadata, config=seen_config))
            for row in rows
        ]

    with pytest.raises(ValueError, match="requires evaluation='unseen'"):
        _validate_training_data(
            with_seen_config(train),
            with_seen_config(validation),
        )


def test_bi_encoder_returns_normalized_ordered_embeddings_and_batches(offers: list[Offer]) -> None:
    torch.manual_seed(11)
    encoder = TransformerBiEncoder(TinyBackbone(), TinyTokenizer(), _model_config(batch_size=2))
    embeddings = encoder.encode_offers(offers)
    by_one = np.concatenate([encoder.encode_offers([offer]) for offer in offers], axis=0)
    assert embeddings.shape == (3, 8)
    assert embeddings.dtype == np.float32
    assert np.isfinite(embeddings).all()
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5)
    assert np.allclose(embeddings, by_one, atol=1e-6)
    assert encoder.encode_offers([]).shape == (0, 8)


def test_pairwise_scorer_returns_finite_ordered_logits_and_batches(
    offers: list[Offer],
) -> None:
    torch.manual_seed(17)
    scorer = TransformerPairwiseScorer(TinyBackbone(), TinyTokenizer(), _model_config(2))
    pairs = [
        (identity_features(offers[0]), identity_features(offers[1])),
        (identity_features(offers[1]), identity_features(offers[2])),
        (identity_features(offers[2]), identity_features(offers[0])),
    ]
    scores = scorer.score_pairs(pairs)
    by_one = [scorer.score_pairs([pair])[0] for pair in pairs]
    assert len(scores) == len(pairs)
    assert np.isfinite(scores).all()
    assert np.allclose(scores, by_one, atol=1e-6)
    assert scorer.score_pairs([]) == []


def test_empty_identity_attributes_are_safe(offers: list[Offer]) -> None:
    encoder = TransformerBiEncoder(TinyBackbone(), TinyTokenizer(), _model_config())
    scorer = TransformerPairwiseScorer(TinyBackbone(), TinyTokenizer(), _model_config())
    empty = offers[2]
    text = offer_identity_text(empty)
    assert text == "product: [missing identity attributes]"
    assert np.isfinite(encoder.encode_offers([empty])).all()
    empty_features = identity_features(empty)
    assert np.isfinite(scorer.score_pairs([(empty_features, empty_features)])).all()


def test_identity_text_excludes_ids_price_currency_and_source_metadata(
    offers: list[Offer],
) -> None:
    original = offers[0]
    formatted = offer_identity_text(original)
    for forbidden in ("offer-a", "private-entity-id", "999.00", "INR", "hidden-cluster"):
        assert forbidden not in formatted
    changed = _offer(
        "different-offer-id",
        title=original.title,
        brand=original.brand,
        description=original.description,
        price="1.00",
        currency="USD",
        entity="different-entity",
        source_fields={"seller": "secret-seller", "pair_id": "secret-pair", "label": 1},
    )
    assert offer_identity_text(changed) == formatted


def test_mutating_non_identity_metadata_does_not_change_model_outputs(
    offers: list[Offer],
) -> None:
    torch.manual_seed(23)
    encoder = TransformerBiEncoder(TinyBackbone(), TinyTokenizer(), _model_config())
    scorer = TransformerPairwiseScorer(TinyBackbone(), TinyTokenizer(), _model_config())
    changed = _offer(
        "other-id",
        title=offers[0].title,
        brand=offers[0].brand,
        description=offers[0].description,
        price="0.01",
        currency="EUR",
        entity="another-cluster",
        source_fields={"is_hard_negative": True, "unseen": True, "pair_id": "other-pair"},
    )
    assert np.allclose(
        encoder.encode_offers([offers[0]]),
        encoder.encode_offers([changed]),
        atol=1e-6,
    )
    original_pair = (identity_features(offers[0]), identity_features(offers[1]))
    changed_pair = (identity_features(changed), identity_features(offers[1]))
    assert scorer.score_pairs([original_pair]) == pytest.approx(
        scorer.score_pairs([changed_pair]),
        abs=1e-6,
    )


def test_bi_encoder_save_load_preserves_embeddings(tmp_path: Path, offers: list[Offer]) -> None:
    torch.manual_seed(31)
    encoder = TransformerBiEncoder(TinyBackbone(), TinyTokenizer(), _model_config())
    expected = encoder.encode_offers(offers)
    checkpoint = tmp_path / "bi-encoder"
    encoder.save_pretrained(checkpoint)
    loaded = TransformerBiEncoder.load_pretrained(
        checkpoint,
        backbone=TinyBackbone(),
        tokenizer=TinyTokenizer(),
    )
    assert np.allclose(expected, loaded.encode_offers(offers), atol=1e-6)
    saved_config = json.loads((checkpoint / "transformer_config.json").read_text())
    assert saved_config["model_checkpoint"] == "offline-tiny-backbone"


def test_pairwise_scorer_save_load_preserves_logits(
    tmp_path: Path,
    offers: list[Offer],
) -> None:
    torch.manual_seed(37)
    scorer = TransformerPairwiseScorer(TinyBackbone(), TinyTokenizer(), _model_config())
    pairs = [
        (identity_features(offers[0]), identity_features(offers[1])),
        (identity_features(offers[2]), identity_features(offers[0])),
    ]
    expected = scorer.score_pairs(pairs)
    checkpoint = tmp_path / "pairwise-scorer"
    scorer.save_pretrained(checkpoint)
    loaded = TransformerPairwiseScorer.load_pretrained(
        checkpoint,
        backbone=TinyBackbone(),
        tokenizer=TinyTokenizer(),
    )
    assert loaded.score_pairs(pairs) == pytest.approx(expected, abs=1e-6)


def test_dense_encoder_and_pair_scorer_follow_external_adapter_contracts(
    offers: list[Offer],
) -> None:
    encoder = TransformerBiEncoder(TinyBackbone(), TinyTokenizer(), _model_config())
    scorer = TransformerPairwiseScorer(TinyBackbone(), TinyTokenizer(), _model_config())
    dense_embeddings = encoder(offers)
    candidate_pairs = [
        (identity_features(offers[0]), identity_features(offers[1])),
        (identity_features(offers[0]), identity_features(offers[2])),
    ]
    reranker_scores = scorer.score_pairs(candidate_pairs)
    assert isinstance(dense_embeddings, np.ndarray)
    assert dense_embeddings.shape == (len(offers), 8)
    assert len(reranker_scores) == len(candidate_pairs)
    assert all(np.isfinite(score) for score in reranker_scores)


def test_training_uses_train_and_validation_only_and_saves_both_models(tmp_path: Path) -> None:
    torch.manual_seed(41)
    train = [_pair("train", index, index % 2) for index in range(6)]
    validation = [_pair("validation", index, index % 2) for index in range(4)]
    model_config = _model_config(batch_size=2)
    training_config = TrainingConfig(
        epochs=2,
        batch_size=2,
        learning_rate=1e-3,
        patience=2,
        seed=41,
    )
    encoder = TransformerBiEncoder(TinyBackbone(), TinyTokenizer(), model_config)
    scorer = TransformerPairwiseScorer(TinyBackbone(), TinyTokenizer(), model_config)
    result = train_transformer_models(
        train,
        validation,
        tmp_path,
        transformer_config=model_config,
        training_config=training_config,
        bi_encoder=encoder,
        pairwise_scorer=scorer,
    )
    assert result["test_split_loaded"] is False
    assert set(result["models"]) == {"bi_encoder", "pairwise_scorer"}
    for name in ("bi_encoder", "pairwise_scorer"):
        model_dir = tmp_path / name
        assert (model_dir / "model_state.pt").exists()
        assert (model_dir / "training_history.json").exists()
        assert (model_dir / "dataset_provenance.json").exists()
        assert result["models"][name]["best_epoch"] in {1, 2}
