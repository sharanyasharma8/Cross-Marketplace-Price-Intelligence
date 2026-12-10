from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scripts import run_pairwise_experiment as pairwise_runner
from torch import nn

from product_resolution.experiments.pairwise import run_pairwise_experiment
from product_resolution.models.bi_encoder import TransformerBiEncoder
from product_resolution.models.common import (
    WDC_PRODUCTS_DISTILBERT_REVISION,
    TransformerModelConfig,
    offer_identity_text,
    validate_backbone_revision,
    validate_reusable_checkpoint_configuration,
)
from product_resolution.models.pairwise_scorer import TransformerPairwiseScorer
from product_resolution.models.training import (
    TrainingConfig,
    _positive_class_weight,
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


def _checkpoint_reuse_case() -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    requested_model = {
        **_model_config().to_dict(),
        "model_checkpoint": "distilbert-base-uncased",
        "revision": WDC_PRODUCTS_DISTILBERT_REVISION,
    }
    saved_training = TrainingConfig(
        epochs=2,
        batch_size=2,
        learning_rate=1e-3,
        patience=2,
        seed=42,
    ).__dict__.copy()
    metadata = {
        "model_checkpoint": requested_model["model_checkpoint"],
        "requested_revision": None,
        "resolved_revision": WDC_PRODUCTS_DISTILBERT_REVISION,
    }
    return requested_model, saved_training, metadata


def test_remote_backbone_loading_requires_immutable_revision(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires an immutable commit revision"):
        validate_backbone_revision("distilbert-base-uncased", None)
    with pytest.raises(ValueError, match="immutable 40-character commit SHAs"):
        validate_backbone_revision("distilbert-base-uncased", "main")

    validate_backbone_revision(
        "distilbert-base-uncased",
        WDC_PRODUCTS_DISTILBERT_REVISION,
    )
    local_checkpoint = tmp_path / "local-backbone"
    local_checkpoint.mkdir()
    validate_backbone_revision(str(local_checkpoint), None)


def test_reusable_checkpoint_accepts_legacy_null_revision_with_verified_resolution() -> None:
    requested, training, metadata = _checkpoint_reuse_case()
    legacy = {**requested, "revision": None}
    compatibility = validate_reusable_checkpoint_configuration(
        saved_model_config=legacy,
        requested_model_config=requested,
        checkpoint_metadata=metadata,
        saved_training_config=training,
        expected_training_config=training,
    )
    assert compatibility == "legacy_null_revision_verified_by_resolved_commit"


def test_legacy_revision_exception_requires_both_saved_and_requested_revision_null() -> None:
    requested, training, metadata = _checkpoint_reuse_case()
    legacy_saved = {**requested, "revision": None}

    requested_pinned = {**metadata, "requested_revision": WDC_PRODUCTS_DISTILBERT_REVISION}
    with pytest.raises(ValueError, match="Saved Transformer architecture configuration"):
        validate_reusable_checkpoint_configuration(
            saved_model_config=legacy_saved,
            requested_model_config=requested,
            checkpoint_metadata=requested_pinned,
            saved_training_config=training,
            expected_training_config=training,
        )

    saved_pinned = dict(requested)
    with pytest.raises(ValueError, match="Legacy null-revision checkpoint differs"):
        validate_reusable_checkpoint_configuration(
            saved_model_config=saved_pinned,
            requested_model_config=requested,
            checkpoint_metadata=metadata,
            saved_training_config=training,
            expected_training_config=training,
        )


def test_reusable_checkpoint_rejects_mismatched_resolved_revision() -> None:
    requested, training, metadata = _checkpoint_reuse_case()
    legacy = {**requested, "revision": None}
    metadata["resolved_revision"] = "0" * 40
    with pytest.raises(ValueError, match="resolved_revision"):
        validate_reusable_checkpoint_configuration(
            saved_model_config=legacy,
            requested_model_config=requested,
            checkpoint_metadata=metadata,
            saved_training_config=training,
            expected_training_config=training,
        )


@pytest.mark.parametrize(
    "missing_field",
    ("requested_revision", "resolved_revision"),
)
def test_reusable_checkpoint_rejects_incomplete_revision_metadata(missing_field: str) -> None:
    requested, training, metadata = _checkpoint_reuse_case()
    legacy = {**requested, "revision": None}
    metadata.pop(missing_field)
    with pytest.raises(ValueError, match="metadata is incomplete"):
        validate_reusable_checkpoint_configuration(
            saved_model_config=legacy,
            requested_model_config=requested,
            checkpoint_metadata=metadata,
            saved_training_config=training,
            expected_training_config=training,
        )


def test_reusable_checkpoint_accepts_new_pinned_configuration_exactly() -> None:
    requested, training, metadata = _checkpoint_reuse_case()
    metadata["requested_revision"] = WDC_PRODUCTS_DISTILBERT_REVISION
    compatibility = validate_reusable_checkpoint_configuration(
        saved_model_config=requested,
        requested_model_config=requested,
        checkpoint_metadata=metadata,
        saved_training_config=training,
        expected_training_config=training,
    )
    assert compatibility == "exact_pinned_configuration"


@pytest.mark.parametrize("mismatch", ("architecture", "training"))
def test_reusable_checkpoint_rejects_architecture_or_training_mismatch(mismatch: str) -> None:
    requested, training, metadata = _checkpoint_reuse_case()
    saved_model = dict(requested)
    saved_training = dict(training)
    if mismatch == "architecture":
        saved_model["max_length"] = int(saved_model["max_length"]) + 1
    else:
        saved_training["epochs"] = int(saved_training["epochs"]) + 1
    metadata["requested_revision"] = WDC_PRODUCTS_DISTILBERT_REVISION
    with pytest.raises(ValueError, match="configuration"):
        validate_reusable_checkpoint_configuration(
            saved_model_config=saved_model,
            requested_model_config=requested,
            checkpoint_metadata=metadata,
            saved_training_config=saved_training,
            expected_training_config=training,
        )


@pytest.mark.parametrize(
    "tampered_file",
    (
        "checkpoint_metadata.json",
        "transformer_config.json",
        "training_config.json",
        "training_history.json",
        "dataset_provenance.json",
        "model_state.pt",
        "backbone_config/config.json",
        "tokenizer/tokenizer.json",
    ),
)
def test_legacy_checkpoint_reuse_hashes_provenance_and_model_components_before_use(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tampered_file: str,
) -> None:
    model_dir = tmp_path / "pairwise_scorer"
    expected_files = dict(pairwise_runner.LEGACY_WDC_CHECKPOINT_FILE_SHA256["pairwise_scorer"])
    actual_expected: dict[str, str] = {}
    for relative_path in expected_files:
        path = model_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        content = f"verified-checkpoint-file:{relative_path}".encode()
        path.write_bytes(content)
        actual_expected[relative_path] = hashlib.sha256(content).hexdigest()

    monkeypatch.setitem(
        pairwise_runner.LEGACY_WDC_CHECKPOINT_FILE_SHA256,
        "pairwise_scorer",
        actual_expected,
    )
    verified = pairwise_runner._verify_legacy_checkpoint_files(model_dir, "pairwise_scorer")
    assert verified == actual_expected

    (model_dir / tampered_file).write_bytes(b"modified-after-provenance-verification")
    with pytest.raises(ValueError, match="checkpoint file hash mismatch"):
        pairwise_runner._verify_legacy_checkpoint_files(model_dir, "pairwise_scorer")


def test_pairwise_resolution_rejects_unconstrained_connected_components(tmp_path: Path) -> None:
    train = [_pair("train", index, index % 2) for index in range(2)]
    validation = [_pair("validation", index, index % 2) for index in range(2)]
    test = [_pair("test", index, index % 2) for index in range(2)]
    with pytest.raises(ValueError, match="connected_components ignores"):
        run_pairwise_experiment(
            train,
            validation,
            test,
            object(),
            artifact_dir=tmp_path / "artifacts",
            output_path=tmp_path / "report.json",
            clustering_method="connected_components",
        )


def test_transformer_training_rejects_seen_pairwise_partitions() -> None:
    train = [_pair("train", 1, 1)]
    validation = [_pair("validation", 1, 1)]
    seen_config = BenchmarkConfig("pairwise", 80, "small", "seen")

    def with_seen_config(rows: list[PairwiseExample]) -> list[PairwiseExample]:
        return [replace(row, metadata=replace(row.metadata, config=seen_config)) for row in rows]

    with pytest.raises(ValueError, match="requires evaluation='unseen'"):
        _validate_training_data(
            with_seen_config(train),
            with_seen_config(validation),
        )


@pytest.fixture
def offers() -> list[Offer]:
    return [
        _offer("offer-a"),
        _offer("offer-b", title="Model X200 portable speaker"),
        _offer("offer-c", title=None, brand=None, description=None),
    ]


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
        assert (model_dir / "checkpoint_metadata.json").exists()
        manifest = json.loads((model_dir / "checkpoint_manifest.json").read_text(encoding="utf-8"))
        assert {
            "checkpoint_metadata.json",
            "dataset_provenance.json",
            "training_config.json",
            "training_history.json",
        }.issubset(manifest["files"])
        assert result["models"][name]["best_epoch"] in {1, 2}


def test_masked_mean_pool_ignores_padding_and_handles_all_masked_rows() -> None:
    hidden = torch.tensor(
        [
            [[2.0, 4.0], [6.0, 8.0], [100.0, 100.0]],
            [[5.0, 7.0], [9.0, 11.0], [13.0, 15.0]],
        ]
    )
    mask = torch.tensor([[1, 1, 0], [0, 0, 0]])
    pooled = TransformerBiEncoder.masked_mean_pool(hidden, mask)
    assert torch.allclose(pooled[0], torch.tensor([4.0, 6.0]))
    assert torch.equal(pooled[1], torch.zeros(2))


def test_checkpoint_manifest_detects_modified_files(tmp_path: Path) -> None:
    encoder = TransformerBiEncoder(TinyBackbone(), TinyTokenizer(), _model_config())
    checkpoint = tmp_path / "tampered"
    encoder.save_pretrained(checkpoint)
    model_config_path = checkpoint / "transformer_config.json"
    model_config_path.write_text(
        model_config_path.read_text(encoding="utf-8") + " ",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="file hash mismatch"):
        TransformerBiEncoder.load_pretrained(
            checkpoint,
            backbone=TinyBackbone(),
            tokenizer=TinyTokenizer(),
        )


def test_checkpoint_rejects_missing_weights_and_wrong_model_class(tmp_path: Path) -> None:
    encoder = TransformerBiEncoder(TinyBackbone(), TinyTokenizer(), _model_config())
    checkpoint = tmp_path / "bi-encoder"
    encoder.save_pretrained(checkpoint)

    with pytest.raises(FileNotFoundError, match="missing file"):
        (checkpoint / "model_state.pt").unlink()
        TransformerBiEncoder.load_pretrained(
            checkpoint,
            backbone=TinyBackbone(),
            tokenizer=TinyTokenizer(),
        )

    replacement = tmp_path / "replacement"
    encoder.save_pretrained(replacement)
    with pytest.raises(ValueError, match="not 'TransformerPairwiseScorer'"):
        TransformerPairwiseScorer.load_pretrained(
            replacement,
            backbone=TinyBackbone(),
            tokenizer=TinyTokenizer(),
        )


def test_training_only_positive_class_weighting() -> None:
    cpu = torch.device("cpu")
    minority_positive = [_pair("train", index, 1 if index < 2 else 0) for index in range(8)]
    minority_negative = [_pair("train", index, 1 if index < 6 else 0) for index in range(8)]
    balanced = [_pair("train", index, index % 2) for index in range(8)]
    assert _positive_class_weight(minority_positive, cpu, 10.0).item() == pytest.approx(3.0)
    assert _positive_class_weight(minority_negative, cpu, 10.0).item() == pytest.approx(1.0)
    assert _positive_class_weight(balanced, cpu, 10.0).item() == pytest.approx(1.0)


def test_checkpoint_reload_in_fresh_process_with_local_transformer_components(
    tmp_path: Path,
) -> None:
    transformers = pytest.importorskip("transformers")
    vocab = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "brand:",
        "acme",
        "title:",
        "model",
        "x100",
        "description:",
        "bluetooth",
        "noise",
        "cancelling",
        "portable",
        "speaker",
        "product:",
        "[missing",
        "identity",
        "attributes]",
    ]
    vocab_path = tmp_path / "vocab.txt"
    vocab_path.write_text("\n".join(vocab) + "\n", encoding="utf-8")
    tokenizer = transformers.DistilBertTokenizerFast(
        vocab_file=str(vocab_path),
        do_lower_case=True,
    )
    backbone_config = transformers.DistilBertConfig(
        vocab_size=len(vocab),
        max_position_embeddings=64,
        n_layers=1,
        n_heads=2,
        dim=16,
        hidden_dim=32,
        dropout=0.2,
        attention_dropout=0.2,
    )
    config = TransformerModelConfig(
        model_checkpoint="local-test-distilbert",
        max_length=32,
        embedding_dim=8,
        batch_size=2,
        temperature=0.5,
    )
    torch.manual_seed(101)
    encoder = TransformerBiEncoder(
        transformers.DistilBertModel(backbone_config),
        tokenizer,
        config,
    )
    torch.manual_seed(103)
    scorer = TransformerPairwiseScorer(
        transformers.DistilBertModel(backbone_config),
        tokenizer,
        config,
    )
    offers = [
        _offer("fresh-a", title="Model X100 headphones"),
        _offer("fresh-b", title="Portable speaker"),
    ]
    feature_pairs = [
        (identity_features(offers[0]), identity_features(offers[1])),
        (identity_features(offers[1]), identity_features(offers[0])),
    ]
    expected_embeddings = encoder.encode_offers(offers).tolist()
    expected_logits = scorer.score_pairs(feature_pairs)

    encoder_dir = tmp_path / "fresh-encoder"
    scorer_dir = tmp_path / "fresh-scorer"
    encoder.save_pretrained(encoder_dir)
    scorer.save_pretrained(scorer_dir)

    child_script = """
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "src"))
from product_resolution.models.bi_encoder import TransformerBiEncoder
from product_resolution.models.pairwise_scorer import TransformerPairwiseScorer
from product_resolution.retrieval.common import identity_features
from product_resolution.schema import Offer

root = Path(sys.argv[1])
offers = [
    Offer(
        "fresh-a",
        "Acme",
        "Model X100 headphones",
        "Bluetooth noise cancelling",
        "999.00",
        "INR",
        "entity-a",
    ),
    Offer(
        "fresh-b",
        "Acme",
        "Portable speaker",
        "Bluetooth noise cancelling",
        "10.00",
        "USD",
        "entity-b",
    ),
]
encoder = TransformerBiEncoder.load_pretrained(root / "fresh-encoder")
scorer = TransformerPairwiseScorer.load_pretrained(root / "fresh-scorer")
pairs = [
    (identity_features(offers[0]), identity_features(offers[1])),
    (identity_features(offers[1]), identity_features(offers[0])),
]
payload = {
    "embeddings": encoder.encode_offers(offers).tolist(),
    "logits": scorer.score_pairs(pairs),
}
print(json.dumps(payload))
"""
    env = dict(os.environ)
    env["TOKENIZERS_PARALLELISM"] = "false"
    completed = subprocess.run(
        [sys.executable, "-c", child_script, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        check=True,
        text=True,
    )
    actual = json.loads(completed.stdout.strip().splitlines()[-1])
    assert np.allclose(actual["embeddings"], expected_embeddings, atol=1e-6)
    assert actual["logits"] == pytest.approx(expected_logits, abs=1e-6)


def test_training_report_contains_data_and_checkpoint_hashes(tmp_path: Path) -> None:
    train = [_pair("train", index, index % 2) for index in range(6)]
    validation = [_pair("validation", index, index % 2) for index in range(4)]
    config = _model_config(batch_size=2)
    result = train_transformer_models(
        train,
        validation,
        tmp_path,
        transformer_config=config,
        training_config=TrainingConfig(epochs=1, batch_size=2, learning_rate=1e-3, seed=43),
        bi_encoder=TransformerBiEncoder(TinyBackbone(), TinyTokenizer(), config),
        pairwise_scorer=TransformerPairwiseScorer(TinyBackbone(), TinyTokenizer(), config),
    )
    report_path = tmp_path / "reproducibility_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["test_split_loaded"] is False
    assert report["execution"]["seed"] == 43
    for name in ("bi_encoder", "pairwise_scorer"):
        model_dir = tmp_path / name
        assert (model_dir / "checkpoint_manifest.json").is_file()
        assert result["models"][name]["checkpoint_manifest_sha256"]
        assert report["models"][name]["checkpoint_manifest_sha256"]
    assert report["dataset_provenance"]["train"]["source_sha256"] == ["train-digest"]


def test_end_to_end_dense_retrieval_reranking_and_price_resolution(
    tmp_path: Path,
) -> None:
    train = [_pair("train", index, index % 2) for index in range(6)]
    validation = [_pair("validation", index, index % 2) for index in range(6)]
    test = [_pair("test", index, index % 2) for index in range(6)]

    class IdentityScorer:
        def score_pairs(self, pairs):
            return [6.0 if left.title == right.title else -6.0 for left, right in pairs]

    torch.manual_seed(151)
    encoder = TransformerBiEncoder(TinyBackbone(), TinyTokenizer(), _model_config())
    scorer = IdentityScorer()
    output_path = tmp_path / "reports" / "pairwise_resolution.json"
    result = run_pairwise_experiment(
        train,
        validation,
        test,
        scorer,
        artifact_dir=tmp_path / "evaluation_artifacts",
        output_path=output_path,
        bi_encoder=encoder,
        candidate_k=100,
    )

    dense = result["retrieval_resolution"]
    assert dense["retrieval"]["positive_test_pairs"] == 3
    assert dense["retrieval"]["positive_test_pairs_retrieved"] == 3
    assert dense["retrieval"]["positive_pair_recall_at_k"] == pytest.approx(1.0)
    assert dense["entity_resolution"]["clustering_metrics"]["offer_count"] == 12
    assert dense["entity_resolution"]["historical_currency_separated_prices"]
    assert (tmp_path / "evaluation_artifacts" / "calibrator.json").is_file()
    assert (tmp_path / "evaluation_artifacts" / "decision_policy.json").is_file()
    manifest_path = Path(result["reproducibility_manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["test_used_for_selection"] is False
    assert manifest["report_sha256"]
    assert output_path.is_file()
