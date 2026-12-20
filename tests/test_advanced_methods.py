from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from product_resolution.models.advanced_methods import (
    apply_structured_attention_pruning,
    contrastive_batch,
    distillation_loss,
    mine_category_aware_hard_negatives,
    quantize_dynamic_int8,
    sample_training_indices,
    select_attention_heads_to_prune,
    supervised_contrastive_loss,
)
from product_resolution.schema import (
    BenchmarkConfig,
    BenchmarkSplitMetadata,
    Offer,
    PairwiseExample,
)


def _offer(
    offer_id: str,
    *,
    category: str = "audio",
    attributes: dict[str, str] | None = None,
    title: str = "wireless headphones",
    entity_id: str | None = None,
) -> Offer:
    return Offer(
        offer_id=offer_id,
        brand="Acme",
        title=title,
        description="Bluetooth over-ear headphones",
        price=None,
        price_currency=None,
        product_entity_id=entity_id,
        source_fields={"category": category, "attributes": attributes or {}},
    )


def _pair(
    index: int,
    label: int,
    *,
    category_left: str = "audio",
    category_right: str = "audio",
    attributes_left: dict[str, str] | None = None,
    attributes_right: dict[str, str] | None = None,
    hard: bool = False,
) -> PairwiseExample:
    metadata = BenchmarkSplitMetadata(
        BenchmarkConfig("pairwise", 80, "small", "unseen"),
        "train",
        "train.jsonl",
        "a" * 64,
    )
    left = _offer(
        f"left-{index}",
        category=category_left,
        attributes=attributes_left or {"wireless": "yes", "impedance": "32 ohm"},
        entity_id=f"entity-{index}",
    )
    right = _offer(
        f"right-{index}",
        category=category_right,
        attributes=attributes_right or {"wireless": "yes", "impedance": "32 ohm"},
        title=f"wireless headphones variant {index}",
        entity_id=f"entity-{index}" if label == 1 else f"other-{index}",
    )
    return PairwiseExample(
        pair_id=f"pair-{index}",
        left=left,
        right=right,
        label=label,
        is_hard_negative=hard,
        metadata=metadata,
    )


def test_category_aware_hard_negative_mining_only_uses_labelled_pairs() -> None:
    rows = [
        _pair(0, 0, hard=True),
        _pair(1, 0, category_right="cameras", hard=True),
        _pair(
            2,
            0,
            attributes_left={"wireless": "yes", "impedance": "32 ohm"},
            attributes_right={"wireless": "no", "impedance": "16 ohm"},
        ),
        _pair(3, 1, hard=True),
    ]
    assert mine_category_aware_hard_negatives(rows, min_attribute_overlap=0.5) == [0]


def test_training_sampler_is_deterministic_and_keeps_both_labels() -> None:
    rows = [_pair(index, index % 2, hard=(index % 2 == 0)) for index in range(12)]
    first = sample_training_indices(rows, 6, seed=17, hard_negative_fraction=0.5)
    second = sample_training_indices(rows, 6, seed=17, hard_negative_fraction=0.5)
    assert first == second
    assert len(first) == 6
    assert len(set(first)) == 6
    assert {rows[index].label for index in first} == {0, 1}


def test_contrastive_batch_builds_only_labelled_edges() -> None:
    first = _pair(0, 1)
    second = PairwiseExample(
        pair_id="pair-1",
        left=first.left,
        right=_offer("third", entity_id="other-0"),
        label=0,
        is_hard_negative=True,
        metadata=first.metadata,
    )
    offers, positive, negative = contrastive_batch([first, second])
    assert len(offers) == 3
    assert positive == [(0, 1)]
    assert negative == [(0, 2), (1, 2)]


def test_supervised_contrastive_loss_has_gradients_and_rejects_conflicts() -> None:
    embeddings = torch.tensor(
        [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]],
        requires_grad=True,
    )
    loss = supervised_contrastive_loss(
        embeddings,
        positive_edges=[(0, 1), (2, 3)],
        negative_edges=[(0, 2), (1, 3)],
        temperature=0.2,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert embeddings.grad is not None
    assert torch.isfinite(embeddings.grad).all()

    with pytest.raises(ValueError, match="conflicts"):
        supervised_contrastive_loss(
            embeddings.detach(),
            positive_edges=[(0, 1), (1, 2)],
            negative_edges=[(0, 2)],
        )


def test_distillation_loss_backpropagates_to_student_only() -> None:
    student = torch.tensor([0.2, -0.3], requires_grad=True)
    teacher = torch.tensor([1.0, -1.0], requires_grad=True)
    labels = torch.tensor([1.0, 0.0])
    loss = distillation_loss(student, teacher, labels, temperature=2.0)
    loss.backward()
    assert student.grad is not None
    assert teacher.grad is None
    assert torch.isfinite(loss)


def test_head_selection_is_per_layer_and_keeps_one_head() -> None:
    importance = torch.tensor([[0.5, 0.1, 0.8, 0.2], [0.9, 0.4, 0.3, 0.1]])
    assert select_attention_heads_to_prune(importance, prune_fraction=0.5) == {
        0: [1, 3],
        1: [3, 2],
    }

    class DummyBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(num_hidden_layers=2, num_attention_heads=4)
            self.plan = None

        def prune_heads(self, plan: dict[int, list[int]]) -> None:
            self.plan = plan

    backbone = DummyBackbone()
    plan = apply_structured_attention_pruning(backbone, importance, prune_fraction=0.5)
    assert backbone.plan == plan


def test_dynamic_int8_quantization_returns_cpu_inference_module() -> None:
    module = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    quantized = quantize_dynamic_int8(module)
    result = quantized(torch.ones((3, 4)))
    assert result.shape == (3, 2)
    assert torch.isfinite(result).all()
    assert result.device.type == "cpu"


def test_category_aware_mining_can_infer_metadata_from_identity_text() -> None:
    rows = [
        _pair(
            10,
            0,
            attributes_left={},
            attributes_right={},
        )
    ]
    left = Offer(
        "phone-left",
        "Acme",
        "Acme Galaxy smartphone 256GB black",
        "5G mobile phone",
        None,
        None,
        "entity-left",
        {},
    )
    right = Offer(
        "phone-right",
        "Acme",
        "Acme Galaxy smartphone 128GB black",
        "5G mobile phone",
        None,
        None,
        "entity-right",
        {},
    )
    rows[0] = PairwiseExample(
        pair_id="phone-left#phone-right",
        left=left,
        right=right,
        label=0,
        is_hard_negative=False,
        metadata=rows[0].metadata,
    )
    assert mine_category_aware_hard_negatives(rows, min_attribute_overlap=0.1) == [0]
