from __future__ import annotations

from product_resolution.experiments.representation_ablation import (
    REPRESENTATION_ABLATIONS,
    ablate_offer,
    ablate_pairwise_examples,
)
from product_resolution.schema import (
    BenchmarkConfig,
    BenchmarkSplitMetadata,
    Offer,
    PairwiseExample,
)


def _pair() -> PairwiseExample:
    metadata = BenchmarkSplitMetadata(
        BenchmarkConfig("pairwise", 80, "small", "unseen"),
        "train",
        "train.jsonl",
        "a" * 64,
    )
    left = Offer(
        "left",
        "Acme",
        "Wireless headset",
        "Bluetooth",
        "100",
        "INR",
        "entity-a",
        {"category": "audio"},
    )
    right = Offer(
        "right",
        "Acme",
        "Wireless headset v2",
        "USB-C",
        "120",
        "INR",
        "entity-a",
        {"category": "audio"},
    )
    return PairwiseExample("left#right", left, right, 1, False, metadata)


def test_ablation_masks_only_model_facing_fields_and_preserves_labels() -> None:
    original = _pair()
    masked = ablate_pairwise_examples([original], {"brand", "title"})[0]
    assert masked.left.brand == "Acme"
    assert masked.left.title == "Wireless headset"
    assert masked.left.description is None
    assert masked.right.description is None
    assert masked.label == original.label
    assert masked.metadata == original.metadata
    assert masked.left.source_fields == original.left.source_fields
    assert original.left.description == "Bluetooth"


def test_ablation_registry_is_predeclared_and_validates_fields() -> None:
    assert REPRESENTATION_ABLATIONS["all_fields"] == {"brand", "title", "description"}
    masked = ablate_offer(_pair().left, {"title"})
    assert masked.brand is None
    assert masked.title == "Wireless headset"
    assert masked.description is None

    try:
        ablate_offer(_pair().left, {"price"})
    except ValueError as exc:
        assert "subset" in str(exc)
    else:
        raise AssertionError("Unsupported predictive fields must be rejected.")
