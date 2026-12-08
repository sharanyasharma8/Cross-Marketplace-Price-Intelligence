from __future__ import annotations

from product_resolution.schema import (
    BenchmarkConfig,
    BenchmarkSplitMetadata,
    MulticlassExample,
    PairwiseExample,
)
from product_resolution.validation import (
    validate_evaluation_config,
    validate_multiclass,
    validate_pairwise,
    validate_split_overlap,
    validate_splits,
)

from tests.conftest import make_offer


def pair(pair_id: str, left: str, right: str, label: int = 1, hard: bool = False, metadata=None):
    config = BenchmarkConfig("pairwise", 80)
    meta = metadata or BenchmarkSplitMetadata(config, "train", "fixture", None)
    return PairwiseExample(
        pair_id, make_offer(left, f"entity-{left}"), make_offer(right, f"entity-{right}"),
        label, hard, meta, {}
    )


def test_valid_pairwise_rows_have_no_errors() -> None:
    assert validate_pairwise([pair("a#b", "a", "b")]) == []


def test_pairwise_rejects_duplicate_pair_id() -> None:
    row = pair("a#b", "a", "b")
    errors = validate_pairwise([row, row])
    assert any("duplicate pair_id" in error for error in errors)


def test_pairwise_rejects_pair_id_mismatch() -> None:
    assert any("does not match" in error for error in validate_pairwise([pair("bad", "a", "b")]))


def test_pairwise_rejects_hard_positive() -> None:
    assert any("hard negative has positive" in error for error in validate_pairwise([pair("a#b", "a", "b", 1, True)]))


def test_pairwise_rejects_same_offer_twice() -> None:
    assert any("same offer twice" in error for error in validate_pairwise([pair("a#a", "a", "a")]))


def test_pairwise_detects_inconsistent_repeated_offer() -> None:
    one = pair("a#b", "a", "b")
    two = PairwiseExample(
        "a#c", make_offer("a", "entity-a", "Different title"), make_offer("c", "entity-c"),
        0, False, one.metadata, {}
    )
    assert any("inconsistent attributes" in error for error in validate_pairwise([one, two]))


def test_multiclass_accepts_unique_records(metadata) -> None:
    rows = [
        MulticlassExample(make_offer("a", "p1"), "p1", False, metadata, {}),
        MulticlassExample(make_offer("b", "p2"), "p2", False, metadata, {}),
    ]
    assert validate_multiclass(rows) == []


def test_multiclass_rejects_duplicate_offer_ids(metadata) -> None:
    offer = make_offer("a", "p1")
    rows = [
        MulticlassExample(offer, "p1", False, metadata, {}),
        MulticlassExample(offer, "p1", False, metadata, {}),
    ]
    assert any("duplicate offer_id" in error for error in validate_multiclass(rows))


def test_splits_reject_offer_overlap() -> None:
    train = [pair("a#b", "a", "b")]
    test = [PairwiseExample(
        "a#c", train[0].left, make_offer("c", "entity-c"), 0, False,
        BenchmarkSplitMetadata(BenchmarkConfig("pairwise", 80), "test", "test", None), {}
    )]
    assert any("offer overlap" in error for error in validate_split_overlap(train, test, "test"))


def test_seen_evaluation_rejects_unseen_entities() -> None:
    train = [pair("a#b", "a", "b")]
    test = [pair("c#d", "c", "d")]
    errors = validate_evaluation_config(train, test, "seen")
    assert any("unseen entities" in error for error in errors)


def test_unseen_evaluation_accepts_disjoint_entities() -> None:
    train = [pair("a#b", "a", "b")]
    test = [pair("c#d", "c", "d")]
    assert validate_evaluation_config(train, test, "unseen") == []


def test_half_seen_evaluation_checks_entity_fraction() -> None:
    train = [pair("a#b", "a", "b")]
    config = BenchmarkConfig("pairwise", 80)
    meta = BenchmarkSplitMetadata(config, "test", "test", None)
    from product_resolution.schema import Offer

    test = [
        PairwiseExample(
            "c#d",
            Offer("c", "Acme", "Phone", None, None, None, "entity-a", {}),
            Offer("d", "Acme", "Phone", None, None, None, "entity-new", {}),
            0, False, meta, {}
        )
    ]
    assert validate_evaluation_config(train, test, "half-seen") == []


def test_validate_splits_flags_partition_overlap() -> None:
    train = [pair("a#b", "a", "b")]
    validation = [pair("c#d", "c", "d")]
    test = [pair("a#c", "a", "c")]
    errors = validate_splits(train, validation, test, "seen")
    assert any("offer overlap" in error for error in errors)
