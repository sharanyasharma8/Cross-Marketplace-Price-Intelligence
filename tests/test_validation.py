from __future__ import annotations

from product_resolution.schema import (
    BenchmarkConfig,
    BenchmarkSplitMetadata,
    MulticlassExample,
    Offer,
    PairwiseExample,
)
from product_resolution.validation import (
    validate_evaluation_config,
    validate_multiclass,
    validate_pairwise,
    validate_split_overlap,
    validate_splits,
    validate_task_consistency,
)


def make_offer(offer_id: str, entity: str, title: str | None = "Phone") -> Offer:
    return Offer(
        offer_id,
        "Acme",
        title,
        "Model X 128 GB, black",
        "10.00",
        "USD",
        entity,
        {},
    )


def pair(
    pair_id: str,
    left: str,
    right: str,
    label: int = 1,
    hard: bool = False,
    metadata: BenchmarkSplitMetadata | None = None,
) -> PairwiseExample:
    config = BenchmarkConfig("pairwise", 80)
    meta = metadata or BenchmarkSplitMetadata(config, "train", "fixture", None)
    return PairwiseExample(
        pair_id,
        make_offer(left, f"entity-{left}"),
        make_offer(right, f"entity-{left}" if label == 1 else f"entity-{right}"),
        label,
        hard,
        meta,
        {},
    )


def test_valid_pairwise_rows_have_no_errors() -> None:
    assert validate_pairwise([pair("a#b", "a", "b")]) == []


def test_pairwise_rejects_duplicate_pair_id() -> None:
    row = pair("a#b", "a", "b")
    errors = validate_pairwise([row, row])
    assert any("duplicate pair_id" in error for error in errors)


def test_pairwise_rejects_reversed_duplicate_unordered_pair() -> None:
    first = pair("a#b", "a", "b")
    reversed_row = PairwiseExample(
        "b#a",
        first.right,
        first.left,
        1,
        False,
        first.metadata,
        {},
    )
    errors = validate_pairwise([first, reversed_row])
    assert any("duplicate offer pair" in error for error in errors)


def test_split_overlap_distinguishes_pair_id_from_unordered_pair() -> None:
    train_row = pair("a#b", "a", "b")
    test_meta = BenchmarkSplitMetadata(
        BenchmarkConfig("pairwise", 80), "test", "test", None
    )
    reversed_test_row = PairwiseExample(
        "b#a",
        train_row.right,
        train_row.left,
        1,
        False,
        test_meta,
        {},
    )
    errors = validate_split_overlap(
        [train_row],
        [reversed_test_row],
        "test",
    )
    assert any("offer overlap" in error for error in errors)
    assert not any("pair_id overlap" in error for error in errors)
    assert any("pair overlap" in error for error in errors)


def test_split_overlap_detects_exact_pair_id_reuse() -> None:
    train_row = pair("a#b", "a", "b")
    test_meta = BenchmarkSplitMetadata(
        BenchmarkConfig("pairwise", 80), "test", "test", None
    )
    test_row = PairwiseExample(
        train_row.pair_id,
        train_row.left,
        train_row.right,
        train_row.label,
        train_row.is_hard_negative,
        test_meta,
        {},
    )
    errors = validate_split_overlap([train_row], [test_row], "test")
    assert any("pair_id overlap" in error for error in errors)
    assert any("pair overlap" in error for error in errors)


def test_pairwise_rejects_pair_id_mismatch() -> None:
    errors = validate_pairwise([pair("bad", "a", "b")])
    assert any("does not match" in error for error in errors)


def test_pairwise_rejects_hard_positive() -> None:
    errors = validate_pairwise([pair("a#b", "a", "b", 1, True)])
    assert any("hard negative has positive" in error for error in errors)


def test_pairwise_rejects_same_offer_twice() -> None:
    errors = validate_pairwise([pair("a#a", "a", "a")])
    assert any("same offer twice" in error for error in errors)


def test_pairwise_detects_inconsistent_repeated_offer() -> None:
    first = pair("a#b", "a", "b")
    second = PairwiseExample(
        "a#c",
        make_offer("a", "entity-a", "Different title"),
        make_offer("c", "entity-c"),
        0,
        False,
        first.metadata,
        {},
    )
    assert any("inconsistent attributes" in error for error in validate_pairwise([first, second]))


def test_multiclass_accepts_unique_records(metadata: BenchmarkSplitMetadata) -> None:
    rows = [
        MulticlassExample(make_offer("a", "p1"), "p1", False, metadata, {}),
        MulticlassExample(make_offer("b", "p2"), "p2", False, metadata, {}),
    ]
    assert validate_multiclass(rows) == []


def test_multiclass_rejects_duplicate_offer_ids(metadata: BenchmarkSplitMetadata) -> None:
    offer = make_offer("a", "p1")
    rows = [
        MulticlassExample(offer, "p1", False, metadata, {}),
        MulticlassExample(offer, "p1", False, metadata, {}),
    ]
    errors = validate_multiclass(rows)
    assert any("duplicate offer_id" in error for error in errors)


def test_splits_reject_offer_overlap() -> None:
    train = [pair("a#b", "a", "b")]
    test_meta = BenchmarkSplitMetadata(BenchmarkConfig("pairwise", 80), "test", "test", None)
    test = [
        PairwiseExample("a#c", train[0].left, make_offer("c", "entity-c"), 0, False, test_meta, {})
    ]
    errors = validate_split_overlap(train, test, "test")
    assert any("offer overlap" in error for error in errors)


def test_split_overlap_reports_both_actual_split_names() -> None:
    validation_meta = BenchmarkSplitMetadata(
        BenchmarkConfig("pairwise", 80), "validation", "validation", None
    )
    test_meta = BenchmarkSplitMetadata(BenchmarkConfig("pairwise", 80), "test", "test", None)
    validation = [
        PairwiseExample(
            "a#b",
            make_offer("a", "entity-a"),
            make_offer("b", "entity-b"),
            0,
            False,
            validation_meta,
            {},
        )
    ]
    test = [
        PairwiseExample(
            "a#c",
            make_offer("a", "entity-a"),
            make_offer("c", "entity-c"),
            0,
            False,
            test_meta,
            {},
        )
    ]
    errors = validate_split_overlap(validation, test, "test", train_name="validation")
    assert "validation/test offer overlap: ['a']" in errors


def test_shared_entity_ids_are_allowed_when_offer_ids_are_disjoint() -> None:
    train = [pair("a#b", "a", "b", label=1)]
    test_meta = BenchmarkSplitMetadata(
        BenchmarkConfig("pairwise", 80, evaluation="seen"), "test", "test", None
    )
    test = [
        PairwiseExample(
            "c#d",
            make_offer("c", "entity-a"),
            make_offer("d", "entity-a"),
            1,
            False,
            test_meta,
            {},
        )
    ]
    assert validate_split_overlap(train, test, "test") == []
    assert validate_evaluation_config(train, test, "seen") == []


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
    meta = BenchmarkSplitMetadata(
        BenchmarkConfig("pairwise", 80, evaluation="half-seen"), "test", "test", None
    )
    test = [
        PairwiseExample(
            "c#d",
            Offer("c", "Acme", "Phone", None, None, None, "entity-a", {}),
            Offer("d", "Acme", "Phone", None, None, None, "entity-new", {}),
            0,
            False,
            meta,
            {},
        )
    ]
    assert validate_evaluation_config(train, test, "half-seen") == []


def test_multiclass_unseen_flags_match_test_configuration() -> None:
    train = [
        MulticlassExample(
            make_offer("a", "p1"),
            "p1",
            False,
            BenchmarkSplitMetadata(BenchmarkConfig("multiclass", 80), "train", "train", None),
            {},
        )
    ]
    test = [
        MulticlassExample(
            make_offer("b", "p2"),
            "p2",
            True,
            BenchmarkSplitMetadata(
                BenchmarkConfig("multiclass", 80, evaluation="unseen"), "test", "test", None
            ),
            {},
        )
    ]
    assert validate_evaluation_config(train, test, "unseen") == []


def test_validate_splits_flags_partition_overlap() -> None:
    train = [pair("a#b", "a", "b")]
    validation_meta = BenchmarkSplitMetadata(
        BenchmarkConfig("pairwise", 80), "validation", "validation", None
    )
    test_meta = BenchmarkSplitMetadata(BenchmarkConfig("pairwise", 80), "test", "test", None)
    validation = [
        PairwiseExample(
            "c#d",
            make_offer("c", "entity-c"),
            make_offer("d", "entity-d"),
            0,
            False,
            validation_meta,
            {},
        )
    ]
    test = [
        PairwiseExample(
            "a#c",
            make_offer("a", "entity-a"),
            make_offer("c", "entity-c"),
            0,
            False,
            test_meta,
            {},
        )
    ]
    errors = validate_splits(train, validation, test, "seen")
    assert any("offer overlap" in error for error in errors)


def test_pairwise_and_multiclass_shared_offer_attributes_match(metadata) -> None:
    pairwise = [pair("a#b", "a", "b")]
    multiclass = [
        MulticlassExample(
            pairwise[0].left,
            "entity-a",
            False,
            BenchmarkSplitMetadata(BenchmarkConfig("multiclass", 80), "train", "multi", None),
            {},
        )
    ]
    assert validate_task_consistency(pairwise, multiclass) == []


def test_pairwise_and_multiclass_shared_offer_mismatch_is_detected(metadata) -> None:
    pairwise = [pair("a#b", "a", "b")]
    multiclass = [
        MulticlassExample(
            make_offer("a", "entity-a", "other title"),
            "entity-a",
            False,
            BenchmarkSplitMetadata(BenchmarkConfig("multiclass", 80), "train", "multi", None),
            {},
        )
    ]
    assert validate_task_consistency(pairwise, multiclass)


def test_pairwise_rejects_reversed_pair_identifier() -> None:
    errors = validate_pairwise([pair("b#a", "a", "b")])
    assert any("does not match" in error for error in errors)


def test_pairwise_label_must_match_entity_identifiers() -> None:
    row = pair("a#b", "a", "b", label=0)
    row = PairwiseExample(
        row.pair_id,
        row.left,
        Offer(
            "b",
            "Acme",
            "Phone",
            "Model X 128 GB, black",
            "10.00",
            "USD",
            row.left.product_entity_id,
            {},
        ),
        row.label,
        row.is_hard_negative,
        row.metadata,
        {},
    )
    errors = validate_pairwise([row])
    assert any("label disagrees with entity IDs" in error for error in errors)


def test_multiclass_label_must_match_entity_identifier(metadata) -> None:
    row = MulticlassExample(make_offer("a", "p1"), "different-cluster", False, metadata, {})
    errors = validate_multiclass([row])
    assert any("label disagrees with entity ID" in error for error in errors)


def test_unseen_flags_must_match_each_offer_entity_in_development() -> None:
    train = [pair("a#b", "a", "b")]
    validation = [
        PairwiseExample(
            "c#d",
            make_offer("c", "entity-c"),
            make_offer("d", "entity-c"),
            1,
            False,
            BenchmarkSplitMetadata(BenchmarkConfig("pairwise", 80), "validation", "valid", None),
            {},
        )
    ]
    test_config = BenchmarkConfig("multiclass", 80, evaluation="half-seen")
    test_meta = BenchmarkSplitMetadata(test_config, "test", "test", None)
    test = [
        MulticlassExample(make_offer("e", "entity-c"), "entity-c", True, test_meta, {}),
        MulticlassExample(make_offer("f", "entity-new"), "entity-new", False, test_meta, {}),
    ]
    errors = validate_evaluation_config(train, test, "half-seen", validation)
    assert any("unseen metadata disagrees" in error for error in errors)


def test_seen_evaluation_includes_validation_entities() -> None:
    train = [pair("a#b", "a", "b")]
    validation = [
        pair(
            "c#d",
            "c",
            "d",
            metadata=BenchmarkSplitMetadata(
                BenchmarkConfig("pairwise", 80), "validation", "valid", None
            ),
        )
    ]
    test_config = BenchmarkConfig("pairwise", 80)
    test_meta = BenchmarkSplitMetadata(test_config, "test", "test", None)
    test = [
        PairwiseExample(
            "e#f",
            make_offer("e", "entity-c"),
            make_offer("f", "entity-c"),
            1,
            False,
            test_meta,
            {},
        )
    ]
    assert validate_evaluation_config(train, test, "seen", validation) == []
