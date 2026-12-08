"""Data-contract checks for WDC schema, labels, split integrity, and leakage."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from product_resolution.schema import MulticlassExample, Offer, PairwiseExample


def _offer_signature(offer: Offer) -> tuple[str | None, ...]:
    return (
        offer.brand,
        offer.title,
        offer.description,
        offer.price,
        offer.price_currency,
        offer.product_entity_id,
    )


def _offers(rows: Sequence[PairwiseExample] | Sequence[MulticlassExample]) -> list[Offer]:
    result: list[Offer] = []
    for row in rows:
        if isinstance(row, PairwiseExample):
            result.extend((row.left, row.right))
        else:
            result.append(row.offer)
    return result


def validate_offer_consistency(
    rows: Sequence[PairwiseExample] | Sequence[MulticlassExample],
) -> list[str]:
    """Find offer IDs with inconsistent repeated attributes."""

    known: dict[str, tuple[str | None, ...]] = {}
    errors: list[str] = []
    for offer in _offers(rows):
        signature = _offer_signature(offer)
        if offer.offer_id in known and known[offer.offer_id] != signature:
            errors.append(f"inconsistent attributes for offer_id={offer.offer_id}")
        known[offer.offer_id] = signature
    return errors


def validate_pairwise(rows: Sequence[PairwiseExample]) -> list[str]:
    """Validate pair IDs, binary labels, hard-negative flags, and repeated offers."""

    errors: list[str] = []
    pair_ids = [row.pair_id for row in rows]
    duplicates = [value for value, count in Counter(pair_ids).items() if count > 1]
    if duplicates:
        errors.append(f"duplicate pair_id values: {duplicates[:5]}")
    seen_pairs: set[tuple[str, str]] = set()
    for row in rows:
        if row.label not in {0, 1}:
            errors.append(f"invalid label for pair_id={row.pair_id}: {row.label!r}")
        if not isinstance(row.is_hard_negative, bool):
            errors.append(f"invalid is_hard_negative for pair_id={row.pair_id}")
        if row.is_hard_negative and row.label != 0:
            errors.append(f"hard negative has positive label: pair_id={row.pair_id}")
        if row.left.offer_id == row.right.offer_id:
            errors.append(f"pair contains the same offer twice: pair_id={row.pair_id}")
        expected = f"{row.left.offer_id}#{row.right.offer_id}"
        if row.pair_id != expected:
            errors.append(f"pair_id does not match offer identifiers: {row.pair_id}")
        left_id, right_id = row.left.offer_id, row.right.offer_id
        key = (
            (left_id, right_id) if left_id <= right_id else (right_id, left_id)
        )
        if key in seen_pairs:
            errors.append(f"duplicate offer pair: {key}")
        seen_pairs.add(key)
    errors.extend(validate_offer_consistency(rows))
    return errors


def validate_multiclass(rows: Sequence[MulticlassExample]) -> list[str]:
    """Validate multiclass offer IDs, labels, unseen flags, and repeated attributes."""

    errors: list[str] = []
    identifiers = [row.offer.offer_id for row in rows]
    duplicates = [value for value, count in Counter(identifiers).items() if count > 1]
    if duplicates:
        errors.append(f"duplicate offer_id values: {duplicates[:5]}")
    for row in rows:
        if row.label == "":
            errors.append(f"missing multiclass label for offer_id={row.offer.offer_id}")
        if not isinstance(row.unseen, bool):
            errors.append(f"invalid unseen flag for offer_id={row.offer.offer_id}")
    errors.extend(validate_offer_consistency(rows))
    return errors


def validate_split_overlap(
    train: Sequence[PairwiseExample] | Sequence[MulticlassExample],
    other: Sequence[PairwiseExample] | Sequence[MulticlassExample],
    other_name: str,
) -> list[str]:
    """Check offer, pair-ID, and unordered pair disjointness across two splits."""

    errors: list[str] = []
    train_ids = {offer.offer_id for offer in _offers(train)}
    other_ids = {offer.offer_id for offer in _offers(other)}
    overlap = train_ids & other_ids
    if overlap:
        errors.append(f"train/{other_name} offer overlap: {sorted(overlap)[:5]}")
    if (
        train
        and other
        and isinstance(train[0], PairwiseExample)
        and isinstance(other[0], PairwiseExample)
    ):
        train_pairs = {row.pair_id for row in train if isinstance(row, PairwiseExample)}
        other_pairs = {row.pair_id for row in other if isinstance(row, PairwiseExample)}
        shared = train_pairs & other_pairs
        if shared:
            errors.append(f"train/{other_name} pair_id overlap: {sorted(shared)[:5]}")
        train_keys = {
            tuple(sorted((row.left.offer_id, row.right.offer_id)))
            for row in train
            if isinstance(row, PairwiseExample)
        }
        other_keys = {
            tuple(sorted((row.left.offer_id, row.right.offer_id)))
            for row in other
            if isinstance(row, PairwiseExample)
        }
        if train_keys & other_keys:
            errors.append(f"train/{other_name} pair overlap: {list(train_keys & other_keys)[:5]}")
    return errors


def validate_evaluation_config(
    train: Sequence[PairwiseExample] | Sequence[MulticlassExample],
    test: Sequence[PairwiseExample] | Sequence[MulticlassExample],
    evaluation: str,
) -> list[str]:
    """Validate test entity membership and multiclass unseen flags."""

    train_entities = {offer.product_entity_id for offer in _offers(train)}
    train_entities.discard(None)
    test_entities = {offer.product_entity_id for offer in _offers(test)}
    test_entities.discard(None)
    if not test_entities:
        return ["test split contains no product entity identifiers"]
    seen_fraction = len(train_entities & test_entities) / len(test_entities)
    if evaluation == "seen" and seen_fraction != 1.0:
        return [f"seen evaluation contains unseen entities ({seen_fraction:.1%} seen)"]
    if evaluation == "unseen" and seen_fraction != 0.0:
        return [f"unseen evaluation contains seen entities ({seen_fraction:.1%} seen)"]
    if evaluation == "half-seen" and not 0.45 <= seen_fraction <= 0.55:
        return [f"half-seen evaluation is not approximately balanced ({seen_fraction:.1%} seen)"]
    if evaluation not in {"seen", "half-seen", "unseen"}:
        return [f"unknown evaluation configuration: {evaluation}"]
    multiclass_rows = [row for row in test if isinstance(row, MulticlassExample)]
    if multiclass_rows:
        unseen_fraction = sum(row.unseen for row in multiclass_rows) / len(multiclass_rows)
        if evaluation == "seen" and unseen_fraction != 0.0:
            return ["unseen metadata disagrees with seen evaluation"]
        if evaluation == "unseen" and unseen_fraction != 1.0:
            return ["unseen metadata disagrees with unseen evaluation"]
        if evaluation == "half-seen" and not 0.45 <= unseen_fraction <= 0.55:
            return ["unseen metadata is not approximately balanced for half-seen evaluation"]
    return []


def validate_task_consistency(
    pairwise: Sequence[PairwiseExample], multiclass: Sequence[MulticlassExample]
) -> list[str]:
    """Compare shared offers across the two official task representations."""

    pair_map = {offer.offer_id: _offer_signature(offer) for offer in _offers(pairwise)}
    multi_map = {row.offer.offer_id: _offer_signature(row.offer) for row in multiclass}
    errors: list[str] = []
    for offer_id in pair_map.keys() & multi_map.keys():
        if pair_map[offer_id] != multi_map[offer_id]:
            errors.append(f"pairwise/multiclass offer mismatch: offer_id={offer_id}")
    return errors


def validate_splits(
    train: Sequence[PairwiseExample] | Sequence[MulticlassExample],
    validation: Sequence[PairwiseExample] | Sequence[MulticlassExample],
    test: Sequence[PairwiseExample] | Sequence[MulticlassExample],
    evaluation: str,
) -> list[str]:
    """Run schema, metadata, overlap, and evaluation checks on official partitions."""

    errors: list[str] = []
    for expected_split, rows in (
        ("train", train),
        ("validation", validation),
        ("test", test),
    ):
        for row in rows:
            if row.metadata.split != expected_split:
                errors.append(
                    f"row metadata split is {row.metadata.split}, expected {expected_split}"
                )
            if row.metadata.config.evaluation != evaluation:
                errors.append(f"row evaluation metadata does not match {evaluation}")
        if rows and isinstance(rows[0], PairwiseExample):
            pair_rows = [row for row in rows if isinstance(row, PairwiseExample)]
            errors.extend(f"{expected_split}: {error}" for error in validate_pairwise(pair_rows))
        elif rows:
            multi_rows = [row for row in rows if isinstance(row, MulticlassExample)]
            errors.extend(f"{expected_split}: {error}" for error in validate_multiclass(multi_rows))
    errors.extend(validate_split_overlap(train, validation, "validation"))
    errors.extend(validate_split_overlap(train, test, "test"))
    errors.extend(validate_split_overlap(validation, test, "test"))
    errors.extend(validate_evaluation_config(train, test, evaluation))
    return errors


def raise_for_errors(errors: Sequence[str]) -> None:
    """Raise one actionable exception when validation errors exist."""

    if errors:
        raise ValueError("Dataset validation failed:\n- " + "\n- ".join(errors))
