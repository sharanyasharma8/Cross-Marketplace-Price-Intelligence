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
        if isinstance(row.label, bool) or row.label not in {0, 1}:
            errors.append(f"invalid label for pair_id={row.pair_id}: {row.label!r}")
        if not isinstance(row.is_hard_negative, bool):
            errors.append(f"invalid is_hard_negative for pair_id={row.pair_id}")
        if row.is_hard_negative and row.label != 0:
            errors.append(f"hard negative has positive label: pair_id={row.pair_id}")
        if row.left.product_entity_id is None or row.right.product_entity_id is None:
            errors.append(f"pair has a missing product entity ID: pair_id={row.pair_id}")
        else:
            expected_label = int(row.left.product_entity_id == row.right.product_entity_id)
            if row.label != expected_label:
                errors.append(f"pair label disagrees with entity IDs: pair_id={row.pair_id}")
        if row.left.offer_id == row.right.offer_id:
            errors.append(f"pair contains the same offer twice: pair_id={row.pair_id}")
        expected = f"{row.left.offer_id}#{row.right.offer_id}"
        if row.pair_id != expected:
            errors.append(f"pair_id does not match offer identifiers: {row.pair_id}")
        left_id, right_id = row.left.offer_id, row.right.offer_id
        key = (left_id, right_id) if left_id <= right_id else (right_id, left_id)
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
        if row.offer.product_entity_id is None:
            errors.append(f"missing product entity ID for offer_id={row.offer.offer_id}")
        elif row.label != row.offer.product_entity_id:
            errors.append(
                f"multiclass label disagrees with entity ID for offer_id={row.offer.offer_id}"
            )
        if not isinstance(row.unseen, bool):
            errors.append(f"invalid unseen flag for offer_id={row.offer.offer_id}")
    errors.extend(validate_offer_consistency(rows))
    return errors


def validate_split_overlap(
    train: Sequence[PairwiseExample] | Sequence[MulticlassExample],
    other: Sequence[PairwiseExample] | Sequence[MulticlassExample],
    other_name: str,
    train_name: str = "train",
) -> list[str]:
    """Check offer/pair disjointness while reporting the real split names.

    Repeated offer IDs, pair IDs and unordered pairs are leakage checks. Entity
    membership is validated separately according to the approved evaluation mode.
    """

    errors: list[str] = []
    train_ids = {offer.offer_id for offer in _offers(train)}
    other_ids = {offer.offer_id for offer in _offers(other)}
    overlap = train_ids & other_ids
    if overlap:
        errors.append(f"{train_name}/{other_name} offer overlap: {sorted(overlap)[:5]}")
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
            errors.append(f"{train_name}/{other_name} pair_id overlap: {sorted(shared)[:5]}")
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
            errors.append(
                f"{train_name}/{other_name} pair overlap: "
                f"{list(train_keys & other_keys)[:5]}"
            )
    return errors


def validate_evaluation_config(
    train: Sequence[PairwiseExample] | Sequence[MulticlassExample],
    test: Sequence[PairwiseExample] | Sequence[MulticlassExample],
    evaluation: str,
    validation: Sequence[PairwiseExample] | Sequence[MulticlassExample] | None = None,
) -> list[str]:
    """Validate test entity membership against the full development split.

    Validation is optional for backward compatibility. Full split validation passes
    both training and validation records because WDC defines unseen entities relative
    to the development data, not training rows alone.
    """

    if evaluation not in {"seen", "half-seen", "unseen"}:
        return [f"unknown evaluation configuration: {evaluation}"]
    if (
        train
        and test
        and isinstance(train[0], PairwiseExample)
        and isinstance(test[0], PairwiseExample)
        and evaluation != "unseen"
    ):
        return [
            "WDC Products pairwise resolution requires evaluation='unseen'; "
            "seen and half-seen are not permitted"
        ]
    development_offers = _offers(train)
    if validation is not None:
        development_offers.extend(_offers(validation))
    train_entities = {offer.product_entity_id for offer in development_offers}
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
    for row in multiclass_rows:
        entity_id = row.offer.product_entity_id
        if entity_id is None:
            return [f"test offer has no product entity ID: {row.offer.offer_id}"]
        expected_unseen = entity_id not in train_entities
        if row.unseen != expected_unseen:
            return [
                f"unseen metadata disagrees with development membership for "
                f"offer_id={row.offer.offer_id}"
            ]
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
    partitions = (
        ("train", train),
        ("validation", validation),
        ("test", test),
    )
    reference_rows = next((rows for _, rows in partitions if rows), [])
    reference_config = reference_rows[0].metadata.config if reference_rows else None
    reference_pairwise = isinstance(reference_rows[0], PairwiseExample) if reference_rows else None
    expected_task = "pairwise" if reference_pairwise else "multiclass" if reference_rows else None
    if reference_pairwise and evaluation != "unseen":
        errors.append(
            "WDC Products pairwise resolution requires evaluation='unseen'; "
            "seen and half-seen are not permitted"
        )
    for expected_split, rows in partitions:
        if not rows:
            errors.append(f"{expected_split} split is empty")
            continue
        for row in rows:
            if reference_pairwise is not None and (
                isinstance(row, PairwiseExample) != reference_pairwise
            ):
                errors.append(f"{expected_split} split mixes pairwise and multiclass records")
            if reference_config is not None and row.metadata.config != reference_config:
                errors.append(f"{expected_split} split uses a different benchmark configuration")
            if expected_task is not None and row.metadata.config.task != expected_task:
                errors.append(
                    f"{expected_split} row configuration task is {row.metadata.config.task}, "
                    f"expected {expected_task}"
                )
            if (
                not isinstance(row.metadata.source_file, str)
                or not row.metadata.source_file.strip()
            ):
                errors.append(f"{expected_split} row has an empty source file")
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
    errors.extend(validate_split_overlap(validation, test, "test", train_name="validation"))
    errors.extend(validate_evaluation_config(train, test, evaluation, validation))
    return errors


def raise_for_errors(errors: Sequence[str]) -> None:
    """Raise one actionable exception when validation errors exist."""

    if errors:
        raise ValueError("Dataset validation failed:\n- " + "\n- ".join(errors))
