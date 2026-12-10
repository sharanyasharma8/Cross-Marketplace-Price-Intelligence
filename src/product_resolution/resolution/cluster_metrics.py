"""Pairwise and B-cubed metrics for predicted product clusters."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any


def _counts(
    true_ids: Sequence[Any], predicted_ids: Sequence[Any]
) -> tuple[Counter[tuple[Any, Any]], Counter[Any], Counter[Any]]:
    if len(true_ids) != len(predicted_ids) or len(true_ids) == 0:
        raise ValueError("true_ids and predicted_ids must have equal non-zero length.")
    table = Counter(zip(true_ids, predicted_ids, strict=True))
    true_sizes = Counter(true_ids)
    predicted_sizes = Counter(predicted_ids)
    return table, true_sizes, predicted_sizes


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def clustering_metrics(
    true_ids: Sequence[Any],
    predicted_ids: Sequence[Any],
    max_examples: int = 20,
    offer_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    table, true_sizes, predicted_sizes = _counts(true_ids, predicted_ids)
    total = len(true_ids)
    b3_precision = sum(
        count / predicted_sizes[predicted] * count / total
        for (truth, predicted), count in table.items()
    )
    b3_recall = sum(
        count / true_sizes[truth] * count / total for (truth, predicted), count in table.items()
    )
    tp = sum(count * (count - 1) // 2 for count in table.values())
    predicted_pairs = sum(size * (size - 1) // 2 for size in predicted_sizes.values())
    true_pairs = sum(size * (size - 1) // 2 for size in true_sizes.values())
    fp = predicted_pairs - tp
    fn = true_pairs - tp
    pair_precision = tp / predicted_pairs if predicted_pairs else 0.0
    pair_recall = tp / true_pairs if true_pairs else 0.0
    purity = (
        sum(
            max(table[(truth, predicted)] for truth in true_sizes if (truth, predicted) in table)
            for predicted in predicted_sizes
        )
        / total
    )
    completeness = (
        sum(
            max(
                table[(truth, predicted)]
                for predicted in predicted_sizes
                if (truth, predicted) in table
            )
            for truth in true_sizes
        )
        / total
    )

    examples = cluster_error_examples(
        true_ids, predicted_ids, max_examples=max_examples, offer_ids=offer_ids
    )
    return {
        "offer_count": total,
        "true_entity_count": len(true_sizes),
        "predicted_cluster_count": len(predicted_sizes),
        "b_cubed_precision": float(b3_precision),
        "b_cubed_recall": float(b3_recall),
        "b_cubed_f1": float(_f1(b3_precision, b3_recall)),
        "pairwise_precision": float(pair_precision),
        "pairwise_recall": float(pair_recall),
        "pairwise_f1": float(_f1(pair_precision, pair_recall)),
        "cluster_purity": float(purity),
        "cluster_completeness": float(completeness),
        "true_positive_pairs": int(tp),
        "false_positive_pairs": int(fp),
        "false_negative_pairs": int(fn),
        "error_examples": examples,
    }


def cluster_error_examples(
    true_ids: Sequence[Any],
    predicted_ids: Sequence[Any],
    max_examples: int = 20,
    offer_ids: Sequence[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    if len(true_ids) != len(predicted_ids):
        raise ValueError("true_ids and predicted_ids must have equal lengths.")
    if max_examples < 1:
        raise ValueError("max_examples must be positive.")
    if offer_ids is not None and len(offer_ids) != len(true_ids):
        raise ValueError("offer_ids must have the same length as the cluster assignments.")

    def offer_key(index: int) -> str | int:
        return str(offer_ids[index]) if offer_ids is not None else index

    true_groups: dict[Any, list[int]] = defaultdict(list)
    predicted_groups: dict[Any, list[int]] = defaultdict(list)
    for index, (truth, predicted) in enumerate(zip(true_ids, predicted_ids, strict=True)):
        true_groups[truth].append(index)
        predicted_groups[predicted].append(index)

    wrong_merges = []
    for predicted, indices in predicted_groups.items():
        by_true: dict[Any, list[int]] = defaultdict(list)
        for index in indices:
            by_true[true_ids[index]].append(index)
        true_groups_in_prediction = list(by_true.values())
        for left_group_index in range(len(true_groups_in_prediction)):
            for right_group_index in range(left_group_index + 1, len(true_groups_in_prediction)):
                for left in true_groups_in_prediction[left_group_index]:
                    for right in true_groups_in_prediction[right_group_index]:
                        wrong_merges.append(
                            {
                                "left_index": left,
                                "right_index": right,
                                "left_offer_id": offer_key(left),
                                "right_offer_id": offer_key(right),
                                "predicted_cluster": str(predicted),
                                "true_left": str(true_ids[left]),
                                "true_right": str(true_ids[right]),
                            }
                        )
                        if len(wrong_merges) >= max_examples:
                            break
                    if len(wrong_merges) >= max_examples:
                        break
                if len(wrong_merges) >= max_examples:
                    break
            if len(wrong_merges) >= max_examples:
                break
        if len(wrong_merges) >= max_examples:
            break

    fragments = []
    for truth, indices in true_groups.items():
        by_predicted: dict[Any, list[int]] = defaultdict(list)
        for index in indices:
            by_predicted[predicted_ids[index]].append(index)
        predicted_groups_for_truth = list(by_predicted.values())
        for left_group_index in range(len(predicted_groups_for_truth)):
            for right_group_index in range(left_group_index + 1, len(predicted_groups_for_truth)):
                for left in predicted_groups_for_truth[left_group_index]:
                    for right in predicted_groups_for_truth[right_group_index]:
                        fragments.append(
                            {
                                "left_index": left,
                                "right_index": right,
                                "left_offer_id": offer_key(left),
                                "right_offer_id": offer_key(right),
                                "true_cluster": str(truth),
                                "predicted_left": str(predicted_ids[left]),
                                "predicted_right": str(predicted_ids[right]),
                            }
                        )
                        if len(fragments) >= max_examples:
                            break
                    if len(fragments) >= max_examples:
                        break
                if len(fragments) >= max_examples:
                    break
            if len(fragments) >= max_examples:
                break
        if len(fragments) >= max_examples:
            break
    return {"incorrect_merges": wrong_merges, "fragmented_entities": fragments}
