"""Research methods for contrastive matching, mining, distillation and compression.

All sampling labels come from the supplied training partition. Structured category and
attribute fields are optional metadata used only to select already-labelled negatives;
they are never added to the model's predictive text representation.
"""
# ruff: noqa: I001
from __future__ import annotations

import math
import re
import statistics
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from product_resolution.models.common import offer_identity_text, pair_identity_text
from product_resolution.schema import Offer, PairwiseExample


_CATEGORY_KEYS = ("category", "category_name", "category_path", "product_type")
_ATTRIBUTE_KEYS = ("attributes", "specifications", "features", "product_attributes")
_CATEGORY_TERMS: dict[str, tuple[str, ...]] = {
    "smartphone": ("smartphone", "mobile phone", "iphone", "galaxy", "pixel phone"),
    "computer": ("laptop", "notebook", "desktop computer", "chromebook", "macbook"),
    "computer_component": ("graphics card", "video card", "ssd", "solid state drive", "ram"),
    "audio": ("headphone", "earphone", "earbud", "speaker", "soundbar", "headset"),
    "camera": ("camera", "camcorder", "camera lens", "dslr"),
    "watch": ("watch", "chronograph", "smartwatch"),
    "printer": ("printer", "toner cartridge", "ink cartridge"),
    "furniture": ("chair", "sofa", "couch", "desk", "table", "cabinet"),
    "apparel": ("shirt", "jacket", "dress", "trouser", "jeans", "sweater"),
    "footwear": ("shoe", "sneaker", "boot", "sandal"),
    "tool": ("wrench", "drill", "saw", "screwdriver", "hand tool"),
    "vehicle_part": ("brake pad", "car part", "vehicle part", "oil filter"),
}
_VALUE_PATTERN = re.compile(
    r"(?<![a-z0-9])(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>mah|tb|gb|mb|khz|hz|"
    r"watts?|w|volts?|v|mm|cm|inch(?:es)?|in|ft|kg|g|oz)\b",
    flags=re.IGNORECASE,
)
_COLOR_PATTERN = re.compile(
    r"\b(black|white|silver|gold|red|blue|green|pink|purple|gray|grey|brown|orange|yellow)\b",
    flags=re.IGNORECASE,
)
_MATERIAL_PATTERN = re.compile(
    r"\b(stainless steel|carbon fiber|aluminium|aluminum|leather|cotton|wool|"
    r"plastic|ceramic|titanium)\b",
    flags=re.IGNORECASE,
)
_MODEL_PATTERN = re.compile(
    r"\b(?:[a-z]{1,5}[-_]?\d{2,}[a-z0-9._-]*|\d{2,}[a-z]{1,5}[a-z0-9._-]*)\b",
    flags=re.IGNORECASE,
)


def _identity_text(offer: Offer) -> str:
    return " ".join(
        value for value in (offer.brand, offer.title, offer.description) if value
    ).casefold()


def _normalise(value: Any) -> str | None:
    if value is None:
        return None
    text = " ".join(str(value).casefold().split())
    return text or None


def _category(offer: Offer) -> str | None:
    for key in _CATEGORY_KEYS:
        value = _normalise(offer.source_fields.get(key))
        if value is not None:
            return value
    text = _identity_text(offer)
    matches = [
        (len(term), category)
        for category, terms in _CATEGORY_TERMS.items()
        for term in terms
        if term in text
    ]
    return max(matches)[1] if matches else None


def _attributes(offer: Offer) -> frozenset[str]:
    values: set[str] = set()
    for key in _ATTRIBUTE_KEYS:
        raw = offer.source_fields.get(key)
        if isinstance(raw, Mapping):
            for name, value in raw.items():
                name_text, value_text = _normalise(name), _normalise(value)
                if name_text and value_text:
                    values.add(f"{name_text}={value_text}")
        elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            values.update(text for item in raw if (text := _normalise(item)) is not None)
    if values:
        return frozenset(values)

    # Fallback to deterministic, selection-only attribute extraction from identity text.
    text = _identity_text(offer)
    for match in _VALUE_PATTERN.finditer(text):
        value = match.group("value").replace(".", "")
        unit = match.group("unit").casefold()
        values.add(f"measurement={value}{unit}")
    values.update(
        f"color={match.casefold()}" for match in _COLOR_PATTERN.findall(text)
    )
    values.update(
        f"material={match.casefold()}" for match in _MATERIAL_PATTERN.findall(text)
    )
    values.update(
        f"model={match.casefold()}" for match in _MODEL_PATTERN.findall(text)
    )
    return frozenset(values)


def attribute_overlap(left: Offer, right: Offer) -> float:
    """Jaccard overlap of explicitly supplied structured attributes."""
    left_values, right_values = _attributes(left), _attributes(right)
    if not left_values or not right_values:
        return 0.0
    return len(left_values & right_values) / len(left_values | right_values)


def mine_category_aware_hard_negatives(
    examples: Sequence[PairwiseExample],
    *,
    min_attribute_overlap: float = 0.1,
) -> list[int]:
    """Return indices of labelled negatives sharing category and attributes.

    The function never manufactures labels: an item is eligible only when the
    source pair is labelled negative. It returns no candidates when category or
    structured-attribute metadata is absent.
    """
    if not 0.0 <= min_attribute_overlap <= 1.0:
        raise ValueError("min_attribute_overlap must be between 0 and 1.")
    ranked: list[tuple[float, int]] = []
    for index, row in enumerate(examples):
        if row.label != 0:
            continue
        left_category, right_category = _category(row.left), _category(row.right)
        if left_category is None or left_category != right_category:
            continue
        overlap = attribute_overlap(row.left, row.right)
        if overlap >= min_attribute_overlap and overlap > 0.0:
            ranked.append((overlap, index))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [index for _, index in ranked]


def sample_training_indices(
    examples: Sequence[PairwiseExample],
    batch_size: int,
    *,
    seed: int,
    hard_negative_fraction: float = 0.25,
    min_attribute_overlap: float = 0.1,
) -> list[int]:
    """Sample a batch with a positive pair and a configurable hard-negative share."""
    import random

    if batch_size < 2 or batch_size > len(examples):
        raise ValueError("batch_size must be between 2 and the number of examples.")
    if not 0.0 <= hard_negative_fraction <= 1.0:
        raise ValueError("hard_negative_fraction must be between 0 and 1.")
    rng = random.Random(seed)
    positives = [i for i, row in enumerate(examples) if row.label == 1]
    negatives = [i for i, row in enumerate(examples) if row.label == 0]
    if not positives or not negatives:
        raise ValueError("Training sampling requires positive and negative labelled pairs.")

    mined = mine_category_aware_hard_negatives(
        examples, min_attribute_overlap=min_attribute_overlap
    )
    source_hard = [i for i in negatives if examples[i].is_hard_negative]
    hard_pool = list(dict.fromkeys([*mined, *source_hard]))
    hard_count = min(round((batch_size - 2) * hard_negative_fraction), batch_size - 2)
    selected: list[int] = [rng.choice(positives), rng.choice(negatives)]
    available_hard = [i for i in hard_pool if i not in selected]
    hard_take = min(hard_count, len(available_hard))
    selected.extend(rng.sample(available_hard, hard_take) if hard_take else [])
    remaining_pool = [i for i in range(len(examples)) if i not in selected]
    selected.extend(rng.sample(remaining_pool, batch_size - len(selected)))
    rng.shuffle(selected)
    return selected


def contrastive_batch(
    examples: Sequence[PairwiseExample],
) -> tuple[list[Offer], list[tuple[int, int]], list[tuple[int, int]]]:
    """Deduplicate offers and build supervised groups from training entity labels.

    Product entity IDs are used only as training supervision. They are never passed
    to the encoder or rendered into model text.
    """
    offers: list[Offer] = []
    indices: dict[str, int] = {}
    signatures: dict[str, str] = {}
    entity_by_offer: dict[str, str] = {}

    for row in examples:
        pair_indices: list[int] = []
        for offer in (row.left, row.right):
            signature = offer_identity_text(offer)
            if offer.product_entity_id is None or not str(offer.product_entity_id).strip():
                raise ValueError("Contrastive training requires product entity labels.")
            entity_id = str(offer.product_entity_id)
            previous = signatures.get(offer.offer_id)
            if previous is not None and previous != signature:
                raise ValueError(
                    f"Offer ID {offer.offer_id!r} has conflicting identity text in one batch."
                )
            previous_entity = entity_by_offer.get(offer.offer_id)
            if previous_entity is not None and previous_entity != entity_id:
                raise ValueError(
                    f"Offer ID {offer.offer_id!r} has conflicting product entity labels."
                )
            if offer.offer_id not in indices:
                indices[offer.offer_id] = len(offers)
                signatures[offer.offer_id] = signature
                entity_by_offer[offer.offer_id] = entity_id
                offers.append(offer)
            pair_indices.append(indices[offer.offer_id])
        if pair_indices[0] == pair_indices[1]:
            raise ValueError("A pairwise example cannot compare an offer with itself.")
        expected_label = int(
            str(row.left.product_entity_id) == str(row.right.product_entity_id)
        )
        if expected_label != row.label:
            raise ValueError(
                f"Pair {row.pair_id!r} label conflicts with product entity IDs."
            )

    positive: list[tuple[int, int]] = []
    negative: list[tuple[int, int]] = []
    for left in range(len(offers)):
        for right in range(left + 1, len(offers)):
            edge = (left, right)
            if entity_by_offer[offers[left].offer_id] == entity_by_offer[offers[right].offer_id]:
                positive.append(edge)
            else:
                negative.append(edge)

    if not offers or not positive or not negative:
        raise ValueError(
            "A contrastive batch must contain at least one positive and one negative entity pair."
        )
    return offers, positive, negative


def supervised_contrastive_loss(
    embeddings: Tensor,
    positive_edges: Sequence[tuple[int, int]],
    negative_edges: Sequence[tuple[int, int]],
    *,
    temperature: float = 0.07,
) -> Tensor:
    """Supervised contrastive loss over known pair labels, excluding unknown pairs.

    Positive edges are transitively grouped. Only explicit labelled-negative
    edges enter the denominator; unrelated offer pairs are not assumed negative.
    Contradictory positive/negative constraints fail closed.
    """
    if embeddings.ndim != 2 or embeddings.shape[0] < 2:
        raise ValueError("embeddings must have shape (n_offers, embedding_dim), n_offers >= 2.")
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError("temperature must be finite and positive.")
    count = embeddings.shape[0]
    parent = list(range(count))

    def find(value: int) -> int:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def validate_edge(edge: tuple[int, int]) -> tuple[int, int]:
        left, right = edge
        if left == right or not (0 <= left < count and 0 <= right < count):
            raise ValueError(f"invalid contrastive edge: {edge}")
        return left, right

    for raw_edge in positive_edges:
        left, right = validate_edge(raw_edge)
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    groups = [find(index) for index in range(count)]
    positives: list[set[int]] = [set() for _ in range(count)]
    negatives: list[set[int]] = [set() for _ in range(count)]
    for anchor in range(count):
        positives[anchor] = {
            candidate for candidate in range(count)
            if candidate != anchor and groups[candidate] == groups[anchor]
        }
    for raw_edge in negative_edges:
        left, right = validate_edge(raw_edge)
        if groups[left] == groups[right]:
            raise ValueError("A labelled-negative edge conflicts with positive connectivity.")
        negatives[left].add(right)
        negatives[right].add(left)

    normalized = F.normalize(embeddings, p=2, dim=1)
    logits = normalized @ normalized.T / temperature
    losses: list[Tensor] = []
    for anchor in range(count):
        positive_ids = positives[anchor]
        if not positive_ids:
            continue
        denominator_ids = sorted(positive_ids | negatives[anchor])
        denominator = torch.logsumexp(logits[anchor, denominator_ids], dim=0)
        positive_logsum = torch.logsumexp(logits[anchor, sorted(positive_ids)], dim=0)
        losses.append(denominator - positive_logsum)
    if not losses:
        return embeddings.sum() * 0.0
    return torch.stack(losses).mean()


def distillation_loss(
    student_logits: Tensor,
    teacher_logits: Tensor,
    labels: Tensor,
    *,
    temperature: float = 2.0,
    hard_label_weight: float = 0.25,
) -> Tensor:
    """Blend soft teacher imitation with source-label supervision."""
    if student_logits.shape != teacher_logits.shape or student_logits.shape != labels.shape:
        raise ValueError("student_logits, teacher_logits and labels must have matching shapes.")
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError("temperature must be finite and positive.")
    if not 0.0 <= hard_label_weight <= 1.0:
        raise ValueError("hard_label_weight must be between 0 and 1.")
    soft_targets = torch.sigmoid(teacher_logits.detach() / temperature)
    soft_loss = F.binary_cross_entropy_with_logits(
        student_logits / temperature, soft_targets
    ) * (temperature**2)
    hard_loss = F.binary_cross_entropy_with_logits(student_logits, labels)
    return (1.0 - hard_label_weight) * soft_loss + hard_label_weight * hard_loss


def estimate_attention_head_importance(
    scorer: Any,
    examples: Sequence[PairwiseExample],
    *,
    batch_size: int = 8,
) -> Tensor:
    """Estimate head importance with first-order Taylor scores on labelled train pairs.

    For each attention head, the score is the mean absolute product of its attention
    weights and loss gradient. Use training examples for importance estimation; use
    validation data to choose the pruning fraction and test data only for final audit.
    """
    if not examples or batch_size < 1:
        raise ValueError("examples must be non-empty and batch_size must be positive.")
    backbone = getattr(scorer, "backbone", None)
    if backbone is None or not callable(getattr(scorer, "score_pair_tensors", None)):
        raise TypeError("scorer must be a TransformerPairwiseScorer-compatible model.")
    totals: Tensor | None = None
    batches = 0
    scorer.cpu().eval()
    for start in range(0, len(examples), batch_size):
        batch = list(examples[start : start + batch_size])
        left_texts, right_texts = [], []
        for row in batch:
            left, right = pair_identity_text(row.left, row.right)
            left_texts.append(left)
            right_texts.append(right)
        tokens = scorer._tokenize(left_texts, right_texts)
        scorer.zero_grad(set_to_none=True)
        outputs = backbone(**tokens, output_attentions=True)
        attentions = getattr(outputs, "attentions", None)
        if not attentions:
            raise RuntimeError(
                "The backbone did not return attention tensors; use an eager-attention model."
            )
        for attention in attentions:
            if not isinstance(attention, Tensor) or not attention.requires_grad:
                raise RuntimeError("Attention tensors must support gradient-based importance.")
            attention.retain_grad()
        hidden = scorer.last_hidden_state(outputs)
        pooled = scorer.masked_mean_pool(hidden, tokens["attention_mask"])
        logits = scorer.classifier(pooled).squeeze(-1)
        labels = torch.tensor([row.label for row in batch], dtype=torch.float32)
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        loss.backward()
        layer_scores: list[Tensor] = []
        for attention in attentions:
            gradient = attention.grad
            if gradient is None:
                raise RuntimeError("Could not obtain gradients for an attention head.")
            layer_scores.append((attention.detach() * gradient.detach()).abs().sum(dim=(0, 2, 3)))
        scores = torch.stack(layer_scores)
        totals = scores if totals is None else totals + scores
        batches += 1
    if totals is None:
        raise RuntimeError("No attention-head importance scores were produced.")
    return totals / batches


def select_attention_heads_to_prune(
    importance: Tensor,
    *,
    prune_fraction: float = 0.25,
) -> dict[int, list[int]]:
    """Select the lowest-scoring heads per layer from a supplied importance matrix."""
    if importance.ndim != 2 or importance.shape[0] < 1 or importance.shape[1] < 2:
        raise ValueError("importance must have shape (layers, heads) with at least two heads.")
    if not torch.isfinite(importance).all():
        raise ValueError("importance scores must be finite.")
    if not 0.0 < prune_fraction < 1.0:
        raise ValueError("prune_fraction must be strictly between 0 and 1.")
    layer_count, head_count = importance.shape
    prune_count = min(head_count - 1, max(1, int(round(head_count * prune_fraction))))
    plan: dict[int, list[int]] = {}
    for layer in range(layer_count):
        values = importance[layer].detach().cpu().tolist()
        plan[layer] = sorted(range(head_count), key=lambda head: (values[head], head))[:prune_count]
    return plan


def apply_structured_attention_pruning(
    model: nn.Module,
    importance: Tensor,
    *,
    prune_fraction: float = 0.25,
) -> dict[int, list[int]]:
    """Physically remove selected attention heads through the Transformers prune API."""
    backbone = getattr(model, "backbone", model)
    plan = select_attention_heads_to_prune(importance, prune_fraction=prune_fraction)
    config = getattr(backbone, "config", None)
    layer_count = getattr(config, "num_hidden_layers", getattr(config, "n_layers", None))
    head_count = getattr(config, "num_attention_heads", getattr(config, "n_heads", None))
    if layer_count != importance.shape[0] or head_count != importance.shape[1]:
        raise ValueError("Importance dimensions do not match the model's attention configuration.")
    prune = getattr(backbone, "prune_heads", None)
    if not callable(prune):
        raise TypeError("The backbone does not expose the Transformers prune_heads API.")
    prune(plan)
    return plan


def quantize_dynamic_int8(module: nn.Module) -> nn.Module:
    """Create a CPU dynamic-INT8 copy of Linear layers for inference benchmarking."""
    module = module.cpu().eval()
    quantize = getattr(torch.ao.quantization, "quantize_dynamic", None)
    if not callable(quantize):
        raise RuntimeError("This PyTorch build does not provide dynamic quantization.")
    return quantize(module, {nn.Linear}, dtype=torch.qint8)


def parameter_count(module: nn.Module) -> int:
    """Count currently materialized floating-point parameters."""
    return sum(parameter.numel() for parameter in module.parameters())


def serialized_state_bytes(module: nn.Module) -> int:
    """Return the actual serialized state-dictionary size, including quantized tensors."""
    import io

    buffer = io.BytesIO()
    torch.save(module.state_dict(), buffer)
    return buffer.tell()


def benchmark_pair_scorer(
    scorer: Any,
    pairs: Sequence[tuple[Any, Any]],
    *,
    warmup: int = 2,
    repetitions: int = 10,
) -> dict[str, float | int]:
    """Measure CPU pair-scoring latency with warmup and robust percentile summaries."""
    if not pairs:
        raise ValueError("pairs must not be empty.")
    if warmup < 0 or repetitions < 1:
        raise ValueError("warmup must be non-negative and repetitions must be positive.")
    scorer.cpu().eval()
    for _ in range(warmup):
        scorer.score_pairs(pairs)
    timings: list[float] = []
    for _ in range(repetitions):
        started = time.perf_counter()
        scores = scorer.score_pairs(pairs)
        elapsed = time.perf_counter() - started
        if len(scores) != len(pairs) or not np.isfinite(np.asarray(scores, dtype=float)).all():
            raise ValueError("Scorer returned invalid outputs during benchmarking.")
        timings.append(elapsed * 1000.0)
    mean_ms = statistics.mean(timings)
    return {
        "pairs": len(pairs),
        "repetitions": repetitions,
        "mean_batch_latency_ms": mean_ms,
        "p50_batch_latency_ms": float(np.quantile(timings, 0.50)),
        "p95_batch_latency_ms": float(np.quantile(timings, 0.95)),
        "mean_pair_latency_ms": mean_ms / len(pairs),
        "throughput_pairs_per_second": len(pairs) / (mean_ms / 1000.0),
        "serialized_state_bytes": serialized_state_bytes(scorer),
        "parameter_count": parameter_count(scorer),
    }
