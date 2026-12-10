"""Reproducible supervised training for the bi-encoder and pairwise Transformer."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from product_resolution.models.base import TransformerModule
from product_resolution.models.bi_encoder import TransformerBiEncoder
from product_resolution.models.common import TransformerModelConfig
from product_resolution.models.pairwise_scorer import OfferPair, TransformerPairwiseScorer
from product_resolution.retrieval.common import identity_features
from product_resolution.schema import PairwiseExample
from product_resolution.validation import (
    raise_for_errors,
    validate_pairwise,
    validate_split_overlap,
)


@dataclass(frozen=True)
class TrainingConfig:
    """Optimization and early-stopping settings."""

    epochs: int = 3
    batch_size: int = 16
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    patience: int = 2
    seed: int = 42
    gradient_clip: float = 1.0
    class_weight_cap: float = 10.0

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch_size < 1 or self.patience < 1:
            raise ValueError("epochs, batch_size, and patience must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning_rate must be positive and weight_decay non-negative")
        if self.gradient_clip <= 0 or self.class_weight_cap < 1:
            raise ValueError("gradient_clip must be positive and class_weight_cap at least one")


def set_training_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def _validate_training_data(
    train: list[PairwiseExample],
    validation: list[PairwiseExample],
) -> None:
    if not train or not validation:
        raise ValueError("Both official train and validation partitions must be non-empty")
    config = train[0].metadata.config
    if config.task != "pairwise" or config.evaluation != "unseen":
        raise ValueError("WDC Products Transformer training requires evaluation='unseen'.")
    for expected_split, rows in (("train", train), ("validation", validation)):
        for row in rows:
            if row.metadata.config != config:
                raise ValueError(f"{expected_split} row has a different benchmark configuration")
            if row.metadata.split != expected_split:
                raise ValueError(
                    f"{expected_split} input contains metadata split={row.metadata.split!r}"
                )
    errors = validate_pairwise(train)
    errors.extend(validate_pairwise(validation))
    errors.extend(validate_split_overlap(train, validation, "validation"))
    raise_for_errors(errors)
    if {row.label for row in train} != {0, 1}:
        raise ValueError("Training partition must contain both binary classes")
    if {row.label for row in validation} != {0, 1}:
        raise ValueError("Validation partition must contain both binary classes")


def _positive_class_weight(
    examples: list[PairwiseExample],
    device: torch.device,
    maximum: float,
) -> Tensor:
    labels = np.asarray([row.label for row in examples], dtype=np.int64)
    positives = int(np.sum(labels == 1))
    negatives = int(np.sum(labels == 0))
    ratio = max(positives, negatives) / max(min(positives, negatives), 1)
    # BCEWithLogitsLoss(pos_weight=...) is for under-represented positives only.
    weight = negatives / positives if positives < negatives and ratio >= 1.5 else 1.0
    return torch.tensor(min(max(weight, 1.0), maximum), dtype=torch.float32, device=device)


def _bi_encoder_logits(
    model: nn.Module,
    examples: list[PairwiseExample],
    temperature: float,
) -> Tensor:
    if not isinstance(model, TransformerBiEncoder):
        raise TypeError("Bi-encoder training requires TransformerBiEncoder")
    offers = [row.left for row in examples] + [row.right for row in examples]
    vectors = model.encode_offer_tensors(offers)
    count = len(examples)
    left = vectors[:count]
    right = vectors[count:]
    return F.cosine_similarity(left, right, dim=1) / temperature


def _pairwise_logits(
    model: nn.Module,
    examples: list[PairwiseExample],
    temperature: float,
) -> Tensor:
    del temperature
    if not isinstance(model, TransformerPairwiseScorer):
        raise TypeError("Pairwise training requires TransformerPairwiseScorer")
    pairs: list[OfferPair] = [
        (identity_features(row.left), identity_features(row.right)) for row in examples
    ]
    return model.score_pair_tensors(pairs)


def _metrics(labels: np.ndarray, logits: np.ndarray) -> dict[str, float]:
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float64), -60, 60)))
    predictions = (logits >= 0).astype(np.int64)
    y_true = labels.astype(np.int64)
    true_positive = int(np.sum((y_true == 1) & (predictions == 1)))
    false_positive = int(np.sum((y_true == 0) & (predictions == 1)))
    false_negative = int(np.sum((y_true == 1) & (predictions == 0)))
    true_negative = int(np.sum((y_true == 0) & (predictions == 0)))
    precision = (
        true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    )
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    order = np.argsort(-probabilities, kind="stable")
    sorted_scores = probabilities[order]
    sorted_labels = y_true[order]
    total_positives = int(np.sum(y_true == 1))
    average_precision = 0.0
    cumulative_true = 0
    start = 0
    while start < len(sorted_labels):
        end = start + 1
        while end < len(sorted_labels) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        group_positives = int(np.sum(sorted_labels[start:end] == 1))
        cumulative_true += group_positives
        average_precision += (
            (group_positives / total_positives) * (cumulative_true / end)
            if total_positives
            else 0.0
        )
        start = end
    return {
        "accuracy": float((true_positive + true_negative) / max(len(y_true), 1)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "pr_auc": average_precision,
        "roc_auc": _roc_auc(y_true, probabilities),
    }


def _roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    positives = int(np.sum(labels == 1))
    negatives = int(np.sum(labels == 0))
    if positives == 0 or negatives == 0:
        return 0.0
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    rank_sum = 0.0
    start = 0
    while start < len(sorted_scores):
        end = start + 1
        while end < len(sorted_scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        average_rank = ((start + 1) + end) / 2.0
        rank_sum += average_rank * int(np.sum(sorted_labels[start:end] == 1))
        start = end
    return float((rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives))


def _batches(
    examples: list[PairwiseExample],
    batch_size: int,
    seed: int,
    shuffle: bool,
) -> list[list[PairwiseExample]]:
    indexes = list(range(len(examples)))
    if shuffle:
        random.Random(seed).shuffle(indexes)
    return [
        [examples[index] for index in indexes[start : start + batch_size]]
        for start in range(0, len(indexes), batch_size)
    ]


def _evaluate(
    model: nn.Module,
    examples: list[PairwiseExample],
    logits_fn: Callable[[nn.Module, list[PairwiseExample], float], Tensor],
    temperature: float,
    batch_size: int,
    pos_weight: Tensor,
) -> tuple[float, dict[str, float]]:
    was_training = model.training
    model.eval()
    all_logits: list[np.ndarray] = []
    weighted_loss = 0.0
    try:
        with torch.inference_mode():
            for batch in _batches(examples, batch_size, seed=0, shuffle=False):
                logits = logits_fn(model, batch, temperature)
                labels = torch.tensor(
                    [row.label for row in batch],
                    dtype=torch.float32,
                    device=logits.device,
                )
                loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)
                weighted_loss += float(loss.item()) * len(batch)
                all_logits.append(logits.detach().cpu().numpy())
    finally:
        model.train(was_training)
    values = np.concatenate(all_logits)
    labels_array = np.asarray([row.label for row in examples], dtype=np.int64)
    return weighted_loss / len(examples), _metrics(labels_array, values)


def _save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _provenance(
    train: list[PairwiseExample],
    validation: list[PairwiseExample],
) -> dict[str, Any]:
    def split_details(rows: list[PairwiseExample]) -> dict[str, Any]:
        metadata = rows[0].metadata
        return {
            "split": metadata.split,
            "source_files": sorted({row.metadata.source_file for row in rows}),
            "source_sha256": sorted(
                {row.metadata.source_sha256 for row in rows if row.metadata.source_sha256}
            ),
            "pair_count": len(rows),
            "positive_count": sum(row.label == 1 for row in rows),
            "negative_count": sum(row.label == 0 for row in rows),
        }

    config = train[0].metadata.config
    return {
        "benchmark_config": {
            "task": config.task,
            "corner_case_percent": config.corner_case_percent,
            "development_size": config.development_size,
            "evaluation": config.evaluation,
        },
        "train": split_details(train),
        "validation": split_details(validation),
        "test_loaded": False,
        "feature_profile": "identity",
    }


def _train_one(
    model: TransformerModule,
    model_name: str,
    train: list[PairwiseExample],
    validation: list[PairwiseExample],
    output_dir: Path,
    transformer_config: TransformerModelConfig,
    training_config: TrainingConfig,
    logits_fn: Callable[[nn.Module, list[PairwiseExample], float], Tensor],
    temperature: float,
    dataset_provenance: dict[str, Any],
) -> dict[str, Any]:
    set_training_seed(training_config.seed)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    model.to(device)
    pos_weight = _positive_class_weight(train, device, training_config.class_weight_cap)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )
    history: list[dict[str, Any]] = []
    best_score = float("-inf")
    best_epoch = 0
    best_state: dict[str, Tensor] | None = None
    epochs_without_improvement = 0
    started = time.perf_counter()

    for epoch in range(1, training_config.epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        for batch in _batches(
            train,
            training_config.batch_size,
            seed=training_config.seed + epoch,
            shuffle=True,
        ):
            optimizer.zero_grad(set_to_none=True)
            logits = logits_fn(model, batch, temperature)
            labels = torch.tensor(
                [row.label for row in batch],
                dtype=torch.float32,
                device=logits.device,
            )
            loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)
            loss.backward()  # type: ignore[no-untyped-call]  # torch is untyped at this method
            nn.utils.clip_grad_norm_(model.parameters(), training_config.gradient_clip)
            optimizer.step()
            total_loss += float(loss.item()) * len(batch)
            seen += len(batch)

        validation_loss, validation_metrics = _evaluate(
            model,
            validation,
            logits_fn,
            temperature,
            training_config.batch_size,
            pos_weight,
        )
        epoch_record = {
            "epoch": epoch,
            "train_loss": total_loss / max(seen, 1),
            "validation_loss": validation_loss,
            "validation_metrics": validation_metrics,
        }
        history.append(epoch_record)
        selection_score = validation_metrics["pr_auc"]
        if selection_score > best_score + 1e-8:
            best_score = selection_score
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= training_config.patience:
            break

    if best_state is None:
        raise RuntimeError(f"{model_name} training did not produce a validation checkpoint")
    model.load_state_dict(best_state)
    model.to("cpu")
    runtime_seconds = time.perf_counter() - started
    model_dir = output_dir / model_name
    model.save_pretrained(model_dir)
    backbone_config = getattr(model.backbone, "config", None)
    resolved_revision = getattr(backbone_config, "_commit_hash", None)
    checkpoint_metadata = {
        "model_checkpoint": transformer_config.model_checkpoint,
        "requested_revision": transformer_config.revision,
        "resolved_revision": resolved_revision,
        "architecture_config_path": str(model_dir / "backbone_config"),
        "weights_path": str(model_dir / "model_state.pt"),
        "tokenizer_path": str(model_dir / "tokenizer"),
        "checkpoint_manifest_path": str(model_dir / "checkpoint_manifest.json"),
        "device": str(device),
    }
    _save_json(model_dir / "checkpoint_metadata.json", checkpoint_metadata)
    _save_json(model_dir / "training_config.json", asdict(training_config))
    _save_json(model_dir / "dataset_provenance.json", dataset_provenance)
    _save_json(
        model_dir / "training_history.json",
        {
            "selection_metric": "validation_pr_auc",
            "best_epoch": best_epoch,
            "best_validation_metrics": history[best_epoch - 1]["validation_metrics"],
            "runtime_seconds": runtime_seconds,
            "epochs_completed": len(history),
            "history": history,
            "class_pos_weight": float(pos_weight.detach().cpu().item()),
            "training_device": str(device),
            "deterministic_algorithms": True,
            "cudnn_deterministic": bool(
                torch.backends.cudnn.deterministic if hasattr(torch.backends, "cudnn") else False
            ),
        },
    )
    manifest_path = model.write_checkpoint_manifest(model_dir)
    manifest_sha256 = _sha256_file(manifest_path)
    return {
        "model": model_name,
        "checkpoint_identifier": transformer_config.model_checkpoint,
        "checkpoint_path": str(model_dir),
        "checkpoint_revision": resolved_revision,
        "checkpoint_manifest_sha256": manifest_sha256,
        "training_device": str(device),
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "runtime_seconds": runtime_seconds,
        "best_validation_metrics": history[best_epoch - 1]["validation_metrics"],
        "training_history_path": str(model_dir / "training_history.json"),
        "dataset_provenance_path": str(model_dir / "dataset_provenance.json"),
    }


def train_transformer_models(
    train: list[PairwiseExample],
    validation: list[PairwiseExample],
    output_dir: str | Path,
    transformer_config: TransformerModelConfig | None = None,
    training_config: TrainingConfig | None = None,
    bi_encoder: TransformerBiEncoder | None = None,
    pairwise_scorer: TransformerPairwiseScorer | None = None,
) -> dict[str, Any]:
    """Train both models on train pairs and select checkpoints on validation only.

    No test split is accepted by this API, making test-set model selection impossible
    through the training entry point.
    """
    _validate_training_data(train, validation)
    model_settings = transformer_config or TransformerModelConfig()
    train_settings = training_config or TrainingConfig()
    if model_settings.batch_size != train_settings.batch_size:
        model_settings = replace(model_settings, batch_size=train_settings.batch_size)
    set_training_seed(train_settings.seed)
    encoder = bi_encoder or TransformerBiEncoder.from_huggingface(model_settings)
    scorer = pairwise_scorer or TransformerPairwiseScorer.from_huggingface(model_settings)
    if encoder.model_config != model_settings or scorer.model_config != model_settings:
        raise ValueError("Injected model configurations must match transformer_config")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    provenance = _provenance(train, validation)
    result = {
        "benchmark_config": provenance["benchmark_config"],
        "model_checkpoint": model_settings.model_checkpoint,
        "training_config": asdict(train_settings),
        "dataset_provenance": provenance,
        "execution": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "seed": train_settings.seed,
            "deterministic_algorithms": True,
        },
        "models": {},
        "test_split_loaded": False,
        "limitations": [
            "Training and checkpoint selection use train and validation partitions only.",
            "No test partition is loaded or evaluated by this training API.",
            "Validation PR-AUC is the checkpoint-selection metric.",
        ],
    }
    result["models"]["bi_encoder"] = _train_one(
        encoder,
        "bi_encoder",
        train,
        validation,
        output,
        model_settings,
        train_settings,
        _bi_encoder_logits,
        model_settings.temperature,
        provenance,
    )
    result["models"]["pairwise_scorer"] = _train_one(
        scorer,
        "pairwise_scorer",
        train,
        validation,
        output,
        model_settings,
        train_settings,
        _pairwise_logits,
        model_settings.temperature,
        provenance,
    )
    summary_path = output / "training_run_summary.json"
    _save_json(summary_path, result)
    result["training_run_summary_sha256"] = _sha256_file(summary_path)
    _save_json(output / "reproducibility_report.json", result)
    return result


def train_pairwise_cross_encoder(
    train: list[PairwiseExample],
    validation: list[PairwiseExample],
    output_dir: str | Path,
    transformer_config: TransformerModelConfig,
    training_config: TrainingConfig,
    pairwise_scorer: TransformerPairwiseScorer | None = None,
) -> dict[str, Any]:
    """Fine-tune only the pairwise cross-encoder using train and validation.

    This reuses the same TransformerPairwiseScorer, optimizer, weighting,
    checkpoint-selection, and checkpoint-persistence implementation as the
    two-model training entry point, without constructing an unnecessary
    second bi-encoder for a cross-encoder comparison.
    """
    _validate_training_data(train, validation)
    model_settings = transformer_config
    train_settings = training_config
    if model_settings.batch_size != train_settings.batch_size:
        model_settings = replace(model_settings, batch_size=train_settings.batch_size)
    set_training_seed(train_settings.seed)
    scorer = pairwise_scorer or TransformerPairwiseScorer.from_huggingface(model_settings)
    if scorer.model_config != model_settings:
        raise ValueError("Injected pairwise scorer configuration must match transformer_config")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    provenance = _provenance(train, validation)
    result: dict[str, Any] = {
        "benchmark_config": provenance["benchmark_config"],
        "model_checkpoint": model_settings.model_checkpoint,
        "training_config": asdict(train_settings),
        "dataset_provenance": provenance,
        "execution": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "seed": train_settings.seed,
            "deterministic_algorithms": True,
        },
        "models": {},
        "test_split_loaded": False,
        "limitations": [
            "Only the pairwise cross-encoder is trained by this entry point.",
            "Training and checkpoint selection use train and validation partitions only.",
            "No test partition is accepted or loaded by this training API.",
            "Validation PR-AUC is the checkpoint-selection metric.",
        ],
    }
    result["models"]["pairwise_scorer"] = _train_one(
        scorer,
        "pairwise_scorer",
        train,
        validation,
        output,
        model_settings,
        train_settings,
        _pairwise_logits,
        model_settings.temperature,
        provenance,
    )
    summary_path = output / "training_run_summary.json"
    _save_json(summary_path, result)
    result["training_run_summary_sha256"] = _sha256_file(summary_path)
    _save_json(output / "reproducibility_report.json", result)
    return result
