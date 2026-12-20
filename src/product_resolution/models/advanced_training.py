from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from product_resolution.models.advanced_methods import (
    contrastive_batch,
    distillation_loss,
    mine_category_aware_hard_negatives,
    sample_training_indices,
    supervised_contrastive_loss,
)
from product_resolution.models.bi_encoder import TransformerBiEncoder
from product_resolution.models.pairwise_scorer import TransformerPairwiseScorer
from product_resolution.models.training import (
    TrainingConfig,
    _metrics,
    _provenance,
    _save_json,
    _validate_training_data,
    set_training_seed,
)
from product_resolution.retrieval.common import identity_features
from product_resolution.schema import PairwiseExample


def _student_logits(
    encoder: TransformerBiEncoder,
    examples: list[PairwiseExample],
    batch_size: int,
) -> np.ndarray:
    values: list[np.ndarray] = []
    was_training = encoder.training
    encoder.eval()
    try:
        with torch.inference_mode():
            for start in range(0, len(examples), batch_size):
                batch = examples[start : start + batch_size]
                offers = [row.left for row in batch] + [row.right for row in batch]
                embeddings = encoder.encode_offer_tensors(offers)
                count = len(batch)
                logits = (
                    F.cosine_similarity(embeddings[:count], embeddings[count:], dim=1)
                    / encoder.model_config.temperature
                )
                values.append(logits.detach().cpu().numpy())
    finally:
        encoder.train(was_training)
    return np.concatenate(values)


def _persist_student(
    encoder: TransformerBiEncoder,
    output_dir: Path,
    training_config: TrainingConfig,
    train: list[PairwiseExample],
    validation: list[PairwiseExample],
    history: list[dict[str, Any]],
    *,
    objective: str,
    extra_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    model_dir = output_dir / "bi_encoder"
    model_dir.mkdir(parents=True, exist_ok=True)
    encoder.to("cpu")
    encoder.save_pretrained(model_dir)
    provenance = _provenance(train, validation)
    if extra_provenance:
        provenance.update(extra_provenance)
    best_epoch = max(
        history,
        key=lambda item: float(item["validation_metrics"]["pr_auc"]),
    )["epoch"]
    _save_json(model_dir / "training_config.json", asdict(training_config))
    _save_json(model_dir / "dataset_provenance.json", provenance)
    _save_json(
        model_dir / "training_history.json",
        {
            "objective": objective,
            "selection_metric": "validation_pr_auc",
            "best_epoch": best_epoch,
            "history": history,
            "test_split_loaded": False,
        },
    )
    manifest_path = encoder.write_checkpoint_manifest(model_dir)
    summary = {
        "objective": objective,
        "best_epoch": best_epoch,
        "best_validation_metrics": next(
            item["validation_metrics"] for item in history if item["epoch"] == best_epoch
        ),
        "dataset_provenance": provenance,
        "test_split_loaded": False,
        "checkpoint_manifest": str(manifest_path),
    }
    _save_json(output_dir / "training_run_summary.json", summary)
    return summary


def train_contrastive_bi_encoder(
    train: list[PairwiseExample],
    validation: list[PairwiseExample],
    encoder: TransformerBiEncoder,
    output_dir: str | Path,
    *,
    training_config: TrainingConfig | None = None,
    hard_negative_fraction: float = 0.25,
    min_attribute_overlap: float = 0.1,
) -> dict[str, Any]:
    """Train with supervised contrastive loss on labelled training pairs.

    Checkpoint selection uses validation PR-AUC. The API accepts no test partition.
    Structured metadata is used only to select already-labelled negatives; it is
    never added to the encoder's predictive text representation.
    """
    _validate_training_data(train, validation)
    config = training_config or TrainingConfig()
    if config.batch_size < 2:
        raise ValueError("Contrastive training requires batch_size >= 2.")
    if not 0.0 <= hard_negative_fraction <= 1.0:
        raise ValueError("hard_negative_fraction must be between 0 and 1.")
    if not 0.0 <= min_attribute_overlap <= 1.0:
        raise ValueError("min_attribute_overlap must be between 0 and 1.")
    set_training_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder.to(device)
    optimizer = torch.optim.AdamW(
        encoder.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    batches_per_epoch = max(1, math.ceil(len(train) / config.batch_size))
    attribute_hard_negative_indices = mine_category_aware_hard_negatives(
        train, min_attribute_overlap=min_attribute_overlap
    )
    attribute_hard_negative_set = set(attribute_hard_negative_indices)
    history: list[dict[str, Any]] = []
    best_score = float("-inf")
    best_state: dict[str, Tensor] | None = None
    best_epoch = 0
    stale_epochs = 0

    for epoch in range(1, config.epochs + 1):
        encoder.train()
        epoch_loss = 0.0
        mined_count = 0
        for step in range(batches_per_epoch):
            selected = sample_training_indices(
                train,
                min(config.batch_size, len(train)),
                seed=config.seed + epoch * 100_003 + step,
                hard_negative_fraction=hard_negative_fraction,
                min_attribute_overlap=min_attribute_overlap,
            )
            mined_count += sum(index in attribute_hard_negative_set for index in selected)
            batch = [train[index] for index in selected]
            offers, positive, negative = contrastive_batch(batch)
            embeddings = encoder.encode_offer_tensors(offers)
            loss = supervised_contrastive_loss(
                embeddings,
                positive,
                negative,
                temperature=encoder.model_config.temperature,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Contrastive training produced a non-finite loss.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), config.gradient_clip)
            optimizer.step()
            epoch_loss += float(loss.detach().cpu())

        validation_logits = _student_logits(encoder, validation, config.batch_size)
        validation_labels = np.asarray([row.label for row in validation], dtype=np.int64)
        metrics = _metrics(validation_labels, validation_logits)
        history.append(
            {
                "epoch": epoch,
                "mean_training_loss": epoch_loss / batches_per_epoch,
                "validation_metrics": metrics,
                "attribute_aware_hard_negative_samples": mined_count,
            }
        )
        if metrics["pr_auc"] > best_score + 1e-8:
            best_score = metrics["pr_auc"]
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone() for name, value in encoder.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= config.patience:
            break

    if best_state is None:
        raise RuntimeError("Contrastive training did not produce a validation-selected checkpoint.")
    encoder.load_state_dict(best_state, strict=True)
    summary = _persist_student(
        encoder,
        Path(output_dir),
        config,
        train,
        validation,
        history,
        objective="supervised_contrastive",
        extra_provenance={
            "category_aware_hard_negative_count": len(attribute_hard_negative_indices),
            "hard_negative_fraction": hard_negative_fraction,
            "min_attribute_overlap": min_attribute_overlap,
            "sampling_metadata_scope": "selection_only_not_model_input",
        },
    )
    summary["best_epoch"] = best_epoch
    return summary


def distill_bi_encoder_from_cross_encoder(
    train: list[PairwiseExample],
    validation: list[PairwiseExample],
    teacher: TransformerPairwiseScorer,
    student: TransformerBiEncoder,
    output_dir: str | Path,
    *,
    teacher_checkpoint_sha256: str,
    teacher_provenance: dict[str, Any],
    training_config: TrainingConfig | None = None,
    distillation_temperature: float = 2.0,
    hard_label_weight: float = 0.25,
    hard_negative_fraction: float = 0.25,
) -> dict[str, Any]:
    """Distil a frozen pairwise teacher into a compact dual-encoder student.

    Teacher provenance must identify the same train/validation source hashes and
    explicitly state that the test partition was not loaded. Student selection is
    based on validation PR-AUC; this API accepts no test data.
    """
    _validate_training_data(train, validation)
    if not 0.0 <= hard_negative_fraction <= 1.0:
        raise ValueError("hard_negative_fraction must be between 0 and 1.")
    if len(teacher_checkpoint_sha256) != 64 or any(
        char not in "0123456789abcdef" for char in teacher_checkpoint_sha256
    ):
        raise ValueError("teacher_checkpoint_sha256 must be a lowercase SHA-256 digest.")
    if teacher_provenance.get("test_loaded") is not False:
        raise ValueError("Teacher provenance must prove that test data were not loaded.")
    expected = _provenance(train, validation)
    for split in ("train", "validation"):
        if teacher_provenance.get(split) != expected[split]:
            raise ValueError(f"Teacher {split} provenance does not match this training run.")
    config = training_config or TrainingConfig()
    set_training_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher.to(device).eval()
    student.to(device)
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        student.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    batches_per_epoch = max(1, math.ceil(len(train) / config.batch_size))
    history: list[dict[str, Any]] = []
    best_score = float("-inf")
    best_state: dict[str, Tensor] | None = None
    best_epoch = 0
    stale_epochs = 0

    for epoch in range(1, config.epochs + 1):
        student.train()
        epoch_loss = 0.0
        for step in range(batches_per_epoch):
            selected = sample_training_indices(
                train,
                min(config.batch_size, len(train)),
                seed=config.seed + epoch * 100_003 + step,
                hard_negative_fraction=hard_negative_fraction,
            )
            batch = [train[index] for index in selected]
            pairs = [(identity_features(row.left), identity_features(row.right)) for row in batch]
            labels = torch.tensor([row.label for row in batch], dtype=torch.float32, device=device)
            with torch.inference_mode():
                teacher_logits = teacher.score_pair_tensors(pairs)
            offers = [row.left for row in batch] + [row.right for row in batch]
            vectors = student.encode_offer_tensors(offers)
            count = len(batch)
            student_logits = (
                F.cosine_similarity(vectors[:count], vectors[count:], dim=1)
                / student.model_config.temperature
            )
            loss = distillation_loss(
                student_logits,
                teacher_logits.detach(),
                labels,
                temperature=distillation_temperature,
                hard_label_weight=hard_label_weight,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Distillation produced a non-finite loss.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(student.parameters(), config.gradient_clip)
            optimizer.step()
            epoch_loss += float(loss.detach().cpu())

        validation_logits = _student_logits(student, validation, config.batch_size)
        validation_labels = np.asarray([row.label for row in validation], dtype=np.int64)
        metrics = _metrics(validation_labels, validation_logits)
        history.append(
            {
                "epoch": epoch,
                "mean_training_loss": epoch_loss / batches_per_epoch,
                "validation_metrics": metrics,
            }
        )
        if metrics["pr_auc"] > best_score + 1e-8:
            best_score = metrics["pr_auc"]
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone() for name, value in student.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= config.patience:
            break

    if best_state is None:
        raise RuntimeError("Distillation did not produce a validation-selected checkpoint.")
    student.load_state_dict(best_state, strict=True)
    summary = _persist_student(
        student,
        Path(output_dir),
        config,
        train,
        validation,
        history,
        objective="cross_encoder_knowledge_distillation",
        extra_provenance={
            "teacher_checkpoint_sha256": teacher_checkpoint_sha256,
            "teacher_provenance": teacher_provenance,
            "distillation_temperature": distillation_temperature,
            "hard_label_weight": hard_label_weight,
        },
    )
    summary["best_epoch"] = best_epoch
    return summary
