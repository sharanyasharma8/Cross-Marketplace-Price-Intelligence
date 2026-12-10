"""Adapters that reuse the repository's existing model families."""

from __future__ import annotations

import hashlib
import inspect
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

from product_resolution.marketplace_eval.splits import PairRecord
from product_resolution.schema import PairwiseExample


@dataclass
class FittedMatcher:
    name: str
    kind: str
    seed: int | None
    model: Any
    artifact_path: str | None
    fit_seconds: float
    model_revision: str | None = None

    def score_pairs(self, rows: list[PairRecord]) -> np.ndarray:
        if self.kind == "tfidf":
            values = [row.retrieval_score for row in rows]
            if any(value is None for value in values):
                raise ValueError("TF-IDF baseline requires frozen retrieval scores.")
            return np.asarray(values, dtype=np.float64)
        if self.kind == "transformer":
            from product_resolution.retrieval.common import identity_features

            pairs = [(identity_features(row.left), identity_features(row.right)) for row in rows]
            return np.asarray(self.model.score_pairs(pairs), dtype=np.float64)
        if not hasattr(self.model, "predict_scores"):
            raise TypeError(f"Unsupported fitted matcher type: {self.kind}")
        return np.asarray(self.model.predict_scores(rows), dtype=np.float64)

    def metadata(self) -> dict[str, Any]:
        details: dict[str, Any] = {}
        if self.kind == "classical" and self.model is not None:
            details = {
                "algorithm": getattr(self.model, "model_name", None),
                "parameters": getattr(self.model, "parameters", {}),
                "feature_profile": getattr(self.model, "feature_profile", "baseline"),
                "feature_names": list(getattr(self.model, "feature_names", ())),
            }
        elif self.kind == "transformer" and self.model is not None:
            config = getattr(self.model, "model_config", None)
            if config is not None:
                details = {
                    "model_config": config.to_dict(),
                    "parameter_count": sum(
                        int(parameter.numel())
                        for parameter in self.model.parameters()
                    ),
                }
        return {
            "model": self.name,
            "kind": self.kind,
            "training_seed": self.seed,
            "model_revision": self.model_revision,
            "tokenizer_revision": self.model_revision if self.kind == "transformer" else None,
            "training_seconds": self.fit_seconds,
            "artifact_path": self.artifact_path,
            "artifact_size_bytes": artifact_size(self.artifact_path),
            "artifact_sha256": artifact_sha256(self.artifact_path),
            "model_details": details,
        }


def artifact_size(path: str | None) -> int | None:
    if path is None:
        return None
    root = Path(path)
    if root.is_file():
        return root.stat().st_size
    if root.is_dir():
        return sum(item.stat().st_size for item in root.rglob("*") if item.is_file())
    return None


def artifact_sha256(path: str | None) -> str | None:
    """Hash one artifact file or a directory tree with stable relative paths."""
    if path is None:
        return None
    root = Path(path)
    if not root.exists():
        return None
    digest = hashlib.sha256()
    files = [root] if root.is_file() else sorted(item for item in root.rglob("*") if item.is_file())
    for item in files:
        relative = item.name if root.is_file() else item.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        with item.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def fit_classical_matchers(
    train_rows: list[PairRecord],
    validation_rows: list[PairRecord],
    *,
    output_dir: str | Path,
    seeds: list[int],
    include_xgboost: bool = True,
) -> tuple[list[FittedMatcher], dict[str, str]]:
    """Fit existing RF/XGBoost models; use Account 2's typed profile if merged."""
    from product_resolution.classical.models import fit_random_forest, fit_xgboost

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    try:
        import joblib
    except ImportError as exc:
        raise RuntimeError("joblib is required to persist reproducible model artifacts") from exc

    typed_available = all(
        "feature_profile" in inspect.signature(fit_function).parameters
        for fit_function in (fit_random_forest, fit_xgboost)
    )
    fitted: list[FittedMatcher] = []
    skipped: dict[str, str] = {}
    for seed in seeds:
        specifications = [
            ("rf_baseline", "rf", "baseline"),
        ]
        if include_xgboost:
            specifications.append(("xgb_baseline", "xgb", "baseline"))
        if typed_available:
            specifications.append(("rf_account2_typed_all", "rf", "typed_all"))
            if include_xgboost:
                specifications.append(("xgb_account2_typed_all", "xgb", "typed_all"))
        else:
            skipped["account2_typed_all"] = (
                "Account 2 typed feature-profile API is not present on the target main branch; "
                "PR #28 is still required before this controlled comparison can run."
            )
        for label, family, profile in specifications:
            name = f"{label}_seed{seed}"
            started = time.perf_counter()
            try:
                if family == "rf":
                    if profile == "baseline":
                        model = fit_random_forest(
                            cast(list[PairwiseExample], train_rows),
                            cast(list[PairwiseExample], validation_rows),
                            seed=seed,
                        )
                    else:
                        model = fit_random_forest(
                            cast(list[PairwiseExample], train_rows),
                            cast(list[PairwiseExample], validation_rows),
                            seed=seed,
                            feature_profile=profile,
                        )
                else:
                    if profile == "baseline":
                        model = fit_xgboost(
                            cast(list[PairwiseExample], train_rows),
                            cast(list[PairwiseExample], validation_rows),
                            seed=seed,
                        )
                    else:
                        model = fit_xgboost(
                            cast(list[PairwiseExample], train_rows),
                            cast(list[PairwiseExample], validation_rows),
                            seed=seed,
                            feature_profile=profile,
                        )
            except (ImportError, RuntimeError) as exc:
                skipped[f"{name}"] = str(exc)
                continue
            elapsed = time.perf_counter() - started
            model_path = destination / f"{name}.joblib"
            joblib.dump(model, model_path)
            fitted.append(
                FittedMatcher(
                    name=name,
                    kind="classical",
                    seed=seed,
                    model=model,
                    artifact_path=str(model_path),
                    fit_seconds=elapsed,
                )
            )
    return fitted, skipped


def fit_transformer_matchers(
    train_rows: list[PairRecord],
    validation_rows: list[PairRecord],
    *,
    output_dir: str | Path,
    seeds: list[int],
    epochs: int = 3,
    batch_size: int = 8,
    max_length: int = 128,
) -> tuple[list[FittedMatcher], dict[str, str]]:
    """Train existing cross-encoder implementations on the external train/validation data.

    This deliberately calls the shared TransformerPairwiseScorer and the existing
    training/checkpoint helper. It does not create a new model architecture or use
    the WDC-specific training API/partition metadata.
    """
    from product_resolution.models.common import TransformerModelConfig
    from product_resolution.models.pairwise_scorer import TransformerPairwiseScorer
    from product_resolution.models.training import (
        TrainingConfig,
        _pairwise_logits,
        _train_one,
        set_training_seed,
    )

    backbones = (
        ("distilbert", "distilbert-base-uncased", "12040accade4e8a0f71eabdb258fecc2e7e948be"),
        ("roberta", "FacebookAI/roberta-base", "e2da8e2f811d1448a5b465c236feacd80ffbac7b"),
    )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    fitted: list[FittedMatcher] = []
    skipped: dict[str, str] = {}
    dataset_provenance = {
        "task": "cross_source_product_matching",
        "training_pair_count": len(train_rows),
        "validation_pair_count": len(validation_rows),
        "test_split_loaded": False,
        "feature_profile": "brand_title_description_only",
        "source_domain_split": "disjoint_train_validation_test",
    }
    for seed in seeds:
        for short_name, checkpoint, revision in backbones:
            name = f"{short_name}_cross_encoder_seed{seed}"
            started = time.perf_counter()
            try:
                # Seed before constructing the model so the randomly initialized head is controlled too.
                set_training_seed(seed)
                model_config = TransformerModelConfig(
                    model_checkpoint=checkpoint,
                    revision=revision,
                    max_length=max_length,
                    batch_size=batch_size,
                )
                scorer = TransformerPairwiseScorer.from_huggingface(model_config)
                training_config = TrainingConfig(
                    epochs=epochs,
                    batch_size=batch_size,
                    patience=2,
                    seed=seed,
                )
                summary = _train_one(
                    scorer,
                    name,
                    cast(list[PairwiseExample], train_rows),
                    cast(list[PairwiseExample], validation_rows),
                    destination,
                    model_config,
                    training_config,
                    _pairwise_logits,
                    model_config.temperature,
                    dataset_provenance,
                )
                checkpoint_path = str(destination / name)
                loaded_model = TransformerPairwiseScorer.load_pretrained(checkpoint_path)
            except (ImportError, RuntimeError, OSError, ValueError) as exc:
                skipped[name] = str(exc)
                continue
            elapsed = time.perf_counter() - started
            fitted.append(
                FittedMatcher(
                    name=name,
                    kind="transformer",
                    seed=seed,
                    model=loaded_model,
                    artifact_path=checkpoint_path,
                    fit_seconds=float(summary.get("runtime_seconds", elapsed)),
                    model_revision=revision,
                )
            )
    return fitted, skipped


def save_matcher_registry(
    matchers: list[FittedMatcher],
    skipped: dict[str, str],
    path: str | Path,
) -> dict[str, Any]:
    registry = {
        "models": [matcher.metadata() for matcher in matchers],
        "not_run": skipped,
    }
    Path(path).write_text(json.dumps(registry, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return registry


def load_classical_matcher(
    model_path: str | Path,
    *,
    name: str,
    seed: int,
) -> FittedMatcher:
    import joblib

    model = joblib.load(model_path)
    return FittedMatcher(
        name=name,
        kind="classical",
        seed=seed,
        model=model,
        artifact_path=str(model_path),
        fit_seconds=0.0,
    )


def load_transformer_matcher(
    checkpoint_path: str | Path,
    *,
    name: str,
    seed: int,
    revision: str,
) -> FittedMatcher:
    from product_resolution.models.pairwise_scorer import TransformerPairwiseScorer

    model = TransformerPairwiseScorer.load_pretrained(checkpoint_path)
    return FittedMatcher(
        name=name,
        kind="transformer",
        seed=seed,
        model=model,
        artifact_path=str(checkpoint_path),
        fit_seconds=0.0,
        model_revision=revision,
    )
