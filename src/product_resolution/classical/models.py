"""Validation-tuned, imbalance-aware Random Forest and XGBoost baselines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from product_resolution.classical.evaluation import select_threshold
from product_resolution.classical.structured import (
    FEATURE_NAMES,
    build_structured_features,
    structured_feature_names,
)
from product_resolution.schema import PairwiseExample


@dataclass
class StructuredModel:
    classifier: Any
    model_name: str
    parameters: dict[str, Any]
    threshold: float
    validation_metrics: dict[str, Any]
    feature_names: tuple[str, ...] = FEATURE_NAMES
    feature_profile: str = "baseline"

    def predict_scores(self, examples: list[PairwiseExample]) -> np.ndarray:
        features = build_structured_features(examples, profile=self.feature_profile)
        scores = np.asarray(self.classifier.predict_proba(features))
        return scores[:, 1]

    def feature_importance(self) -> dict[str, float]:
        values = getattr(self.classifier, "feature_importances_", None)
        if values is None:
            return {}
        return {
            name: float(value)
            for name, value in zip(self.feature_names, values, strict=True)
        }


def _check_training_labels(
    train: list[PairwiseExample], validation: list[PairwiseExample]
) -> tuple[np.ndarray, np.ndarray]:
    raw_train = np.asarray([item.label for item in train])
    raw_validation = np.asarray([item.label for item in validation])
    if raw_train.ndim != 1 or raw_validation.ndim != 1:
        raise ValueError("Training and validation labels must be one-dimensional")
    if not np.isin(raw_train, [0, 1]).all() or not np.isin(raw_validation, [0, 1]).all():
        raise ValueError("Training and validation labels must be binary")
    y_train = raw_train.astype(np.int8)
    y_validation = raw_validation.astype(np.int8)
    if len(np.unique(y_train)) != 2:
        raise ValueError("Training split must contain both classes")
    if len(np.unique(y_validation)) != 2:
        raise ValueError("Validation split must contain both classes for model selection")
    return y_train, y_validation


def _candidate_metrics(
    y_validation: np.ndarray, scores: np.ndarray
) -> tuple[float, float, dict[str, Any]]:
    threshold, metrics = select_threshold(y_validation, scores)
    return threshold, float(metrics["f1"]), metrics


def fit_random_forest(
    train: list[PairwiseExample],
    validation: list[PairwiseExample],
    seed: int,
    candidates: tuple[dict[str, Any], ...] | None = None,
    class_weight: str | dict[int, float] | None = "balanced_subsample",
    feature_profile: str = "baseline",
) -> StructuredModel:
    y_train, y_validation = _check_training_labels(train, validation)
    x_train = build_structured_features(train, profile=feature_profile)
    x_validation = build_structured_features(validation, profile=feature_profile)
    feature_names = structured_feature_names(feature_profile)
    if candidates is None:
        candidates = (
            {
                "n_estimators": 300,
                "max_depth": None,
                "min_samples_leaf": 1,
                "max_features": "sqrt",
            },
            {
                "n_estimators": 300,
                "max_depth": 32,
                "min_samples_leaf": 1,
                "max_features": "sqrt",
            },
            {
                "n_estimators": 300,
                "max_depth": None,
                "min_samples_leaf": 2,
                "max_features": "sqrt",
            },
            {
                "n_estimators": 300,
                "max_depth": 32,
                "min_samples_leaf": 2,
                "max_features": "sqrt",
            },
        )
    if not candidates:
        raise ValueError("At least one Random Forest candidate is required")

    best: (
        tuple[float, float, int, RandomForestClassifier, float, dict[str, Any], dict[str, Any]]
        | None
    ) = None
    for index, candidate_params in enumerate(candidates):
        params = dict(candidate_params)
        params.setdefault("class_weight", class_weight)
        classifier = RandomForestClassifier(
            **params,
            random_state=seed,
            n_jobs=1,
        )
        classifier.fit(x_train, y_train)
        scores = classifier.predict_proba(x_validation)[:, 1]
        threshold, f1, metrics = _candidate_metrics(y_validation, scores)
        pr_auc = float(metrics["pr_auc"])
        candidate = (
            f1,
            pr_auc,
            -index,
            classifier,
            threshold,
            params,
            metrics,
        )
        if best is None or candidate[:3] > best[:3]:
            best = candidate
    if best is None:
        raise RuntimeError("Random Forest candidate search produced no fitted model")
    return StructuredModel(
        best[3],
        "random_forest",
        best[5],
        best[4],
        best[6],
        feature_names=feature_names,
        feature_profile=feature_profile,
    )


def fit_xgboost(
    train: list[PairwiseExample],
    validation: list[PairwiseExample],
    seed: int,
    early_stopping_rounds: int = 40,
    candidates: tuple[dict[str, Any], ...] | None = None,
    feature_profile: str = "baseline",
) -> StructuredModel:
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise RuntimeError(
            "XGBoost is required for the XGBoost baseline; install project dependencies"
        ) from exc

    y_train, y_validation = _check_training_labels(train, validation)
    x_train = build_structured_features(train, profile=feature_profile)
    x_validation = build_structured_features(validation, profile=feature_profile)
    feature_names = structured_feature_names(feature_profile)
    if candidates is None:
        candidates = (
            {
                "max_depth": 3,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
            },
            {
                "max_depth": 5,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
            },
            {
                "max_depth": 3,
                "learning_rate": 0.1,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
            },
            {
                "max_depth": 5,
                "learning_rate": 0.1,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
            },
        )
    if not candidates:
        raise ValueError("At least one XGBoost candidate is required")
    if early_stopping_rounds < 1:
        raise ValueError("early_stopping_rounds must be positive")

    positive_count = int(np.count_nonzero(y_train == 1))
    negative_count = int(np.count_nonzero(y_train == 0))
    scale_pos_weight = negative_count / positive_count

    best: tuple[float, float, int, Any, float, dict[str, Any], dict[str, Any]] | None = None
    for index, candidate_params in enumerate(candidates):
        params = dict(candidate_params)
        if "scale_pos_weight" in params:
            raise ValueError(
                "scale_pos_weight is derived from training labels and must not be "
                "overridden in the XGBoost candidate configuration"
            )
        classifier = XGBClassifier(
            **params,
            n_estimators=1000,
            min_child_weight=1,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="logloss",
            early_stopping_rounds=early_stopping_rounds,
            random_state=seed,
            n_jobs=1,
            tree_method="hist",
            scale_pos_weight=scale_pos_weight,
            verbosity=0,
        )
        classifier.fit(
            x_train,
            y_train,
            eval_set=[(x_validation, y_validation)],
            verbose=False,
        )
        scores = classifier.predict_proba(x_validation)[:, 1]
        threshold, f1, metrics = _candidate_metrics(y_validation, scores)
        params_with_stop = {
            **params,
            "n_estimators": 1000,
            "min_child_weight": 1,
            "reg_lambda": 1.0,
            "early_stopping_rounds": early_stopping_rounds,
            "best_iteration": int(getattr(classifier, "best_iteration", 999)),
            "scale_pos_weight": scale_pos_weight,
            "n_jobs": 1,
        }
        candidate = (
            f1,
            float(metrics["pr_auc"]),
            -index,
            classifier,
            threshold,
            params_with_stop,
            metrics,
        )
        if best is None or candidate[:3] > best[:3]:
            best = candidate
    if best is None:
        raise RuntimeError("XGBoost candidate search produced no fitted model")
    return StructuredModel(
        best[3],
        "xgboost",
        best[5],
        best[4],
        best[6],
        feature_names=feature_names,
        feature_profile=feature_profile,
    )
