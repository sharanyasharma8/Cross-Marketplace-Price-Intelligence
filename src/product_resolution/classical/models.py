"""Validation-tuned identity-only structured classifiers and price-aware ablations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from product_resolution.classical.evaluation import select_threshold
from product_resolution.classical.structured import (
    IDENTITY_FEATURE_NAMES,
    PRICE_AWARE_FEATURE_NAMES,
    build_price_aware_structured_features,
    build_structured_features,
)
from product_resolution.schema import PairwiseExample

FeatureProfile = Literal["identity", "price_aware"]


def _feature_matrix(
    examples: list[PairwiseExample], feature_profile: FeatureProfile
) -> np.ndarray:
    if feature_profile == "identity":
        return build_structured_features(examples)
    if feature_profile == "price_aware":
        return build_price_aware_structured_features(examples)
    raise ValueError(f"Unsupported structured feature profile: {feature_profile}")


def _feature_names(feature_profile: FeatureProfile) -> tuple[str, ...]:
    return (
        IDENTITY_FEATURE_NAMES
        if feature_profile == "identity"
        else PRICE_AWARE_FEATURE_NAMES
    )


@dataclass
class StructuredModel:
    classifier: Any
    model_name: str
    parameters: dict[str, Any]
    threshold: float
    validation_metrics: dict[str, Any]
    feature_profile: FeatureProfile = "identity"
    feature_names: tuple[str, ...] = IDENTITY_FEATURE_NAMES

    def predict_scores(self, examples: list[PairwiseExample]) -> np.ndarray:
        features = _feature_matrix(examples, self.feature_profile)
        scores = np.asarray(self.classifier.predict_proba(features))
        return scores[:, 1]

    def feature_importance(self) -> dict[str, float]:
        values = getattr(self.classifier, "feature_importances_", None)
        if values is not None:
            return {
                name: float(value)
                for name, value in zip(self.feature_names, values, strict=True)
            }
        coefficients = getattr(self.classifier, "coef_", None)
        if coefficients is not None:
            return {
                name: float(value)
                for name, value in zip(
                    self.feature_names,
                    np.asarray(coefficients).reshape(-1),
                    strict=True,
                )
            }
        return {}


def _check_training_labels(
    train: list[PairwiseExample], validation: list[PairwiseExample]
) -> tuple[np.ndarray, np.ndarray]:
    raw_train = np.asarray([item.label for item in train])
    raw_validation = np.asarray([item.label for item in validation])
    if not np.isin(raw_train, [0, 1]).all() or not np.isin(raw_validation, [0, 1]).all():
        raise ValueError("Training and validation labels must be binary")
    y_train = raw_train.astype(np.int8)
    y_validation = raw_validation.astype(np.int8)
    if len(np.unique(y_train)) != 2:
        raise ValueError("Training split must contain both classes")
    if len(np.unique(y_validation)) != 2:
        raise ValueError("Validation split must contain both classes for model selection")
    return y_train, y_validation


def _select_candidate(
    candidates: list[tuple[float, float, int, Any, float, dict[str, Any], dict[str, Any]]]
) -> tuple[float, float, int, Any, float, dict[str, Any], dict[str, Any]]:
    if not candidates:
        raise ValueError("At least one model candidate is required")
    return max(candidates, key=lambda item: item[:3])


def fit_feature_logistic(
    train: list[PairwiseExample],
    validation: list[PairwiseExample],
    seed: int,
    c_values: tuple[float, ...] = (0.1, 1.0, 10.0),
    class_weight: str | None = "balanced",
) -> StructuredModel:
    """Fit an interpretable logistic baseline on identity-only pair similarities."""
    y_train, y_validation = _check_training_labels(train, validation)
    if not c_values or any(value <= 0 or not np.isfinite(value) for value in c_values):
        raise ValueError("c_values must contain finite positive values")
    x_train = build_structured_features(train)
    x_validation = build_structured_features(validation)
    candidates = []
    for index, c_value in enumerate(c_values):
        classifier = LogisticRegression(
            C=c_value,
            max_iter=2000,
            solver="liblinear",
            random_state=seed,
            class_weight=class_weight,
        )
        classifier.fit(x_train, y_train)
        scores = classifier.predict_proba(x_validation)[:, 1]
        threshold, metrics = select_threshold(y_validation, scores)
        candidates.append(
            (
                float(metrics["f1"]),
                float(metrics["pr_auc"]),
                -index,
                classifier,
                threshold,
                {"C": float(c_value), "class_weight": class_weight},
                metrics,
            )
        )
    best = _select_candidate(candidates)
    return StructuredModel(
        best[3],
        "identity_feature_logistic",
        best[5],
        best[4],
        best[6],
    )


def fit_random_forest(
    train: list[PairwiseExample],
    validation: list[PairwiseExample],
    seed: int,
    candidates: tuple[dict[str, Any], ...] | None = None,
    feature_profile: FeatureProfile = "identity",
    class_weight: str | None = "balanced_subsample",
) -> StructuredModel:
    y_train, y_validation = _check_training_labels(train, validation)
    x_train = _feature_matrix(train, feature_profile)
    x_validation = _feature_matrix(validation, feature_profile)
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
    results = []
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
        threshold, metrics = select_threshold(y_validation, scores)
        results.append(
            (
                float(metrics["f1"]),
                float(metrics["pr_auc"]),
                -index,
                classifier,
                threshold,
                params,
                metrics,
            )
        )
    best = _select_candidate(results)
    return StructuredModel(
        best[3],
        f"{feature_profile}_random_forest",
        best[5],
        best[4],
        best[6],
        feature_profile,
        _feature_names(feature_profile),
    )


def fit_xgboost(
    train: list[PairwiseExample],
    validation: list[PairwiseExample],
    seed: int,
    early_stopping_rounds: int = 40,
    candidates: tuple[dict[str, Any], ...] | None = None,
    feature_profile: FeatureProfile = "identity",
) -> StructuredModel:
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise RuntimeError(
            "XGBoost is required for the XGBoost baseline; install project dependencies"
        ) from exc

    y_train, y_validation = _check_training_labels(train, validation)
    x_train = _feature_matrix(train, feature_profile)
    x_validation = _feature_matrix(validation, feature_profile)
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
    if early_stopping_rounds < 1:
        raise ValueError("early_stopping_rounds must be positive")
    positive_count = int(np.count_nonzero(y_train == 1))
    negative_count = int(np.count_nonzero(y_train == 0))
    scale_pos_weight = negative_count / positive_count

    results = []
    for index, candidate_params in enumerate(candidates):
        params = dict(candidate_params)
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
        threshold, metrics = select_threshold(y_validation, scores)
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
        results.append(
            (
                float(metrics["f1"]),
                float(metrics["pr_auc"]),
                -index,
                classifier,
                threshold,
                params_with_stop,
                metrics,
            )
        )
    best = _select_candidate(results)
    return StructuredModel(
        best[3],
        f"{feature_profile}_xgboost",
        best[5],
        best[4],
        best[6],
        feature_profile,
        _feature_names(feature_profile),
    )
