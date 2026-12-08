"""Sparse word/character TF-IDF pair baselines with train-only vocabularies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from product_resolution.classical.normalization import normalized_edit_similarity, token_jaccard
from product_resolution.schema import Offer, PairwiseExample, offer_to_features

FIELDS = ("brand", "title", "description")
TfidfMode = Literal["word", "character", "hybrid"]


def _field_text(offer: Offer, field: str) -> str:
    value = getattr(offer_to_features(offer, profile="identity"), field)
    return value if isinstance(value, str) else ""


def _training_offers(examples: list[PairwiseExample]) -> list[Offer]:
    offers: dict[str, Offer] = {}
    for example in examples:
        for offer in (example.left, example.right):
            prior = offers.get(offer.offer_id)
            if prior is not None and (
                prior.brand,
                prior.title,
                prior.description,
            ) != (offer.brand, offer.title, offer.description):
                raise ValueError(f"Offer ID {offer.offer_id!r} has conflicting training values")
            offers[offer.offer_id] = offer
    return list(offers.values())


@dataclass
class TfidfFeatureBuilder:
    """Fit selected TF-IDF vocabularies on training offers only."""

    vectorizers: dict[str, TfidfVectorizer | None]
    fitted: bool = False
    word_ngram_range: tuple[int, int] = (1, 2)
    character_ngram_range: tuple[int, int] = (3, 5)
    feature_mode: TfidfMode = "hybrid"

    @classmethod
    def create(
        cls,
        word_ngram_range: tuple[int, int] = (1, 2),
        character_ngram_range: tuple[int, int] = (3, 5),
        feature_mode: TfidfMode = "hybrid",
    ) -> TfidfFeatureBuilder:
        if feature_mode not in {"word", "character", "hybrid"}:
            raise ValueError(f"Unsupported TF-IDF feature mode: {feature_mode}")
        return cls(
            vectorizers={},
            word_ngram_range=word_ngram_range,
            character_ngram_range=character_ngram_range,
            feature_mode=feature_mode,
        )

    @property
    def feature_names(self) -> tuple[str, ...]:
        kinds = (
            ("word", "character")
            if self.feature_mode == "hybrid"
            else (self.feature_mode,)
        )
        names: list[str] = []
        for field in FIELDS:
            for kind in kinds:
                names.append(f"{field}_{kind}_tfidf_cosine")
            if self.feature_mode == "hybrid":
                names.extend((f"{field}_token_jaccard", f"{field}_edit_similarity"))
        return tuple(names)

    def fit(self, train_examples: list[PairwiseExample]) -> TfidfFeatureBuilder:
        if not train_examples:
            raise ValueError("TF-IDF feature fitting requires non-empty training pairs")
        offers = _training_offers(train_examples)
        if self.feature_mode == "hybrid":
            kinds = ("word", "character")
        else:
            kinds = (self.feature_mode,)
        for field in FIELDS:
            values = [_field_text(offer, field) for offer in offers]
            for kind in kinds:
                settings: dict[str, Any]
                if kind == "word":
                    settings = {"analyzer": "word", "ngram_range": self.word_ngram_range}
                else:
                    settings = {
                        "analyzer": "char",
                        "ngram_range": self.character_ngram_range,
                    }
                key = f"{field}_{kind}"
                vectorizer = TfidfVectorizer(
                    lowercase=True,
                    min_df=1,
                    dtype=np.float64,
                    **settings,
                )
                if not any(value.strip() for value in values):
                    self.vectorizers[key] = None
                    continue
                try:
                    vectorizer.fit(values)
                    self.vectorizers[key] = vectorizer
                except ValueError as exc:
                    if "empty vocabulary" not in str(exc).lower():
                        raise
                    self.vectorizers[key] = None
        self.fitted = True
        return self

    def transform(self, examples: list[PairwiseExample]) -> csr_matrix:
        if not self.fitted:
            raise RuntimeError("TF-IDF vectorizers must be fitted on training examples first")
        columns: list[np.ndarray] = []
        kinds = (
            ("word", "character")
            if self.feature_mode == "hybrid"
            else (self.feature_mode,)
        )
        for field in FIELDS:
            left_values = [_field_text(pair.left, field) for pair in examples]
            right_values = [_field_text(pair.right, field) for pair in examples]
            for kind in kinds:
                vectorizer = self.vectorizers[f"{field}_{kind}"]
                if vectorizer is None:
                    similarity = np.zeros(len(examples), dtype=np.float64)
                else:
                    left_matrix = vectorizer.transform(left_values)
                    right_matrix = vectorizer.transform(right_values)
                    similarity = np.asarray(
                        left_matrix.multiply(right_matrix).sum(axis=1)
                    ).ravel()
                columns.append(similarity)
            if self.feature_mode == "hybrid":
                columns.append(
                    np.asarray(
                        [
                            token_jaccard(left, right)
                            for left, right in zip(left_values, right_values, strict=True)
                        ],
                        dtype=np.float64,
                    )
                )
                columns.append(
                    np.asarray(
                        [
                            normalized_edit_similarity(left, right)
                            for left, right in zip(left_values, right_values, strict=True)
                        ],
                        dtype=np.float64,
                    )
                )
        if not columns:
            return csr_matrix((len(examples), 0), dtype=np.float64)
        return csr_matrix(np.column_stack(columns), dtype=np.float64)

    def vocabulary_sizes(self) -> dict[str, int]:
        return {
            key: 0 if vectorizer is None else len(vectorizer.vocabulary_)
            for key, vectorizer in self.vectorizers.items()
        }


@dataclass
class TfidfModel:
    feature_builder: TfidfFeatureBuilder
    classifier: LogisticRegression
    selected_c: float
    threshold: float
    validation_metrics: dict[str, Any]
    feature_mode: TfidfMode = "hybrid"
    class_weight: str | None = "balanced"

    @property
    def feature_profile(self) -> str:
        return "identity"

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self.feature_builder.feature_names

    @property
    def parameters(self) -> dict[str, Any]:
        return {"C": self.selected_c, "class_weight": self.class_weight}

    def predict_scores(self, examples: list[PairwiseExample]) -> np.ndarray:
        scores = cast(
            np.ndarray, self.classifier.predict_proba(self.feature_builder.transform(examples))
        )
        return scores[:, 1]

    def feature_importance(self) -> dict[str, float]:
        coefficients = np.asarray(self.classifier.coef_).reshape(-1)
        return {
            name: float(value)
            for name, value in zip(
                self.feature_builder.feature_names, coefficients, strict=True
            )
        }


def fit_tfidf_model(
    train: list[PairwiseExample],
    validation: list[PairwiseExample],
    seed: int,
    c_values: tuple[float, ...] = (0.1, 1.0, 10.0),
    word_ngram_range: tuple[int, int] = (1, 2),
    character_ngram_range: tuple[int, int] = (3, 5),
    feature_mode: TfidfMode = "hybrid",
    class_weight: str | None = "balanced",
) -> TfidfModel:
    from product_resolution.classical.evaluation import select_threshold

    if not c_values or any(not np.isfinite(value) or value <= 0 for value in c_values):
        raise ValueError("c_values must contain finite positive regularization strengths")
    y_train = np.asarray([item.label for item in train], dtype=np.int8)
    y_validation = np.asarray([item.label for item in validation], dtype=np.int8)
    if len(np.unique(y_train)) != 2:
        raise ValueError("Training split must contain both classes")
    if len(np.unique(y_validation)) != 2:
        raise ValueError("Validation split must contain both classes for model selection")
    builder = TfidfFeatureBuilder.create(
        word_ngram_range,
        character_ngram_range,
        feature_mode,
    ).fit(train)
    x_train = builder.transform(train)
    x_validation = builder.transform(validation)
    best: tuple[float, float, float, LogisticRegression, float, float, dict[str, Any]] | None = None
    for c_value in c_values:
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
        candidate = (
            float(metrics["f1"]),
            float(metrics["pr_auc"]),
            -c_value,
            classifier,
            threshold,
            c_value,
            metrics,
        )
        if best is None or candidate[:3] > best[:3]:
            best = candidate
    if best is None:
        raise ValueError("At least one C value is required")
    return TfidfModel(
        builder,
        best[3],
        best[5],
        best[4],
        best[6],
        feature_mode,
        class_weight,
    )
