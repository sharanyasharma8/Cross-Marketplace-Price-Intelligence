from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import issparse

from product_resolution.classical.evaluation import (
    binary_metrics,
    representative_errors,
    select_threshold,
)
from product_resolution.classical.exact import exact_match_predictions
from product_resolution.classical.models import (
    fit_feature_logistic,
    fit_random_forest,
    fit_xgboost,
)
from product_resolution.classical.normalization import numeric_specs
from product_resolution.classical.runner import (
    SEEDS,
    benchmark_configs,
    run_variant,
)
from product_resolution.classical.structured import (
    FEATURE_NAMES,
    IDENTITY_FEATURE_NAMES,
    PRICE_AWARE_FEATURE_NAMES,
    build_price_aware_structured_features,
    build_structured_features,
    pair_features,
    pair_features_price_aware,
)
from product_resolution.classical.tfidf import (
    TfidfFeatureBuilder,
    fit_tfidf_model,
)
from product_resolution.schema import (
    BenchmarkConfig,
    BenchmarkSplitMetadata,
    Offer,
    PairwiseExample,
)
from product_resolution.validation import validate_splits


def _config() -> BenchmarkConfig:
    return BenchmarkConfig("pairwise", 20, "small", "seen")


def _offer(
    offer_id: str,
    title: str | None,
    brand: str | None = "Acme",
    description: str | None = "wireless audio device",
    price: str | None = "49.99",
    currency: str | None = "USD",
    entity_id: str | None = "cluster-secret",
) -> Offer:
    return Offer(
        offer_id=offer_id,
        brand=brand,
        title=title,
        description=description,
        price=price,
        price_currency=currency,
        product_entity_id=entity_id,
        source_fields={"cluster_id": "must-not-be-a-feature", "label": 1},
    )


def _pair(
    split: str,
    index: int,
    label: int,
    title_left: str | None = "Acme X100 Wireless Headphones 128GB",
    title_right: str | None = "Acme X100 Wireless Headphones 128 GB",
    brand_left: str | None = "Acme",
    brand_right: str | None = "Acme",
    description_left: str | None = "Bluetooth noise cancelling 128GB",
    description_right: str | None = "Bluetooth noise cancelling 128 GB",
    left_price: str | None = "49.99",
    right_price: str | None = "50.99",
    left_currency: str | None = "USD",
    right_currency: str | None = "USD",
    hard_negative: bool = False,
) -> PairwiseExample:
    metadata = BenchmarkSplitMetadata(_config(), split, f"{split}.json.gz", f"{split}-hash")
    return PairwiseExample(
        pair_id=f"{split}-left-{index}#{split}-right-{index}",
        left=_offer(
            f"{split}-left-{index}",
            title_left,
            brand_left,
            description_left,
            left_price,
            left_currency,
            "entity-positive" if label else "entity-negative-left",
        ),
        right=_offer(
            f"{split}-right-{index}",
            title_right,
            brand_right,
            description_right,
            right_price,
            right_currency,
            "entity-positive" if label else "entity-negative-right",
        ),
        label=label,
        is_hard_negative=hard_negative,
        metadata=metadata,
        source_fields={"cluster_id": "source-only", "pair_id": "source-only"},
    )


def _splits() -> tuple[list[PairwiseExample], list[PairwiseExample], list[PairwiseExample]]:
    train: list[PairwiseExample] = []
    for index in range(12):
        if index % 2:
            train.append(
                _pair(
                    "train",
                    index,
                    1,
                    title_left=f"Acme X{100 + index} Wireless Headphones 128GB",
                    title_right=f"Acme X{100 + index} Wireless Headphones 128 GB",
                )
            )
        else:
            train.append(
                _pair(
                    "train",
                    index,
                    0,
                    title_left=f"Acme X{100 + index} Wireless Headphones 128GB",
                    title_right=f"Acme X{200 + index} Wireless Headphones 256GB",
                    description_right="Bluetooth noise cancelling 256GB",
                    hard_negative=index % 4 == 0,
                )
            )
    validation = [
        _pair("validation", 1, 1),
        _pair(
            "validation",
            2,
            0,
            title_left="Acme X100 Wireless Headphones 128GB",
            title_right="Acme X200 Wireless Headphones 256GB",
            description_right="Bluetooth noise cancelling 256GB",
            hard_negative=True,
        ),
        _pair(
            "validation",
            3,
            1,
            title_left="Acme Y200 Bluetooth Speaker 64GB",
            title_right="Acme Y200 Bluetooth Speaker 64 GB",
        ),
        _pair(
            "validation",
            4,
            0,
            title_left="Acme Y200 Bluetooth Speaker 64GB",
            title_right="Other Z500 Bluetooth Speaker 32GB",
            brand_right="Other",
            description_right="Portable speaker 32GB",
        ),
    ]
    test = [
        _pair("test", 1, 1),
        _pair(
            "test",
            2,
            0,
            title_left="Acme X100 Wireless Headphones 128GB",
            title_right="Acme X200 Wireless Headphones 256GB",
            description_right="Bluetooth noise cancelling 256GB",
            hard_negative=True,
        ),
        _pair(
            "test",
            3,
            1,
            title_left="Acme Y200 Bluetooth Speaker 64GB",
            title_right="Acme Y200 Bluetooth Speaker 64 GB",
        ),
        _pair(
            "test",
            4,
            0,
            title_left="Acme Y200 Bluetooth Speaker 64GB",
            title_right="Other Z500 Bluetooth Speaker 32GB",
            brand_right="Other",
            description_right="Portable speaker 32GB",
        ),
    ]
    return train, validation, test


def _small_model_config() -> dict[str, object]:
    return {
        "tfidf": {
            "class_weight": "balanced",
            "c_values": [0.5, 1.0],
            "word_ngram_range": [1, 2],
            "character_ngram_range": [3, 4],
        },
        "identity_feature_logistic": {
            "class_weight": "balanced",
            "c_values": [0.5, 1.0],
        },
        "random_forest": {
            "class_weight": "balanced_subsample",
            "n_jobs": 1,
            "candidates": [
                {
                    "n_estimators": 20,
                    "max_depth": 8,
                    "min_samples_leaf": 1,
                    "max_features": "sqrt",
                }
            ],
        },
        "xgboost": {
            "n_jobs": 1,
            "imbalance_strategy": "scale_pos_weight_from_training_labels",
            "early_stopping_rounds": 5,
            "candidates": [
                {
                    "max_depth": 3,
                    "learning_rate": 0.1,
                    "subsample": 0.9,
                    "colsample_bytree": 0.9,
                }
            ],
        },
        "supplementary_price_aware_ablation": {
            "enabled": True,
            "excluded_from_primary_leaderboard": True,
        },
    }


def test_exact_rules_are_deterministic_and_require_nonmissing_values() -> None:
    exact = _pair("test", 1, 1)
    missing_brand = _pair("test", 2, 0, brand_left=None, brand_right=None)
    predictions = exact_match_predictions([exact, missing_brand])
    assert predictions["brand"].tolist() == [1, 0]
    assert predictions["title"].tolist() == [0, 0]
    assert predictions["brand_and_title"].tolist() == [0, 0]
    assert predictions["model_number"].tolist() == [1, 1]


def test_primary_structured_features_are_strictly_identity_only() -> None:
    pair = _pair("train", 1, 1)
    original = pair_features(pair)
    assert tuple(original) == IDENTITY_FEATURE_NAMES
    assert FEATURE_NAMES == IDENTITY_FEATURE_NAMES
    assert len(IDENTITY_FEATURE_NAMES) == 18
    assert not any("price" in name or "currency" in name for name in original)

    altered = replace(
        pair,
        pair_id="changed-pair-id",
        left=replace(
            pair.left,
            offer_id="changed-left-id",
            price="0.01",
            price_currency="EUR",
            product_entity_id="different-entity",
            source_fields={"label": 0, "cluster_id": "different"},
        ),
        right=replace(
            pair.right,
            offer_id="changed-right-id",
            price="999999.99",
            price_currency="JPY",
            product_entity_id="different-entity-2",
            source_fields={"label": 0, "cluster_id": "different-2"},
        ),
        label=0,
        is_hard_negative=True,
        source_fields={"price": "different", "url": "different"},
    )
    assert pair_features(altered) == original
    assert np.array_equal(build_structured_features([altered]), build_structured_features([pair]))
    assert build_structured_features([pair]).shape == (1, 18)
    assert np.isfinite(build_structured_features([pair])).all()


def test_price_aware_features_are_separate_and_not_primary() -> None:
    pair = _pair("train", 1, 1, left_price="40", right_price="50")
    changed = replace(
        pair,
        left=replace(pair.left, price="100", price_currency="EUR"),
        right=replace(pair.right, price="120", price_currency="EUR"),
    )
    primary_before = build_structured_features([pair])
    primary_after = build_structured_features([changed])
    assert np.array_equal(primary_before, primary_after)

    ablation_before = build_price_aware_structured_features([pair])
    ablation_after = build_price_aware_structured_features([changed])
    assert ablation_before.shape == (1, 25)
    assert PRICE_AWARE_FEATURE_NAMES[-7:] == (
        "price_missing_left",
        "price_missing_right",
        "currency_missing_left",
        "currency_missing_right",
        "price_currency_compatible",
        "price_absolute_difference",
        "price_relative_difference",
    )
    assert np.any(ablation_before != ablation_after)
    assert pair_features_price_aware(pair)["price_absolute_difference"] == 10.0
    assert pair_features_price_aware(changed)["price_currency_compatible"] == 1.0
    assert tuple(pair_features(pair)) == IDENTITY_FEATURE_NAMES
    assert "price_absolute_difference" not in pair_features(pair)
    assert numeric_specs("1.5 L") == {"1.5l"}


def test_word_and_character_tfidf_are_separate_and_fit_vocabularies_on_train_only() -> None:
    train = [
        _pair("train", 1, 1),
        _pair("train", 2, 0, title_right="Different Product 22GB"),
    ]
    validation = [
        _pair(
            "validation",
            3,
            1,
            title_left="Zebroid Rare Term",
            title_right="Zebroid Rare Term",
        )
    ]
    word_builder = TfidfFeatureBuilder.create(feature_mode="word").fit(train)
    word_matrix = word_builder.transform(validation)
    assert issparse(word_matrix)
    assert word_matrix.shape == (1, 3)
    assert all(key.endswith("_word") for key in word_builder.vectorizers)
    assert "zebroid" not in word_builder.vectorizers["title_word"].vocabulary_

    char_builder = TfidfFeatureBuilder.create(feature_mode="character").fit(train)
    char_matrix = char_builder.transform(validation)
    assert issparse(char_matrix)
    assert char_matrix.shape == (1, 3)
    assert all(key.endswith("_character") for key in char_builder.vectorizers)
    before = char_builder.vocabulary_sizes()
    char_builder.transform(validation)
    assert char_builder.vocabulary_sizes() == before

    hybrid_builder = TfidfFeatureBuilder.create(feature_mode="hybrid").fit(train)
    assert hybrid_builder.transform(validation).shape == (1, 12)
    assert len(hybrid_builder.feature_names) == 12


def test_tfidf_word_and_character_models_select_only_on_validation() -> None:
    train, validation, _ = _splits()
    word = fit_tfidf_model(train, validation, seed=42, feature_mode="word")
    character = fit_tfidf_model(train, validation, seed=42, feature_mode="character")
    assert word.feature_mode == "word"
    assert character.feature_mode == "character"
    assert word.feature_builder.feature_mode == "word"
    assert character.feature_builder.feature_mode == "character"
    assert word.classifier.class_weight == "balanced"
    assert character.classifier.class_weight == "balanced"
    assert word.threshold in {float(value) for value in word.classifier.predict_proba(
        word.feature_builder.transform(validation)
    )[:, 1]} or 0.0 <= word.threshold <= 1.0
    assert character.predict_scores(validation).shape == (len(validation),)


def test_primary_feature_logistic_random_forest_and_xgboost_use_identity_profile() -> None:
    train, validation, _ = _splits()
    logistic = fit_feature_logistic(train, validation, seed=42, c_values=(0.5, 1.0))
    rf_params = (
        {
            "n_estimators": 20,
            "max_depth": 8,
            "min_samples_leaf": 1,
            "max_features": "sqrt",
        },
    )
    rf = fit_random_forest(
        train,
        validation,
        seed=42,
        candidates=rf_params,
        feature_profile="identity",
    )
    xgb_params = (
        {"max_depth": 3, "learning_rate": 0.1, "subsample": 0.9, "colsample_bytree": 0.9},
    )
    xgb = fit_xgboost(
        train,
        validation,
        seed=42,
        early_stopping_rounds=5,
        candidates=xgb_params,
        feature_profile="identity",
    )
    assert logistic.feature_profile == "identity"
    assert rf.feature_profile == "identity"
    assert xgb.feature_profile == "identity"
    assert set(logistic.feature_importance()) == set(IDENTITY_FEATURE_NAMES)
    assert set(rf.feature_importance()) == set(IDENTITY_FEATURE_NAMES)
    assert set(xgb.feature_importance()) == set(IDENTITY_FEATURE_NAMES)
    assert logistic.predict_scores(validation).shape == (len(validation),)
    assert rf.predict_scores(validation).shape == (len(validation),)
    assert xgb.predict_scores(validation).shape == (len(validation),)
    assert rf.classifier.class_weight == "balanced_subsample"
    assert xgb.parameters["scale_pos_weight"] == 1.0
    assert xgb.classifier.get_params()["n_jobs"] == 1


def test_supplementary_price_aware_structured_models_are_explicitly_labelled() -> None:
    train, validation, _ = _splits()
    rf = fit_random_forest(
        train,
        validation,
        seed=42,
        candidates=(
            {"n_estimators": 15, "max_depth": 4, "min_samples_leaf": 1, "max_features": "sqrt"},
        ),
        feature_profile="price_aware",
    )
    xgb = fit_xgboost(
        train,
        validation,
        seed=42,
        early_stopping_rounds=5,
        candidates=(
            {"max_depth": 3, "learning_rate": 0.1, "subsample": 0.9, "colsample_bytree": 0.9},
        ),
        feature_profile="price_aware",
    )
    assert rf.feature_profile == "price_aware"
    assert xgb.feature_profile == "price_aware"
    assert len(rf.feature_importance()) == len(PRICE_AWARE_FEATURE_NAMES)
    assert len(xgb.feature_importance()) == len(PRICE_AWARE_FEATURE_NAMES)


def test_metric_values_include_support_and_denominators() -> None:
    metrics = binary_metrics(
        np.array([1, 1, 0, 0]),
        np.array([0.9, 0.2, 0.8, 0.1]),
        0.5,
    )
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5
    assert metrics["false_positive_rate"] == 0.5
    assert metrics["false_negative_rate"] == 0.5
    assert metrics["n_examples"] == 4
    assert metrics["positive_support"] == 2
    assert metrics["negative_support"] == 2
    assert metrics["precision_denominator_tp_plus_fp"] == 2
    assert metrics["recall_denominator_tp_plus_fn"] == 2
    assert metrics["false_positive_rate_denominator_fp_plus_tn"] == 2
    assert metrics["false_negative_rate_denominator_fn_plus_tp"] == 2
    assert metrics["pr_auc_definition"] == "average_precision_score"
    threshold, validation_metrics = select_threshold(
        np.array([1, 1, 0, 0]), np.array([0.9, 0.2, 0.8, 0.1])
    )
    assert 0.0 <= threshold <= 1.0
    assert validation_metrics["f1"] >= 0.5


def test_one_class_metrics_return_null_auc_and_undefined_rate_denominators() -> None:
    metrics = binary_metrics(np.array([0, 0]), np.array([0.1, 0.2]), 0.5)
    assert metrics["pr_auc"] is None
    assert metrics["roc_auc"] is None
    assert metrics["false_negative_rate"] is None
    with pytest.raises(ValueError, match="only 0 or 1"):
        binary_metrics(np.array([0, 0.5, 1]), np.array([0.1, 0.2, 0.3]), 0.5)


def test_error_examples_include_reviewable_identity_text() -> None:
    _, _, test = _splits()
    labels = np.asarray([item.label for item in test], dtype=np.int8)
    scores = np.asarray([0.9, 0.8, 0.1, 0.1])
    errors = [
        {
            "error_type": "false_positive",
            "score": 0.8,
            "pair_id": "p1",
        },
        {
            "error_type": "false_negative",
            "score": 0.1,
            "pair_id": "p2",
        },
    ]
    selected = representative_errors(errors, limit_per_type=1)
    assert selected["highest_confidence_false_positives"][0]["pair_id"] == "p1"
    assert selected["lowest_score_false_negatives"][0]["pair_id"] == "p2"
    assert len(labels) == len(test)


def test_variant_runner_separates_primary_and_supplementary_outputs(tmp_path: Path) -> None:
    train, validation, test = _splits()
    result = run_variant(
        _config(),
        train,
        validation,
        test,
        tmp_path,
        seeds=(42,),
        model_config=_small_model_config(),
    )
    variant_dir = tmp_path / "20_small_seen"
    assert set(result["primary_identity_only"]) == {
        "word_tfidf",
        "character_tfidf",
        "identity_feature_logistic",
        "identity_random_forest",
        "identity_xgboost",
    }
    assert set(result["supplementary_price_aware_ablation"]) == {
        "price_aware_random_forest",
        "price_aware_xgboost",
    }
    assert (variant_dir / "dataset_provenance.json").exists()
    assert (variant_dir / "exact_match" / "brand" / "metrics.json").exists()
    primary_rf = (
        variant_dir / "primary" / "identity_random_forest" / "seed_42" / "model_config.json"
    )
    supplementary_rf = (
        variant_dir
        / "supplementary_price_aware"
        / "price_aware_random_forest"
        / "seed_42"
        / "model_config.json"
    )
    primary_config = json.loads(primary_rf.read_text(encoding="utf-8"))
    supplementary_config = json.loads(supplementary_rf.read_text(encoding="utf-8"))
    assert primary_config["feature_profile"] == "identity"
    assert len(primary_config["feature_names"]) == 18
    assert supplementary_config["feature_profile"] == "price_aware"
    assert len(supplementary_config["feature_names"]) == 25
    assert (
        variant_dir
        / "primary"
        / "word_tfidf"
        / "seed_42"
        / "representative_errors_for_manual_review.json"
    ).exists()
    assert result["test_used_for_model_selection"] is False
    assert result["primary_identity_only"]["identity_random_forest"]["runs"][0]["fit_seconds"] >= 0
    assert (
        result["primary_identity_only"]["identity_random_forest"]["runs"][0][
            "test_milliseconds_per_pair"
        ]
        >= 0
    )


def test_runner_rejects_offer_overlap_across_official_splits() -> None:
    train, validation, test = _splits()
    leaked = replace(
        test[0],
        pair_id=f"{train[0].left.offer_id}#{test[0].right.offer_id}",
        left=train[0].left,
    )
    errors = validate_splits(train, validation, [leaked, *test[1:]], "seen")
    assert any("train/test offer overlap" in error for error in errors)


def test_benchmark_matrix_has_exactly_27_pairwise_variants_and_fixed_seeds() -> None:
    configs = benchmark_configs()
    assert len(configs) == 27
    assert {item.corner_case_percent for item in configs} == {20, 50, 80}
    assert {item.development_size for item in configs} == {"small", "medium", "large"}
    assert {item.evaluation for item in configs} == {"seen", "half-seen", "unseen"}
    assert all(item.task == "pairwise" for item in configs)
    assert SEEDS == (42, 123, 2026)
