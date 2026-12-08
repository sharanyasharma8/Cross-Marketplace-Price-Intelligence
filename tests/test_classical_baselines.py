from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import issparse

from product_resolution.classical.evaluation import binary_metrics, select_threshold
from product_resolution.classical.exact import exact_match_predictions
from product_resolution.classical.models import fit_random_forest, fit_xgboost
from product_resolution.classical.normalization import numeric_specs
from product_resolution.classical.runner import benchmark_configs, run_variant
from product_resolution.classical.structured import (
    FEATURE_NAMES,
    build_structured_features,
    pair_features,
)
from product_resolution.classical.tfidf import TfidfFeatureBuilder, fit_tfidf_model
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
    train = []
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
    # Keep a modest but non-trivial negative-class skew to exercise training-only
    # imbalance handling in the learned baselines.
    for index in (12, 13, 14):
        train.append(
            _pair(
                "train",
                index,
                0,
                title_left=f"Acme X{300 + index} Wireless Headphones 512GB",
                title_right=f"Other Z{400 + index} Portable Speaker 64GB",
                brand_right="Other",
                description_right="Portable speaker 64GB",
                hard_negative=index % 2 == 0,
            )
        )
    return train, validation, test


def test_exact_rules_are_deterministic_and_require_nonmissing_values() -> None:
    exact = _pair("test", 1, 1)
    missing_brand = _pair("test", 2, 0, brand_left=None, brand_right=None)
    predictions = exact_match_predictions([exact, missing_brand])
    assert predictions["brand"].tolist() == [1, 0]
    assert predictions["title"].tolist() == [0, 0]
    assert predictions["brand_and_title"].tolist() == [0, 0]
    assert predictions["model_number"].tolist() == [1, 1]


def test_structured_features_cover_missingness_currency_and_specifications() -> None:
    pair = _pair(
        "train",
        1,
        0,
        brand_left=None,
        description_left=None,
        title_right="Acme X200 Wireless Headphones 256GB",
        right_currency="EUR",
    )
    features = pair_features(pair)
    assert tuple(features) == FEATURE_NAMES
    assert features["brand_missing_left"] == 1.0
    assert features["description_missing_left"] == 1.0
    assert not any("price" in name or "currency" in name for name in features)
    changed_prices = _pair(
        "train",
        1,
        0,
        brand_left=None,
        description_left=None,
        title_right="Acme X200 Wireless Headphones 256GB",
        left_price="0.01",
        right_price="999999.99",
        left_currency="EUR",
        right_currency="JPY",
    )
    assert pair_features(changed_prices) == features
    assert numeric_specs("1.5 L") == {"1.5l"}
    matrix = build_structured_features([pair])
    assert matrix.shape == (1, len(FEATURE_NAMES))
    assert np.isfinite(matrix).all()


def test_tfidf_is_sparse_and_fits_vocabulary_from_training_only() -> None:
    train = [_pair("train", 1, 1), _pair("train", 2, 0, title_right="Different Product 22GB")]
    validation = [
        _pair(
            "validation",
            3,
            1,
            title_left="Zebroid Rare Term",
            title_right="Zebroid Rare Term",
        )
    ]
    builder = TfidfFeatureBuilder.create().fit(train)
    before = builder.vocabulary_sizes()
    matrix = builder.transform(validation)
    after = builder.vocabulary_sizes()
    assert issparse(matrix)
    assert matrix.shape == (1, 12)
    assert before == after
    assert "zebroid" not in builder.vectorizers["title_word"].vocabulary_


def test_metric_values_match_hand_calculation() -> None:
    metrics = binary_metrics(np.array([1, 1, 0, 0]), np.array([0.9, 0.2, 0.8, 0.1]), 0.5)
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


def test_metadata_identifiers_and_labels_do_not_enter_features() -> None:
    pair = _pair("train", 1, 1)
    original = build_structured_features([pair])
    changed = PairwiseExample(
        pair_id="different-pair-id",
        left=Offer(
            "different-left-id",
            pair.left.brand,
            pair.left.title,
            pair.left.description,
            pair.left.price,
            pair.left.price_currency,
            "different-entity-id",
            {"cluster_id": "different-cluster", "label": 0},
        ),
        right=Offer(
            "different-right-id",
            pair.right.brand,
            pair.right.title,
            pair.right.description,
            pair.right.price,
            pair.right.price_currency,
            "different-entity-id-2",
            {"cluster_id": "different-cluster-2", "label": 0},
        ),
        label=0,
        is_hard_negative=False,
        metadata=pair.metadata,
        source_fields={"cluster_id": "different-source-cluster"},
    )
    assert np.array_equal(original, build_structured_features([changed]))


def test_tfidf_training_is_reproducible() -> None:
    train, validation, _ = _splits()
    first = fit_tfidf_model(train, validation, seed=123)
    second = fit_tfidf_model(train, validation, seed=123)
    assert first.selected_c == second.selected_c
    assert first.threshold == second.threshold
    assert np.array_equal(first.predict_scores(validation), second.predict_scores(validation))


def test_tfidf_rejects_non_binary_targets_before_integer_conversion() -> None:
    train, validation, _ = _splits()
    invalid_train = [replace(train[0], label=0.5), *train[1:]]
    with pytest.raises(ValueError, match="labels must be binary"):
        fit_tfidf_model(invalid_train, validation, seed=42)


def test_random_forest_and_xgboost_accept_shared_pairwise_examples() -> None:
    train, validation, _ = _splits()
    rf_params = (
        {"n_estimators": 30, "max_depth": 8, "min_samples_leaf": 1, "max_features": "sqrt"},
    )
    rf = fit_random_forest(train, validation, seed=42, candidates=rf_params)
    rf_repeat = fit_random_forest(train, validation, seed=42, candidates=rf_params)
    xgb_params = (
        {"max_depth": 3, "learning_rate": 0.1, "subsample": 0.9, "colsample_bytree": 0.9},
    )
    xgb = fit_xgboost(
        train,
        validation,
        seed=42,
        early_stopping_rounds=5,
        candidates=xgb_params,
    )
    xgb_repeat = fit_xgboost(
        train,
        validation,
        seed=42,
        early_stopping_rounds=5,
        candidates=xgb_params,
    )
    assert rf.predict_scores(validation).shape == (len(validation),)
    assert np.array_equal(rf.predict_scores(validation), rf_repeat.predict_scores(validation))
    assert xgb.predict_scores(validation).shape == (len(validation),)
    assert np.allclose(xgb.predict_scores(validation), xgb_repeat.predict_scores(validation))
    assert set(rf.feature_importance()) == set(FEATURE_NAMES)
    assert xgb.feature_importance()
    assert rf.threshold >= 0.0 and xgb.threshold >= 0.0
    assert rf.classifier.class_weight == "balanced_subsample"
    assert xgb.parameters["scale_pos_weight"] == 1.5
    assert xgb.classifier.get_params()["n_jobs"] == 1


def test_variant_runner_saves_metrics_predictions_and_reproducible_artifacts(
    tmp_path: Path,
) -> None:
    train, validation, test = _splits()
    model_config = {
        "tfidf": {"c_values": [1.0]},
        "random_forest": {
            "candidates": [
                {
                    "n_estimators": 20,
                    "max_depth": 8,
                    "min_samples_leaf": 1,
                    "max_features": "sqrt",
                }
            ]
        },
        "xgboost": {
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
    }
    result = run_variant(
        _config(),
        train,
        validation,
        test,
        tmp_path,
        seeds=(42,),
        model_config=model_config,
    )
    variant_dir = tmp_path / "20_small_seen"
    assert set(result["models"]) == {"tfidf", "magellan_random_forest", "xgboost"}
    assert (variant_dir / "dataset_provenance.json").exists()
    assert (variant_dir / "exact_match" / "brand" / "predictions.jsonl").exists()
    assert (variant_dir / "tfidf" / "seed_42" / "model.joblib").exists()
    assert (variant_dir / "xgboost" / "seed_42" / "precision_recall_curve.png").exists()
    with (variant_dir / "tfidf" / "seed_42" / "predictions.jsonl").open() as stream:
        assert len([json.loads(line) for line in stream]) == len(test)

    # An identical completed variant is reused; different run inputs are not
    # allowed to silently overwrite the completed result directory.
    resumed = run_variant(
        _config(), train, validation, test, tmp_path, seeds=(42,), model_config=model_config
    )
    assert resumed["run_signature"] == result["run_signature"]
    with pytest.raises(FileExistsError, match="do not match this run"):
        run_variant(
            _config(), train, validation, test, tmp_path, seeds=(123,), model_config=model_config
        )

    missing_exact_artifact = variant_dir / "exact_match" / "brand" / "metrics.json"
    missing_exact_artifact.unlink()
    with pytest.raises(FileExistsError, match="missing artifacts"):
        run_variant(
            _config(), train, validation, test, tmp_path, seeds=(42,), model_config=model_config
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


def test_benchmark_matrix_has_exactly_27_pairwise_variants() -> None:
    configs = benchmark_configs()
    assert len(configs) == 27
    assert {item.corner_case_percent for item in configs} == {20, 50, 80}
    assert {item.development_size for item in configs} == {"small", "medium", "large"}
    assert {item.evaluation for item in configs} == {"seen", "half-seen", "unseen"}
    assert all(item.task == "pairwise" for item in configs)


def test_classical_matrix_is_declared_and_validated_from_configuration() -> None:
    project_root = Path(__file__).resolve().parents[1]
    actual_config = json.loads(
        (project_root / "config" / "classical_baselines.json").read_text(encoding="utf-8")
    )
    configured_variants = benchmark_configs(actual_config)
    assert len(configured_variants) == 27
    assert {
        (item.corner_case_percent, item.development_size, item.evaluation)
        for item in configured_variants
    } == {
        (corner, size, mode)
        for corner in (20, 50, 80)
        for size in ("small", "medium", "large")
        for mode in ("seen", "half-seen", "unseen")
    }

    matrix_config = {
        "benchmark_matrix": {
            "task": "pairwise",
            "corner_case_percentages": [20, 50, 80],
            "development_sizes": ["small", "medium", "large"],
            "evaluation_modes": ["seen", "half-seen", "unseen"],
            "expected_variants": 27,
        }
    }
    configs = benchmark_configs(matrix_config)
    assert len(configs) == 27
    assert (
        len(
            {(item.corner_case_percent, item.development_size, item.evaluation) for item in configs}
        )
        == 27
    )

    invalid = {
        "benchmark_matrix": {
            **matrix_config["benchmark_matrix"],
            "corner_case_percentages": [20, 50, 70],
        }
    }
    with pytest.raises(ValueError, match="corner_case_percentages"):
        benchmark_configs(invalid)

    unsafe_features = {
        "feature_policy": {
            "allowed_identity_fields": ["brand", "title", "description", "price"],
            "forbidden_predictive_fields": [
                "offer_id",
                "pair_id",
                "label",
                "cluster_id",
                "product_entity_id",
                "source_fields",
                "is_hard_negative",
                "price",
                "priceCurrency",
            ],
        }
    }
    with pytest.raises(ValueError, match="allow only"):
        benchmark_configs(unsafe_features)

    incomplete_forbidden_fields = {
        "feature_policy": {
            "allowed_identity_fields": ["brand", "title", "description"],
            "forbidden_predictive_fields": [
                "offer_id",
                "pair_id",
                "label",
                "cluster_id",
                "product_entity_id",
                "source_fields",
                "is_hard_negative",
                "price",
                "priceCurrency",
            ],
        }
    }
    with pytest.raises(ValueError, match="missing forbidden predictive fields"):
        benchmark_configs(incomplete_forbidden_fields)

    nondeterministic_xgboost = {"xgboost": {"n_jobs": -1}}
    with pytest.raises(ValueError, match="n_jobs must be 1"):
        benchmark_configs(nondeterministic_xgboost)

    unbalanced_logistic = {"tfidf": {"class_weight": None}}
    with pytest.raises(ValueError, match="must use class_weight='balanced'"):
        benchmark_configs(unbalanced_logistic)

    unbalanced_forest = {"random_forest": {"class_weight": None}}
    with pytest.raises(ValueError, match="balanced_subsample"):
        benchmark_configs(unbalanced_forest)


def test_structured_features_exclude_price_currency_and_source_metadata() -> None:
    baseline = _pair("train", 1, 1)
    altered = PairwiseExample(
        pair_id="unrelated-pair-id",
        left=_offer(
            "other-left-id",
            baseline.left.title,
            baseline.left.brand,
            baseline.left.description,
            "0.01",
            "EUR",
            "different-entity-left",
        ),
        right=_offer(
            "other-right-id",
            baseline.right.title,
            baseline.right.brand,
            baseline.right.description,
            "999999.99",
            "JPY",
            "different-entity-right",
        ),
        label=0,
        is_hard_negative=True,
        metadata=baseline.metadata,
        source_fields={
            "label": 0,
            "cluster_id": "changed-source-cluster",
            "price": "source-only-value",
            "url": "https://example.invalid/product",
        },
    )
    assert np.array_equal(
        build_structured_features([baseline]),
        build_structured_features([altered]),
    )


def test_binary_metrics_return_null_auc_for_single_class_and_reject_invalid_labels() -> None:
    one_class = binary_metrics(
        np.array([0, 0, 0]),
        np.array([0.1, 0.2, 0.3]),
        0.5,
    )
    assert one_class["pr_auc"] is None
    assert one_class["roc_auc"] is None
    with pytest.raises(ValueError, match="only 0 or 1"):
        binary_metrics(
            np.array([0, 0.5, 1]),
            np.array([0.1, 0.2, 0.3]),
            0.5,
        )


def test_runner_rejects_duplicate_or_negative_seeds(tmp_path: Path) -> None:
    train, validation, test = _splits()
    with pytest.raises(ValueError, match="unique"):
        run_variant(_config(), train, validation, test, tmp_path, seeds=(42, 42))
    with pytest.raises(ValueError, match="non-negative"):
        run_variant(_config(), train, validation, test, tmp_path, seeds=(-1,))
