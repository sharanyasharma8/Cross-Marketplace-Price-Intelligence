from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import issparse

from product_resolution.classical import runner as classical_runner
from product_resolution.classical.evaluation import (
    binary_metrics,
    representative_errors,
    select_threshold,
)
from product_resolution.classical.exact import RULE_NAMES, exact_match_predictions
from product_resolution.classical.models import fit_random_forest, fit_xgboost
from product_resolution.classical.normalization import numeric_specs
from product_resolution.classical.provenance import verify_approved_unseen_provenance
from product_resolution.classical.runner import (
    SEEDS,
    benchmark_configs,
    run_benchmark_matrix,
    run_variant,
    select_benchmark_configs,
)
from product_resolution.classical.shards import (
    EXPECTED_ARCHIVES,
    aggregate_shards,
    verify_cell_directory,
    write_cell_manifest,
)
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
    return BenchmarkConfig("pairwise", 20, "small", "unseen")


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
    # Keep test entity membership disjoint from both training and validation.
    isolated_test = []
    for row in test:
        entity = f"test-entity-{row.pair_id.split('#')[0].rsplit('-', 1)[-1]}"
        left_entity = entity if row.label == 1 else f"{entity}-left"
        right_entity = entity if row.label == 1 else f"{entity}-right"
        isolated_test.append(
            replace(
                row,
                left=replace(row.left, product_entity_id=left_entity),
                right=replace(row.right, product_entity_id=right_entity),
            )
        )
    return train, validation, isolated_test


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
    variant_dir = tmp_path / "20_small_unseen"
    assert set(result["models"]) == {
        "word_tfidf",
        "character_tfidf",
        "magellan_random_forest",
        "xgboost",
    }
    assert (variant_dir / "dataset_provenance.json").exists()
    assert (variant_dir / "exact_match" / "brand" / "predictions.jsonl").exists()
    assert (
        variant_dir / "exact_match" / "brand" / "representative_errors_for_manual_review.json"
    ).exists()
    assert (variant_dir / "word_tfidf" / "seed_42" / "model.joblib").exists()
    assert (variant_dir / "character_tfidf" / "seed_42" / "model.joblib").exists()
    assert (variant_dir / "xgboost" / "seed_42" / "precision_recall_curve.png").exists()
    for model_name in result["models"]:
        run = result["models"][model_name]["runs"][0]
        assert run["timing"]["fit_seconds_including_validation_selection"] >= 0
        assert run["timing"]["test_inference_seconds"] >= 0
        assert run["test_milliseconds_per_pair"] >= 0
        assert run["test_pairs_per_second"] is None or run["test_pairs_per_second"] >= 0
        seed_dir = variant_dir / model_name / "seed_42"
        representative_error_path = seed_dir / "representative_errors_for_manual_review.json"
        assert representative_error_path.exists()
        assert (variant_dir / model_name / "seed_42" / "timing.json").exists()
    with (variant_dir / "word_tfidf" / "seed_42" / "predictions.jsonl").open() as stream:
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
    errors = validate_splits(train, validation, [leaked, *test[1:]], "unseen")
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


@pytest.mark.parametrize(
    ("evaluation_modes", "expected_count", "full_matrix"),
    [(None, 9, False), (("unseen",), 9, False)],
)
def test_matrix_runner_defaults_to_and_preserves_only_the_approved_unseen_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    evaluation_modes: tuple[str, ...] | None,
    expected_count: int,
    full_matrix: bool,
) -> None:
    base_splits = _splits()
    loaded_variants: list[str] = []
    fitted_variants: list[str] = []

    def load_split(config: BenchmarkConfig, split: str) -> list[PairwiseExample]:
        loaded_variants.append(
            f"{config.corner_case_percent}_{config.development_size}_{config.evaluation}"
        )
        base = base_splits[{"train": 0, "validation": 1, "test": 2}[split]]
        return [
            replace(
                item,
                metadata=BenchmarkSplitMetadata(
                    config,
                    split,
                    f"{config.corner_case_percent}_{config.development_size}_{split}.jsonl",
                    f"{config.corner_case_percent}-{config.development_size}-{split}-sha",
                ),
            )
            for item in base
        ]

    def fake_run_variant(
        config: BenchmarkConfig,
        train: list[PairwiseExample],
        validation: list[PairwiseExample],
        test: list[PairwiseExample],
        output_root: Path,
        seeds: tuple[int, ...] = (42,),
        model_config: dict[str, object] | None = None,
        overwrite: bool = False,
        archive_provenance: dict[str, object] | None = None,
    ) -> dict[str, object]:
        variant = f"{config.corner_case_percent}_{config.development_size}_{config.evaluation}"
        fitted_variants.append(variant)
        metrics = {
            "n_examples": 4,
            "positive_support": 2,
            "negative_support": 2,
            "predicted_positive": 2,
            "predicted_negative": 2,
            "precision": 0.5,
            "recall": 0.5,
            "f1": 0.5,
            "pr_auc": 0.5,
            "roc_auc": 0.5,
            "false_positive_rate": 0.5,
            "false_negative_rate": 0.5,
            "confusion_matrix": {"tn": 1, "fp": 1, "fn": 1, "tp": 1},
        }
        diagnostics = {
            "hard_negative": {"count": 2, "false_positives": 1, "false_positive_rate": 0.5},
            "random_negative": {"count": 2, "false_positives": 1, "false_positive_rate": 0.5},
        }
        summary = {
            metric: {"mean": 0.5, "std": 0.0, "runs": 1}
            for metric in (
                "precision",
                "recall",
                "f1",
                "pr_auc",
                "roc_auc",
                "false_positive_rate",
                "false_negative_rate",
                "fit_seconds",
                "inference_seconds",
                "test_milliseconds_per_pair",
                "test_pairs_per_second",
            )
        }
        model_result = {
            "runs": [
                {
                    "seed": 42,
                    "test": metrics,
                    "error_examples": [],
                    "negative_diagnostics": diagnostics,
                }
            ],
            "summary": summary,
        }
        return {
            "exact_match": {},
            "models": {
                "word_tfidf": model_result,
                "character_tfidf": model_result,
                "magellan_random_forest": model_result,
                "xgboost": model_result,
            },
        }

    monkeypatch.setattr(classical_runner, "validate_splits", lambda *args, **kwargs: [])
    monkeypatch.setattr(classical_runner, "run_variant", fake_run_variant)
    output_root = tmp_path / ("explicit" if evaluation_modes else "default")
    results = run_benchmark_matrix(
        load_split,
        output_root,
        seeds=(42,),
        model_config={},
        evaluation_modes=evaluation_modes,  # type: ignore[arg-type]
    )

    assert len(results) == expected_count
    assert len(set(fitted_variants)) == expected_count
    assert len(set(loaded_variants)) == expected_count
    manifest = json.loads((output_root / "matrix_manifest.json").read_text(encoding="utf-8"))
    assert manifest["expected_variant_count"] == expected_count
    assert manifest["full_matrix_expected_variant_count"] == 27
    assert manifest["is_full_matrix"] is full_matrix
    assert manifest["full_matrix_complete"] is full_matrix
    assert manifest["status"] == "complete"
    assert manifest["evaluation_modes"] == ["unseen"]
    assert len(manifest["expected_variants"]) == 9
    assert manifest["full_matrix_complete"] is False
    report = (output_root / "classical_comparison_report.md").read_text(encoding="utf-8")
    assert "Selected configurations completed: 9 / 9" in report
    assert "Full 27-cell matrix completed: no" in report


def test_evaluation_subset_selection_keeps_official_27_cell_definition() -> None:
    full = benchmark_configs()
    unseen = select_benchmark_configs(evaluation_modes=("unseen",))
    default_unseen = select_benchmark_configs()
    assert len(full) == 27
    assert len(unseen) == 9
    assert default_unseen == unseen
    assert {item.evaluation for item in unseen} == {"unseen"}
    assert {(item.corner_case_percent, item.development_size) for item in unseen} == {
        (corner, size) for corner in (20, 50, 80) for size in ("small", "medium", "large")
    }
    with pytest.raises(ValueError, match="unique"):
        select_benchmark_configs(evaluation_modes=("unseen", "unseen"))
    with pytest.raises(ValueError, match="Unsupported evaluation"):
        select_benchmark_configs(evaluation_modes=("other",))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Only the unseen"):
        select_benchmark_configs(evaluation_modes=("seen",))
    with pytest.raises(ValueError, match="Only the unseen"):
        select_benchmark_configs(evaluation_modes=("half-seen",))


def test_approved_archive_provenance_requires_exactly_nine_unseen_configs(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="exactly the nine unseen"):
        verify_approved_unseen_provenance(tmp_path / "extracted", benchmark_configs()[:8])


def test_independent_tfidf_modes_keep_train_only_vocabularies() -> None:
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
    character_builder = TfidfFeatureBuilder.create(feature_mode="character").fit(train)

    assert set(word_builder.vectorizers) == {
        "brand_word",
        "title_word",
        "description_word",
    }
    assert set(character_builder.vectorizers) == {
        "brand_character",
        "title_character",
        "description_character",
    }
    assert all(name.endswith("_word_tfidf_cosine") for name in word_builder.feature_names)
    assert all(name.endswith("_character_tfidf_cosine") for name in character_builder.feature_names)
    assert "zebroid" not in word_builder.vectorizers["title_word"].vocabulary_
    assert "zebroid" not in character_builder.vectorizers["title_character"].vocabulary_
    assert word_builder.transform(validation).shape == (1, 3)
    assert character_builder.transform(validation).shape == (1, 3)


def test_representative_errors_are_bounded_and_ordered_for_review() -> None:
    errors = [
        {"error_type": "false_positive", "score": score, "pair_id": str(score)}
        for score in (0.51, 0.99, 0.75)
    ] + [
        {"error_type": "false_negative", "score": score, "pair_id": str(score)}
        for score in (0.49, 0.01, 0.2)
    ]
    selected = representative_errors(errors, limit_per_type=2)
    assert [item["score"] for item in selected["highest_confidence_false_positives"]] == [
        0.99,
        0.75,
    ]
    assert [item["score"] for item in selected["lowest_score_false_negatives"]] == [0.01, 0.2]
    assert selected["human_review_required"] is True
    with pytest.raises(ValueError, match="non-negative"):
        representative_errors(errors, limit_per_type=-1)


def _shard_contract_result() -> dict[str, object]:
    config = select_benchmark_configs(evaluation_modes=("unseen",))[0]
    variant = f"{config.corner_case_percent}_{config.development_size}_{config.evaluation}"
    metrics = {
        "n_examples": 4,
        "positive_support": 2,
        "negative_support": 2,
        "predicted_positive": 2,
        "predicted_negative": 2,
        "precision": 0.5,
        "precision_denominator_tp_plus_fp": 2,
        "recall": 0.5,
        "recall_denominator_tp_plus_fn": 2,
        "f1": 0.5,
        "pr_auc": 0.5,
        "pr_auc_definition": "average_precision_score",
        "roc_auc": 0.5,
        "false_positive_rate": 0.5,
        "false_positive_rate_denominator_fp_plus_tn": 2,
        "false_negative_rate": 0.5,
        "false_negative_rate_denominator_fn_plus_tp": 2,
        "threshold": 0.5,
        "confusion_matrix": {"tn": 1, "fp": 1, "fn": 1, "tp": 1},
    }
    diagnostics = {
        "hard_negative": {
            "count": 1,
            "false_positives": 1,
            "false_positive_rate": 1.0,
        },
        "random_negative": {
            "count": 1,
            "false_positives": 0,
            "false_positive_rate": 0.0,
        },
    }
    representative = {
        "human_review_required": True,
        "highest_confidence_false_positives": [],
        "lowest_score_false_negatives": [],
    }
    exact_timing = {
        "validation_exact_seconds_all_rules": 0.01,
        "test_inference_seconds_all_rules": 0.01,
        "test_milliseconds_per_pair_all_rules": 2.5,
        "test_pairs_per_second_all_rules": 400.0,
        "test_pair_count": 4,
    }
    exact = {
        rule: {
            "validation": metrics,
            "test": metrics,
            "error_examples": [],
            "representative_errors_for_manual_review": representative,
            "negative_diagnostics": diagnostics,
            "timing": exact_timing,
        }
        for rule in RULE_NAMES
    }
    model_names = (
        "word_tfidf",
        "character_tfidf",
        "magellan_random_forest",
        "xgboost",
    )
    models = {}
    for model_name in model_names:
        models[model_name] = {
            "runs": [
                {
                    "seed": seed,
                    "feature_mode": (
                        "word"
                        if model_name == "word_tfidf"
                        else "character"
                        if model_name == "character_tfidf"
                        else None
                    ),
                    "validation": metrics,
                    "test": metrics,
                    "error_examples": [],
                    "representative_errors_for_manual_review": representative,
                    "negative_diagnostics": diagnostics,
                    "timing": {
                        "fit_seconds_including_validation_selection": 1.0,
                        "test_inference_seconds": 0.1,
                        "test_milliseconds_per_pair": 25.0,
                        "test_pairs_per_second": 40.0,
                    },
                }
                for seed in SEEDS
            ]
        }

    partitions = {}
    split_sources = {}
    for split_name in ("train", "validation", "test"):
        digest = f"{split_name}-partition-sha256"
        path = f"official/20pair/{variant}_{split_name}.json.gz"
        partitions[split_name] = {"path": path, "rows": 4, "sha256": digest}
        split_sources[split_name] = {
            "source_files": [path],
            "source_sha256": [digest],
            "rows": 4,
        }
    return {
        "status": "complete",
        "run_signature": "a" * 64,
        "benchmark": config.__dict__,
        "seeds": list(SEEDS),
        "model_config": {
            "feature_policy": {"allowed_identity_fields": ["brand", "title", "description"]}
        },
        "implementation": {
            "source_file_sha256": {"runner.py": "b" * 64},
            "package_versions": {"numpy": "2.0"},
        },
        "dataset_provenance": {
            "archive": {
                "name": "20pair",
                "sha256": EXPECTED_ARCHIVES["20pair"],
            },
            "partitions": partitions,
            "splits": split_sources,
        },
        "exact_match": exact,
        "models": models,
    }


def _write_shard_fixture(cell_dir: Path) -> None:
    import json

    def write_prediction_fixture(path: Path) -> None:
        rows = [json.dumps({"label": 1}) for _ in range(4)]
        newline = chr(10)
        path.write_text(newline.join(rows) + newline, encoding="utf-8")

    result = _shard_contract_result()
    cell_dir.mkdir(parents=True, exist_ok=True)
    (cell_dir / "variant_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (cell_dir / "variant_progress.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "run_signature": result["run_signature"],
                "stage": "complete",
            }
        ),
        encoding="utf-8",
    )
    exact_files = (
        "predictions.jsonl",
        "metrics.json",
        "validation_metrics.json",
        "error_examples.json",
        "representative_errors_for_manual_review.json",
        "negative_diagnostics.json",
        "timing.json",
        "precision_recall_curve.json",
        "precision_recall_curve.png",
        "confusion_matrix.json",
        "confusion_matrix.png",
    )
    for rule, exact_result in result["exact_match"].items():
        rule_dir = cell_dir / "exact_match" / rule
        rule_dir.mkdir(parents=True, exist_ok=True)
        exact_payloads = {
            "metrics.json": exact_result["test"],
            "validation_metrics.json": exact_result["validation"],
            "error_examples.json": exact_result["error_examples"],
            "representative_errors_for_manual_review.json": (
                exact_result["representative_errors_for_manual_review"]
            ),
            "negative_diagnostics.json": exact_result["negative_diagnostics"],
            "timing.json": exact_result["timing"],
        }
        for filename in exact_files:
            path = rule_dir / filename
            if filename in exact_payloads:
                path.write_text(json.dumps(exact_payloads[filename]), encoding="utf-8")
            elif filename == "predictions.jsonl":
                write_prediction_fixture(path)
            else:
                path.write_text("fixture", encoding="utf-8")
    model_files = (
        "model.joblib",
        "predictions.jsonl",
        "metrics.json",
        "validation_metrics.json",
        "error_examples.json",
        "representative_errors_for_manual_review.json",
        "negative_diagnostics.json",
        "timing.json",
        "model_config.json",
        "precision_recall_curve.json",
        "precision_recall_curve.png",
        "confusion_matrix.json",
        "confusion_matrix.png",
    )
    for model_name, model_result in result["models"].items():
        for run in model_result["runs"]:
            seed = run["seed"]
            model_dir = cell_dir / model_name / f"seed_{seed}"
            model_dir.mkdir(parents=True, exist_ok=True)
            payloads = {
                "metrics.json": run["test"],
                "validation_metrics.json": run["validation"],
                "error_examples.json": run["error_examples"],
                "representative_errors_for_manual_review.json": (
                    run["representative_errors_for_manual_review"]
                ),
                "negative_diagnostics.json": run["negative_diagnostics"],
                "timing.json": run["timing"],
                "model_config.json": {"model": model_name, "seed": seed},
            }
            for filename in model_files:
                path = model_dir / filename
                if filename in payloads:
                    path.write_text(json.dumps(payloads[filename]), encoding="utf-8")
                elif filename == "predictions.jsonl":
                    write_prediction_fixture(path)
                else:
                    path.write_text("fixture", encoding="utf-8")


def test_signed_cell_artifact_detects_tampering(tmp_path: Path) -> None:
    variant = "20_small_unseen"
    cell_dir = tmp_path / variant
    _write_shard_fixture(cell_dir)
    manifest = write_cell_manifest(cell_dir)
    assert manifest["variant"] == variant
    assert manifest["seeds"] == list(SEEDS)
    valid, reasons, result = verify_cell_directory(cell_dir, variant)
    assert valid, reasons
    assert result is not None

    target = cell_dir / "word_tfidf" / "seed_42" / "predictions.jsonl"
    target.write_text("x" * target.stat().st_size, encoding="utf-8")
    valid, reasons, result = verify_cell_directory(cell_dir, variant)
    assert not valid
    assert result is None
    assert any("hash changed" in reason for reason in reasons)


def test_shard_aggregator_records_incomplete_cells_without_publishing_report(
    tmp_path: Path,
) -> None:
    project_root = Path(__file__).resolve().parents[1]
    model_config = json.loads(
        (project_root / "config" / "classical_baselines.json").read_text(encoding="utf-8")
    )
    shard_root = tmp_path / "cells"
    output_root = tmp_path / "aggregate"
    cell_dir = shard_root / "20_small_unseen"
    _write_shard_fixture(cell_dir)
    write_cell_manifest(cell_dir)

    manifest = aggregate_shards(shard_root, output_root, model_config)
    assert manifest["status"] == "incomplete"
    assert manifest["expected_variant_count"] == 9
    assert manifest["completed_variant_count"] == 1
    assert manifest["completed_variants"] == ["20_small_unseen"]
    assert len(manifest["missing_variants"]) == 8
    assert len(manifest["blocked_variants"]) == 18
    assert manifest["full_matrix_complete"] is False
    assert not (output_root / "CLASSICAL_UNSEEN_RESULTS.md").exists()
    assert not (output_root / "word_tfidf_results.json").exists()
