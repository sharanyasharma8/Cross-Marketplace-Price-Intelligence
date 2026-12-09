# ruff: noqa: E501
# Long Markdown strings in this module are report text, not executable statement layout.
from __future__ import annotations

from typing import Any

import pytest

from product_resolution.experiments.comparison_report import render_comparison_report


def _model(name: str) -> dict[str, Any]:
    return {
        "model_checkpoint": name,
        "revision": "revision",
        "tokenizer_class": "TestTokenizer",
        "tokenizer_files_sha256": {"tokenizer.json": "tokenizer-hash"},
        "training_history": {
            "best_epoch": 2,
            "epochs_completed": 2,
            "best_validation_metrics": {
                "precision": 0.72,
                "recall": 0.68,
                "f1": 0.70,
                "pr_auc": 0.61,
                "roc_auc": 0.72,
            },
        },
        "validation": {
            "sample_count": 4,
            "fit_split": "validation",
            "calibration_method": "temperature_scaling",
            "temperature": 1.2,
            "calibration_metrics": {
                "brier_score": 0.18,
                "log_loss": 0.55,
                "expected_calibration_error": 0.04,
            },
            "decision_policy": {"match_threshold": 0.8, "reject_threshold": 0.2},
        },
        "test": {
            "confusion_matrix": {
                "true_negative": 2,
                "false_positive": 0,
                "false_negative": 0,
                "true_positive": 2,
            },
            "decision_distribution": {
                "automatic_match": {"rate": 0.5},
                "manual_review": {"rate": 0.25},
                "reject": {"rate": 0.25},
            },
            "negative_strata": {
                "hard_negative": {
                    "negative_count": 1,
                    "false_positive_count": 0,
                    "false_positive_rate": 0.0,
                },
                "random_negative": {
                    "negative_count": 1,
                    "false_positive_count": 0,
                    "false_positive_rate": 0.0,
                },
            },
            "risk_coverage": [
                {
                    "coverage": 0.25,
                    "accepted": 1,
                    "risk": 0.0,
                    "false_positives": 0,
                    "false_negatives": 0,
                },
                {
                    "coverage": 0.50,
                    "accepted": 2,
                    "risk": 0.0,
                    "false_positives": 0,
                    "false_negatives": 0,
                },
                {
                    "coverage": 0.75,
                    "accepted": 3,
                    "risk": 0.0,
                    "false_positives": 0,
                    "false_negatives": 0,
                },
                {
                    "coverage": 1.0,
                    "accepted": 4,
                    "risk": 0.0,
                    "false_positives": 0,
                    "false_negatives": 0,
                },
            ],
            "error_analysis": {"difficult_product_pairs": []},
        },
        "test_metrics_summary": {
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "pr_auc": 1.0,
            "roc_auc": 1.0,
            "brier_score": 0.1,
            "log_loss": 0.2,
            "expected_calibration_error": 0.03,
        },
        "engineering": {
            "parameter_count": 1000,
            "checkpoint_size_bytes": 4096,
            "training_seconds": 120.0,
            "inference": {
                "latency_ms_per_pair": 1.0,
                "throughput_pairs_per_second": 1000.0,
            },
        },
        "model_state_sha256": "model-state-hash",
        "checkpoint_manifest_sha256": "manifest-hash",
        "local_checkpoint_reload_passed": True,
    }


def _summary(torch_version: str = "2.6.0+cpu") -> dict[str, Any]:
    return {
        "status": "completed",
        "workflow": {
            "run_id": "48152872502",
            "source_branch": "integration/account-4-transformer-workflow",
            "source_commit": "8d8a50f08329b6eee7532ba25ebd20f076ea34a1",
        },
        "dataset": {
            "configuration": {
                "task": "pairwise",
                "corner_case_percent": 80,
                "development_size": "small",
                "evaluation": "unseen",
            },
            "archive": {"sha256": "archive-hash", "size_bytes": 100},
            "partitions": {
                "train": "train-hash",
                "validation": "validation-hash",
                "test": "test-hash",
            },
            "observed_counts": {
                "train": 2500,
                "validation": 2500,
                "test": 4500,
                "test_positive": 500,
                "test_negative": 4000,
            },
        },
        "training_config": {
            "seed": 42,
            "epochs": 2,
            "patience": 1,
            "learning_rate": 0.00002,
            "weight_decay": 0.01,
            "gradient_clip": 1.0,
        },
        "shared_model_config": {
            "max_length": 128,
            "batch_size": 16,
            "pooling": "mean",
        },
        "decision_costs": {
            "false_positive_cost": 5.0,
            "false_negative_cost": 1.0,
            "review_cost": 0.25,
        },
        "comparison_config_sha256": "config-hash",
        "test_pair_predictions_sha256": "predictions-hash",
        "models": {
            "distilbert": _model("distilbert-base-uncased"),
            "roberta": _model("FacebookAI/roberta-base"),
        },
        "paired_bootstrap": {
            "valid_repetitions": 1000,
            "seed": 2026,
            "metrics": {
                "pr_auc": {
                    "point_difference_roberta_minus_distilbert": 0.01,
                    "ci95_low": -0.02,
                    "ci95_high": 0.03,
                }
            },
        },
        "environment": {
            "python_version": "3.11.10",
            "torch_version": torch_version,
            "transformers_version": "4.50.0",
            "numpy_version": "2.2.0",
            "peak_memory_note": "Peak memory not comparably measured.",
        },
        "test_pair_predictions": [],
    }


def _config() -> dict[str, Any]:
    return {
        "dataset": {
            "approved_matrix": {"workflow_run_id": 1, "artifact_id": 2},
        },
        "models": {
            "distilbert": {
                "model_checkpoint": "distilbert-base-uncased",
                "revision": "revision",
            },
            "roberta": {
                "model_checkpoint": "FacebookAI/roberta-base",
                "revision": "revision",
            },
        },
    }


def test_report_uses_stored_torch_version_attribute_value() -> None:
    report = render_comparison_report(_summary("2.6.0+cpu"), _config())

    assert "PyTorch 2.6.0+cpu" in report
    assert "training-seed variability" in report
    assert "risk-coverage" in report.lower()
    assert "RoBERTa minus DistilBERT" in report


def test_report_refuses_unfinished_or_unfitted_comparison() -> None:
    summary = _summary()
    summary["status"] = "running"
    with pytest.raises(ValueError, match="completed comparison summary"):
        render_comparison_report(summary, _config())

    summary = _summary()
    summary["models"]["roberta"]["validation"]["fit_split"] = "test"
    with pytest.raises(ValueError, match="validation-only"):
        render_comparison_report(summary, _config())


def test_experiment_runner_uses_torch_version_as_an_attribute() -> None:
    from pathlib import Path

    runner = Path("scripts/run_transformer_model_comparison.py").read_text(encoding="utf-8")
    assert '"torch_version": torch.__version' in runner
    assert "torch.__version()" not in runner


def test_report_calls_out_zero_automatic_matches_at_frozen_thresholds() -> None:
    summary = _summary()
    for name, review_rate, reject_rate in (
        ("distilbert", 0.414, 0.586),
        ("roberta", 0.272, 0.728),
    ):
        summary["models"][name]["test"]["confusion_matrix"] = {
            "true_negative": 2,
            "false_positive": 0,
            "false_negative": 2,
            "true_positive": 0,
        }
        summary["models"][name]["test"]["decision_distribution"] = {
            "automatic_match": {"rate": 0.0},
            "manual_review": {"rate": review_rate},
            "reject": {"rate": reject_rate},
        }

    report = render_comparison_report(summary, _config())

    assert "zero automatic matches and zero true positives" in report
    assert "policies were not retuned on test" in report
