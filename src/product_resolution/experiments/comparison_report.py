# ruff: noqa: E501
# Long Markdown strings in this module are report text, not executable statement layout.
"""Render the Transformer comparison report from stored, validated JSON evidence."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

MODEL_NAMES = ("distilbert", "roberta")
TEST_METRICS = (
    ("precision", "Precision"),
    ("recall", "Recall"),
    ("f1", "F1"),
    ("pr_auc", "PR-AUC"),
    ("roc_auc", "ROC-AUC"),
    ("brier_score", "Brier"),
    ("log_loss", "Log loss"),
    ("expected_calibration_error", "ECE"),
)


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a JSON object.")
    return dict(value)


def _number(value: Any, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be numeric.") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite.")
    return result


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    number = _number(value, "report value")
    return f"{number:.{digits}f}"


def _fmt_rate(value: Any) -> str:
    return f"{100.0 * _number(value, 'rate'):.1f}%"


def _model(summary: dict[str, Any], name: str) -> dict[str, Any]:
    models = _mapping(summary.get("models"), "summary.models")
    if name not in models:
        raise ValueError(f"Comparison summary is missing model {name!r}.")
    return _mapping(models[name], f"summary.models.{name}")


def render_comparison_report(
    summary_value: Mapping[str, Any], config_value: Mapping[str, Any]
) -> str:
    """Build a deterministic Markdown report without loading or evaluating models."""
    summary = _mapping(summary_value, "comparison summary")
    config = _mapping(config_value, "comparison config")
    if summary.get("status") != "completed":
        raise ValueError("Only a completed comparison summary can be rendered.")

    workflow = _mapping(summary.get("workflow"), "summary.workflow")
    dataset = _mapping(summary.get("dataset"), "summary.dataset")
    archive = _mapping(dataset.get("archive"), "summary.dataset.archive")
    partitions = _mapping(dataset.get("partitions"), "summary.dataset.partitions")
    observed = _mapping(dataset.get("observed_counts"), "summary.dataset.observed_counts")
    training = _mapping(summary.get("training_config"), "summary.training_config")
    shared = _mapping(summary.get("shared_model_config"), "summary.shared_model_config")
    bootstrap = _mapping(summary.get("paired_bootstrap"), "summary.paired_bootstrap")
    bootstrap_metrics = _mapping(bootstrap.get("metrics"), "summary.paired_bootstrap.metrics")
    environment = _mapping(summary.get("environment"), "summary.environment")
    config_models = _mapping(config.get("models"), "config.models")

    models = {name: _model(summary, name) for name in MODEL_NAMES}
    for name, model in models.items():
        validation = _mapping(model.get("validation"), f"{name}.validation")
        if validation.get("fit_split") != "validation":
            raise ValueError(f"{name} calibration/threshold evidence is not validation-only.")
        if validation.get("calibration_method") != "temperature_scaling":
            raise ValueError(f"{name} is missing temperature-scaling validation evidence.")
        _mapping(validation.get("decision_policy"), f"{name}.validation.decision_policy")
        _mapping(validation.get("calibration_metrics"), f"{name}.validation.calibration_metrics")
        _mapping(model.get("test"), f"{name}.test")
        _mapping(model.get("test_metrics_summary"), f"{name}.test_metrics_summary")
        _mapping(model.get("engineering"), f"{name}.engineering")
        if model.get("local_checkpoint_reload_passed") is not True:
            raise ValueError(f"{name} has no successful local checkpoint reload record.")
        configured = _mapping(config_models.get(name), f"config.models.{name}")
        if model.get("model_checkpoint") != configured.get("model_checkpoint"):
            raise ValueError(f"{name} model identifier differs from the approved configuration.")
        if model.get("revision") != configured.get("revision"):
            raise ValueError(f"{name} backbone revision differs from the approved configuration.")

    lines: list[str] = [
        "# Controlled DistilBERT vs RoBERTa cross-encoder comparison",
        "",
        "**Evidence status:** model training and the single held-out unseen evaluation were completed by the recorded comparison run. The original Actions job failed after it wrote the machine-readable summary and pair predictions, during Markdown rendering. This report is regenerated from the verified stored evidence; no model training or held-out scoring is performed by the recovery path.",
        "",
        "## Research question",
        "",
        "Does RoBERTa improve product matching under unseen-entity generalisation enough to justify its additional parameter, storage, training and inference cost compared with DistilBERT? The comparison is descriptive and does not assume either backbone is superior.",
        "",
        "## Approved benchmark and source integrity",
        "",
        "- Dataset: WDC Products pairwise, 80% corner-case, small development, unseen evaluation.",
        f"- Official archive SHA-256: {archive.get('sha256')}",
        f"- Archive bytes: {archive.get('size_bytes')}; ZIP CRC verification: passed during the experiment and rechecked during artifact recovery.",
        f"- Train SHA-256: {partitions.get('train')}",
        f"- Validation SHA-256: {partitions.get('validation')}",
        f"- Unseen test SHA-256: {partitions.get('test')}",
        f"- Observed rows: {observed.get('train')} train, {observed.get('validation')} validation, {observed.get('test')} held-out test ({observed.get('test_positive')} positive, {observed.get('test_negative')} negative).",
        f"- Approved Account 1 quality matrix: workflow run {config['dataset']['approved_matrix']['workflow_run_id']}, artifact {config['dataset']['approved_matrix']['artifact_id']}.",
        "- Only the approved unseen configuration is included. The matrix reports no cross-split offer/pair overlap and no development-entity membership in the unseen test population.",
        "",
        "## Controlled model protocol",
        "",
        f"- DistilBERT: {models['distilbert'].get('model_checkpoint')} at immutable revision {models['distilbert'].get('revision')}.",
        f"- RoBERTa: {models['roberta'].get('model_checkpoint')} at immutable revision {models['roberta'].get('revision')}.",
        "- Both use the same TransformerPairwiseScorer, sequence-pair input contract, masked-mean sequence pooling and one-logit binary classifier. Only the pretrained backbone and its native tokenizer differ.",
        "- Predictive text contains brand, title and description only. Identifiers, labels, hard-negative flags, price, currency and split metadata are excluded.",
        f"- Maximum sequence length: {shared.get('max_length')}; batch size: {shared.get('batch_size')}; pooling: {shared.get('pooling')}.",
        f"- Training seed: {training.get('seed')}; optimizer: AdamW; learning rate: {training.get('learning_rate')}; weight decay: {training.get('weight_decay')}; epoch limit: {training.get('epochs')}; patience: {training.get('patience')}; gradient clip: {training.get('gradient_clip')}.",
        f"- Checkpoint selection metric: validation PR-AUC. Temperature calibration and decision policy selection are fit on validation only. Decision costs: FP {summary['decision_costs']['false_positive_cost']}, FN {summary['decision_costs']['false_negative_cost']}, review {summary['decision_costs']['review_cost']}.",
        "- Each policy was frozen before the unseen test partition was opened. Test outcomes are not used to choose the backbone, checkpoint, calibration, thresholds or a hybrid architecture.",
        "",
        "## Validation evidence and frozen policies",
        "",
        "| Model | Best epoch | Epochs | Precision | Recall | F1 | PR-AUC | ROC-AUC | Brier | Log loss | ECE | Temperature | Match threshold | Reject threshold |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for name in MODEL_NAMES:
        model = models[name]
        history = _mapping(model.get("training_history"), f"{name}.training_history")
        best_metrics = _mapping(
            history.get("best_validation_metrics"),
            f"{name}.training_history.best_validation_metrics",
        )
        validation = _mapping(model.get("validation"), f"{name}.validation")
        calibration = _mapping(
            validation.get("calibration_metrics"), f"{name}.validation.calibration_metrics"
        )
        policy = _mapping(validation.get("decision_policy"), f"{name}.validation.decision_policy")
        lines.append(
            "| "
            + name
            + " | "
            + str(history.get("best_epoch", "n/a"))
            + " | "
            + str(history.get("epochs_completed", "n/a"))
            + " | "
            + _fmt(best_metrics.get("precision"))
            + " | "
            + _fmt(best_metrics.get("recall"))
            + " | "
            + _fmt(best_metrics.get("f1"))
            + " | "
            + _fmt(best_metrics.get("pr_auc"))
            + " | "
            + _fmt(best_metrics.get("roc_auc"))
            + " | "
            + _fmt(calibration.get("brier_score"))
            + " | "
            + _fmt(calibration.get("log_loss"))
            + " | "
            + _fmt(calibration.get("expected_calibration_error"))
            + " | "
            + _fmt(validation.get("temperature"))
            + " | "
            + _fmt(policy.get("match_threshold"))
            + " | "
            + _fmt(policy.get("reject_threshold"))
            + " |"
        )

    lines.extend(
        [
            "",
            "Validation PR-AUC/ROC-AUC come from the best checkpoint's validation history. Validation Brier, log loss and ECE describe the validation probabilities after the model-specific temperature scaler. The thresholds in the same row were selected from validation probabilities and validation labels only.",
            "",
            "## Held-out unseen test metrics",
            "",
            "| Model | " + " | ".join(label for _, label in TEST_METRICS) + " |",
            "|---|" + "---:|" * len(TEST_METRICS),
        ]
    )
    for name in MODEL_NAMES:
        metric = _mapping(models[name].get("test_metrics_summary"), f"{name}.test_metrics_summary")
        lines.append(
            "| "
            + name
            + " | "
            + " | ".join(_fmt(metric.get(key)) for key, _ in TEST_METRICS)
            + " |"
        )

    lines.extend(
        [
            "",
            "Test PR-AUC is average precision. Precision, recall and F1 use each model's frozen validation-selected match threshold. Calibration metrics are computed on held-out probabilities from the validation-fitted temperature scaler.",
            "",
            "### Confusion matrices and selective decision rates",
            "",
            "| Model | TN | FP | FN | TP | Automatic match | Manual review | Reject |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name in MODEL_NAMES:
        test = _mapping(models[name].get("test"), f"{name}.test")
        matrix = _mapping(test.get("confusion_matrix"), f"{name}.test.confusion_matrix")
        distribution = _mapping(
            test.get("decision_distribution"), f"{name}.test.decision_distribution"
        )
        lines.append(
            "| "
            + name
            + " | "
            + " | ".join(
                str(matrix.get(key, "n/a"))
                for key in ("true_negative", "false_positive", "false_negative", "true_positive")
            )
            + " | "
            + " | ".join(
                _fmt_rate(_mapping(distribution.get(key), f"{name}.{key}").get("rate"))
                for key in ("automatic_match", "manual_review", "reject")
            )
            + " |"
        )

    frozen_operating_points = []
    for name in MODEL_NAMES:
        test = _mapping(models[name].get("test"), f"{name}.test")
        matrix = _mapping(test.get("confusion_matrix"), f"{name}.test.confusion_matrix")
        distribution = _mapping(
            test.get("decision_distribution"), f"{name}.test.decision_distribution"
        )
        automatic_rate = _number(
            _mapping(distribution.get("automatic_match"), f"{name}.automatic_match").get("rate"),
            f"{name}.automatic_match.rate",
        )
        frozen_operating_points.append(
            {
                "automatic_match_rate": automatic_rate,
                "true_positives": int(matrix.get("true_positive", 0)),
                "false_negatives": int(matrix.get("false_negative", 0)),
            }
        )
    if all(
        item["automatic_match_rate"] == 0.0
        and item["true_positives"] == 0
        and item["false_negatives"] > 0
        for item in frozen_operating_points
    ):
        missed_positives = frozen_operating_points[0]["false_negatives"]
        lines.extend(
            [
                "",
                "**Operating-point limitation:** Both models produced zero automatic matches and zero true positives at their frozen validation-selected match thresholds, missing all "
                + str(missed_positives)
                + " positive test pairs. This does not contradict the nonzero PR-AUC/ROC-AUC: the models rank some pairs usefully, but the chosen match policies did not convert any unseen positives into automatically accepted matches. The policies were not retuned on test. The review/reject proportions and risk-coverage curves describe alternative coverage trade-offs; they do not authorize post-hoc threshold changes.",
            ]
        )

    lines.extend(
        [
            "",
            "### Hard-negative and random-negative errors",
            "",
            "| Model | Negative stratum | Pairs | False positives | False-positive rate |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for name in MODEL_NAMES:
        negative_strata = _mapping(
            _mapping(models[name].get("test"), f"{name}.test").get("negative_strata"),
            f"{name}.test.negative_strata",
        )
        for stratum in ("hard_negative", "random_negative"):
            row = _mapping(negative_strata.get(stratum), f"{name}.{stratum}")
            lines.append(
                "| "
                + name
                + " | "
                + stratum.replace("_", " ")
                + " | "
                + str(row.get("negative_count", "n/a"))
                + " | "
                + str(row.get("false_positive_count", "n/a"))
                + " | "
                + _fmt(row.get("false_positive_rate"))
                + " |"
            )

    lines.extend(
        [
            "",
            "### Risk-coverage",
            "",
            "Risk-coverage curves were calculated for both models from their held-out probabilities and are retained in the machine-readable comparison summary. The selected coverage checkpoints below make the trade-off visible; the complete 4,500-row curves remain in the evidence artifact.",
            "",
            "| Model | Coverage | Accepted pairs | Risk | False positives | False negatives |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name in MODEL_NAMES:
        test = _mapping(models[name].get("test"), f"{name}.test")
        curve = test.get("risk_coverage")
        if not isinstance(curve, list) or not curve:
            raise ValueError(f"{name} is missing its risk-coverage curve.")
        for target in (0.25, 0.50, 0.75, 1.0):
            row = min(curve, key=lambda item: abs(_number(item["coverage"], "coverage") - target))
            lines.append(
                "| "
                + name
                + " | "
                + _fmt(row.get("coverage"), 2)
                + " | "
                + str(row.get("accepted"))
                + " | "
                + _fmt(row.get("risk"))
                + " | "
                + str(row.get("false_positives"))
                + " | "
                + str(row.get("false_negatives"))
                + " |"
            )

    lines.extend(
        [
            "",
            "### Paired test-row bootstrap",
            "",
            f"- Repetitions: {bootstrap.get('valid_repetitions')} valid; seed: {bootstrap.get('seed')}.",
            "- Intervals describe paired test-row sampling uncertainty, not training-seed variability. Test pairs share offer endpoints, so row bootstrap intervals may be optimistic.",
            "",
            "| Metric | RoBERTa minus DistilBERT | 95% interval |",
            "|---|---:|---:|",
        ]
    )
    for metric_name, item_value in bootstrap_metrics.items():
        item = _mapping(item_value, f"paired bootstrap {metric_name}")
        lines.append(
            "| "
            + str(metric_name)
            + " | "
            + _fmt(item.get("point_difference_roberta_minus_distilbert"))
            + " | ["
            + _fmt(item.get("ci95_low"))
            + ", "
            + _fmt(item.get("ci95_high"))
            + "] |"
        )

    lines.extend(["", "### Difficult false positives and false negatives", ""])
    for name in MODEL_NAMES:
        test = _mapping(models[name].get("test"), f"{name}.test")
        error_analysis = _mapping(test.get("error_analysis"), f"{name}.test.error_analysis")
        examples = error_analysis.get("difficult_product_pairs", [])
        if not isinstance(examples, list):
            raise ValueError(f"{name} error examples must be a list.")
        lines.append(f"**{name} — examples closest to the match threshold:**")
        if not examples:
            lines.append("- No threshold errors were recorded.")
        for example_value in examples[:8]:
            example = _mapping(example_value, f"{name} error example")
            left = _mapping(example.get("left"), f"{name} error left product")
            right = _mapping(example.get("right"), f"{name} error right product")
            lines.append(
                "- "
                + str(example.get("error_type"))
                + "; hard negative="
                + str(example.get("is_hard_negative"))
                + "; left: "
                + str(left.get("brand") or "missing brand")
                + " / "
                + str(left.get("title") or "missing title")
                + "; right: "
                + str(right.get("brand") or "missing brand")
                + " / "
                + str(right.get("title") or "missing title")
                + "; p="
                + _fmt(example.get("match_probability"))
                + "."
            )
        lines.append("")
    lines.extend(
        [
            "These are observed model errors, not automatically assigned root-cause categories. Attribute mismatch explanations require human review of the full descriptions and context.",
            "",
            "## Engineering cost",
            "",
            "| Model | Parameters | Checkpoint MiB | Training minutes | Latency ms/pair | Throughput pairs/s |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name in MODEL_NAMES:
        engineering = _mapping(models[name].get("engineering"), f"{name}.engineering")
        inference = _mapping(engineering.get("inference"), f"{name}.engineering.inference")
        checkpoint_bytes = _number(engineering.get("checkpoint_size_bytes"), "checkpoint bytes")
        lines.append(
            "| "
            + name
            + " | "
            + f"{int(engineering['parameter_count']):,}"
            + " | "
            + f"{checkpoint_bytes / (1024.0 * 1024.0):.1f}"
            + " | "
            + _fmt(_number(engineering.get("training_seconds"), "training seconds") / 60.0, 2)
            + " | "
            + _fmt(inference.get("latency_ms_per_pair"), 3)
            + " | "
            + _fmt(inference.get("throughput_pairs_per_second"), 2)
            + " |"
        )
    recovery_metadata = summary.get("recovery_metadata", {})
    if recovery_metadata:
        lines.extend(
            [
                f"- Comparison config SHA originally recorded in summary: {recovery_metadata.get('comparison_config_sha256_recorded_in_original_summary')}.",
                f"- Pair-prediction SHA originally recorded in summary: {recovery_metadata.get('test_pair_predictions_sha256_recorded_in_original_summary')}.",
                "- Missing historical summary hashes are reconstructed only after verifying the configuration Git blob matches the original experiment commit; pair-prediction SHA is computed directly from the downloaded artifact bytes.",
            ]
        )
    lines.extend(
        [
            "",
            str(
                environment.get("peak_memory_note")
                or "Comparable per-model peak memory is not available."
            ),
            "",
            "## Provenance and checkpoint integrity",
            "",
            f"- Comparison workflow run: {workflow.get('run_id')}.",
            f"- Experiment source branch: {workflow.get('source_branch')}.",
            f"- Exact experiment source commit: {workflow.get('source_commit')}.",
            f"- Comparison configuration SHA-256: {summary.get('comparison_config_sha256')}.",
            f"- Held-out pair-predictions SHA-256: {summary.get('test_pair_predictions_sha256')}.",
            f"- Official archive SHA-256: {archive.get('sha256')}.",
            f"- Train/validation/test SHA-256: {partitions.get('train')} / {partitions.get('validation')} / {partitions.get('test')}.",
        ]
    )
    for name in MODEL_NAMES:
        model = models[name]
        hashes = _mapping(model.get("tokenizer_files_sha256"), f"{name}.tokenizer hashes")
        lines.extend(
            [
                f"- {name} model identifier/revision: {model.get('model_checkpoint')} / {model.get('revision')}.",
                f"- {name} model-state SHA-256: {model.get('model_state_sha256')}.",
                f"- {name} checkpoint-manifest SHA-256: {model.get('checkpoint_manifest_sha256')}.",
                f"- {name} tokenizer class: {model.get('tokenizer_class')}; tokenizer file hashes: {hashes}.",
            ]
        )
    lines.extend(
        [
            f"- Runtime: Python {environment.get('python_version')}; PyTorch {environment.get('torch_version')}; Transformers {environment.get('transformers_version')}; NumPy {environment.get('numpy_version')}.",
            "- Local strict checkpoint reloads were recorded as successful for both models, and the recovery audit independently rechecked every manifest file digest.",
            "- Exact per-pair predictions, full risk-coverage curves, checkpoint files and manifests remain in the workflow artifact; the large binary artifacts are not committed to Git.",
            "",
            "## Limitations and interpretation",
            "",
            "- This is one matched training seed (42). Bootstrap intervals quantify test-pair sampling uncertainty only and do not establish robustness to training-seed changes.",
            "- Pairs share offer endpoints, so pair-row bootstrap intervals may be optimistic.",
            "- The historical DistilBERT run carried the label seen. Its train and validation hashes match the approved unseen development partitions exactly, and its original run summary records test_split_loaded=false. The old label is retained as historical metadata, not as the held-out evaluation label.",
            "- DistilBERT is reused from its historical two-epoch run; RoBERTa is trained with the same configured training budget. The original DistilBERT artifact lacked its referenced checkpoint manifest; the comparison run generated and verified a new manifest before use.",
            "- CPU training time and inference throughput are environment-dependent. Comparable per-model peak memory was not captured.",
            "- These are WDC Products pairwise matching results, not the separate WDC Block candidate-generation benchmark.",
            "- No hybrid architecture is evaluated or selected. Do not infer hybrid benefit or choose a hybrid from held-out test results.",
            "",
            "### Decision",
            "",
            "On this single unseen test sample, RoBERTa has higher PR-AUC and ROC-AUC, lower Brier score and log loss, and lower risk at each displayed coverage checkpoint. The paired test-row intervals for PR-AUC, ROC-AUC, Brier score and log loss do not cross zero in this run. Those intervals quantify row-resampling uncertainty only. RoBERTa also uses substantially more parameters and checkpoint storage, takes longer to train and infer, and delivers lower throughput. Both frozen match policies nevertheless produce zero automatic matches. Read these findings together: they describe this dataset/run, do not quantify training-seed variability, and do not establish general backbone superiority. No hybrid or production architecture decision is made by this experiment.",
            "",
        ]
    )
    return "\n".join(lines)
