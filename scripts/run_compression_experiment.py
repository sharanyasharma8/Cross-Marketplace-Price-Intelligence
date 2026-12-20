"""Benchmark structured attention pruning and dynamic INT8 on a frozen scorer.

Importance is computed from training pairs only. Compression candidates are measured
and selected using validation data; calibration and decision thresholds are fitted on
validation. The test partition is opened only after a single compressed candidate has
been selected, and test evaluation is limited to the baseline and that candidate.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from product_resolution.experiments.transformer_comparison import (
    evaluate_frozen_policy,
    fit_validation_policy,
    score_examples,
)
from product_resolution.loader import load_pairwise
from product_resolution.models.advanced_methods import (
    apply_structured_attention_pruning,
    benchmark_pair_scorer,
    estimate_attention_head_importance,
    quantize_dynamic_int8,
)
from product_resolution.models.pairwise_scorer import TransformerPairwiseScorer
from product_resolution.models.training import _metrics
from product_resolution.retrieval.common import identity_features
from product_resolution.schema import BenchmarkConfig, PairwiseExample


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _expected_hash(manifest: dict[str, Any], split: str) -> str:
    direct = manifest.get("source_sha256", {}).get(split)
    if isinstance(direct, str):
        return direct
    value = manifest.get("partitions", {}).get(split, {}).get("sha256")
    if not isinstance(value, str):
        raise ValueError(f"Manifest is missing the {split} SHA-256.")
    return value


def _load_verified_split(
    manifest: dict[str, Any],
    split: str,
    benchmark: BenchmarkConfig,
) -> list[PairwiseExample]:
    path = Path(manifest[split])
    expected = _expected_hash(manifest, split)
    actual = _sha256(path)
    if actual != expected:
        raise ValueError(f"{split} source SHA-256 mismatch: {actual} != {expected}")
    rows = load_pairwise(path, benchmark, split=split)
    if not all(isinstance(row, PairwiseExample) for row in rows):
        raise TypeError(f"{split} partition contains a non-pairwise record.")
    return rows


def _pairs(rows: list[PairwiseExample]) -> list[tuple[Any, Any]]:
    return [(identity_features(row.left), identity_features(row.right)) for row in rows]


def _validation_candidate(
    name: str,
    scorer: TransformerPairwiseScorer,
    validation: list[PairwiseExample],
    output_dir: Path,
    *,
    max_validation_f1_drop: float,
) -> dict[str, Any]:
    logits, inference = score_examples(scorer, validation)
    labels = np.asarray([row.label for row in validation], dtype=np.int64)
    metrics = _metrics(labels, logits)
    calibrator, policy, calibration_report = fit_validation_policy(scorer, validation)
    validation_policy_report = evaluate_frozen_policy(
        scorer, validation, calibrator, policy, max_error_examples=0
    )
    benchmark_rows = validation[: min(64, len(validation))]
    cost = benchmark_pair_scorer(
        scorer,
        _pairs(benchmark_rows),
        warmup=1,
        repetitions=5,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    if name.endswith("_int8"):
        # Dynamic quantized Linear modules have packed weights; preserve their state
        # dictionary as a separate inference artifact rather than a float checkpoint.
        torch.save(scorer.state_dict(), output_dir / "quantized_state.pt")
    else:
        scorer.save_pretrained(output_dir)
    return {
        "name": name,
        "scorer": scorer,
        "calibrator": calibrator,
        "policy": policy,
        "validation_metrics": metrics,
        "validation_policy_f1": float(validation_policy_report["f1"]),
        "validation_inference": inference,
        "validation_calibration": calibration_report,
        "cost": cost,
        "latency_benchmark_sample_size": len(benchmark_rows),
        "artifact_dir": str(output_dir),
        "max_validation_f1_drop": max_validation_f1_drop,
    }


def run_compression(
    manifest: dict[str, Any],
    checkpoint_dir: Path,
    benchmark: BenchmarkConfig,
    output_dir: Path,
    *,
    max_validation_f1_drop: float = 0.01,
) -> dict[str, Any]:
    if not 0.0 <= max_validation_f1_drop < 1.0:
        raise ValueError("max_validation_f1_drop must be between 0 and 1.")
    train = _load_verified_split(manifest, "train", benchmark)
    validation = _load_verified_split(manifest, "validation", benchmark)
    baseline = TransformerPairwiseScorer.load_pretrained(checkpoint_dir)
    importance = estimate_attention_head_importance(
        baseline, train, batch_size=baseline.model_config.batch_size
    )
    baseline_plan = {
        "layer_count": int(importance.shape[0]),
        "heads_per_layer": int(importance.shape[1]),
        "importance": importance.detach().cpu().tolist(),
        "importance_method": "mean_absolute_attention_times_loss_gradient",
        "importance_split": "train",
    }
    torch.save(importance.cpu(), output_dir / "attention_head_importance.pt")

    candidates: list[dict[str, Any]] = []
    failures: dict[str, str] = {}
    baseline_candidate = _validation_candidate(
        "baseline",
        copy.deepcopy(baseline),
        validation,
        output_dir / "baseline",
        max_validation_f1_drop=max_validation_f1_drop,
    )
    candidates.append(baseline_candidate)

    for fraction, label in ((0.10, "pruned_10"), (0.20, "pruned_20"), (0.30, "pruned_30")):
        try:
            pruned = copy.deepcopy(baseline)
            apply_structured_attention_pruning(pruned, importance, prune_fraction=fraction)
            candidates.append(
                _validation_candidate(
                    label,
                    pruned,
                    validation,
                    output_dir / label,
                    max_validation_f1_drop=max_validation_f1_drop,
                )
            )
            if label == "pruned_20":
                quantized = quantize_dynamic_int8(copy.deepcopy(pruned))
                candidates.append(
                    _validation_candidate(
                        "pruned_20_int8",
                        quantized,  # type: ignore[arg-type]
                        validation,
                        output_dir / "pruned_20_int8",
                        max_validation_f1_drop=max_validation_f1_drop,
                    )
                )
        except Exception as exc:
            failures[label] = f"{type(exc).__name__}: {exc}"

    baseline_f1 = float(baseline_candidate["validation_policy_f1"])
    eligible = [
        item
        for item in candidates
        if float(item["validation_policy_f1"]) >= baseline_f1 - max_validation_f1_drop
    ]
    if not eligible:
        raise RuntimeError("No compression candidate met the validation F1 constraint.")
    selected = min(
        eligible,
        key=lambda item: (
            int(item["cost"]["serialized_state_bytes"]),
            float(item["cost"]["p95_batch_latency_ms"]),
        ),
    )

    # Test is loaded only after the validation-only compression choice is frozen.
    test = _load_verified_split(manifest, "test", benchmark)
    baseline_test = evaluate_frozen_policy(
        baseline_candidate["scorer"],
        test,
        baseline_candidate["calibrator"],
        baseline_candidate["policy"],
    )
    selected_test = evaluate_frozen_policy(
        selected["scorer"], test, selected["calibrator"], selected["policy"]
    )
    baseline_bytes = int(baseline_candidate["cost"]["serialized_state_bytes"])
    selected_bytes = int(selected["cost"]["serialized_state_bytes"])
    baseline_parameters = int(baseline_candidate["cost"]["parameter_count"])
    selected_is_int8 = str(selected["name"]).endswith("_int8")
    selected_parameters = None if selected_is_int8 else int(selected["cost"]["parameter_count"])
    report = {
        "benchmark": {
            "task": benchmark.task,
            "corner_case_percent": benchmark.corner_case_percent,
            "development_size": benchmark.development_size,
            "evaluation": benchmark.evaluation,
        },
        "head_importance": baseline_plan,
        "candidate_validation_results": [
            {
                key: value
                for key, value in item.items()
                if key not in {"scorer", "calibrator", "policy"}
            }
            for item in candidates
        ],
        "validation_selection": {
            "criterion": (
                "minimum serialized state size, then p95 latency, subject to "
                "validation F1 drop constraint"
            ),
            "baseline_validation_f1": baseline_f1,
            "maximum_allowed_absolute_f1_drop": max_validation_f1_drop,
            "selected_candidate": selected["name"],
            "selected_validation_f1": selected["validation_policy_f1"],
            "eligible_candidates": [item["name"] for item in eligible],
        },
        "failures": failures,
        "test_loaded_after_selection": True,
        "test_comparison": {
            "baseline": baseline_test,
            "selected": selected_test,
            "selected_minus_baseline_f1_percentage_points": (
                float(selected_test["f1"]) - float(baseline_test["f1"])
            )
            * 100.0,
            "selected_minus_baseline_latency_ms_per_pair": (
                float(selected["cost"]["mean_pair_latency_ms"])
                - float(baseline_candidate["cost"]["mean_pair_latency_ms"])
            ),
        },
        "compression": {
            "baseline_serialized_state_bytes": baseline_bytes,
            "selected_serialized_state_bytes": selected_bytes,
            "serialized_state_size_reduction_fraction": (
                1.0 - selected_bytes / baseline_bytes if baseline_bytes else 0.0
            ),
            "baseline_parameter_count": baseline_parameters,
            "selected_parameter_count": selected_parameters,
            "parameter_count_reduction_fraction": (
                None
                if selected_parameters is None
                else (
                    1.0 - selected_parameters / baseline_parameters if baseline_parameters else 0.0
                )
            ),
            "baseline_p95_batch_latency_ms": baseline_candidate["cost"]["p95_batch_latency_ms"],
            "selected_p95_batch_latency_ms": selected["cost"]["p95_batch_latency_ms"],
            "baseline_throughput_pairs_per_second": baseline_candidate["cost"][
                "throughput_pairs_per_second"
            ],
            "selected_throughput_pairs_per_second": selected["cost"]["throughput_pairs_per_second"],
        },
        "source_sha256": {
            split: _expected_hash(manifest, split) for split in ("train", "validation", "test")
        },
        "limitations": [
            "Attention importance was computed on training pairs; compression selection "
            "used validation only.",
            "Only the validation-selected compression candidate and uncompressed "
            "baseline were evaluated on test.",
            "INT8 serialized state size is reported; quantized Linear modules do not "
            "have a directly comparable floating-point parameter count.",
            "Latency is a local CPU microbenchmark and is hardware/runtime dependent.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "compression_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--corner-case-percent", type=int, choices=(20, 50, 80), default=80)
    parser.add_argument("--development-size", choices=("small", "medium", "large"), default="small")
    parser.add_argument("--evaluation", choices=("unseen",), default="unseen")
    parser.add_argument("--max-validation-f1-drop", type=float, default=0.01)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/compression"))
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    benchmark = BenchmarkConfig(
        task="pairwise",
        corner_case_percent=args.corner_case_percent,
        development_size=args.development_size,
        evaluation=args.evaluation,
    )
    report = run_compression(
        manifest,
        args.checkpoint,
        benchmark,
        args.output_dir,
        max_validation_f1_drop=args.max_validation_f1_drop,
    )
    result = report["test_comparison"]
    result = {
        "selected_candidate": report["validation_selection"]["selected_candidate"],
        "test_baseline_f1": result["baseline"]["f1"],
        "test_selected_f1": result["selected"]["f1"],
        "test_f1_delta_percentage_points": result["selected_minus_baseline_f1_percentage_points"],
        "serialized_state_size_reduction_fraction": report["compression"][
            "serialized_state_size_reduction_fraction"
        ],
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
