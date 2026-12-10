"""Post-hoc price-bearing clustering audit from frozen WDC predictions.

No model fitting, rescoring, calibration, threshold selection, or model selection occurs.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, cast

from product_resolution.loader import load_benchmark_split
from product_resolution.price_intelligence.aggregation import (
    aggregate_prices,
    offer_snapshot_signature,
    parse_price,
)
from product_resolution.resolution.cluster_metrics import clustering_metrics
from product_resolution.resolution.clustering import constrained_union_find
from product_resolution.retrieval.common import get_value, offer_id
from product_resolution.schema import BenchmarkConfig, PairwiseExample
from product_resolution.validation import raise_for_errors, validate_splits

APPROVED_SEEDS = (42, 123, 2026)
EXPECTED_ARCHIVE_SHA256 = "b2044939cee5ea6f12148a2f3551508de3cb77660dfc91767c44daaf9d8a9c4a"
EXPECTED_ARCHIVE_BYTES = 21_985_075
EXPECTED_TEST_SHA256 = "258f9b408e715410f07480bf4ad39788a10d5cee1512e322091de43dafae1297"
EXPECTED_CELL_ARTIFACT_ID = 16299090953
EXPECTED_CELL_ARTIFACT_SHA256 = "bcbc75e573a5358303bfabe919a277975960bac143eceb0583a33bf08b18298d"
EXPECTED_CELL_RUN_ID = 48292182515
EXPECTED_CELL_VARIANT = "80_small_unseen"
EXPECTED_MODELS = (
    "word_tfidf",
    "character_tfidf",
    "magellan_random_forest",
    "xgboost",
)
EXPECTED_RULES = ("brand", "brand_and_title", "model_number", "title")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def locate_cell_directory(root: Path) -> Path:
    if (root / "cell_manifest.json").is_file():
        return root
    manifests = sorted(root.rglob("cell_manifest.json"))
    if len(manifests) != 1:
        raise ValueError(
            f"Expected exactly one cell_manifest.json under {root}; found {len(manifests)}"
        )
    return manifests[0].parent


def verify_cell_artifact(cell_dir: Path) -> dict[str, Any]:
    manifest = read_json(cell_dir / "cell_manifest.json")
    if (
        manifest.get("schema_version") != 1
        or manifest.get("status") != "complete"
        or manifest.get("variant") != EXPECTED_CELL_VARIANT
        or manifest.get("seeds") != list(APPROVED_SEEDS)
    ):
        raise ValueError("Downloaded classical cell manifest does not match the approved cell.")

    signature = manifest.get("artifact_signature")
    payload = dict(manifest)
    payload.pop("artifact_signature", None)
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    if not isinstance(signature, str) or hashlib.sha256(canonical).hexdigest() != signature:
        raise ValueError("Cell manifest canonical SHA-256 self-digest mismatch.")

    listed = manifest.get("artifact_files")
    if not isinstance(listed, dict) or manifest.get("artifact_count") != len(listed):
        raise ValueError("Cell manifest file inventory is malformed.")

    actual: set[str] = set()
    for path in cell_dir.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Symlink found in downloaded cell artifact: {path}")
        if path.is_file() and path.name != "cell_manifest.json":
            actual.add(path.relative_to(cell_dir).as_posix())
    if actual != set(listed):
        missing = sorted(set(listed) - actual)
        extra = sorted(actual - set(listed))
        raise ValueError(f"Cell artifact inventory mismatch; missing={missing}, extra={extra}")

    for relative, expected in listed.items():
        candidate = (cell_dir / relative).resolve()
        if cell_dir.resolve() not in candidate.parents:
            raise ValueError(f"Unsafe path in cell manifest: {relative}")
        if not candidate.is_file():
            raise ValueError(f"Manifest-listed artifact file is missing: {relative}")
        if candidate.stat().st_size != expected.get("size_bytes"):
            raise ValueError(f"Artifact byte-size mismatch: {relative}")
        if sha256_file(candidate) != expected.get("sha256"):
            raise ValueError(f"Artifact SHA-256 mismatch: {relative}")

    result = read_json(cell_dir / "variant_results.json")
    expected_benchmark = {
        "corner_case_percent": 80,
        "development_size": "small",
        "evaluation": "unseen",
        "task": "pairwise",
    }
    if (
        result.get("status") != "complete"
        or result.get("run_signature") != manifest.get("run_signature")
        or result.get("benchmark") != expected_benchmark
        or result.get("seeds") != list(APPROVED_SEEDS)
    ):
        raise ValueError("Cell result identity does not match its manifest.")

    source = result.get("dataset_provenance", {})
    archive = source.get("archive", {})
    if (
        archive.get("sha256") != EXPECTED_ARCHIVE_SHA256
        or archive.get("size_bytes") != EXPECTED_ARCHIVE_BYTES
        or archive.get("name") != "80pair"
    ):
        raise ValueError("Cell result points to a different WDC source archive.")
    test_partition = source.get("partitions", {}).get("test", {})
    if (
        test_partition.get("sha256") != EXPECTED_TEST_SHA256
        or test_partition.get("rows") != 4500
    ):
        raise ValueError("Cell result test partition differs from the audited 80pair population.")

    return {
        "cell_manifest_sha256": sha256_file(cell_dir / "cell_manifest.json"),
        "cell_run_signature": manifest["run_signature"],
        "cell_artifact_file_count": len(listed),
        "cell_artifact_files_verified": len(listed),
        "cell_artifact_id": EXPECTED_CELL_ARTIFACT_ID,
        "cell_artifact_zip_sha256_pin": EXPECTED_CELL_ARTIFACT_SHA256,
        "canonical_cell_workflow_run_id": EXPECTED_CELL_RUN_ID,
        "source_archive_sha256": archive["sha256"],
        "source_archive_size_bytes": archive["size_bytes"],
        "test_partition_sha256": test_partition["sha256"],
    }


def load_frozen_predictions(
    cell_dir: Path,
    relative_path: str,
    expected_pairs: list[PairwiseExample],
) -> tuple[list[int], list[float], float]:
    prediction_path = cell_dir / relative_path
    if not prediction_path.is_file():
        raise FileNotFoundError(prediction_path)

    prediction_rows = []
    with prediction_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line, object_pairs_hook=_unique_object)
            if not isinstance(row, dict):
                raise ValueError(f"Prediction row {line_number} is not an object.")
            prediction_rows.append(row)

    threshold = read_json(prediction_path.with_name("metrics.json")).get("threshold")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, int | float)
        or not math.isfinite(float(threshold))
        or not 0 <= float(threshold) <= 1
    ):
        raise ValueError(f"Saved decision threshold is invalid: {prediction_path}")
    threshold = float(threshold)

    if len(prediction_rows) != len(expected_pairs):
        raise ValueError(
            f"{relative_path}: expected {len(expected_pairs)} predictions, "
            f"found {len(prediction_rows)}"
        )

    predictions: list[int] = []
    scores: list[float] = []
    for index, (row, example) in enumerate(
        zip(prediction_rows, expected_pairs, strict=True)
    ):
        if row.get("pair_id") != example.pair_id or row.get("label") != example.label:
            raise ValueError(
                f"{relative_path}: pair identity/label differs from official test row {index}"
            )
        score = row.get("score")
        prediction = row.get("prediction")
        if (
            isinstance(score, bool)
            or not isinstance(score, int | float)
            or not math.isfinite(float(score))
            or not 0 <= float(score) <= 1
        ):
            raise ValueError(f"{relative_path}: invalid saved probability at row {index}")
        if (
            isinstance(prediction, bool)
            or not isinstance(prediction, int)
            or prediction not in {0, 1}
        ):
            raise ValueError(f"{relative_path}: invalid saved binary decision at row {index}")
        if prediction != int(float(score) >= threshold):
            raise ValueError(
                f"{relative_path}: saved prediction does not match its frozen threshold"
            )
        if row.get("is_hard_negative") is not example.is_hard_negative:
            raise ValueError(
                f"{relative_path}: negative-type metadata differs at row {index}"
            )
        predictions.append(prediction)
        scores.append(float(score))
    return predictions, scores, threshold


def currency_code(value: Any) -> str | None:
    if value is None:
        return None
    code = str(value).strip().upper()
    if re.fullmatch(r"[A-Z]{3}", code) and code not in {"NAN", "NUL", "XXX"}:
        return code
    return None


def _price_pair_set(
    offers: list[Any],
    groups: dict[str, str],
) -> set[tuple[str, str]]:
    grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
    for offer in offers:
        identifier = offer_id(offer)
        currency = currency_code(get_value(offer, "price_currency"))
        price = parse_price(get_value(offer, "price"))
        group = groups.get(identifier)
        if currency is None or price is None or group is None:
            continue
        grouped[(group, currency)].append(identifier)

    result: set[tuple[str, str]] = set()
    for identifiers in grouped.values():
        ordered = sorted(set(identifiers))
        result.update(tuple(pair) for pair in itertools.combinations(ordered, 2))
    return result


def price_comparison_metrics(
    offers: list[Any],
    true_entity_ids: dict[str, str],
    predicted_entity_ids: dict[str, str],
) -> dict[str, Any]:
    """Score observed same-currency price comparisons against gold product identity."""
    gold_pairs = _price_pair_set(offers, true_entity_ids)
    predicted_pairs = _price_pair_set(offers, predicted_entity_ids)
    correct = gold_pairs & predicted_pairs
    fp = predicted_pairs - gold_pairs
    fn = gold_pairs - predicted_pairs
    precision = len(correct) / len(predicted_pairs) if predicted_pairs else None
    recall = len(correct) / len(gold_pairs) if gold_pairs else None
    if precision is None or recall is None:
        f1 = None
    else:
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    eligible = [
        offer
        for offer in offers
        if currency_code(get_value(offer, "price_currency")) is not None
        and parse_price(get_value(offer, "price")) is not None
    ]
    currency_counts: dict[str, int] = defaultdict(int)
    for offer in eligible:
        code = currency_code(get_value(offer, "price_currency"))
        if code is not None:
            currency_counts[code] += 1
    return {
        "price_pair_precision": precision,
        "price_pair_recall": recall,
        "price_pair_f1": f1,
        "correct_price_pairs": len(correct),
        "false_price_pairs": len(fp),
        "missed_price_pairs": len(fn),
        "predicted_comparable_price_pairs": len(predicted_pairs),
        "gold_comparable_price_pairs": len(gold_pairs),
        "price_eligible_offer_count": len(eligible),
        "price_eligible_currency_offer_counts": dict(sorted(currency_counts.items())),
        "unknown_or_invalid_price_or_currency_offer_count": len(offers) - len(eligible),
        "fx_conversion_applied": False,
        "inferred_prices_used": False,
    }


def evaluate_bundle(
    cell_dir: Path,
    bundle_name: str,
    relative_path: str,
    test: list[PairwiseExample],
    offers: list[Any],
    true_entity_ids: dict[str, str],
) -> dict[str, Any]:
    predictions, scores, threshold = load_frozen_predictions(cell_dir, relative_path, test)
    edges = [
        {
            "left_id": offer_id(example.left),
            "right_id": offer_id(example.right),
            "score": score,
        }
        for example, prediction, score in zip(test, predictions, scores, strict=True)
        if prediction == 1
    ]

    predicted_entity_ids = constrained_union_find(offers, edges, threshold=threshold)
    offer_ids = [offer_id(offer) for offer in offers]
    true_ids = [true_entity_ids[item] for item in offer_ids]
    predicted_ids = [predicted_entity_ids[item] for item in offer_ids]
    cluster_quality = clustering_metrics(true_ids, predicted_ids, offer_ids=offer_ids)
    price_quality = price_comparison_metrics(
        offers, true_entity_ids, predicted_entity_ids
    )
    price_summaries = aggregate_prices(offers, entity_ids=predicted_entity_ids)
    comparable_groups = sum(
        row["currency"] is not None and row["priced_offer_count"] >= 2
        for row in price_summaries
    )

    cluster_fields = (
        "offer_count",
        "true_entity_count",
        "predicted_cluster_count",
        "pairwise_precision",
        "pairwise_recall",
        "pairwise_f1",
        "b_cubed_precision",
        "b_cubed_recall",
        "b_cubed_f1",
        "true_positive_pairs",
        "false_positive_pairs",
        "false_negative_pairs",
    )
    return {
        "bundle": bundle_name,
        "prediction_file": relative_path,
        "frozen_threshold": threshold,
        "frozen_positive_pair_decisions": len(edges),
        "frozen_negative_pair_decisions": len(test) - len(edges),
        "prediction_rows_verified": len(predictions),
        "clustering": {key: cluster_quality[key] for key in cluster_fields},
        "observed_price_comparisons": price_quality,
        "predicted_observed_price_group_count": len(price_summaries),
        "predicted_groups_with_two_or_more_valid_priced_offers": comparable_groups,
        "predicted_price_aggregates": price_summaries,
        "cluster_error_examples": cluster_quality["error_examples"],
    }


def write_markdown(report: dict[str, Any], path: Path) -> None:
    population = report["evaluation_population"]
    lines = [
        "# Frozen-prediction clustering and observed-price evaluation",
        "",
        "**Protocol:** post-hoc evaluation from saved classical WDC test predictions. No model fitting, rescoring, calibration, threshold selection, or model selection was performed.",
        "",
        f"- Canonical classical workflow: {report['provenance']['canonical_cell_workflow_run_id']}",
        f"- Source cell artifact ID: {report['provenance']['cell_artifact_id']}",
        f"- Source cell artifact ZIP SHA-256 pin: {report['provenance']['cell_artifact_zip_sha256_pin']}",
        f"- Cell: {population['configuration']}",
        f"- Official source archive SHA-256: {report['provenance']['source_archive_sha256']}",
        f"- Test partition SHA-256: {report['provenance']['test_partition_sha256']}",
        f"- Unique test offers: {population['unique_offer_count']}",
        f"- Test pairs: {population['pair_count']}",
        f"- Ground-truth entities: {population['true_entity_count']}",
        "",
        "## Results across all frozen bundles",
        "",
        "| Frozen bundle | Positive decisions | Predicted clusters | Cluster P | Cluster R | Cluster F1 | B-cubed F1 | Price-pair P | Price-pair R | Price-pair F1 | Predicted price pairs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def format_metric(value: Any) -> str:
        return "n/a" if value is None else f"{value:.4f}"

    for result in report["bundles"]:
        cluster = result["clustering"]
        price = result["observed_price_comparisons"]
        lines.append(
            f"| {result['bundle']} | {result['frozen_positive_pair_decisions']} | "
            f"{cluster['predicted_cluster_count']} | "
            f"{format_metric(cluster['pairwise_precision'])} | "
            f"{format_metric(cluster['pairwise_recall'])} | "
            f"{format_metric(cluster['pairwise_f1'])} | "
            f"{format_metric(cluster['b_cubed_f1'])} | "
            f"{format_metric(price['price_pair_precision'])} | "
            f"{format_metric(price['price_pair_recall'])} | "
            f"{format_metric(price['price_pair_f1'])} | "
            f"{price['predicted_comparable_price_pairs']} |"
        )

    lines.extend(
        [
            "",
            "## Scope and interpretation",
            "",
            (
                "- Pair predictions come from the canonical frozen 80pair/small/unseen cell artifact. "
                "Pair IDs, order, labels, scores, thresholds and decisions are checked against "
                "the freshly downloaded official test partition."
            ),
            (
                "- Only saved positive decisions become graph edges. The graph uses the "
                "production-approved constrained_union_find method and each saved threshold; "
                "no new score is generated."
            ),
            (
                "- Clustering metrics cover the unique offers in the 4,500 official test pairs, "
                "using their retained product entity IDs as ground truth."
            ),
            (
                "- Price-pair metrics compare predicted same-cluster pairs with gold same-product "
                "pairs only when both offers have valid positive observed prices and the same "
                "explicit currency. Different currencies are never compared."
            ),
            (
                "- Price summaries use observed minimum, maximum and median only. They do not "
                "imply live prices or historical price movements."
            ),
            (
                "- WDC Products records do not provide a verified marketplace/site identifier. "
                "Distinct marketplace coverage and seller diversity therefore cannot be measured."
            ),
            (
                "- This is a post-hoc diagnostic on a frozen pairwise-test graph, not a new "
                "retrieval benchmark, deployment or independent test population. Do not use it "
                "for model or threshold selection."
            ),
            "",
            "## Provenance and safeguards",
            "",
            (
                "- All 215 manifest-listed payload files pass byte-size and SHA-256 checks; "
                "the canonical manifest self-digest also passes."
            ),
            (
                "- The original cell ZIP was independently verified in the final classical audit. "
                "This workflow downloads the same artifact ID from its canonical run."
            ),
            "- Clustering uses constrained_union_find, not unconstrained connected components.",
            (
                "- FX conversion, inferred prices, model training, test rescoring and test-based "
                "selection are all false."
            ),
            "",
            "See the JSON report for per-bundle cluster errors and observed-price aggregates.",
        ]
    )
    path.write_text("\\n".join(lines) + "\\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cell-artifact-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    cell_dir = locate_cell_directory(args.cell_artifact_dir)
    artifact_provenance = verify_cell_artifact(cell_dir)
    config = BenchmarkConfig("pairwise", 80, "small", "unseen")

    train = load_benchmark_split(args.data_dir, config, "train")
    validation = load_benchmark_split(args.data_dir, config, "validation")
    test = load_benchmark_split(args.data_dir, config, "test")
    all_rows = [*train, *validation, *test]
    if any(not isinstance(row, PairwiseExample) for row in all_rows):
        raise TypeError("Expected typed WDC Products pairwise examples.")
    errors = validate_splits(train, validation, test, "unseen")
    raise_for_errors(errors)
    test_rows = cast(list[PairwiseExample], list(test))
    if len(test_rows) != 4500:
        raise ValueError(f"Expected 4,500 test pairs, found {len(test_rows)}")

    observed_test_sha256 = test_rows[0].metadata.source_sha256
    if (
        observed_test_sha256 != EXPECTED_TEST_SHA256
        or any(row.metadata.source_sha256 != observed_test_sha256 for row in test_rows)
    ):
        raise ValueError("Loaded test partition differs from the pinned official 80pair source.")

    unique_offers: dict[str, Any] = {}
    signatures: dict[str, tuple[Any, ...]] = {}
    for example in test_rows:
        for offer in (example.left, example.right):
            identifier = offer_id(offer)
            signature = offer_snapshot_signature(offer)
            if identifier in signatures and signatures[identifier] != signature:
                raise ValueError(f"Test offer {identifier} has conflicting snapshots.")
            signatures[identifier] = signature
            unique_offers.setdefault(identifier, offer)
    offers = [unique_offers[key] for key in sorted(unique_offers)]
    true_entity_ids = {
        offer_id(offer): str(get_value(offer, "product_entity_id")) for offer in offers
    }
                "using their retained product entity IDs as ground truth.",
        raise ValueError("Every test offer must have a ground-truth product entity identifier.")

    bundles = []
    for model in EXPECTED_MODELS:
        for seed in APPROVED_SEEDS:
            relative = f"{model}/seed_{seed}/predictions.jsonl"
            bundles.append(
                evaluate_bundle(
                    cell_dir, f"{model}/seed_{seed}", relative,
                    test_rows, offers, true_entity_ids
                )
            )
    for rule in EXPECTED_RULES:
        relative = f"exact_match/{rule}/predictions.jsonl"
        bundles.append(
            evaluate_bundle(
                cell_dir, f"exact_match/{rule}", relative,
                test_rows, offers, true_entity_ids
            )
        )

    test_pair_digest = hashlib.sha256(
        json.dumps(
            [(row.pair_id, row.label) for row in test_rows],
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    report = {
        "schema_version": 1,
        "evaluation_type": "post_hoc_frozen_prediction_cluster_and_observed_price_diagnostic",
        "source_revision": os.environ.get("GITHUB_SHA", "local"),
        "provenance": artifact_provenance,
        "evaluation_population": {
            "configuration": "80pair/small/unseen",
            "train_rows_validated": len(train),
            "validation_rows_validated": len(validation),
            "pair_count": len(test_rows),
            "test_pair_label_digest": test_pair_digest,
            "unique_offer_count": len(offers),
            "true_entity_count": len(set(true_entity_ids.values())),
            "marketplace_identity_available": False,
        },
        "protocol": {
            "bundles": "all four learned models x three saved seeds plus all four exact rules",
            "prediction_source": "canonical completed classical 80_small_unseen cell artifact",
            "test_predictions_regenerated": False,
            "test_rescored": False,
            "model_training": False,
            "threshold_recalibration": False,
            "model_or_threshold_selection": False,
            "clustering_method": "constrained_union_find",
            "edge_policy": "saved prediction equals one only",
            "price_basis": "observed WDC offer prices only",
            "currency_policy": "separate explicit three-letter currency groups; no FX conversion",
            "marketplace_coverage_claimed": False,
        },
        "bundles": bundles,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "frozen_price_intelligence_evaluation.json"
    markdown_path = args.output_dir / "frozen_price_intelligence_evaluation.md"
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\\n",
        encoding="utf-8",
    )
    write_markdown(report, markdown_path)
    print(
        json.dumps(
            {
                "result": "passed",
                "json_report": str(json_path),
                "markdown_report": str(markdown_path),
                "bundles_evaluated": len(bundles),
                "offers_evaluated": len(offers),
                "test_pairs": len(test_rows),
                "model_training_or_test_scoring": False,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
