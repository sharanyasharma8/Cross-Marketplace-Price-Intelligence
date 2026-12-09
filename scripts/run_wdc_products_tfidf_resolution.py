"""Evaluate the existing TF-IDF pairwise baseline through real WDC resolution."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from product_resolution.classical.evaluation import binary_metrics, error_examples
from product_resolution.classical.tfidf import fit_tfidf_model
from product_resolution.download import extract_archive
from product_resolution.loader import load_benchmark_split
from product_resolution.price_intelligence.aggregation import aggregate_prices
from product_resolution.resolution.cluster_metrics import clustering_metrics
from product_resolution.resolution.clustering import constrained_union_find
from product_resolution.resolution.graph_builder import build_match_graph
from product_resolution.schema import BenchmarkConfig, Offer, PairwiseExample
from product_resolution.validation import (
    raise_for_errors,
    validate_evaluation_config,
    validate_offer_consistency,
    validate_pairwise,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _test_offers(examples: list[PairwiseExample]) -> list[Offer]:
    """Collect one consistent snapshot per test offer ID."""
    offers: dict[str, Offer] = {}
    for example in examples:
        for offer in (example.left, example.right):
            previous = offers.get(offer.offer_id)
            if previous is not None:
                left = (
                    previous.brand,
                    previous.title,
                    previous.description,
                    previous.product_entity_id,
                    previous.price,
                    previous.price_currency,
                )
                right = (
                    offer.brand,
                    offer.title,
                    offer.description,
                    offer.product_entity_id,
                    offer.price,
                    offer.price_currency,
                )
                if left != right:
                    raise ValueError(
                        f"Test offer {offer.offer_id!r} has conflicting source snapshots."
                    )
            else:
                offers[offer.offer_id] = offer
    return [offers[key] for key in sorted(offers)]


def _validate_pairwise_splits(
    train: list[PairwiseExample],
    validation: list[PairwiseExample],
    test: list[PairwiseExample],
    benchmark: BenchmarkConfig,
) -> dict[str, Any]:
    """Validate the unseen-only source pairs and require disjoint offer identifiers.

    WDC Products pairwise resolution uses the official unseen partition. Offer IDs,
    pair IDs, and unordered pairs must be disjoint across train, validation, and test.
    """
    partitions = {
        "train": train,
        "validation": validation,
        "test": test,
    }
    errors: list[str] = []
    if benchmark.task != "pairwise" or benchmark.evaluation != "unseen":
        errors.append(
            "WDC Products pairwise resolution requires task='pairwise' and evaluation='unseen'."
        )
    for split_name, rows in partitions.items():
        if not rows:
            errors.append(f"{split_name} split is empty")
            continue
        for row in rows:
            if row.metadata.split != split_name or row.metadata.config != benchmark:
                errors.append(f"{split_name} row has mismatched split/config metadata")
        errors.extend(f"{split_name}: {error}" for error in validate_pairwise(rows))

    all_rows = [*train, *validation, *test]
    errors.extend(validate_offer_consistency(all_rows))
    errors.extend(validate_evaluation_config(train, test, benchmark.evaluation, validation))

    offer_sets = {
        name: {offer.offer_id for row in rows for offer in (row.left, row.right)}
        for name, rows in partitions.items()
    }
    pair_ids = {name: {row.pair_id for row in rows} for name, rows in partitions.items()}
    pair_keys = {
        name: {tuple(sorted((row.left.offer_id, row.right.offer_id))) for row in rows}
        for name, rows in partitions.items()
    }
    overlaps: dict[str, dict[str, int]] = {}
    names = tuple(partitions)
    for index, left_name in enumerate(names):
        for right_name in names[index + 1 :]:
            split_name = f"{left_name}_{right_name}"
            offer_overlap = offer_sets[left_name] & offer_sets[right_name]
            pair_id_overlap = pair_ids[left_name] & pair_ids[right_name]
            pair_overlap = pair_keys[left_name] & pair_keys[right_name]
            overlaps[split_name] = {
                "offer_id_overlap_count": len(offer_overlap),
                "pair_id_overlap_count": len(pair_id_overlap),
                "unordered_pair_overlap_count": len(pair_overlap),
            }
            if pair_id_overlap:
                errors.append(
                    f"{left_name}/{right_name} share pair IDs: {sorted(pair_id_overlap)[:5]}"
                )
            if pair_overlap:
                errors.append(
                    f"{left_name}/{right_name} share exact offer pairs: {list(pair_overlap)[:5]}"
                )
            if offer_overlap:
                errors.append(
                    f"{left_name}/{right_name} share offer IDs in unseen evaluation: "
                    f"{sorted(offer_overlap)[:5]}"
                )

    raise_for_errors(errors)
    return {
        "offer_pair_overlap_counts": overlaps,
        "offer_id_overlap_policy": (
            "unseen evaluation requires disjoint offer IDs, pair IDs and unordered pairs"
        ),
        "offer_snapshot_consistency": "all repeated offer IDs have identical source attributes",
    }


def _enrich_cluster_errors(metrics: dict[str, Any], offers: list[Offer]) -> dict[str, Any]:
    lookup = {offer.offer_id: offer for offer in offers}
    for error_type in ("incorrect_merges", "fragmented_entities"):
        for example in metrics["error_examples"][error_type]:
            for side in ("left", "right"):
                offer = lookup[example[f"{side}_offer_id"]]
                example[f"{side}_offer"] = {
                    "brand": offer.brand,
                    "title": offer.title,
                    "description": offer.description,
                    "price": offer.price,
                    "price_currency": offer.price_currency,
                }
    return metrics


def evaluate_tfidf_resolution(
    train: list[PairwiseExample],
    validation: list[PairwiseExample],
    test: list[PairwiseExample],
    *,
    seed: int = 42,
    c_values: tuple[float, ...] = (0.1, 1.0, 10.0),
    word_ngram_range: tuple[int, int] = (1, 2),
    character_ngram_range: tuple[int, int] = (3, 5),
) -> dict[str, Any]:
    """Fit existing TF-IDF baseline on train, select on validation, test once."""
    if not train or not validation or not test:
        raise ValueError("Train, validation and test must all be non-empty.")
    benchmark = train[0].metadata.config
    split_integrity_audit = _validate_pairwise_splits(train, validation, test, benchmark)

    model = fit_tfidf_model(
        train,
        validation,
        seed,
        c_values,
        word_ngram_range,
        character_ngram_range,
    )
    # The only test scoring pass. The fitted vocabulary, C and threshold are
    # frozen before the test examples are scored.
    labels = np.asarray([row.label for row in test], dtype=np.int8)
    scores = model.predict_scores(test)
    pairwise = binary_metrics(labels, scores, model.threshold)
    pairwise["pair_count"] = len(test)
    pairwise["positive_pair_count"] = int(labels.sum())
    pairwise["negative_pair_count"] = int((labels == 0).sum())
    pairwise["decision_counts"] = {
        "automatic_match": int((scores >= model.threshold).sum()),
        "reject": int((scores < model.threshold).sum()),
    }
    pairwise["error_examples"] = error_examples(test, labels, scores, model.threshold)[:20]

    offers = _test_offers(test)
    accepted_edges = [
        {
            "left_id": example.left.offer_id,
            "right_id": example.right.offer_id,
            "score": float(score),
        }
        for example, score in zip(test, scores, strict=True)
        if score >= model.threshold
    ]
    graph = build_match_graph(offers, accepted_edges, threshold=model.threshold)
    predicted_entities = constrained_union_find(
        offers,
        graph["edges"],
        threshold=model.threshold,
    )
    true_entities = [offer.product_entity_id for offer in offers]
    if any(entity is None for entity in true_entities):
        raise ValueError("All test offers require product_entity_id for clustering evaluation.")
    clustering = clustering_metrics(
        [str(entity) for entity in true_entities],
        [predicted_entities[offer.offer_id] for offer in offers],
        offer_ids=[offer.offer_id for offer in offers],
    )
    clustering = _enrich_cluster_errors(clustering, offers)
    prices = aggregate_prices(offers, entity_ids=predicted_entities)

    return {
        "benchmark": {
            "task": benchmark.task,
            "corner_case_percent": benchmark.corner_case_percent,
            "development_size": benchmark.development_size,
            "evaluation": benchmark.evaluation,
            "train_pairs": len(train),
            "validation_pairs": len(validation),
            "test_pairs": len(test),
            "unique_test_offers": len(offers),
        },
        "split_integrity_audit": split_integrity_audit,
        "model": {
            "baseline": "existing_classical_tfidf_logistic_regression",
            "implementation": "product_resolution.classical.tfidf.fit_tfidf_model",
            "seed": seed,
            "feature_profile": "identity_only_brand_title_description",
            "selected_c": model.selected_c,
            "validation_selected_threshold": model.threshold,
            "validation_metrics": model.validation_metrics,
            "vocabulary_sizes": model.feature_builder.vocabulary_sizes(),
        },
        "test_pairwise": pairwise,
        "clustering": clustering,
        "automatic_match_edge_count": len(graph["edges"]),
        "accepted_match_edges": graph["edges"],
        "resolved_entity_ids": predicted_entities,
        "observed_offer_price_summaries": prices,
        "limitations": [
            "This is the existing classical TF-IDF pairwise baseline, not a Transformer result.",
            "The test partition was scored once after C and threshold selection on validation.",
            "Only threshold-positive pair predictions entered the accepted match graph.",
            "Clustering metrics use unique offers in the labelled test-pair population.",
            "Prices are grouped by predicted entity and currency only.",
        ],
    }


def _render_report(result: dict[str, Any]) -> str:
    pair = result["test_pairwise"]
    cluster = result["clustering"]
    lines = [
        "# WDC Products 80pair small — TF-IDF pairwise resolution",
        "",
        "## Test pair classification",
        "",
        f"- Test pairs: {pair['pair_count']:,}",
        f"- Validation-selected threshold: {result['model']['validation_selected_threshold']:.6f}",
        f"- Selected C: {result['model']['selected_c']}",
        f"- Precision / recall / F1: {pair['precision']:.4f} / "
        f"{pair['recall']:.4f} / {pair['f1']:.4f}",
        f"- PR-AUC / ROC-AUC: {pair['pr_auc']:.4f} / {pair['roc_auc']:.4f}",
        f"- Accepted automatic-match edges: {result['automatic_match_edge_count']:,}",
        "",
        "## Test entity clustering",
        "",
        f"- Unique test offers: {cluster['offer_count']:,}",
        f"- B-cubed precision / recall / F1: "
        f"{cluster['b_cubed_precision']:.4f} / {cluster['b_cubed_recall']:.4f} / "
        f"{cluster['b_cubed_f1']:.4f}",
        f"- Pairwise precision / recall / F1: "
        f"{cluster['pairwise_precision']:.4f} / {cluster['pairwise_recall']:.4f} / "
        f"{cluster['pairwise_f1']:.4f}",
        f"- Purity / completeness: {cluster['cluster_purity']:.4f} / "
        f"{cluster['cluster_completeness']:.4f}",
        f"- False-positive cluster pairs / false-negative pairs: "
        f"{cluster['false_positive_pairs']:,} / {cluster['false_negative_pairs']:,}",
        "",
        "## Representative false merges",
        "",
    ]
    merges = cluster["error_examples"]["incorrect_merges"][:10]
    if not merges:
        lines.append("No false-merge example was observed in the evaluated test offers.")
    for item in merges:
        left = item["left_offer"]
        right = item["right_offer"]
        lines.append(
            f"- {item['left_offer_id']} ({left.get('brand')}: {left.get('title')}) "
            f"↔ {item['right_offer_id']} ({right.get('brand')}: {right.get('title')})"
        )
    lines.extend(["", "## Representative fragmented entities", ""])
    fragments = cluster["error_examples"]["fragmented_entities"][:10]
    if not fragments:
        lines.append("No fragmented-entity example was observed in the evaluated test offers.")
    for item in fragments:
        left = item["left_offer"]
        right = item["right_offer"]
        lines.append(
            f"- {item['left_offer_id']} ({left.get('brand')}: {left.get('title')}) "
            f"↔ {item['right_offer_id']} ({right.get('brand')}: {right.get('title')})"
        )
    lines.extend(["", "## Observed offer-price summaries", ""])
    summary_count = len(result["observed_offer_price_summaries"])
    lines.append(f"- Currency/entity summary groups: {summary_count:,}")
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {note}" for note in result["limitations"])
    return "\n".join(lines) + "\n"


def run(
    data_dir: Path,
    output: Path,
    *,
    config_path: Path = Path("config/classical_baselines.json"),
    seed: int = 42,
) -> dict[str, Any]:
    config = BenchmarkConfig(
        task="pairwise",
        corner_case_percent=80,
        development_size="small",
        evaluation="unseen",
    )
    archive = data_dir.parent / "80pair.zip"
    if not archive.exists():
        archive = data_dir / "80pair.zip"
    if not archive.exists():
        raise FileNotFoundError(
            "Expected official 80pair.zip; run scripts/download_wdc.py --dataset 80pair first."
        )
    extracted = data_dir
    if not any(extracted.rglob("*.json")) and not any(extracted.rglob("*.json.gz")):
        extract_archive(archive, extracted)
    splits = {
        name: load_benchmark_split(extracted, config, name)
        for name in ("train", "validation", "test")
    }
    for name, rows in splits.items():
        if not rows or not all(isinstance(row, PairwiseExample) for row in rows):
            raise ValueError(f"Expected non-empty pairwise {name} split.")
    model_settings = json.loads(config_path.read_text(encoding="utf-8"))
    tfidf_settings = model_settings.get("tfidf", {})
    result = evaluate_tfidf_resolution(
        splits["train"],
        splits["validation"],
        splits["test"],
        seed=seed,
        c_values=tuple(float(value) for value in tfidf_settings.get("c_values", (0.1, 1, 10))),
        word_ngram_range=tuple(
            int(value) for value in tfidf_settings.get("word_ngram_range", (1, 2))
        ),
        character_ngram_range=tuple(
            int(value) for value in tfidf_settings.get("character_ngram_range", (3, 5))
        ),
    )
    download_manifest_path = archive.parent / "download_manifest.json"
    download_manifest = (
        json.loads(download_manifest_path.read_text(encoding="utf-8"))
        if download_manifest_path.exists()
        else {}
    )
    source_paths = [
        "scripts/run_wdc_products_tfidf_resolution.py",
        "src/product_resolution/classical/tfidf.py",
        "src/product_resolution/classical/normalization.py",
        "src/product_resolution/classical/evaluation.py",
        "src/product_resolution/resolution/cluster_metrics.py",
        "src/product_resolution/resolution/clustering.py",
        "src/product_resolution/resolution/constraints.py",
        "src/product_resolution/resolution/graph_builder.py",
        "src/product_resolution/price_intelligence/aggregation.py",
        ".github/workflows/wdc-products-tfidf-resolution.yml",
        str(config_path),
    ]
    result["provenance"] = {
        "git_commit_sha": os.environ.get("GITHUB_SHA"),
        "github_actions_run_id": os.environ.get("GITHUB_RUN_ID"),
        "github_actions_run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
        "archive_file": archive.name,
        "archive_sha256": _sha256(archive),
        "archive_bytes": archive.stat().st_size,
        "download_manifest": download_manifest.get("archives", {}).get("80pair"),
        "split_source_files": {
            name: sorted({row.metadata.source_file for row in rows})
            for name, rows in splits.items()
        },
        "split_source_sha256": {
            name: sorted({row.metadata.source_sha256 for row in rows if row.metadata.source_sha256})
            for name, rows in splits.items()
        },
        "source_file_sha256": {path: _sha256(Path(path)) for path in source_paths},
        "test_evaluation_passes": 1,
    }
    serializable = _json_safe(result)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(serializable, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    output.with_suffix(".md").write_text(_render_report(serializable), encoding="utf-8")
    return serializable


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw/wdc-products/extracted"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/metrics/wdc_products_tfidf_resolution.json"),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/classical_baselines.json"),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.data_dir, args.output, config_path=args.config, seed=args.seed)


if __name__ == "__main__":
    main()
