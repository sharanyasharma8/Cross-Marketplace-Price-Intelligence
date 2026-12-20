"""Train and evaluate a MiniLM -> FAISS -> BERT two-stage product matcher.

The bi-encoder choice is made on validation Recall@K. The BERT cross-encoder is
calibrated on candidates retrieved from validation. The test partition is opened
only after those choices are frozen and is used for the selected bi-encoder and
the corresponding cross-encoder reranking evaluation.
"""

# ruff: noqa: I001
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from product_resolution.experiments.transformer_comparison import (
    evaluate_frozen_policy,
    fit_validation_policy,
    score_examples,
)
from product_resolution.loader import load_pairwise
from product_resolution.models.advanced_training import (
    distill_bi_encoder_from_cross_encoder,
    train_contrastive_bi_encoder,
)
from product_resolution.models.bi_encoder import TransformerBiEncoder
from product_resolution.models.common import TransformerModelConfig
from product_resolution.models.pairwise_scorer import TransformerPairwiseScorer
from product_resolution.models.training import (
    TrainingConfig,
    train_pairwise_cross_encoder,
)
from product_resolution.retrieval.common import offer_id, unique_records
from product_resolution.retrieval.dense_index import DenseIndex
from product_resolution.schema import (
    BenchmarkConfig,
    Offer,
    PairwiseExample,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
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


def _candidate_pairs(
    encoder: TransformerBiEncoder,
    rows: list[PairwiseExample],
    *,
    candidate_k: int,
) -> dict[str, Any]:
    """Index right-side offers and retrieve top-K candidates for unique left offers."""
    queries, _ = unique_records([row.left for row in rows])
    catalogue, _ = unique_records([row.right for row in rows])
    if not queries or not catalogue:
        raise ValueError("Each split must contain queries and a candidate catalogue.")
    catalogue_embeddings = encoder.encode_offers(catalogue)
    index = DenseIndex(use_faiss=True, approximate=False).fit(catalogue, catalogue_embeddings)
    if index.backend != "faiss_exact":
        raise RuntimeError(
            "The two-stage matcher requires FAISS exact retrieval. "
            "Install faiss-cpu>=1.8,<2 and rerun."
        )
    query_embeddings = encoder.encode_offers(queries)
    query_to_candidates: dict[str, list[Offer]] = {}
    query_to_truth: dict[str, set[str]] = {}
    pair_examples: list[PairwiseExample] = []
    metadata = rows[0].metadata

    for query, query_vector in zip(queries, query_embeddings, strict=True):
        query_id = offer_id(query)
        entity_id = str(query.product_entity_id)
        truth = {
            offer_id(candidate)
            for candidate in catalogue
            if candidate.product_entity_id is not None
            and str(candidate.product_entity_id) == entity_id
            and offer_id(candidate) != query_id
        }
        query_to_truth[query_id] = truth
        retrieved = index.search(
            query_vector,
            k=min(candidate_k, len(catalogue)),
            query_id=query_id,
        )
        selected = [item["offer"] for item in retrieved]
        query_to_candidates[query_id] = selected
        for candidate in selected:
            label = int(
                query.product_entity_id is not None
                and candidate.product_entity_id is not None
                and str(query.product_entity_id) == str(candidate.product_entity_id)
            )
            pair_examples.append(
                PairwiseExample(
                    pair_id=f"{query_id}#{offer_id(candidate)}",
                    left=query,
                    right=candidate,
                    label=label,
                    is_hard_negative=False,
                    metadata=metadata,
                    source_fields={},
                )
            )

    eligible = {query_id: truth for query_id, truth in query_to_truth.items() if truth}
    retrieved_positive_count = sum(
        len({offer_id(candidate) for candidate in query_to_candidates[query_id]} & truth)
        for query_id, truth in eligible.items()
    )
    total_positive_count = sum(len(truth) for truth in eligible.values())
    hit_count = sum(
        bool({offer_id(candidate) for candidate in query_to_candidates[query_id]} & truth)
        for query_id, truth in eligible.items()
    )
    recall = retrieved_positive_count / total_positive_count if total_positive_count else 0.0
    hit_rate = hit_count / len(eligible) if eligible else 0.0
    return {
        "queries": queries,
        "catalogue": catalogue,
        "query_to_candidates": query_to_candidates,
        "query_to_truth": query_to_truth,
        "eligible_query_count": len(eligible),
        "pair_recall_at_k": recall,
        "query_hit_rate_at_k": hit_rate,
        "retrieved_positive_count": retrieved_positive_count,
        "total_positive_count": total_positive_count,
        "pair_examples": pair_examples,
        "candidate_k": candidate_k,
        "catalogue_size": len(catalogue),
        "query_count": len(queries),
        "retrieval_backend": index.backend,
    }


def _ranking_metrics(
    retrieval: dict[str, Any],
    examples: list[PairwiseExample],
    logits: np.ndarray,
) -> dict[str, float]:
    score_by_pair = {row.pair_id: float(score) for row, score in zip(examples, logits, strict=True)}
    reciprocal_ranks: list[float] = []
    ndcg_values: list[float] = []
    for query_id, candidates in retrieval["query_to_candidates"].items():
        truth = retrieval["query_to_truth"].get(query_id, set())
        if not truth:
            continue
        ranked = sorted(
            candidates,
            key=lambda candidate: (
                -score_by_pair.get(f"{query_id}#{offer_id(candidate)}", float("-inf")),
                offer_id(candidate),
            ),
        )
        relevant_ranks = [
            rank for rank, candidate in enumerate(ranked, start=1) if offer_id(candidate) in truth
        ]
        reciprocal_ranks.append(1.0 / relevant_ranks[0] if relevant_ranks else 0.0)
        dcg = sum(1.0 / math.log2(rank + 1) for rank in relevant_ranks)
        ideal_count = min(len(truth), len(ranked))
        ideal_dcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
        ndcg_values.append(dcg / ideal_dcg if ideal_dcg else 0.0)
    return {
        "mrr_at_k": float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0,
        "ndcg_at_k": float(np.mean(ndcg_values)) if ndcg_values else 0.0,
        "eligible_query_count": len(reciprocal_ranks),
    }


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_two_stage(
    manifest: dict[str, Any],
    minilm_settings: TransformerModelConfig,
    minilm_training: TrainingConfig,
    bert_settings: TransformerModelConfig,
    bert_training: TrainingConfig,
    benchmark: BenchmarkConfig,
    output_dir: Path,
    *,
    candidate_k: int = 100,
) -> dict[str, Any]:
    if candidate_k < 1:
        raise ValueError("candidate_k must be positive.")
    train = _load_verified_split(manifest, "train", benchmark)
    validation = _load_verified_split(manifest, "validation", benchmark)

    # Stage 1: supervised-contrastive MiniLM training on train; checkpoint selection on validation.
    mini_encoder = TransformerBiEncoder.from_huggingface(minilm_settings)
    contrastive_summary = train_contrastive_bi_encoder(
        train,
        validation,
        mini_encoder,
        output_dir / "minilm_contrastive",
        training_config=minilm_training,
    )
    contrastive_checkpoint = output_dir / "minilm_contrastive" / "bi_encoder"
    contrastive_encoder = TransformerBiEncoder.load_pretrained(contrastive_checkpoint)

    # Stage 2: fine-tune BERT cross-encoder on labelled pairs; checkpoint selection on validation.
    train_pairwise_cross_encoder(
        train,
        validation,
        output_dir / "bert_cross_encoder",
        transformer_config=bert_settings,
        training_config=bert_training,
    )
    bert_checkpoint = output_dir / "bert_cross_encoder" / "pairwise_scorer"
    teacher = TransformerPairwiseScorer.load_pretrained(bert_checkpoint)
    teacher_provenance = json.loads(
        (bert_checkpoint / "dataset_provenance.json").read_text(encoding="utf-8")
    )
    teacher_manifest = bert_checkpoint / "checkpoint_manifest.json"
    teacher_manifest_sha = _sha256(teacher_manifest)

    # Distil the BERT teacher into a separate MiniLM student using train labels
    # and validation-only model selection.
    distilled_student = TransformerBiEncoder.load_pretrained(contrastive_checkpoint)
    distillation_summary = distill_bi_encoder_from_cross_encoder(
        train,
        validation,
        teacher,
        distilled_student,
        output_dir / "minilm_distilled",
        teacher_checkpoint_sha256=teacher_manifest_sha,
        teacher_provenance=teacher_provenance,
        training_config=minilm_training,
    )
    distilled_checkpoint = output_dir / "minilm_distilled" / "bi_encoder"
    distilled_encoder = TransformerBiEncoder.load_pretrained(distilled_checkpoint)

    # Choose the retriever by validation Recall@K, with nDCG@K as a deterministic tie-break.
    validation_candidates: dict[str, dict[str, Any]] = {}
    for name, encoder in (
        ("minilm_contrastive", contrastive_encoder),
        ("minilm_distilled", distilled_encoder),
    ):
        validation_candidates[name] = _candidate_pairs(encoder, validation, candidate_k=candidate_k)
    selected_retriever_name = max(
        validation_candidates,
        key=lambda name: (
            validation_candidates[name]["query_hit_rate_at_k"],
            validation_candidates[name]["pair_recall_at_k"],
            name == "minilm_distilled",
        ),
    )
    selected_encoder = (
        contrastive_encoder
        if selected_retriever_name == "minilm_contrastive"
        else distilled_encoder
    )
    selected_validation = validation_candidates[selected_retriever_name]

    # Fit cross-encoder calibration and the selective match policy on the selected
    # retriever's validation candidates only.
    calibration_rows = selected_validation["pair_examples"]
    if not calibration_rows or {row.label for row in calibration_rows} != {0, 1}:
        raise RuntimeError(
            "Retrieved validation candidates must contain both positive and negative labels."
        )
    calibrator, decision_policy, calibration_report = fit_validation_policy(
        teacher, calibration_rows
    )
    validation_logits, _ = score_examples(teacher, calibration_rows)
    validation_ranking = _ranking_metrics(selected_validation, calibration_rows, validation_logits)

    # Test is opened only after retriever choice and validation-only calibration are frozen.
    test = _load_verified_split(manifest, "test", benchmark)
    test_candidates = _candidate_pairs(selected_encoder, test, candidate_k=candidate_k)
    test_rows = test_candidates["pair_examples"]
    if not test_rows:
        raise RuntimeError("No test candidates were retrieved.")
    test_report = evaluate_frozen_policy(teacher, test_rows, calibrator, decision_policy)
    test_logits, _ = score_examples(teacher, test_rows)
    test_ranking = _ranking_metrics(test_candidates, test_rows, test_logits)
    report = {
        "benchmark": {
            "task": benchmark.task,
            "corner_case_percent": benchmark.corner_case_percent,
            "development_size": benchmark.development_size,
            "evaluation": benchmark.evaluation,
        },
        "models": {
            "bi_encoder": {
                "name": "sentence-transformers/all-MiniLM-L6-v2",
                "revision": minilm_settings.revision,
                "training_objective": "supervised_contrastive",
                "contrastive_training": contrastive_summary,
                "distillation": distillation_summary,
                "selected_validation_variant": selected_retriever_name,
            },
            "cross_encoder": {
                "name": bert_settings.model_checkpoint,
                "revision": bert_settings.revision,
                "training_objective": "binary_pairwise_classification",
                "checkpoint_manifest_sha256": teacher_manifest_sha,
            },
        },
        "candidate_generation": {
            "k": candidate_k,
            "validation": {
                name: {
                    key: value
                    for key, value in result.items()
                    if key
                    not in {
                        "queries",
                        "catalogue",
                        "query_to_candidates",
                        "query_to_truth",
                        "pair_examples",
                    }
                }
                for name, result in validation_candidates.items()
            },
            "selected_retriever": selected_retriever_name,
            "test": {
                key: value
                for key, value in test_candidates.items()
                if key
                not in {
                    "queries",
                    "catalogue",
                    "query_to_candidates",
                    "query_to_truth",
                    "pair_examples",
                }
            },
        },
        "cross_encoder_reranking": {
            "validation_calibration": calibration_report,
            "validation_ranking": validation_ranking,
            "test_classification": test_report,
            "test_ranking": test_ranking,
        },
        "source_sha256": {
            split: _expected_hash(manifest, split) for split in ("train", "validation", "test")
        },
        "test_loaded_after_validation_selection": True,
        "test_used_for_model_or_threshold_selection": False,
        "limitations": [
            "The public WDC 80pair-small-unseen configuration is a small benchmark, "
            "not 180K listings.",
            "Recall@K is computed over unique left-side queries and the right-side catalogue "
            "present in each official partition.",
            "Category/attribute-aware mining uses explicitly supplied structured metadata "
            "when present and otherwise deterministic category/attribute extraction from "
            "brand, title and description; these fields are used for sampling only.",
            "This result does not establish performance on other WDC configurations "
            "or live marketplaces.",
        ],
    }
    _write_json(output_dir / "two_stage_matcher_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--minilm-config",
        type=Path,
        default=Path("configs/models/transformer_minilm_bi_encoder_80_small.json"),
    )
    parser.add_argument(
        "--bert-config",
        type=Path,
        default=Path("configs/models/transformer_bert_cross_encoder_80_small.json"),
    )
    parser.add_argument("--corner-case-percent", type=int, choices=(20, 50, 80), default=80)
    parser.add_argument("--development-size", choices=("small", "medium", "large"), default="small")
    parser.add_argument("--evaluation", choices=("unseen",), default="unseen")
    parser.add_argument("--candidate-k", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/two_stage"))
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    minilm = json.loads(args.minilm_config.read_text(encoding="utf-8"))
    bert = json.loads(args.bert_config.read_text(encoding="utf-8"))
    benchmark = BenchmarkConfig(
        task="pairwise",
        corner_case_percent=args.corner_case_percent,
        development_size=args.development_size,
        evaluation=args.evaluation,
    )
    for config in (minilm, bert):
        dataset = config["dataset"]
        expected = {
            "task": benchmark.task,
            "corner_case_percent": benchmark.corner_case_percent,
            "development_size": benchmark.development_size,
            "evaluation": benchmark.evaluation,
        }
        if any(dataset.get(key) != value for key, value in expected.items()):
            parser.error(
                "Model configuration dataset settings do not match the selected benchmark."
            )
    report = run_two_stage(
        manifest,
        TransformerModelConfig.from_dict(minilm["model"]),
        TrainingConfig(**minilm["training"]),
        TransformerModelConfig.from_dict(bert["model"]),
        TrainingConfig(**bert["training"]),
        benchmark,
        args.output_dir,
        candidate_k=args.candidate_k,
    )
    result = {
        "selected_retriever": report["candidate_generation"]["selected_retriever"],
        "test_candidate_query_hit_rate_at_k": report["candidate_generation"]["test"][
            "query_hit_rate_at_k"
        ],
        "test_candidate_pair_recall_at_k": report["candidate_generation"]["test"][
            "pair_recall_at_k"
        ],
        "test_cross_encoder_f1": report["cross_encoder_reranking"]["test_classification"]["f1"],
        "test_cross_encoder_mrr_at_k": report["cross_encoder_reranking"]["test_ranking"][
            "mrr_at_k"
        ],
        "report": str(args.output_dir / "two_stage_matcher_report.json"),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
