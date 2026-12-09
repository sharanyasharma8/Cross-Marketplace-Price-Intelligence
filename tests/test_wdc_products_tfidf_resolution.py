from scripts.run_wdc_products_tfidf_resolution import evaluate_tfidf_resolution

from product_resolution.schema import (
    BenchmarkConfig,
    BenchmarkSplitMetadata,
    Offer,
    PairwiseExample,
)


def _offer(identifier: str, entity: str, brand: str, title: str, price: str) -> Offer:
    return Offer(
        offer_id=identifier,
        brand=brand,
        title=title,
        description=f"{brand} {title}",
        price=price,
        price_currency="USD",
        product_entity_id=entity,
    )


def _pair(
    left: Offer,
    right: Offer,
    label: int,
    split: str,
    config: BenchmarkConfig,
) -> PairwiseExample:
    metadata = BenchmarkSplitMetadata(
        config=config,
        split=split,
        source_file=f"synthetic/{split}.jsonl",
        source_sha256=None,
    )
    return PairwiseExample(
        pair_id=f"{left.offer_id}#{right.offer_id}",
        left=left,
        right=right,
        label=label,
        is_hard_negative=False,
        metadata=metadata,
    )


def _partition(split: str, config: BenchmarkConfig) -> list[PairwiseExample]:
    prefix = {"train": "tr", "validation": "va", "test": "te"}[split]
    entity_prefix = "unseen-" if split == "test" else ""
    a = _offer(f"{prefix}-a", f"{entity_prefix}p1", "Acme", "Wireless headphones Model X", "100")
    b = _offer(f"{prefix}-b", f"{entity_prefix}p1", "Acme", "Model X wireless headset", "110")
    c = _offer(f"{prefix}-c", f"{entity_prefix}p2", "Contoso", "Television 55 inch", "300")
    d = _offer(f"{prefix}-d", f"{entity_prefix}p2", "Contoso", "55 inch TV UHD", "320")
    return [
        _pair(a, b, 1, split, config),
        _pair(a, c, 0, split, config),
        _pair(c, d, 1, split, config),
        _pair(b, d, 0, split, config),
    ]


def test_existing_tfidf_baseline_runs_pairwise_clustering_and_observed_prices():
    config = BenchmarkConfig("pairwise", 80, "small", "unseen")
    result = evaluate_tfidf_resolution(
        _partition("train", config),
        _partition("validation", config),
        _partition("test", config),
        seed=42,
        c_values=(0.1, 1.0),
    )

    assert result["model"]["baseline"] == "existing_classical_tfidf_logistic_regression"
    assert result["test_pairwise"]["pair_count"] == 4
    assert set(("precision", "recall", "f1", "pr_auc", "roc_auc")).issubset(result["test_pairwise"])
    assert result["clustering"]["offer_count"] == 4
    assert set(
        (
            "b_cubed_precision",
            "b_cubed_recall",
            "b_cubed_f1",
            "pairwise_precision",
            "pairwise_recall",
            "pairwise_f1",
            "cluster_purity",
            "cluster_completeness",
        )
    ).issubset(result["clustering"])
    assert all(
        edge["score"] >= result["model"]["validation_selected_threshold"]
        for edge in result.get("match_edges", [])
    )
    assert result["observed_offer_price_summaries"]
    assert all(
        item["price_basis"] == "observed_marketplace_offers_only"
        and item["inferred"] is False
        and item["fx_conversion_applied"] is False
        for item in result["observed_offer_price_summaries"]
    )
