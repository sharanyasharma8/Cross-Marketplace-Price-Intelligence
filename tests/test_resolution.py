from product_resolution.resolution.cluster_metrics import clustering_metrics
from product_resolution.resolution.clustering import (
    complete_linkage,
    connected_components,
    constrained_union_find,
)
from product_resolution.resolution.constraints import compatibility_conflicts


def sample_offers():
    return [
        {"id": "a", "cluster_id": "p1", "brand": "Sony", "title": "Sony WH-1000XM5 headphones"},
        {
            "id": "b",
            "cluster_id": "p1",
            "brand": "Sony",
            "title": "Sony WH1000XM5 wireless headset",
        },
        {"id": "c", "cluster_id": "p2", "brand": "Sony", "title": "Sony WH-1000XM4 headphones"},
        {"id": "d", "cluster_id": "p3", "brand": "Samsung", "title": "Samsung Galaxy S24 256GB"},
    ]


def test_identity_constraints_detect_conflicting_model_numbers():
    rows = sample_offers()
    assert "model_number" in compatibility_conflicts(rows[0], rows[2])
    assert not compatibility_conflicts(rows[0], rows[1])


def test_connected_components_keeps_singletons_and_follows_edges():
    rows = sample_offers()
    groups = connected_components(
        rows,
        [
            {"left_id": "a", "right_id": "b", "score": 0.99},
            {"left_id": "b", "right_id": "c", "score": 0.98},
        ],
        threshold=0.9,
    )
    assert groups["a"] == groups["c"]
    assert groups["d"] not in {groups["a"]}


def test_constrained_union_find_prevents_false_positive_chain():
    rows = sample_offers()
    groups = constrained_union_find(
        rows,
        [
            {"left_id": "a", "right_id": "b", "score": 0.99},
            {"left_id": "b", "right_id": "c", "score": 0.98},
        ],
        threshold=0.9,
    )
    assert groups["a"] == groups["b"]
    assert groups["c"] != groups["a"]


def test_complete_linkage_requires_all_cross_cluster_edges():
    rows = sample_offers()
    groups = complete_linkage(
        rows,
        [
            {"left_id": "a", "right_id": "b", "score": 0.99},
            {"left_id": "b", "right_id": "c", "score": 0.98},
        ],
        threshold=0.9,
    )
    assert groups["a"] == groups["b"]
    assert groups["c"] != groups["a"]


def test_cluster_metrics_report_pairwise_and_b_cubed_quality():
    result = clustering_metrics(["p1", "p1", "p2", "p2"], ["c1", "c1", "c2", "c2"])
    assert result["b_cubed_f1"] == 1.0
    assert result["pairwise_f1"] == 1.0
    assert result["cluster_purity"] == 1.0
    assert result["cluster_completeness"] == 1.0


def test_cluster_metrics_include_offer_ids_in_error_examples():
    result = clustering_metrics(["p1", "p2", "p1"], ["c1", "c1", "c2"], offer_ids=["a", "b", "c"])
    assert result["offer_count"] == 3
    assert result["error_examples"]["incorrect_merges"][0]["left_offer_id"] in {"a", "b"}
    assert result["error_examples"]["fragmented_entities"][0]["left_offer_id"] in {"a", "c"}


def test_clustering_constraints_ignore_separate_metadata_fields() -> None:
    left = {
        "id": "left",
        "brand": "Acme",
        "title": "Acme X100 Router 128 GB",
        "description": "Wi-Fi 7",
    }
    right = {
        "id": "right",
        "brand": "Acme",
        "title": "Acme X200 Router 256 GB",
        "description": "Wi-Fi 7",
    }
    baseline = compatibility_conflicts(left, right)
    assert "model_number" in baseline

    enriched_left = {
        **left,
        "model_number": "SAME-500",
        "specifications": "500 TB",
        "attributes": {"capacity": "500 TB"},
        "capacity": "500 TB",
        "dimensions": "1x1 mm",
        "pack_quantity": "10 pack",
        "configuration": "left",
        "generation": "left",
        "product_type": "router",
        "variant": "left",
        "price": "0.01",
        "price_currency": "JPY",
    }
    enriched_right = {
        **right,
        "model_number": "SAME-500",
        "specifications": "500 TB",
        "attributes": {"capacity": "500 TB"},
        "capacity": "500 TB",
        "dimensions": "1x1 mm",
        "pack_quantity": "10 pack",
        "configuration": "right",
        "generation": "right",
        "product_type": "speaker",
        "variant": "right",
        "price": "99999",
        "price_currency": "USD",
    }
    assert compatibility_conflicts(enriched_left, enriched_right) == baseline
