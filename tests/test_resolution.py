from product_resolution.resolution.cluster_metrics import clustering_metrics
from product_resolution.resolution.clustering import (
    complete_linkage,
    connected_components,
    constrained_union_find,
)
from product_resolution.resolution.constraints import compatibility_conflicts
from product_resolution.resolution.graph_builder import build_match_graph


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


def test_graph_builder_canonicalizes_duplicate_edges_and_keeps_maximum_score():
    rows = sample_offers()[:2]
    graph = build_match_graph(
        rows,
        [
            {"left_id": "a", "right_id": "b", "score": 0.81},
            {"left_id": "b", "right_id": "a", "score": 0.94},
        ],
        threshold=0.8,
    )
    assert graph["edges"] == [{"left_id": "a", "right_id": "b", "score": 0.94}]


def test_graph_and_clustering_reject_non_finite_edge_probabilities():
    import math

    import pytest

    rows = sample_offers()
    with pytest.raises(ValueError, match="finite"):
        build_match_graph(rows, [{"left_id": "a", "right_id": "b", "score": math.nan}])
    with pytest.raises(ValueError, match="finite"):
        connected_components(rows, [{"left_id": "a", "right_id": "b", "score": math.inf}])


def test_constrained_clustering_blocks_conflicting_capacity_along_a_chain():
    rows = [
        {"id": "small", "title": "Phone 128GB storage"},
        {"id": "bridge", "title": "Phone"},
        {"id": "large", "title": "Phone 256GB storage"},
    ]
    groups = constrained_union_find(
        rows,
        [
            {"left_id": "small", "right_id": "bridge", "score": 0.99},
            {"left_id": "bridge", "right_id": "large", "score": 0.98},
        ],
        threshold=0.9,
    )
    assert groups["small"] == groups["bridge"]
    assert groups["large"] != groups["small"]


def test_missing_non_finite_identity_attributes_are_not_contradictions():
    import math

    left = {
        "id": "a",
        "title": "Acme Phone",
        "model_number": float("nan"),
        "capacity": float("nan"),
        "product_type": float("nan"),
    }
    right = {
        "id": "b",
        "title": "Acme Phone 128GB",
        "model_number": None,
        "capacity": "128GB",
        "product_type": "phone",
    }
    assert compatibility_conflicts(left, right) == []
    assert math.isnan(left["model_number"])


def test_clustering_uses_only_high_confidence_text_derived_identity_values():
    left = {
        "id": "left",
        "brand": "Acme",
        "title": "Acme Product ab123",
        "model_number": "X100",
        "capacity": "128GB",
        "category": "phone",
    }
    right = {
        "id": "right",
        "brand": "Acme",
        "title": "Acme Product ab124",
        "model_number": "X200",
        "capacity": "256GB",
        "category": "tablet",
    }
    # Lowercase incidental model-like tokens are ambiguous, and metadata is outside
    # the identity-only contract. It must not create a hard clustering contradiction.
    assert compatibility_conflicts(left, right) == []


def test_text_model_number_cue_can_support_a_hard_conflict():
    left = {"id": "left", "brand": "Acme", "title": "Acme device Model No: ab123"}
    right = {"id": "right", "brand": "Acme", "title": "Acme device Model No: ab124"}
    assert compatibility_conflicts(left, right) == ["model_number"]


def test_clustering_blocks_device_to_accessory_merge_from_title_text():
    left = {
        "id": "phone",
        "brand": "Samsung",
        "title": "Samsung Galaxy S24 smartphone",
    }
    right = {
        "id": "case",
        "brand": "Samsung",
        "title": "Protective case for Samsung Galaxy S24",
    }
    assert "product_type" in compatibility_conflicts(left, right)


def test_multi_valued_or_generic_specification_does_not_hard_veto():
    left = {"id": "left", "brand": "Acme", "title": "Acme device 128GB or 256GB"}
    right = {"id": "right", "brand": "Acme", "title": "Acme device 512GB"}
    assert compatibility_conflicts(left, right) == []


def test_connectivity_version_is_pairwise_evidence_not_universal_cluster_veto():
    left = {"id": "left", "brand": "Acme", "title": "Acme wireless router Wi-Fi 6"}
    right = {"id": "right", "brand": "Acme", "title": "Acme wireless router Wi-Fi 7"}
    assert compatibility_conflicts(left, right) == []
