from __future__ import annotations

import pytest

from product_resolution.retrieval.field_aware_hybrid import (
    WEIGHT_PROFILES,
    FieldAwareHybridIndex,
    model_codes,
    specifications,
)


def test_model_codes_normalize_punctuation_from_title_and_description_only() -> None:
    query = {
        "offer_id": "A:q",
        "title": "Sony WH-1000XM5",
        "description": "Wireless headset",
        "model_number": "NOT-USED-900",
    }
    candidate = {
        "offer_id": "B:c",
        "title": "WH1000XM5 wireless headphones",
        "description": "Sony headset",
        "model_number": "OTHER-123",
    }
    assert model_codes(query)["canonical"] & model_codes(candidate)["canonical"]
    assert "notused900" not in model_codes(query)["canonical"]
    assert "other123" not in model_codes(candidate)["canonical"]


def test_specifications_normalize_spacing_case_and_integer_zeroes() -> None:
    first = {"offer_id": "A:q", "title": "Laptop 100 GB SSD", "description": "Screen 15.6 inches"}
    second = {"offer_id": "B:c", "title": "100GB storage", "description": "15.6 in display"}
    assert specifications(first) == {"100gb", "15.6in"}
    assert specifications(first) == specifications(second)


def test_field_views_use_only_brand_title_description() -> None:
    original = [
        {
            "offer_id": "B:one",
            "brand": "Acme",
            "title": "Acme X100 router",
            "description": "Wi-Fi 7 128 GB",
            "category": "bad category",
            "model_number": "FAKE-999",
            "specifications": "999 TB",
            "price": "0.01",
            "price_currency": "JPY",
            "seller": "do-not-use",
        },
        {
            "offer_id": "B:two",
            "brand": "Other",
            "title": "Other X200 router",
            "description": "Wi-Fi 6 256 GB",
        },
    ]
    altered = [
        {
            **original[0],
            "category": "different",
            "model_number": "DIFFERENT-888",
            "specifications": "888 TB",
            "price": "9999",
            "price_currency": "USD",
            "seller": "different",
        },
        original[1],
    ]
    query = {"offer_id": "A:q", "brand": "Acme", "title": "X100 router", "description": "Wi-Fi 7"}
    baseline = FieldAwareHybridIndex().fit(original).search(query, k=2)
    changed = FieldAwareHybridIndex().fit(altered).search(query, k=2)
    assert [(row["offer_id"], row["score"]) for row in baseline] == [
        (row["offer_id"], row["score"]) for row in changed
    ]


def test_model_number_and_specification_components_recover_reformatted_pair() -> None:
    query = {
        "offer_id": "A:q",
        "brand": None,
        "title": "WH1000XM5 wireless headset",
        "description": "128 GB storage",
    }
    catalogue = [
        {
            "offer_id": "B:format",
            "brand": "Sony",
            "title": "Sony WH-1000XM5 headphones",
            "description": "128GB memory",
        },
        {
            "offer_id": "B:wrong",
            "brand": "Sony",
            "title": "Sony WH-1000XM4 headphones",
            "description": "256 GB memory",
        },
        {
            "offer_id": "B:other",
            "brand": "Other",
            "title": "Portable speaker",
            "description": "Bluetooth audio",
        },
    ]
    index = FieldAwareHybridIndex().fit(catalogue)
    components = index.rank_components(query, depth=3)
    assert components["model_code"][0] == "B:format"
    assert components["specification"][0] == "B:format"
    fused = index.fuse(
        components,
        k=3,
        weights=WEIGHT_PROFILES["balanced"],
    )
    assert len({row["offer_id"] for row in fused}) == len(fused)
    assert fused[0]["offer_id"] == "B:format"


def test_reciprocal_rank_fusion_is_deterministic_and_deduplicates() -> None:
    catalogue = [
        {"offer_id": "B:z", "brand": "Acme", "title": "Phone Z"},
        {"offer_id": "B:a", "brand": "Acme", "title": "Phone A"},
    ]
    index = FieldAwareHybridIndex().fit(catalogue)
    ranks = {
        "title": ["B:z", "B:a", "B:z"],
        "brand": ["B:a", "B:z"],
        "description": [],
        "identity_fallback": ["B:z", "B:a"],
        "rare_token": [],
        "model_code": [],
        "specification": [],
        "dense_fallback": [],
    }
    first = index.fuse(ranks, k=2, weights=WEIGHT_PROFILES["balanced"])
    second = index.fuse(ranks, k=2, weights=WEIGHT_PROFILES["balanced"])
    assert [(row["offer_id"], row["score"]) for row in first] == [
        (row["offer_id"], row["score"]) for row in second
    ]
    assert len({row["offer_id"] for row in first}) == 2


def test_rrf_rejects_invalid_weights_and_depth() -> None:
    index = FieldAwareHybridIndex().fit([{"offer_id": "B:a", "brand": "Acme", "title": "Phone"}])
    ranks = {name: [] for name in WEIGHT_PROFILES["balanced"]}
    invalid = dict(WEIGHT_PROFILES["balanced"])
    invalid["title"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        index.fuse(ranks, k=1, weights=invalid)
    with pytest.raises(ValueError, match="positive"):
        FieldAwareHybridIndex(rrf_constant=0)
    with pytest.raises(ValueError, match="depth"):
        index.rank_components({"offer_id": "A:q", "title": "Phone"}, depth=0)


def test_search_has_adaptive_depth_and_excludes_duplicate_ids() -> None:
    catalogue = [
        {"offer_id": f"B:{i}", "brand": "Acme", "title": f"Acme Phone Model {i}"} for i in range(20)
    ]
    index = FieldAwareHybridIndex().fit(catalogue)
    query = {"offer_id": "A:1", "brand": "Acme", "title": "Acme Phone Model 1"}
    result = index.search(query, k=10)
    ids = [row["offer_id"] for row in result]
    assert len(ids) == len(set(ids))
    assert "A:1" not in ids
    assert len(result) <= 10


def test_empty_identity_field_views_are_skipped_safely() -> None:
    catalogue = [
        {"offer_id": "B:one", "title": "Router AX3000", "brand": None, "description": None},
        {"offer_id": "B:two", "title": "Router AX1800", "brand": "", "description": ""},
    ]
    index = FieldAwareHybridIndex().fit(catalogue)
    ranks = index.rank_components(
        {"offer_id": "A:q", "title": "Router AX3000", "brand": None, "description": None},
        depth=2,
    )
    assert ranks["brand"] == []
    assert ranks["description"] == []
    assert ranks["title"]
    assert ranks["identity_fallback"]


def test_public_search_includes_the_dense_fallback_component() -> None:
    catalogue = [
        {"offer_id": "B:match", "brand": "Acme", "title": "WH-1000XM5 headset"},
        {"offer_id": "B:other", "brand": "Other", "title": "Kitchen blender 500W"},
    ]
    query = {
        "offer_id": "A:query",
        "brand": "Acme",
        "title": "WH1000XM5 headphones",
        "description": None,
    }
    index = FieldAwareHybridIndex().fit(catalogue)
    ranks = index.rank_components(query, depth=2)
    assert ranks["dense_fallback"]
    assert "B:match" in ranks["dense_fallback"]
    results = index.search(query, k=2)
    expected = index.fuse(
        ranks,
        k=2,
        weights=WEIGHT_PROFILES["title_emphasis"],
    )
    assert [row["offer_id"] for row in results] == [
        row["offer_id"] for row in expected
    ]
    assert "B:match" in [row["offer_id"] for row in results]


def test_dense_fallback_handles_an_empty_identity_query_without_crashing() -> None:
    catalogue = [
        {"offer_id": "B:one", "brand": "Acme", "title": "Acme phone", "description": None},
        {"offer_id": "B:two", "brand": None, "title": "Other tablet", "description": None},
    ]
    query = {"offer_id": "A:empty", "brand": None, "title": None, "description": None}
    index = FieldAwareHybridIndex().fit(catalogue)
    ranks = index.rank_components(query, depth=2)
    assert ranks["dense_fallback"] == []
