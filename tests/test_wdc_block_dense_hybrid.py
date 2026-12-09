from __future__ import annotations

import pandas as pd
import pytest

from scripts.run_wdc_block_dense_hybrid import (
    _identity_records,
    _selected_k,
    reciprocal_rank_fusion,
)


def test_identity_records_expose_only_allowed_text_and_lookup_id() -> None:
    frame = pd.DataFrame(
        [
            {
                "offer_id": "42",
                "brand": "Acme",
                "title": "Router X100",
                "description": "Wi-Fi 7",
                "price": "0.01",
                "priceCurrency": "JPY",
                "category": "leak",
                "cluster_id": "entity-leak",
                "model_number": "OTHER-999",
            }
        ]
    )
    rows = _identity_records(frame, "B")
    assert rows == [
        {
            "offer_id": "B:42",
            "brand": "Acme",
            "title": "Router X100",
            "description": "Wi-Fi 7",
        }
    ]


def test_rrf_is_deterministic_and_deduplicates_candidates() -> None:
    lexical = [
        {"offer_id": "B:z", "score": 0.9, "offer": {"id": "z"}},
        {"offer_id": "B:a", "score": 0.8, "offer": {"id": "a"}},
        {"offer_id": "B:z", "score": 0.7, "offer": {"id": "z"}},
    ]
    dense = [
        {"offer_id": "B:a", "score": 0.99, "offer": {"id": "a"}},
        {"offer_id": "B:b", "score": 0.98, "offer": {"id": "b"}},
    ]
    first = reciprocal_rank_fusion(
        lexical,
        dense,
        rrf_constant=30,
        lexical_weight=1.0,
        dense_weight=1.0,
        k=3,
    )
    second = reciprocal_rank_fusion(
        lexical,
        dense,
        rrf_constant=30,
        lexical_weight=1.0,
        dense_weight=1.0,
        k=3,
    )
    assert [row["offer_id"] for row in first] == ["B:a", "B:z", "B:b"]
    assert first == second
    assert len({row["offer_id"] for row in first}) == len(first)


def test_rrf_rejects_invalid_constants_weights_and_depth() -> None:
    rows = [{"offer_id": "B:a", "score": 1.0, "offer": {}}]
    with pytest.raises(ValueError, match="positive"):
        reciprocal_rank_fusion(
            rows, rows, rrf_constant=0, lexical_weight=1, dense_weight=1, k=1
        )
    with pytest.raises(ValueError, match="positive"):
        reciprocal_rank_fusion(
            rows, rows, rrf_constant=10, lexical_weight=0, dense_weight=1, k=1
        )
    with pytest.raises(ValueError, match="positive"):
        reciprocal_rank_fusion(
            rows, rows, rrf_constant=10, lexical_weight=1, dense_weight=1, k=0
        )


def test_validation_selects_smallest_k_meeting_target_or_preserves_maximum() -> None:
    metrics = {
        "by_k": {
            "1": {"pair_completeness_at_k": 0.80},
            "2": {"pair_completeness_at_k": 0.995},
            "3": {"pair_completeness_at_k": 1.0},
        }
    }
    assert _selected_k(metrics, 0.995) == (2, True)
    assert _selected_k(metrics, 1.0) == (50, False)
