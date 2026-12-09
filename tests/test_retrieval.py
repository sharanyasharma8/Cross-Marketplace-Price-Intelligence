from product_resolution.retrieval.bm25_index import BM25Index
from product_resolution.retrieval.dense_index import DenseIndex
from product_resolution.retrieval.metrics import evaluate_labeled_retrieval, evaluate_retrieval
from product_resolution.retrieval.rule_blocker import RuleBlocker
from product_resolution.retrieval.tfidf_index import TfidfIndex


def offers():
    return [
        {
            "id": "a1",
            "cluster_id": "p1",
            "brand": "Sony",
            "title": "Sony WH-1000XM5 headphones",
            "description": "Wireless noise cancelling",
        },
        {
            "id": "a2",
            "cluster_id": "p1",
            "brand": "Sony",
            "title": "WH1000XM5 wireless headset",
            "description": "Noise cancelling headphones",
        },
        {
            "id": "a3",
            "cluster_id": "p2",
            "brand": "Sony",
            "title": "Sony WH-1000XM4 headphones",
            "description": "Wireless noise cancelling",
        },
    ]


def test_tfidf_search_excludes_query_and_returns_unique_ids():
    rows = offers()
    index = TfidfIndex().fit(rows)
    found = index.search(rows[0], k=10)
    ids = [row["offer_id"] for row in found]
    assert "a1" not in ids
    assert len(ids) == len(set(ids))
    assert "a2" in ids


def test_bm25_search_excludes_query():
    rows = offers()
    index = BM25Index().fit(rows)
    found = index.search(rows[0], k=10)
    assert found
    assert all(row["offer_id"] != "a1" for row in found)


def test_bm25_trigram_supports_punctuation_variation():
    rows = offers()
    index = BM25Index(with_trigrams=True).fit(rows)
    found = index.search(rows[0], k=2)
    assert found[0]["offer_id"] == "a2"


def test_rule_blocking_finds_model_and_brand_candidate():
    rows = offers()
    blocker = RuleBlocker().fit(rows[1:])
    found = blocker.search(rows[0], k=10)
    assert "a2" in [row["offer_id"] for row in found]


def test_dense_index_exact_numpy_fallback_and_self_exclusion():
    rows = offers()
    index = DenseIndex(use_faiss=False).fit(rows, [[1, 0], [0.99, 0.01], [0, 1]])
    found = index.search([1, 0], k=2, query_id="a1")
    assert found[0]["offer_id"] == "a2"
    assert all(row["offer_id"] != "a1" for row in found)
    assert index.backend == "numpy_exact"


def test_dense_index_rejects_zero_vectors():
    rows = offers()
    try:
        DenseIndex(use_faiss=False).fit(rows, [[0, 0], [1, 0], [0, 1]])
    except ValueError as exc:
        assert "zero" in str(exc)
    else:
        raise AssertionError("Expected zero-vector validation")


def test_dense_index_rejects_conflicting_embeddings_for_duplicate_offer_id():
    import pytest

    rows = [
        {"id": "duplicate", "brand": "Acme", "title": "Same product"},
        {"id": "duplicate", "brand": "Acme", "title": "Same product"},
    ]
    with pytest.raises(ValueError, match="conflicting dense embeddings"):
        DenseIndex(use_faiss=False).fit(rows, [[1.0, 0.0], [0.0, 1.0]])


def test_retrieval_metrics_calculate_recall_and_candidate_precision():
    rows = offers()
    retrieved = {
        "a1": [{"offer_id": "a2", "score": 0.9}, {"offer_id": "a3", "score": 0.2}],
    }
    metrics = evaluate_retrieval([rows[0]], rows[1:], retrieved, k_values=(1, 2))
    assert metrics["by_k"]["1"]["recall_at_k"] == 1.0
    assert metrics["by_k"]["1"]["candidate_precision_at_k"] == 1.0
    assert metrics["by_k"]["2"]["candidate_precision_at_k"] == 0.5


def test_external_encoder_builds_dense_index():
    from product_resolution.retrieval.embedding_index import build_embedding_index

    rows = offers()

    def encoder(items):
        return [[1, 0] if item["id"] != "a3" else [0, 1] for item in items]

    index = build_embedding_index(rows, encoder, use_faiss=False)
    assert index.search([1, 0], k=1, query_id="a1")[0]["offer_id"] == "a2"


def test_duplicate_offer_id_with_conflicting_retrieval_text_is_rejected():
    import pytest

    rows = [
        {"id": "duplicate", "brand": "Acme", "title": "Model A"},
        {"id": "duplicate", "brand": "Acme", "title": "Model B"},
    ]
    with pytest.raises(ValueError, match="conflicting retrieval features"):
        TfidfIndex().fit(rows)


def test_bm25_ties_are_broken_by_offer_id_and_duplicate_ids_rejected():
    import pytest

    query = {"id": "query", "brand": "Acme", "title": "Wireless headphones"}
    rows = [
        {"id": "z-offer", "brand": "Acme", "title": "Wireless headphones"},
        {"id": "a-offer", "brand": "Acme", "title": "Wireless headphones"},
    ]
    found = BM25Index().fit(rows).search(query, k=1)
    assert [row["offer_id"] for row in found] == ["a-offer"]

    conflicting = [
        {"id": "duplicate", "brand": "Acme", "title": "Model A"},
        {"id": "duplicate", "brand": "Acme", "title": "Model B"},
    ]
    with pytest.raises(ValueError, match="conflicting retrieval features"):
        BM25Index().fit(conflicting)


def test_tfidf_ties_at_top_k_are_broken_by_offer_id():
    query = {"id": "query", "brand": "Acme", "title": "Wireless headphones"}
    rows = [
        {"id": "z-offer", "brand": "Acme", "title": "Wireless headphones"},
        {"id": "a-offer", "brand": "Acme", "title": "Wireless headphones"},
    ]
    result = TfidfIndex().fit(rows).search(query, k=1)
    assert [row["offer_id"] for row in result] == ["a-offer"]


def test_dense_search_rejects_malformed_query_shapes_and_duplicate_query_ids():
    import pytest

    rows = offers()
    index = DenseIndex(use_faiss=False).fit(rows, [[1, 0], [0, 1], [1, 1]])
    with pytest.raises(ValueError, match="shape"):
        index.search([[1, 0], [0, 1]])
    with pytest.raises(ValueError, match="unique"):
        index.search_many([[1, 0], [0, 1]], query_ids=["same", "same"])


def test_bm25_rejects_invalid_hyperparameters():
    import pytest

    with pytest.raises(ValueError, match="k1"):
        BM25Index(k1=float("nan"))
    with pytest.raises(ValueError, match="b"):
        BM25Index(b=1.1)


def test_retrieval_metrics_use_full_query_population_for_mrr_and_reduction():
    queries = [
        {"id": "q-match", "cluster_id": "p1"},
        {"id": "q-no-match", "cluster_id": "p3"},
    ]
    candidates = [
        {"id": "c-match", "cluster_id": "p1"},
        {"id": "c-other", "cluster_id": "p2"},
    ]
    retrieved = {
        "q-match": [{"offer_id": "c-match", "score": 1.0}],
        "q-no-match": [{"offer_id": "c-other", "score": 1.0}],
    }
    metrics = evaluate_retrieval(queries, candidates, retrieved, k_values=(1,))
    assert metrics["query_count"] == 2
    assert metrics["queries_with_relevant_candidates"] == 1
    assert metrics["queries_without_relevant_candidates"] == 1
    at_one = metrics["by_k"]["1"]
    assert at_one["recall_at_k"] == 1.0
    assert at_one["mean_query_recall_at_k"] == 1.0
    assert at_one["mrr_at_k"] == 0.5
    assert at_one["candidate_precision_at_k"] == 0.5
    assert at_one["reduction_ratio_at_k"] == 0.5
    assert at_one["queries_in_mrr_denominator"] == 2
    assert at_one["candidate_comparisons_denominator"] == 4


def test_rule_blocker_does_not_create_shared_blocks_from_missing_values():
    rows = [
        {"id": "a", "brand": float("nan"), "category": float("nan"), "title": None},
        {"id": "b", "brand": float("nan"), "category": float("nan"), "title": None},
    ]
    blocker = RuleBlocker().fit(rows)
    assert blocker.search(rows[0], k=10) == []


def test_dense_index_rejects_dimension_mismatch_and_non_finite_embeddings():
    import pytest

    rows = offers()
    index = DenseIndex(use_faiss=False).fit(rows, [[1, 0], [0, 1], [1, 1]])
    with pytest.raises(ValueError, match="dimension"):
        index.search([1, 2, 3])
    with pytest.raises(ValueError, match="finite"):
        DenseIndex(use_faiss=False).fit(rows, [[float("nan"), 0], [0, 1], [1, 1]])


def test_dense_index_exact_faiss_matches_numpy_backend_when_available():
    import pytest

    pytest.importorskip("faiss")
    rows = offers()
    embeddings = [[1.0, 0.0], [0.99, 0.01], [0.0, 1.0]]
    faiss_index = DenseIndex(use_faiss=True, approximate=False).fit(rows, embeddings)
    numpy_index = DenseIndex(use_faiss=False).fit(rows, embeddings)

    assert faiss_index.backend == "faiss_exact"
    faiss_results = faiss_index.search([1.0, 0.0], k=10, query_id="a1")
    numpy_results = numpy_index.search([1.0, 0.0], k=10, query_id="a1")
    assert [row["offer_id"] for row in faiss_results] == [row["offer_id"] for row in numpy_results]
    assert [row["offer_id"] for row in faiss_results][0] == "a2"
    assert all(row["offer_id"] != "a1" for row in faiss_results)
    for faiss_row, numpy_row in zip(faiss_results, numpy_results, strict=True):
        assert faiss_row["score"] == pytest.approx(numpy_row["score"], abs=1e-6)


def test_dense_index_exact_faiss_matches_numpy_at_deep_k_when_available():
    import numpy as np
    import pytest

    pytest.importorskip("faiss")
    rng = np.random.default_rng(23)
    embeddings = rng.normal(size=(320, 32)).astype(np.float32)
    embeddings[200:210] = embeddings[:10]
    embeddings[310:315] = embeddings[10:15]
    rows = [{"id": f"offer-{position}"} for position in range(len(embeddings))]

    faiss_index = DenseIndex(use_faiss=True, approximate=False).fit(rows, embeddings)
    numpy_index = DenseIndex(use_faiss=False).fit(rows, embeddings)

    query = embeddings[10]
    faiss_results = faiss_index.search(query, k=200, query_id="offer-10")
    numpy_results = numpy_index.search(query, k=200, query_id="offer-10")
    assert faiss_index.backend == "faiss_exact"
    assert [row["offer_id"] for row in faiss_results] == [row["offer_id"] for row in numpy_results]
    for faiss_row, numpy_row in zip(faiss_results, numpy_results, strict=True):
        assert faiss_row["score"] == pytest.approx(numpy_row["score"], abs=1e-6)
    repeated_faiss_results = faiss_index.search(query, k=200, query_id="offer-10")
    assert [row["offer_id"] for row in repeated_faiss_results] == [
        row["offer_id"] for row in faiss_results
    ]


def test_dense_exact_backends_break_ties_and_filter_blocked_ids_when_faiss_available():
    import numpy as np
    import pytest

    pytest.importorskip("faiss")
    rows = [{"id": value} for value in ("z-offer", "b-offer", "m-offer", "a-offer")]
    embeddings = np.ones((len(rows), 2), dtype=np.float32)
    faiss_index = DenseIndex(use_faiss=True, approximate=False).fit(rows, embeddings)
    numpy_index = DenseIndex(use_faiss=False).fit(rows, embeddings)

    for index in (faiss_index, numpy_index):
        tied = index.search([1.0, 1.0], k=2)
        assert [row["offer_id"] for row in tied] == ["a-offer", "b-offer"]

        filtered = index.search(
            [1.0, 1.0], k=3, query_id="a-offer", exclude_ids={"b-offer"}
        )
        assert [row["offer_id"] for row in filtered] == ["m-offer", "z-offer"]


def test_labelled_retrieval_metrics_do_not_treat_unlabelled_candidates_as_negatives():
    queries = [
        {"offer_id": "A:q1", "brand": "Acme", "title": "phone"},
        {"offer_id": "A:q2", "brand": "Other", "title": "tablet"},
    ]
    candidates = [
        {"offer_id": "B:c1", "brand": "Acme", "title": "phone"},
        {"offer_id": "B:c2", "brand": "Acme", "title": "phone case"},
        {"offer_id": "B:c3", "brand": "Other", "title": "tablet"},
    ]
    retrieved = {
        "A:q1": [
            {"offer_id": "B:c1", "score": 0.9},
            {"offer_id": "B:c2", "score": 0.8},
        ],
        "A:q2": [{"offer_id": "B:c3", "score": 0.7}],
    }
    labelled_pairs = [
        ("A:q1", "B:c1", 1),
        ("A:q1", "B:c2", 0),
        ("A:q2", "B:c1", 1),
    ]

    metrics = evaluate_labeled_retrieval(
        queries, candidates, retrieved, labelled_pairs, k_values=(1, 2)
    )
    at_one = metrics["by_k"]["1"]
    assert metrics["positive_labelled_pairs"] == 2
    assert at_one["pair_completeness_at_k"] == 0.5
    assert at_one["mean_query_recall_at_k"] == 0.5
    assert at_one["mrr_at_k"] == 0.5
    assert at_one["candidate_precision_at_k"] == 1.0
    assert at_one["labelled_candidate_coverage_at_k"] == 0.5
    assert at_one["candidates_returned"] == 2
    assert at_one["labelled_candidates_returned"] == 1
    assert at_one["reduction_ratio_at_k"] == 1.0 - 2 / 6


def test_retrieval_text_uses_only_brand_title_and_description() -> None:
    from product_resolution.retrieval.common import offer_text

    record = {
        "id": "offer-1",
        "brand": "Acme",
        "title": "Router X100",
        "description": "Wi-Fi 7 128 GB",
        "category": "different-category",
        "product_type": "different-type",
        "model_number": "OTHER-999",
        "specifications": "999 TB",
        "attributes": "metadata",
        "price": "0.01",
        "price_currency": "JPY",
    }
    text = offer_text(record)
    assert "brand: Acme" in text
    assert "title: Router X100" in text
    assert "description: Wi-Fi 7 128 GB" in text
    for forbidden in (
        "different-category",
        "different-type",
        "OTHER-999",
        "999 TB",
        "metadata",
        "0.01",
        "JPY",
    ):
        assert forbidden not in text


def test_rule_blocker_is_invariant_to_non_identity_metadata() -> None:
    identity_catalogue = [
        {
            "id": "candidate-a",
            "brand": "Acme",
            "title": "Acme X100 Router 128 GB",
            "description": "Wi-Fi 7",
        },
        {
            "id": "candidate-b",
            "brand": "Acme",
            "title": "Acme X200 Router 256 GB",
            "description": "Wi-Fi 7",
        },
    ]
    metadata_catalogue = [
        {
            **row,
            "category": "unrelated",
            "product_type": "unrelated",
            "model_number": "UNRELATED-999",
            "specifications": "999 TB",
            "attributes": "unrelated",
            "price": "0.01",
            "price_currency": "JPY",
        }
        for row in identity_catalogue
    ]
    query = {
        "id": "query",
        "brand": "Acme",
        "title": "Acme X100 Router 128 GB",
        "description": "Wi-Fi 7",
    }
    metadata_query = {
        **query,
        "category": "another-category",
        "product_type": "another-type",
        "model_number": "DIFFERENT-888",
        "specifications": "888 TB",
        "attributes": "another",
        "price": "99999",
        "price_currency": "USD",
    }
    baseline = RuleBlocker().fit(identity_catalogue).search(query, k=10)
    altered = RuleBlocker().fit(metadata_catalogue).search(metadata_query, k=10)
    assert [(row["offer_id"], row["score"]) for row in baseline] == [
        (row["offer_id"], row["score"]) for row in altered
    ]
