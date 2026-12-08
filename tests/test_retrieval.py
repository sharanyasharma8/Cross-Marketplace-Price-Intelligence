from product_resolution.retrieval.bm25_index import BM25Index
from product_resolution.retrieval.dense_index import DenseIndex
from product_resolution.retrieval.metrics import evaluate_retrieval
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


def test_rule_blocker_ignores_all_non_identity_metadata() -> None:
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
