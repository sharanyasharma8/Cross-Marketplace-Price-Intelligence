from product_resolution.pipeline import run_resolution_pipeline
from product_resolution.price_intelligence.aggregation import aggregate_prices, parse_price
from product_resolution.retrieval.dense_index import DenseIndex


class SimpleRetriever:
    def __init__(self, rows):
        self.rows = rows

    def search(self, query, k=10):
        return [
            {"offer_id": row["id"], "score": 1.0, "offer": row}
            for row in self.rows
            if row["id"] != query["id"]
        ][:k]


class SimpleScorer:
    def score_pairs(self, pairs):
        return [
            5.0
            if "".join(ch for ch in str(left.title).lower() if ch.isalnum())
            == "".join(ch for ch in str(right.title).lower() if ch.isalnum())
            else -5.0
            for left, right in pairs
        ]


def test_price_parser_rejects_invalid_values():
    assert parse_price("1,299.50") == 1299.5
    assert parse_price("N/A") is None
    assert parse_price("-2") is None


def test_price_aggregation_separates_currencies():
    rows = [
        {"id": "a", "price": "10", "priceCurrency": "USD", "seller": "Shop 1"},
        {"id": "b", "price": "12", "priceCurrency": "USD", "seller": "Shop 2"},
        {"id": "c", "price": "900", "priceCurrency": "INR", "seller": "Shop 3"},
    ]
    result = aggregate_prices(rows, entity_ids={"a": "e1", "b": "e1", "c": "e1"})
    assert len(result) == 2
    usd = next(row for row in result if row["currency"] == "USD")
    assert usd["minimum_price"] == 10
    assert usd["maximum_price"] == 12
    assert usd["seller_count"] == 2


def test_integrated_pipeline_routes_and_aggregates():
    rows = [
        {
            "id": "a",
            "cluster_id": "p1",
            "brand": "Sony",
            "title": "WH-1000XM5",
            "price": "100",
            "priceCurrency": "USD",
        },
        {
            "id": "b",
            "cluster_id": "p1",
            "brand": "Sony",
            "title": "WH1000XM5",
            "price": "110",
            "priceCurrency": "USD",
        },
        {
            "id": "c",
            "cluster_id": "p2",
            "brand": "Samsung",
            "title": "Galaxy S24",
            "price": "700",
            "priceCurrency": "USD",
        },
    ]
    result = run_resolution_pipeline(
        [rows[0]],
        SimpleRetriever(rows[1:]),
        SimpleScorer(),
        k=10,
        match_threshold=0.98,
        reject_threshold=0.1,
        scores_are_logits=True,
        clustering_method="constrained_union_find",
    )
    assert result["decisions"]["a"][0]["decision"] == "automatic_match"
    assert result["entity_ids"]["a"] == result["entity_ids"]["b"]
    assert result["price_comparisons"]
    assert result["clustering_metrics"]["offer_count"] == 3
    assert result["entity_ids"]["c"] != result["entity_ids"]["a"]


def test_integrated_pipeline_supports_dense_query_encoder():
    rows = [
        {
            "id": "a",
            "cluster_id": "p1",
            "brand": "Sony",
            "title": "WH-1000XM5",
            "price": "100",
            "priceCurrency": "USD",
        },
        {
            "id": "b",
            "cluster_id": "p1",
            "brand": "Sony",
            "title": "WH1000XM5",
            "price": "110",
            "priceCurrency": "USD",
        },
        {
            "id": "c",
            "cluster_id": "p2",
            "brand": "Samsung",
            "title": "Galaxy S24",
            "price": "700",
            "priceCurrency": "USD",
        },
    ]
    retriever = DenseIndex(use_faiss=False).fit(rows[1:], [[1.0, 0.0], [0.0, 1.0]])
    result = run_resolution_pipeline(
        [rows[0]],
        retriever,
        SimpleScorer(),
        k=10,
        match_threshold=0.98,
        reject_threshold=0.1,
        query_encoder=lambda items: [[1.0, 0.0] for _ in items],
    )
    assert result["decisions"]["a"][0]["offer_id"] == "b"
    assert result["decisions"]["a"][0]["decision"] == "automatic_match"
    assert result["clustering_metrics"]["offer_count"] == 3
    assert result["entity_ids"]["c"] != result["entity_ids"]["a"]
