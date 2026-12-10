import pytest

from product_resolution.experiments.pairwise import _unique_test_offers
from product_resolution.pipeline import run_resolution_pipeline
from product_resolution.price_intelligence.aggregation import aggregate_prices, parse_price
from product_resolution.retrieval.dense_index import DenseIndex
from product_resolution.schema import Offer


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
    assert "seller_count" not in usd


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


def test_price_parser_rejects_locale_ambiguous_and_malformed_values():
    assert parse_price("$1,299.50") == 1299.5
    assert parse_price("10.50 USD") == 10.5
    assert parse_price("1.234,56") is None
    assert parse_price(float("inf")) is None
    assert parse_price(True) is None


def test_unknown_currency_and_invalid_prices_are_not_compared():
    rows = [
        {"id": "usd-priced", "price": "100", "priceCurrency": "USD"},
        {"id": "usd-missing", "price": "N/A", "priceCurrency": "USD"},
        {"id": "currency-missing", "price": "200"},
    ]
    result = aggregate_prices(rows, entity_ids={row["id"]: "entity" for row in rows})
    usd = next(row for row in result if row["currency"] == "USD")
    unknown = next(row for row in result if row["currency"] is None)
    assert usd["minimum_price"] == 100.0
    assert usd["maximum_price"] == 100.0
    assert usd["missing_or_invalid_price_count"] == 1
    assert unknown["minimum_price"] is None
    assert unknown["median_price"] is None
    assert unknown["comparison_status"] == "not_comparable_missing_or_unknown_currency"
    assert unknown["inferred"] is False
    assert unknown["fx_conversion_applied"] is False


def test_end_to_end_pipeline_does_not_propagate_transitive_false_match_into_prices():
    rows = [
        {
            "id": "a",
            "cluster_id": "p1",
            "brand": "Samsung",
            "title": "Galaxy S24 256GB",
            "price": "100",
            "priceCurrency": "USD",
        },
        {
            "id": "b",
            "cluster_id": "p1",
            "brand": "Samsung",
            "title": "Galaxy S24",
            "price": "110",
            "priceCurrency": "USD",
        },
        {
            "id": "c",
            "cluster_id": "p2",
            "brand": "Samsung",
            "title": "Galaxy S24 512GB",
            "price": "120",
            "priceCurrency": "USD",
        },
    ]

    class AllCandidates:
        def search(self, query, k=10):
            return [
                {"offer_id": row["id"], "score": 1.0, "offer": row}
                for row in rows
                if row["id"] != query["id"]
            ][:k]

    class ChainScorer:
        def score_pairs(self, pairs):
            values = []
            for left, right in pairs:
                left_title = left.title or ""
                right_title = right.title or ""
                conflict = ("256GB" in left_title and "512GB" in right_title) or (
                    "512GB" in left_title and "256GB" in right_title
                )
                values.append(-5.0 if conflict else 5.0)
            return values

    result = run_resolution_pipeline(
        rows,
        AllCandidates(),
        ChainScorer(),
        match_threshold=0.98,
        reject_threshold=0.1,
        k=10,
        scores_are_logits=True,
        clustering_method="constrained_union_find",
    )
    assert result["entity_ids"]["a"] == result["entity_ids"]["b"]
    assert result["entity_ids"]["c"] != result["entity_ids"]["a"]
    comparisons = result["price_comparisons"]
    assert len(comparisons) == 2
    assert {row["currency"] for row in comparisons} == {"USD"}
    merged = next(row for row in comparisons if row["entity_id"] == result["entity_ids"]["a"])
    assert merged["minimum_price"] == 100.0
    assert merged["maximum_price"] == 110.0
    assert merged["price_basis"] == "observed_marketplace_offers_only"
    assert merged["inferred"] is False


def test_pipeline_rejects_conflicting_candidate_snapshots_for_same_offer_id():
    import pytest

    queries = [
        {"id": "query-a", "brand": "Acme", "title": "Phone"},
        {"id": "query-b", "brand": "Acme", "title": "Laptop"},
    ]

    class ConflictingRetriever:
        def search(self, query, k=10):
            title = "Acme Phone" if query["id"] == "query-a" else "Acme Laptop"
            return [
                {
                    "offer_id": "shared-candidate",
                    "score": 1.0,
                    "offer": {
                        "id": "shared-candidate",
                        "brand": "Acme",
                        "title": title,
                        "price": "100",
                        "priceCurrency": "USD",
                    },
                }
            ]

    class Scorer:
        def score_pairs(self, pairs):
            return [5.0 for _ in pairs]

    with pytest.raises(ValueError, match="conflicting snapshots"):
        run_resolution_pipeline(
            queries,
            ConflictingRetriever(),
            Scorer(),
            match_threshold=0.9,
            reject_threshold=0.1,
            k=5,
        )


def test_observed_price_summaries_do_not_infer_seller_counts_or_price_history():
    rows = [
        {
            "id": "a",
            "price": "100",
            "priceCurrency": "USD",
            "seller": "Store 1",
            "timestamp": "2024-01-01",
        },
        {
            "id": "b",
            "price": "120",
            "priceCurrency": "USD",
            "seller": "Store 2",
            "timestamp": "2025-01-01",
        },
    ]
    summaries = aggregate_prices(rows, entity_ids={"a": "entity", "b": "entity"})
    assert len(summaries) == 1
    summary = summaries[0]
    assert summary["price_basis"] == "observed_marketplace_offers_only"
    assert summary["minimum_price"] == 100.0
    assert summary["maximum_price"] == 120.0
    assert summary["median_price"] == 110.0
    assert summary["inferred"] is False
    assert summary["fx_conversion_applied"] is False
    assert "seller_count" not in summary
    assert "price_change" not in summary
    assert "historical_price_comparison" not in summary


def test_pipeline_adds_only_automatic_matches_to_final_graph():
    rows = [
        {
            "id": "query",
            "cluster_id": "entity-query",
            "brand": "Acme",
            "title": "Acme Phone",
            "price": "100",
            "priceCurrency": "USD",
        },
        {
            "id": "accepted",
            "cluster_id": "entity-query",
            "brand": "Acme",
            "title": "Acme Phone",
            "price": "110",
            "priceCurrency": "USD",
        },
        {
            "id": "review",
            "cluster_id": "entity-review",
            "brand": "Acme",
            "title": "Acme Tablet",
            "price": "200",
            "priceCurrency": "USD",
        },
        {
            "id": "rejected",
            "cluster_id": "entity-rejected",
            "brand": "Other",
            "title": "Other Camera",
            "price": "300",
            "priceCurrency": "USD",
        },
    ]

    class ThreeWayRetriever:
        def search(self, query, k=10):
            return [{"offer_id": row["id"], "score": 1.0, "offer": row} for row in rows[1:]][:k]

    class ThreeWayScorer:
        def score_pairs(self, pairs):
            scores = []
            for _, right in pairs:
                if right.title == "Acme Phone":
                    scores.append(5.0)
                elif right.title == "Acme Tablet":
                    scores.append(0.0)
                else:
                    scores.append(-5.0)
            return scores

    result = run_resolution_pipeline(
        [rows[0]],
        ThreeWayRetriever(),
        ThreeWayScorer(),
        match_threshold=0.9,
        reject_threshold=0.1,
        k=10,
        scores_are_logits=True,
        clustering_method="constrained_union_find",
    )
    outcomes = {row["offer_id"]: row["decision"] for row in result["decisions"]["query"]}
    assert outcomes == {
        "accepted": "automatic_match",
        "review": "manual_review",
        "rejected": "reject",
    }
    assert result["match_edges"] == [
        {"left_id": "accepted", "right_id": "query", "score": result["match_edges"][0]["score"]}
    ]
    assert result["entity_ids"]["query"] == result["entity_ids"]["accepted"]
    assert result["entity_ids"]["review"] != result["entity_ids"]["query"]
    assert result["entity_ids"]["rejected"] != result["entity_ids"]["query"]


@pytest.mark.parametrize(
    ("field", "first_value", "second_value"),
    (
        ("price", "100", "101"),
        ("priceCurrency", "USD", "EUR"),
        ("seller", "Store A", "Store B"),
    ),
)
def test_pipeline_rejects_conflicting_price_snapshot_for_duplicate_offer_id(
    field, first_value, second_value
):
    queries = [
        {"id": "query-a", "brand": "Acme", "title": "Acme Phone"},
        {"id": "query-b", "brand": "Acme", "title": "Acme Tablet"},
    ]

    class ConflictingPriceRetriever:
        def search(self, query, k=10):
            snapshot = {
                "id": "shared-candidate",
                "brand": "Acme",
                "title": "Acme Shared Product",
                "description": "Same identity snapshot",
                "price": "100",
                "priceCurrency": "USD",
                "seller": "Store A",
            }
            snapshot[field] = first_value if query["id"] == "query-a" else second_value
            return [{"offer_id": "shared-candidate", "score": 1.0, "offer": snapshot}][:k]

    class AcceptScorer:
        def score_pairs(self, pairs):
            return [5.0 for _ in pairs]

    with pytest.raises(ValueError, match="conflicting snapshots"):
        run_resolution_pipeline(
            queries,
            ConflictingPriceRetriever(),
            AcceptScorer(),
            match_threshold=0.9,
            reject_threshold=0.1,
            k=5,
        )


@pytest.mark.parametrize(
    ("field", "first_value", "second_value"),
    (
        ("price", "100", "101"),
        ("priceCurrency", "USD", "EUR"),
        ("seller", "Store A", "Store B"),
    ),
)
def test_pipeline_rejects_conflicting_snapshot_reusing_query_id(field, first_value, second_value):
    query = {
        "id": "query",
        "brand": "Acme",
        "title": "Acme Phone",
        "description": "Same product",
        "price": "100",
        "priceCurrency": "USD",
        "seller": "Store A",
    }

    class SelfDuplicateRetriever:
        def search(self, _query, k=10):
            duplicate = dict(query)
            duplicate[field] = second_value
            return [{"offer_id": "query", "score": 1.0, "offer": duplicate}][:k]

    with pytest.raises(ValueError, match="conflicting snapshots"):
        run_resolution_pipeline(
            [query],
            SelfDuplicateRetriever(),
            SimpleScorer(),
            match_threshold=0.9,
            reject_threshold=0.1,
            k=5,
        )


@pytest.mark.parametrize(
    ("field", "first_value", "second_value"),
    (
        ("price", "100", "101"),
        ("price_currency", "USD", "EUR"),
        ("seller", "Store A", "Store B"),
    ),
)
def test_pipeline_rejects_conflicting_typed_offer_snapshots(field, first_value, second_value):
    values = {
        "price": "100",
        "price_currency": "USD",
        "seller": "Store A",
    }
    query_values = dict(values)
    query_values[field] = first_value
    query = Offer(
        offer_id="typed-query",
        brand="Acme",
        title="Acme Phone",
        description="Same identity",
        price=query_values["price"],
        price_currency=query_values["price_currency"],
        product_entity_id="entity-query",
        source_fields={"seller": query_values["seller"]},
    )
    candidate_values = dict(values)
    candidate_values[field] = second_value
    candidate = Offer(
        offer_id="typed-query",
        brand="Acme",
        title="Acme Phone",
        description="Same identity",
        price=candidate_values["price"],
        price_currency=candidate_values["price_currency"],
        product_entity_id="entity-query",
        source_fields={"seller": candidate_values["seller"]},
    )

    class TypedSelfDuplicateRetriever:
        def search(self, _query, k=10):
            return [{"offer_id": candidate.offer_id, "score": 1.0, "offer": candidate}][:k]

    with pytest.raises(ValueError, match="conflicting snapshots"):
        run_resolution_pipeline(
            [query],
            TypedSelfDuplicateRetriever(),
            SimpleScorer(),
            match_threshold=0.9,
            reject_threshold=0.1,
            k=5,
        )


def test_pipeline_rejects_connected_components_before_price_aggregation():
    query = {"id": "query", "brand": "Acme", "title": "Acme Phone"}
    with pytest.raises(ValueError, match="connected_components ignores"):
        run_resolution_pipeline(
            [query],
            SimpleRetriever([]),
            SimpleScorer(),
            match_threshold=0.9,
            reject_threshold=0.1,
            clustering_method="connected_components",
        )


@pytest.mark.parametrize(
    ("field", "first_value", "second_value"),
    (
        ("price", "100", "101"),
        ("priceCurrency", "USD", "EUR"),
        ("seller", "Store A", "Store B"),
        ("capacity", "128GB", "256GB"),
        ("model_number", "X100", "X200"),
        ("product_type", "phone", "tablet"),
        ("cluster_id", "entity-a", "entity-b"),
    ),
)
def test_price_aggregation_rejects_conflicting_duplicate_offer_snapshots(
    field, first_value, second_value
) -> None:
    first = {
        "id": "duplicate",
        "cluster_id": "entity-a",
        "brand": "Acme",
        "title": "Acme Phone X100",
        "description": "Same identity",
        "price": "100",
        "priceCurrency": "USD",
        "seller": "Store A",
    }
    second = dict(first)
    first[field] = first_value
    second[field] = second_value

    with pytest.raises(ValueError, match="inconsistent offer snapshots"):
        aggregate_prices([first, second], entity_ids={"duplicate": "resolved-entity"})


def test_price_aggregation_deduplicates_identical_offer_snapshots() -> None:
    offer = {
        "id": "same-offer",
        "price": "100.00",
        "priceCurrency": "USD",
        "seller": "Store A",
    }
    rows = aggregate_prices(
        [offer, dict(offer)],
        entity_ids={"same-offer": "resolved-entity"},
    )
    assert len(rows) == 1
    assert rows[0]["offer_count"] == 1
    assert rows[0]["priced_offer_count"] == 1
    assert rows[0]["minimum_price"] == 100.0


def test_price_aggregation_rejects_distinct_unparseable_price_snapshots() -> None:
    first = {"id": "duplicate", "price": "not-a-price", "priceCurrency": "USD"}
    second = {"id": "duplicate", "price": "another-invalid-price", "priceCurrency": "USD"}
    with pytest.raises(ValueError, match="inconsistent offer snapshots"):
        aggregate_prices([first, second], entity_ids={"duplicate": "resolved-entity"})


@pytest.mark.parametrize(
    ("field", "second_value"),
    (
        ("price", "101"),
        ("priceCurrency", "EUR"),
        ("seller", "Store B"),
        ("capacity", "256GB"),
        ("model_number", "X200"),
    ),
)
def test_pairwise_unique_test_offers_rejects_conflicting_snapshots(field, second_value) -> None:
    from types import SimpleNamespace

    first = {
        "id": "repeated",
        "brand": "Acme",
        "title": "Acme Phone X100",
        "description": "Same identity",
        "cluster_id": "entity-a",
        "price": "100",
        "priceCurrency": "USD",
        "seller": "Store A",
    }
    second = dict(first)
    second[field] = second_value
    examples = [
        SimpleNamespace(left=first, right={"id": "right-a"}),
        SimpleNamespace(left=second, right={"id": "right-b"}),
    ]
    with pytest.raises(ValueError, match="inconsistent test-split snapshots"):
        _unique_test_offers(examples)


def test_pipeline_rejects_conflicting_structured_identity_for_duplicate_offer_id() -> None:
    queries = [
        {"id": "query-a", "brand": "Acme", "title": "Phone"},
        {"id": "query-b", "brand": "Acme", "title": "Tablet"},
    ]

    class ConflictingStructuredRetriever:
        def search(self, query, k=10):
            candidate = {
                "id": "shared-candidate",
                "brand": "Acme",
                "title": "Acme Product X100",
                "description": "Same title and description",
                "model_number": "X100" if query["id"] == "query-a" else "X200",
                "price": "100",
                "priceCurrency": "USD",
                "seller": "Store A",
            }
            return [{"offer_id": "shared-candidate", "score": 1.0, "offer": candidate}][:k]

    with pytest.raises(ValueError, match="conflicting snapshots"):
        run_resolution_pipeline(
            queries,
            ConflictingStructuredRetriever(),
            SimpleScorer(),
            match_threshold=0.9,
            reject_threshold=0.1,
            k=5,
        )


@pytest.mark.parametrize(
    ("field", "first_value", "second_value"),
    (
        ("seller_id", "seller-1", "seller-2"),
        ("merchant", "Merchant A", "Merchant B"),
        ("merchant_id", "merchant-1", "merchant-2"),
        ("store", "Store A", "Store B"),
        ("store_id", "store-1", "store-2"),
        ("vendor", "Vendor A", "Vendor B"),
        ("vendor_id", "vendor-1", "vendor-2"),
    ),
)
def test_price_aggregation_checks_secondary_seller_aliases(
    field, first_value, second_value
) -> None:
    first = {
        "id": "duplicate",
        "price": "100",
        "priceCurrency": "USD",
        "seller": "Primary Seller",
        field: first_value,
    }
    second = dict(first)
    second[field] = second_value

    with pytest.raises(ValueError, match="inconsistent offer snapshots"):
        aggregate_prices([first, second], entity_ids={"duplicate": "resolved-entity"})


def test_price_aggregation_checks_currency_aliases_independently() -> None:
    first = {
        "id": "duplicate",
        "price": "100",
        "price_currency": "USD",
        "priceCurrency": "USD",
    }
    second = dict(first)
    second["priceCurrency"] = "EUR"

    with pytest.raises(ValueError, match="inconsistent offer snapshots"):
        aggregate_prices([first, second], entity_ids={"duplicate": "resolved-entity"})


def test_price_aggregation_checks_seller_aliases_in_typed_source_fields() -> None:
    first = Offer(
        offer_id="duplicate",
        brand="Acme",
        title="Acme Phone",
        description="Same identity",
        price="100",
        price_currency="USD",
        product_entity_id="entity",
        source_fields={"seller": "Primary Seller", "merchant": "Merchant A"},
    )
    second = Offer(
        offer_id="duplicate",
        brand="Acme",
        title="Acme Phone",
        description="Same identity",
        price="100",
        price_currency="USD",
        product_entity_id="entity",
        source_fields={"seller": "Primary Seller", "merchant": "Merchant B"},
    )

    with pytest.raises(ValueError, match="inconsistent offer snapshots"):
        aggregate_prices([first, second], entity_ids={"duplicate": "resolved-entity"})
