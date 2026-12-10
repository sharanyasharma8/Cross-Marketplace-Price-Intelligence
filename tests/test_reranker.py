from product_resolution.retrieval.reranker import evaluate_reranking, rerank_candidates


class Scorer:
    def score_pairs(self, pairs):
        return [5.0 if left.title == right.title else -1.0 for left, right in pairs]


def test_reranker_removes_duplicates_and_self_and_sorts_scores():
    query = {"id": "a", "title": "Same title"}
    same = {"id": "b", "title": "Same title"}
    other = {"id": "c", "title": "Different title"}
    rows = rerank_candidates(query, [query, other, same, same], Scorer())
    assert [row["offer_id"] for row in rows] == ["b", "c"]


def test_reranking_metrics_compare_retrieval_before_and_after():
    query = {"id": "a", "cluster_id": "p1"}
    candidates = [
        {"id": "b", "cluster_id": "p2"},
        {"id": "c", "cluster_id": "p1"},
    ]
    before = {
        "a": [
            {"offer_id": "b", "score": 0.9},
            {"offer_id": "c", "score": 0.8},
        ]
    }
    after = {
        "a": [
            {"offer_id": "c", "score": 0.99, "match_probability": 0.99},
            {"offer_id": "b", "score": 0.1, "match_probability": 0.1},
        ]
    }
    metrics = evaluate_reranking([query], candidates, before, after, k_values=(1, 2))
    assert metrics["candidate_generation"]["by_k"]["2"]["recall_at_k"] == 1.0
    assert metrics["reranked_pairwise"]["f1"] == 1.0
    assert metrics["comparisons_avoided"] == 0


def test_reranker_rejects_conflicting_duplicate_identity_features():
    import pytest

    query = {"id": "q", "brand": "Acme", "title": "Model Q"}
    candidates = [
        {"id": "same", "brand": "Acme", "title": "Model A"},
        {"id": "same", "brand": "Acme", "title": "Model B"},
    ]
    with pytest.raises(ValueError, match="conflicting identity features"):
        rerank_candidates(query, candidates, Scorer())


def test_reranker_rejects_non_finite_scores_and_receives_identity_only_features():
    import pytest

    class UnsafeScorer:
        def score_pairs(self, pairs):
            left, right = pairs[0]
            assert not hasattr(left, "price")
            assert not hasattr(left, "price_currency")
            assert not hasattr(right, "price")
            assert not hasattr(right, "price_currency")
            return [float("nan")]

    query = {"id": "q", "title": "Model Q", "price": "999", "priceCurrency": "USD"}
    candidate = {"id": "c", "title": "Model C", "price": "1", "priceCurrency": "INR"}
    with pytest.raises(ValueError, match="finite"):
        rerank_candidates(query, [candidate], UnsafeScorer())
