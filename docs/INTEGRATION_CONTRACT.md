# Integration contract

This document defines the typed boundary between data loading, candidate retrieval, model scoring, clustering and price intelligence.

## Canonical offer contract

The shared dataclass is product_resolution.schema.Offer:

- offer_id
- brand
- title
- description
- price
- price_currency
- product_entity_id
- source_fields

Legacy mapping records may use id, cluster_id and priceCurrency. Retrieval and price helpers resolve those aliases through product_resolution.retrieval.common.get_value.

## Feature boundary

The only accepted model feature representation is OfferFeatures. Call:

~~~python
from product_resolution.retrieval.common import identity_features

safe_features = identity_features(offer)
~~~

The default identity representation consists only of brand, title and description. It does not contain offer IDs, product entity IDs, cluster IDs, labels, pair IDs, hard-negative flags, unseen flags, source fields, price or currency.

The reranker converts candidate records to identity-only OfferFeatures before calling score_pairs. The pairwise experiment runner uses the same feature conversion for both training and inference. Ground-truth identifiers are used only for benchmark relevance and evaluation.

## Retrieval contract

Each index exposes fit(offers) or fit(offers, embeddings) for dense retrieval and search(query, k) -> list[dict].

Each result has offer_id, score and offer. Candidate IDs are unique and exclude the query itself. Indexes accept the shared typed Offer objects or legacy mappings.

Dense embeddings are supplied by an external encoder that accepts a sequence of offers and returns an N x D numeric array. The embedding index does not own or train the encoder. The integrated pipeline receives the callable as query_encoder.

## Pair scorer contract

~~~python
score_pairs(pairs: Sequence[tuple[OfferFeatures, OfferFeatures]]) -> Sequence[float]
~~~

The scorer returns one finite raw binary match logit per input pair in the same order. It does not receive labels, identifiers, entity IDs, source metadata, price or currency. A probability-returning adapter must be explicitly identified and must use a compatible calibration setup; the default interface expects logits.

## Pairwise experiment factory

~~~python
build_scorer(training_feature_pairs, *, artifact_dir, seed) -> scorer
~~~

Each training item is (left_features, right_features, label). The model factory fits only on the training partition and returns a score_pairs implementation. The orchestrator calibrates and selects match/reject thresholds from validation predictions only. Test labels are used only for final reporting.

## Pipeline contract

run_resolution_pipeline accepts query offers, an already-fitted retriever, a feature-safe scorer, explicit match_threshold and reject_threshold, and optional calibration/encoder objects. It returns retrieval rows, reranked scores, three-way decisions, accepted edges, resolved entity IDs, clustering metrics when ground truth is available, and historical currency-separated price summaries.

Thresholds must be selected on held-out validation data. They are mandatory inputs; no default threshold is inferred from the test set.
