# Integration contract

This document defines the typed boundary between benchmark data, candidate retrieval, model scoring, clustering and observed-price intelligence.

## Canonical offer contract

The shared dataclass is `product_resolution.schema.Offer`:

- `offer_id`
- `brand`
- `title`
- `description`
- `price`
- `price_currency`
- `product_entity_id`
- `source_fields`

Legacy mapping records may use `id`, `cluster_id` and `priceCurrency`. Retrieval and price helpers resolve those aliases through `product_resolution.retrieval.common.get_value`.

Raw `Offer` records retain observed price/currency and source identifiers for provenance, evaluation and downstream price reporting. They must not be passed directly as unrestricted predictive features.

## Predictive feature boundary

The model-facing dataclass `OfferFeatures` has exactly three fields: brand, title and description.

```python
from product_resolution.retrieval.common import identity_features

safe_features = identity_features(offer)
```

The predictive representation excludes offer IDs, product entity IDs, cluster IDs, labels, pair IDs, hard-negative flags, unseen flags, split metadata, source fields, price and currency. There is no price-aware predictive profile in the integrated contract.

The reranker converts candidate records to identity-only `OfferFeatures` before calling `score_pairs`. Transformer and classical scorers must use the same feature allow-list. A change that adds another predictive field requires an explicit project-level policy change and must not be introduced implicitly through raw source mappings.

## Retrieval contract

Each index exposes `fit(offers)` or `fit(offers, embeddings)` for dense retrieval and `search(query, k) -> list[dict]`.

Each result has `offer_id`, `score` and `offer`. Candidate IDs are unique and exclude the query itself. Indexes accept shared typed `Offer` objects or supported legacy mappings.

Dense embeddings are supplied by an encoder that accepts a sequence of typed offers and returns a finite N × D numeric array. The embedding index does not own or train the encoder. The integrated pipeline receives the callable as `query_encoder`.

## Pair scorer contract

```python
score_pairs(
    pairs: Sequence[tuple[OfferFeatures, OfferFeatures]]
) -> Sequence[float]
```

The scorer returns one finite raw binary match logit per input pair in the same order. It does not receive labels, identifiers, entity IDs, source metadata, price or currency. Cross-encoder and classical scorers implement this inference interface.

## Training and experiment contract

The Transformer training API accepts train and validation examples only. It uses train labels as optimization targets and validation metrics for checkpoint selection and early stopping. It does not accept or load test data.

The integrated pairwise CLI then loads the saved pairwise checkpoint and only afterward opens the selected held-out test partition. Calibration and decision thresholds are fitted using validation predictions; test is reserved for final reporting.

Current WDC Products source-integrity evidence approves only unseen-mode pairwise configurations for empirical scoring. The seen and half-seen modes remain blocked. Safe defaults in the CLI and model configuration therefore select unseen.

## Pipeline contract

`run_resolution_pipeline` accepts query offers, an already-fitted retriever, a feature-safe scorer, explicit `match_threshold` and `reject_threshold`, and optional calibration/encoder objects. It returns retrieval rows, reranked scores, three-way decisions, accepted edges, resolved entity IDs, clustering metrics when ground truth is available, and currency-separated observed-price summaries.

Thresholds must be selected on held-out validation data. They are mandatory inputs; no default threshold is inferred from the test set.
