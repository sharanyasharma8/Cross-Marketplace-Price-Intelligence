# Integration contract

This document defines the typed boundary between benchmark data, candidate retrieval, model scoring, clustering and price intelligence.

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

## Feature boundary

The predictive model representation is `OfferFeatures`. Use:

```python
from product_resolution.retrieval.common import identity_features

safe_features = identity_features(offer)
```

The default identity representation consists only of brand, title and description. It does not contain offer IDs, product entity IDs, cluster IDs, labels, pair IDs, hard-negative flags, unseen flags, source fields, price or currency.

The reranker converts candidate records to identity-only `OfferFeatures` before calling `score_pairs`. The Transformer pairwise scorer uses the same feature type for training logits and inference. Ground-truth identifiers are used only for benchmark relevance, validation and final evaluation.

## Retrieval contract

Each index exposes `fit(offers)` or `fit(offers, embeddings)` for dense retrieval and `search(query, k) -> list[dict]`.

Each result has `offer_id`, `score` and `offer`. Candidate IDs are unique and exclude the query itself. Indexes accept the shared typed `Offer` objects or legacy mappings.

Dense embeddings are supplied by an encoder that accepts a sequence of typed offers and returns a finite N x D numeric array. The embedding index does not own or train the encoder. The integrated pipeline receives the callable as `query_encoder`.

## Pair scorer contract

```python
score_pairs(
    pairs: Sequence[tuple[OfferFeatures, OfferFeatures]]
) -> Sequence[float]
```

The scorer returns one finite raw binary match logit per input pair in the same order. It does not receive labels, identifiers, entity IDs, source metadata, price or currency. The cross-encoder and classical scorers implement this inference interface.

## Training and experiment contract

The Transformer training API is:

```python
train_transformer_models(
    train: list[PairwiseExample],
    validation: list[PairwiseExample],
    output_dir: str | Path,
    ...
) -> dict[str, Any]
```

The trainer accepts train and validation only. It uses train labels as optimization targets and validation metrics for checkpoint selection and early stopping. It does not accept or load test data.

The integrated pairwise CLI then loads the saved pairwise checkpoint, loads the official test partition, fits the calibrator and decision thresholds on validation predictions, and evaluates test once with the frozen model and decision policy.

The experiment orchestrator accepts an already-trained scorer. It does not train a model or pass test records to a training factory. Test labels are used only for final pairwise, calibration and clustering reports.

## Pipeline contract

`run_resolution_pipeline` accepts query offers, an already-fitted retriever, a feature-safe scorer, explicit `match_threshold` and `reject_threshold`, and optional calibration/encoder objects. It returns retrieval rows, reranked scores, three-way decisions, accepted edges, resolved entity IDs, clustering metrics when ground truth is available, and historical currency-separated price summaries.

Thresholds must be selected on held-out validation data. They are mandatory inputs; no default threshold is inferred from the test set.
