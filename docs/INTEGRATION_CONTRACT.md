# Integration contract

The retrieval and resolution modules accept mappings or objects with the following offer attributes. The data foundation can provide dataclasses or canonical records without requiring changes to these modules.

## Offer fields

Required for retrieval:

- 'offer_id' or 'id': unique offer identifier.
- 'brand', 'title', 'description': identity text; missing values are supported.

Optional fields:

- 'category', 'product_type': retrieval blocking attributes.
- 'model_number', 'capacity', 'dimensions', 'pack_quantity', 'configuration', 'generation', 'variant': structured identity checks.
- 'price', 'priceCurrency', 'seller', 'merchant', 'store', 'source': historical offer data.
- 'cluster_id': evaluation ground truth only. It is not read by candidate-generation feature construction or model scoring.

## Retrieval contract

Each index exposes:

- fit(offers) or fit(offers, embeddings) for dense retrieval.
- search(query, k) -> list[dict].

Each result has 'offer_id', 'score', and 'offer'. Candidate IDs are unique and exclude the query itself.

Dense embeddings are supplied by the Transformer implementation through an encoder callable that accepts a sequence of offers and returns an N x D numeric array. The embedding index does not own or train an encoder. The integrated pipeline receives this callable as 'query_encoder' and uses it to embed each query before searching the dense index.

## Pair scorer contract

The cross-encoder implementation should expose:

score_pairs(pairs) -> sequence[float]

Each input pair is (query_offer, candidate_offer). The output must contain one finite raw binary match logit per input pair, in the same order. If an adapter returns probabilities instead, the pipeline must be called with scores_are_logits=False and probability calibration must use an isotonic calibrator fitted to those scores.

## Pipeline contract

run_resolution_pipeline accepts query offers, an already-fitted retriever, the external scorer, and explicit match_threshold and reject_threshold values. For a dense index, also pass the query_encoder. It returns retrieval results, reranked scores, three-way decisions, accepted match edges, resolved entity IDs and currency-separated historical price summaries.

Thresholds are required inputs, not defaults. Fit calibrators and select thresholds using held-out validation/calibration data, then pass the saved policy to the pipeline. The final test set must not be used for either operation.
