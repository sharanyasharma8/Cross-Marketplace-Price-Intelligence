# WDC Block dense and hybrid candidate retrieval

## Research protocol

This experiment is deliberately separate from PR #8 pairwise-resolution integration. It reuses the previously trained WDC Products bi-encoder checkpoint from training run 48116085488 (artifact 16198399535); it does not fine-tune, retrain or substitute the cross-encoder pairwise scorer.

The checkpoint verifier requires byte-exact approved train and validation source hashes, model-level and run-level test-not-loaded assertions, validation-PR-AUC checkpoint selection, the expected DistilBERT resolved revision, and an exact bi-encoder weights hash. The training run's historical configuration label was seen, but the train/validation source files are exactly the same train_small and valid_small files selected by unseen. The test file is not part of the checkpoint artifact or training process.

## Allowed retrieval inputs

Only brand, title and description enter either the bi-encoder or the lexical index. The typed Offer values passed into the encoder deliberately set price, currency and product-entity metadata to null and leave source fields empty. Offer IDs are retained only for joins, candidate identity and self-match filtering. Price, currency, category, product type and separate specifications are excluded.

## Methods

- Existing word + character TF-IDF baseline.
- Dense exact retrieval with NumPy.
- Dense exact retrieval with FAISS IndexFlatIP.
- Hybrid word + character TF-IDF and FAISS dense candidates using reciprocal-rank fusion (RRF).

NumPy and FAISS exact rankings and scores are compared across every derived validation query. RRF constants are selected by validation pair completeness at K=50; ties are broken by validation mean query recall, MRR and labelled-subset precision, then the smaller RRF constant. K is the smallest validation K reaching the configured 99.5% target, or 50 if the target is unmet. The target is not adjusted.

After the RRF constant and K are frozen, the derived test queries are encoded and retrieved once. Test labels are used only for the final metric pass. The official source test partition is not scored in its entirety: the established SHA-256-sorted alternating policy removes the 13 query-ID overlap, leaving a derived population of 993 test queries and 4,469 labelled pairs.

## Reporting

The experiment records candidate pair completeness, mean query recall, MRR, labelled-subset precision, label coverage, per-query result coverage, candidate reduction ratio, index construction time, test retrieval latency and memory measurements.

Index-memory bytes are estimates for the stored vectors or sparse matrix; they do not fully measure FAISS native allocations or encoder model memory. Process RSS includes the encoder, tokenizers, Python, numerical libraries and other runtime allocations. Embedding generation time is reported separately from index construction and query retrieval.

Unlabelled retrieved candidates are unknown, not negatives. Candidate-generation results are not pairwise-match or clustering metrics. The report must call test outcomes results on the derived query-disjoint population from the official WDC Block source test partition, never the complete untouched official test partition.

## Run status

The controlled workflow is defined in .github/workflows/wdc-block-dense-hybrid.yml. The empirical result tables and exact run/artifact provenance are appended after that workflow completes. No dense performance claim is made by this protocol document alone.
