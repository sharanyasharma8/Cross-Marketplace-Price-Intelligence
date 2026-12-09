# WDC Block dense and hybrid retrieval — research protocol

This is a separate retrieval research stage and is not part of WDC Products pairwise classification.

## Model provenance

The experiment reuses only the Transformer bi-encoder from training workflow 48116085488 / artifact 16198399535. The artifact contains separate bi-encoder and cross-encoder checkpoints. This experiment loads only TransformerBiEncoder. The bi-encoder is checked against the approved WDC Products development partition hashes, validation-PR-AUC selection history, test-not-loaded provenance and exact weight checksum before use.

## Benchmark protocol

The experiment reproduces the WDC Block small archive and its deterministic query-disjoint derived validation/test populations. It indexes all Table B offers and scores Table A query offers. Validation/test query overlap is resolved using the existing SHA-256 sorted alternation policy. Pair-file labels are relevance ground truth; Table A and Table B cluster IDs remain table-local and are not compared.

Only brand, title and description are predictive text. IDs are retained only for joining and self-match filtering. Price, currency, category, product type, separate specifications, labels and identifiers are excluded from model inputs.

## Compared methods

1. Existing word + character TF-IDF retrieval.
2. Dense exact NumPy retrieval using normalized bi-encoder vectors.
3. Exact Faiss retrieval where Faiss is available; its ranked IDs must match NumPy exact results.
4. Lexical + dense reciprocal-rank fusion (RRF).

The RRF grid is predeclared in configs/retrieval/wdc_block_dense_hybrid.yaml. The selected configuration maximizes validation pair completeness at K=50, then validation MRR@50, then labelled candidate precision@50; deterministic parameter ordering breaks remaining ties. K is the smallest validation depth meeting the 99.5% target, or 50 if it is not met. The target is not relaxed.

After RRF parameters and K are frozen, each reported test method is retrieved once at K=50. Test metrics refer only to the derived query-disjoint population from the official source test partition, not to the untouched complete source test partition.

## Metrics and limitations

Report pair completeness, recall, MRR, labelled-subset candidate precision, labelled coverage, candidate reduction, index construction time, retrieval latency, embedding time, vector/index memory bytes and process RSS. Unlabelled retrieved pairs remain unknown, not negatives. Process RSS is process-wide, not the incremental memory attributable to a single index.

The experiment compares candidate generation only. It does not measure cross-encoder reranking or downstream pairwise classification, and it does not mix WDC Block retrieval metrics with WDC Products pairwise metrics. All historical offer prices remain outside this retrieval experiment and must not be described as live marketplace prices.
