# Retrieval methodology

## Purpose

Candidate generation narrows a product catalogue before a pairwise matcher evaluates candidate pairs. Retrieval results and pairwise classification results are reported separately.

## WDC Block

The implementation uses the official WDC Block CSV archive. The default run selects the small dataset and small development set. The archive contains Table A, Table B, and train, validation, and test pair files. The downloader records the source URL, retrieval timestamp, archive size, and SHA-256 digest.

Official benchmark: https://webdatacommons.org/largescaleproductcorpus/wdc-block/

Default archive: `wdcproducts80cc20rnd050un_block_s_train_s.zip`.

The loader normalises offer and pair identifiers while retaining the original columns. `cluster_id` is retained only for relevance evaluation and is never included in retrieval text. Pair labels and split metadata are not used to fit the unsupervised blockers.

## Candidate generators

- TF-IDF combines word unigrams/bigrams and character n-grams.
- BM25 uses token retrieval; the trigram variant augments tokens with character trigrams.
- Rule blocking uses brand, model identifiers, category/product type and numerical specifications.
- Dense retrieval consumes vectors produced by an external offer encoder. Faiss inner-product indexing is used when installed (`pip install faiss-cpu`); exact NumPy cosine search is the fallback.

All indexes exclude a query offer from its own result set. Returned candidate IDs are unique and tie-breaking is deterministic.

## Validation and test protocol

Candidate depth is selected on validation queries only. The WDC Block runner searches up to 50 candidates and selects the smallest depth that reaches the configured 99.5% validation pair-completeness target. If the target is not reached, it records the maximum tested depth and the achieved validation recall. Test results are then calculated at the selected depth and are not used to tune it.

Retrieval reports Recall@K, mean query recall, MRR, candidate precision, pair completeness,
reduction ratio, candidates per query, index-build time, query time, index memory and process
RSS. Recall@K and pair completeness are micro-averaged over all relevant query-catalogue pairs
(the denominator is the total number of Table A / Table B pairs sharing an entity ID, excluding
self-matches). Mean query recall averages only queries with at least one relevant Table B offer.
MRR averages over every query ID, assigning zero to queries without a relevant catalogue match.
Candidate precision uses all returned candidates across the query population; no-match queries
therefore contribute false positives when candidates are returned. Reduction ratio is 1 minus
returned candidates divided by all possible non-self query-catalogue comparisons. The JSON
output records each denominator and the number of queries in each population.

## Matcher interface

`rerank_candidates(query, candidates, scorer)` accepts either a callable receiving `(query, candidate)` pairs or an object exposing `score_pairs(pairs)`. It returns raw scores in descending order. The scorer is supplied by the pairwise model implementation; no second Transformer is created in this module. The expected interface is `score_pairs(pairs) -> one raw match logit per pair`.

The integrated pipeline treats raw scores as logits by default. Set `scores_are_logits=False` only when the scorer explicitly returns probabilities. A fitted calibrator may be supplied to convert raw scores to probabilities.

## Limitations

- Rule blocks are transparent candidate-generation heuristics, not final match decisions.
- Exact NumPy dense search is intended for the small benchmark; larger catalogues should use an installed Faiss backend.
- Dense retrieval is only evaluated after actual trained embeddings are supplied.
- Candidate recall is measured using the benchmark entity identifiers for evaluation, not as model input.


## Input validation and deterministic behaviour

Indexes reject missing/blank offer IDs and conflicting retrieval features under a duplicate
offer ID. Identical duplicate rows are retained once. Dense indexes validate matrix shape,
finite values, non-zero norms and query dimension. Exact TF-IDF and NumPy/exact-Faiss ranking
uses descending score followed by ascending offer ID. Approximate Faiss IVF remains approximate
and is not guaranteed to return the exact global top K.


## Query-level held-out split policy

WDC pair files can reuse the same Table A query offer in validation and test, even when the
pair rows themselves are disjoint. To prevent that query from selecting retrieval depth and
then contributing to held-out test metrics, the runner partitions overlapping left-side IDs
using a deterministic SHA-256 sort and alternating assignment to validation and test. This
assignment uses IDs only, never pair labels or test outcomes. Non-overlapping IDs retain their
original source split. The exact overlap count and policy are saved in the benchmark JSON and
provenance manifest. The runner fails rather than report metrics if this process leaves either
query population empty.

## Reproduction

Install the locked project dependencies and run the official small benchmark:

```bash
uv sync --locked --extra dev --extra monitoring
uv run --no-sync python scripts/run_wdc_block_small.py --force-download \
  --output reports/metrics/wdc_block_small.json \
  --manifest reports/metrics/wdc_block_small_manifest.json \
  --report reports/metrics/wdc_block_small.md
```

The same runner can be started from **Actions → WDC Block retrieval benchmark → Run workflow**.
Its validation target is configurable; the default is 0.995 pair completeness. The workflow
uploads the report, metrics JSON and checksummed provenance manifest as an artifact.
