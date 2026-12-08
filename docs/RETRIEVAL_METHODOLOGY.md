# Retrieval methodology

## Purpose

Candidate generation narrows a catalogue before a pairwise matcher evaluates candidate pairs. Retrieval/blocking results are reported separately from pairwise classification and entity-clustering results.

## Official WDC Block benchmark

The runner uses the official WDC Block small archive:

- Archive: `wdcproducts80cc20rnd050un_block_s_train_s.zip`
- Source: https://data.dws.informatik.uni-mannheim.de/largescaleproductcorpus/data/wdc-block/wdcproducts80cc20rnd050un_block_s_train_s.zip
- Benchmark description: https://webdatacommons.org/largescaleproductcorpus/wdc-block/

The downloader verifies ZIP CRC integrity and records the exact archive byte count, retrieval timestamp, source URL and SHA-256 digest. The runner inspects all five CSV members, recording member paths, CRC32, SHA-256, columns, inferred dtypes, null counts, pair-label counts and row counts. The run manifest additionally hashes the benchmark runner, loader, retrieval implementation, configuration, workflow and dependency lockfile.

The archive contains Table A, Table B and labelled train, validation and test pair files. Each index is fitted on Table B only. The matching validation/test pair labels define the known relevant A–B pairs for candidate-generation evaluation. Pair labels are not retrieval features and are not used to fit the unsupervised blockers. The train pair split is retained for archive-integrity and provenance checks, not used to fit these unsupervised methods.

Table A and Table B IDs are namespaced as `A:<id>` and `B:<id>` inside the runner. This preserves the two-table identity domain for self-match filtering and joining even when the same numeric ID appears on both sides. The synthetic namespace never enters the retrieval text. Offer IDs, entity/cluster IDs, pair labels and pair IDs are excluded from retrieval features.

The source Table A and Table B `cluster_id` columns are table-local identifiers and are not compared across tables. The pair files also carry explicit binary labels; those labels define the known relevant A–B pairs for retrieval evaluation. Unlabelled candidate pairs must not be silently converted into negative examples.

### WDC Block metric definitions

For a selected query population and cut-off K:

- **Recall@K / pair completeness** is the number of positive labelled A–B pairs retrieved in the first K results divided by all positive labelled pairs in that split's selected query population. This is micro-averaged over positive pairs.
- **Mean query recall@K** is the macro average of per-query recall over query IDs with at least one positive labelled pair.
- **MRR@K** averages reciprocal rank over every query ID in the selected split. A query with no positive labelled pair, or with no positive retrieved result, contributes zero.
- **Candidate precision@K** is computed over retrieved candidates that have an explicit label in the corresponding official split. It is therefore labelled-subset precision, not a claim that every unlabelled candidate is negative.
- **Labelled candidate coverage@K** is labelled retrieved pairs divided by all retrieved candidates. This reports how much of the candidate set has an explicit source label and must accompany labelled-subset precision.
- **Reduction ratio@K** is one minus all returned candidates divided by the full cross-table query-catalogue comparison population (number of queries × Table B size).
- Candidate counts, labelled candidate counts, the relevant-pair denominator, query populations, index-build time, total and mean query latency, index memory estimate and process RSS are retained in the JSON and report.

The WDC Block test split contains only a sample of labelled pairs, not exhaustive negative annotations over the full Cartesian product. For that reason, the report never treats an unlabelled retrieved pair as a negative when computing candidate precision. Pair completeness is measured only against the explicit positive pairs supplied by the benchmark.

### K selection and test discipline

Candidate depth is selected using validation query IDs and validation labels only. The runner searches up to K=50 and selects the smallest K that reaches the configured 99.5% validation pair-completeness target. If no K meets the target, it retains K=50 and records `validation_target_reached=false`; the target is never relaxed silently.

The source validation and test pair files can reuse Table A query IDs. The runner partitions any overlapping query IDs deterministically using a SHA-256 sort and alternating assignment, without consulting pair labels. It filters each split's pair labels to the resulting disjoint query population. The exact overlap count and assignment policy are stored in the metrics and provenance manifest.

Each test query is searched once, after validation has frozen K. A single ranked result list at the largest required reporting depth is used to calculate all reported test cut-offs. Test labels are never used to select K, methods or parameters.

## Candidate generators

- **TF-IDF** combines word and character n-grams.
- **BM25** uses token retrieval.
- **BM25 character trigram** augments tokens with character-trigram features.
- **Rule blocking** uses brand, model identifiers, category/product type and numerical specifications.
- **Dense retrieval** consumes vectors supplied by an external offer encoder. Exact Faiss search is used when the optional dependency is installed; otherwise the exact NumPy backend is available. Approximate Faiss IVF is explicitly approximate and is not treated as exact-top-K validation.

No additional retrieval algorithm is introduced merely to increase method count. The existing lexical and rule-based implementations are evaluated first.

## Feature and reranker interface contract

Retrieval text is derived only from brand, title, description, category and product type (with price opt-in disabled for this benchmark). Identifiers, labels, pair IDs, cluster IDs, source metadata, currency and price do not enter the retrieval or reranker feature representation.

`rerank_candidates(query, candidates, scorer)` accepts a callable receiving `(query, candidate)` pairs or an object exposing `score_pairs(pairs)`. It requires one finite numeric score per pair and returns candidates in deterministic descending-score order. The existing pairwise scorer contract returns raw match logits; calibration and automatic-match decisions are separate pipeline stages.

## Retrieval backend validation

The test suite exercises TF-IDF, BM25, BM25 character trigrams, rule blocking, and the exact NumPy dense fallback. A separate CI job installs the optional CPU Faiss dependency and checks exact Faiss result IDs and scores against NumPy exact retrieval. Approximate IVF behaviour is not covered by that parity assertion.

## WDC Products is a separate evaluation

WDC Products pairwise evaluation measures classification, thresholded decisions and entity resolution. Its precision/recall/F1, B-cubed, purity, completeness and false-merge/fragmentation examples are not WDC Block candidate-generation metrics. The two benchmark results must not be merged into one score.

## Reproduction

Install the locked project dependencies:

```bash
uv sync --locked --extra dev --extra monitoring
```

Run the official benchmark:

```bash
uv run --no-sync python scripts/run_wdc_block_small.py --force-download \
  --validation-target 0.995 \
  --output reports/metrics/wdc_block_small.json \
  --manifest reports/metrics/wdc_block_small_manifest.json \
  --report reports/metrics/wdc_block_small.md
```

The same run is available from **Actions → WDC Block retrieval benchmark**. Its validation target defaults to 0.995 and can be supplied manually. The workflow retains the source archive, result JSON, Markdown report and SHA-256 provenance manifest as an evidence artifact.

## Limitations

- WDC Block's labelled pair files cover only a subset of the full A×B space. Candidate precision is therefore labelled-subset precision with explicit coverage, not fully observed catalogue-wide precision.
- WDC Block evaluates candidate generation; it does not by itself evaluate pairwise match decisions or final entity clusters.
- Dense retrieval is only an empirical benchmark result when trained or otherwise controlled embeddings are supplied and actually evaluated.
- Source `cluster_id` values are not compared across Table A and Table B because those identifiers are table-local. Explicit pair-file labels are the retrieval relevance ground truth.


## Completed WDC Block run: source-split audit correction

The completed Actions run used the official WDC Block small source archive, but the runner's query-overlap policy creates derived evaluation populations. Source validation has 212 query IDs / 336 pairs and source test has 1,000 query IDs / 4,500 pairs. Thirteen left-side query IDs occur in both. The run SHA-256-sorts those IDs and alternates them between evaluated validation and evaluated test, filtering each source split to the IDs assigned to it. This yields 206 validation queries / 326 pairs and 993 test queries / 4,469 pairs; seven source test queries and 31 test pair rows are excluded. The resulting test scores must be labelled as results on a derived query-disjoint population from the official source test partition, not on the complete official test partition. The one validation/test pair duplicate (2318, 2250) is assigned to test and its validation copy is excluded, so it does not enter validation K selection. The three train/test pair overlaps do not affect this unsupervised retrieval experiment because the train pair labels are not used to fit or tune any retrieval index; each index is fitted on Table B offer records only.

See [WDC_BLOCK_EVALUATION_AUDIT.md](WDC_BLOCK_EVALUATION_AUDIT.md) for the reproducible ID-level assignment and [WDC_BLOCK_BENCHMARK_REPORT.md](WDC_BLOCK_BENCHMARK_REPORT.md) for the corrected results and claim boundary.
