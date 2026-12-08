# WDC Block small — corrected benchmark report

**Evaluation status:** completed once; the current test metrics apply to a deterministic, query-disjoint **derived evaluation population** from the official source test partition. They are not results on the complete, untouched official test partition.

This is a reporting correction based on the archived outputs from the completed benchmark. It does not rerun retrieval, rescore test queries, change K, or select a different model.

## Run and provenance

- Dataset: WDC Block small
- Source archive: wdcproducts80cc20rnd050un_block_s_train_s.zip
- Canonical source: https://data.dws.informatik.uni-mannheim.de/largescaleproductcorpus/data/wdc-block/wdcproducts80cc20rnd050un_block_s_train_s.zip
- Archive bytes: 2,239,301
- Archive SHA-256: `dd18af229f14376c50dc63c67f44354bb05d9e7b1ddfde5efdedb85a0edefc88`
- Benchmark Actions run: [48146543579](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48146543579)
- Evidence artifact: [wdc-block-small-retrieval-evidence, artifact 16207319431](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48146543579/artifacts/16207319431)
- Benchmark source commit: `74b3f25e8ed93d9e76903d638945edde7a2e9415`
- Environment recorded in manifest: Python 3.12.16, pandas 3.1.2, Linux x86_64

All five CSV members passed ZIP CRC verification. Per-member byte sizes, SHA-256 hashes, CRC32 values, column names, inferred dtypes, null counts and pair label counts are in the evidence artifact.

The evidence ZIP SHA-256 is `bf71d5565dd738d1f8a72a31f93c1f1e5837a56979553691235085820fa20f20`. The hashes recorded in the artifact's provenance manifest are:
- Results JSON: `14601f9518d0f2c553f5c2875f6f4c96f540ad8764d3f71e937ec400ae64b2b6`
- Original generated Markdown: `d7925b013874a20dcc0478a4e31734775628bd02dec663b0436d467e11aee48a`
- Provenance manifest: `df81a2aa15c255ff4d5f4cd1f07880928da9707f38f0a5fc2f3669b79d69629b`

## Source partitions and evaluated populations

The original archive contains:

| Source split | Pair rows | Positive | Negative | Left queries |
|---|---:|---:|---:|---:|
| Train | 674 | 266 | 408 | 313 |
| Validation | 336 | 133 | 203 | 212 |
| Test | 4,500 | 500 | 4,000 | 1,000 |

The source validation and test partitions share 13 left-side query IDs. The runner sorts those IDs by SHA-256 of their string representation and alternates them between evaluated validation and evaluated test. Seven shared IDs are retained in validation and removed from test; six are retained in test and removed from validation. The assignment is label-blind but changes both evaluation populations:

| Evaluated population | Queries | Pair rows | Positive | Negative |
|---|---:|---:|---:|---:|
| Derived validation | 206 | 326 | 131 | 195 |
| Derived test | 993 | 4,469 | 497 | 3,972 |

Thus, 31 rows (3 positive, 28 negative) are removed from source test and ten rows (2 positive, 8 negative) from source validation. The reported test pair-completeness denominator is 497 positive labelled pairs, not all 500 positives in source test. The exact IDs, per-ID assignment order, overlapping pair audit and interpretation are in [WDC_BLOCK_EVALUATION_AUDIT.md](WDC_BLOCK_EVALUATION_AUDIT.md).

**Claim boundary:** “official WDC Block source archive” is accurate. The reported test values must be called results on the derived query-disjoint population from that source test partition, not results on the complete official test partition.

## Retrieval result at K=50

The configured validation target is **99.5% pair completeness**. K is selected using derived validation only: the smallest K from 1 to 50 meeting the target. No method met the target, so K=50 is retained and the target is marked unmet for every method. Each method's derived test queries were searched once after validation selection; the test results were not used to tune K, parameters or method selection.

| Candidate generator | Validation pair completeness@50 | Target met | Derived-test recall@50 / pair completeness | Mean query recall@50 | MRR@50 | Labelled-subset precision@50 | Label coverage@50 | Reduction ratio@50 | Candidates |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| Word + character TF-IDF | 96.95% | No | 96.58% | 96.58% | 0.1387 | 0.2864 | 0.0338 | 0.9900 | 49,650 |
| BM25 | 90.08% | No | 91.15% | 91.15% | 0.1339 | 0.2908 | 0.0314 | 0.9900 | 49,650 |
| BM25 + character trigrams | 80.92% | No | 84.51% | 84.51% | 0.1303 | 0.2945 | 0.0287 | 0.9900 | 49,650 |
| Rule-based blocking | 46.56% | No | 29.58% | 29.58% | 0.0710 | 0.5288 | 0.0504 | 0.9989 | 5,513 |

Word + character TF-IDF is the strongest of the four evaluated candidate generators in pair completeness at K=50. Its 96.95% validation and 96.58% derived-test values remain below the configured 99.5% target. The target is not relaxed, and these results do not establish 99.5% recall.

## Candidate generators and measurement

- **Word + character TF-IDF:** two fitted TF-IDF spaces; word unigrams/bigrams and character 3–5 grams, weighted 0.6/0.4, with deterministic score and offer-ID ordering.
- **BM25:** lexical token retrieval with the configured BM25 parameters (k1=1.5, b=0.75) and deterministic tie ordering.
- **BM25 + character trigrams:** BM25 over word tokens augmented with padded character trigrams for each token.
- **Rule-based blocking:** deterministic blocks for model identifiers parsed from title/description, brand+model and brand+specification combinations parsed from title/description, with weighted hits, de-duplication and deterministic ordering.

All four indexes are fitted on Table B. Retrieval text and rule features use exactly brand, title and description. Model-number and numeric-specification signals are parsed from the allowed title/description text only. Category, product type, separately supplied model-number/specification/attribute fields, offer IDs, cluster IDs, pair labels, pair IDs, price and currency are excluded. The train pair split is loaded and integrity-checked but is not used to fit the unsupervised candidate generators.

### Metric definitions

- **Recall@K / pair completeness:** positive labelled A–B pairs retrieved in the top K divided by all positive labelled pairs in the evaluated population (micro pair recall).
- **Mean query recall@K:** macro-average of per-query recall over queries having at least one positive labelled pair.
- **MRR@K:** reciprocal rank averaged over every query ID; queries without a positive labelled pair contribute zero.
- **Candidate precision@K:** positive retrieved pairs divided only by retrieved candidates with an explicit label in the evaluated source split.
- **Label coverage@K:** retrieved candidates with an explicit label divided by all retrieved candidates.
- **Reduction ratio@K:** one minus returned candidates divided by the full query × catalogue comparison population. For derived test this denominator is 993 × 5,000 = 4,965,000 comparisons.

WDC Block labels do not exhaustively annotate the full A×B Cartesian product. Unlabelled retrieved candidates are unknown, not negatives. Precision is therefore explicitly labelled-subset precision, and label coverage must be read beside it. For example, TF-IDF's 0.2864 precision applies only to its labelled retrieved candidates; label coverage is 0.0338 (3.38%).

For MRR, the denominator is all 993 derived-test queries. Mean query recall is averaged over the 497 derived-test queries with at least one positive labelled pair. Pair completeness is micro-averaged over the 497 positive pairs.

### Runtime and memory

| Candidate generator | Index build (s) | Derived-test query time (s) | Mean query (ms) | Index memory estimate (bytes) | Process RSS after search (MiB) |
|---|---:|---:|---:|---:|---:|
| Word + character TF-IDF | 5.5883 | 35.8791 | 36.132 | 40,613,108 | 465.7 |
| BM25 | 0.8061 | 35.8277 | 36.080 | 20,869,840 | 482.9 |
| BM25 + character trigrams | 1.7733 | 241.0731 | 242.772 | 114,426,320 | 552.9 |
| Rule-based blocking | 0.5620 | 0.0675 | 0.068 | 1,114,047 | 549.9 |

These timings come from one completed Actions run, not repeated trials; there are no confidence intervals or run-to-run variance estimates. Build and query times are specific to the recorded runner environment and should not be treated as hardware-independent latency guarantees. Index-memory values are implementation-reported estimates, not process-wide peak allocations. Process RSS is measured after each method's search and includes the Python process, imported libraries and other runtime allocations; it is not an isolated memory measurement of that index. In particular, the rule blocker’s small index estimate alongside a large process RSS illustrates why those columns are not interchangeable.

## Dense retrieval boundary

Dense retrieval is available through a separate embedding interface. The NumPy exact fallback is tested, and a separate optional Faiss CPU CI job verifies exact Faiss IDs/scores against NumPy. Dense retrieval is **not** ranked in this WDC Block leaderboard because this completed run did not supply a controlled, benchmark-ready embedding encoder and embedding-generation protocol. Backend parity is not empirical WDC Block retrieval performance.

## Candidate generation is not pairwise matching

This WDC Block run measures whether labelled relevant A–B pairs enter a candidate list. It does not measure a pairwise matcher’s classification precision/recall, automatic-match decisions, or final entity-cluster quality. The separate WDC Products pairwise-resolution evaluation is a different experiment and its scores must not be merged into this leaderboard.

## Resolution and observed-price integration

The downstream implementation is a separate pipeline stage:

1. Retrieval narrows the catalogue; the reranker receives identity-only query/candidate features, rejects duplicate candidate IDs with conflicting identity snapshots, validates one finite score per pair and orders results deterministically.
2. The decision policy separates accepted automatic matches from review/reject outcomes. Only accepted automatic-match edges enter the final graph.
3. The graph builder canonicalizes undirected edges, retains the strongest duplicate probability, rejects malformed/non-finite/out-of-range probabilities and sorts deterministically.
4. Constrained union-find checks every cross-cluster offer pair for hard identity contradictions before merging. Complete linkage additionally requires every cross-cluster pair to have an observed edge meeting the threshold. Missing attributes alone are not contradictions. Singletons remain represented. Unconstrained connected components remains available as a baseline, not the conservative default.
5. Observed-price aggregation parses only unambiguous positive finite prices and groups by resolved entity and explicit three-letter currency. It reports minimum, maximum, median, relative spread and offer/valid-price counts within each currency group. Missing or unrecognized currency groups do not receive comparable cross-offer price statistics.

No FX conversion, inferred or estimated price, live-price assertion, seller-count claim or historical price movement is produced by this contract. Observed offer prices are not evidence of a live marketplace quote.

## Conclusion

The completed benchmark provides reproducible comparative evidence for four existing candidate generators on a derived query-disjoint population. Word + character TF-IDF is best at K=50, with 96.95% derived-validation pair completeness and 96.58% derived-test pair completeness. The configured 99.5% target is unmet. The current held-out scores are **not** measurements on the complete official WDC Block test partition. No new retrieval algorithm, re-scoring run or test-driven tuning is part of this correction.


## Maintenance correction to the retrieval contract

The original benchmark code's protocol manifest over-declared category/product-type fields, and the original general-purpose rule blocker accepted several separately supplied metadata fields. The archived WDC Block source CSV schema did not contain those columns; the original result artifact is preserved unchanged, with its original provenance and limitations. The current retrieval interface and rule blocker have now been tightened to use only brand, title and description, and future run manifests reflect that allow-list. This maintenance change does not alter the historical benchmark numbers or imply that they were recomputed with the corrected code.
