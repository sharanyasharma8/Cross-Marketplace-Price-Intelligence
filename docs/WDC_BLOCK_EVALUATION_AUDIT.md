# WDC Block small — empirical evaluation audit

## Run and source provenance

The completed candidate-generation run is GitHub Actions workflow [48146543579](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48146543579), with evidence artifact [16207319431](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48146543579/artifacts/16207319431).

- Source archive: `wdcproducts80cc20rnd050un_block_s_train_s.zip`
- Canonical source URL: `https://data.dws.informatik.uni-mannheim.de/largescaleproductcorpus/data/wdc-block/wdcproducts80cc20rnd050un_block_s_train_s.zip`
- Archive size: 2,239,301 bytes
- Archive SHA-256: `dd18af229f14376c50dc63c67f44354bb05d9e7b1ddfde5efdedb85a0edefc88`
- Five CSV members passed ZIP CRC validation.
- Table A / Table B each contain 5,000 offers.
- Source train / validation / test pair rows: 674 / 336 / 4,500.

The artifact contains the archive, source manifest, result JSON, Markdown report and separate provenance manifest. It records member CRC32, byte size, SHA-256, row counts, columns, inferred data types, null counts and label distributions.

## Source split audit and derived query populations

The source pair files have these exact row-overlap counts:

| Boundary | Repeated ordered pair rows |
|---|---:|
| Train / validation | 0 |
| Train / test | 3 |
| Validation / test | 1 |

Thirteen left-side query IDs occur in both the source validation and source test pair files. The runner deterministically sorts those overlapping IDs by SHA-256 and alternates their assignment between the evaluated validation and test query populations. The procedure does not inspect pair labels.

After assignment, the evaluated populations are:

| Population | Queries | Labelled pairs | Positive | Negative |
|---|---:|---:|---:|---:|
| Derived validation | 206 | 326 | 131 | 195 |
| Derived held-out test | 993 | 4,469 | 497 | 3,972 |

**Interpretation:** the run does not evaluate the untouched original validation/test query populations. It creates derived query-disjoint populations from the source pair files. The held-out results should therefore be described as results on a *derived query-disjoint evaluation population from the official WDC Block source archive*, not as results on the untouched official test split. The deterministic assignment prevents left-query reuse between the derived populations, but does not erase or repair the source-level pair-row overlaps. These limitations must travel with every performance claim.

Table A and Table B reuse numeric offer IDs, so the runner namespaces them as `A:<id>` and `B:<id>` for joins and self-match exclusion only. IDs, cluster IDs and labels are not retrieval features. Table-local cluster IDs are not compared across tables; the explicit pair-file labels are used as relevance ground truth.

## Validation-selected candidate depth

The configured validation pair-completeness target was 99.5%, with K searched from 1 to 50. No method reached the target. The run retains K=50 as a declared maximum-depth fallback and marks the target unmet for every method. Test results were computed after validation selection; test results were not used to choose K.

| Method | Validation pair completeness@50 | Target reached? | Derived test pair completeness@50 |
|---|---:|:---:|---:|
| Word + character TF-IDF | 96.95% | No | 96.58% |
| BM25 | 90.08% | No | 91.15% |
| BM25 + character trigrams | 80.92% | No | 84.51% |
| Rule-based blocking | 46.56% | No | 29.58% |

The strongest evaluated method is word + character TF-IDF. This is a useful candidate-generation baseline, but it does not meet the stated 99.5% target. No target relaxation or post-hoc K selection is justified by the observed result.

## Precision, coverage and reduction

WDC Block supplies labels for only a subset of the full Table A × Table B Cartesian product. Candidate precision is computed only among retrieved candidates with an explicit pair label. Unlabelled retrieved candidates are unknown, not assumed negatives. Label coverage is reported beside labelled-subset precision; the best TF-IDF method's labelled candidate coverage at K=50 was 3.38%. Therefore, labelled-subset precision is not catalogue-wide precision.

The reduction ratio at K=50 is measured against the 993 × 5,000 = 4,965,000 cross-table query/catalogue comparisons in the derived test population. Runtime and memory figures are run-environment measurements; reported process RSS includes process/runtime allocations and should not be interpreted as isolated index memory.

## Retrieval methods and scope

The run evaluated word/character TF-IDF, BM25, BM25 with character trigrams and rule-based blocking. The dense retrieval interface and NumPy/Faiss backend parity are tested separately, but dense retrieval is not included in this empirical leaderboard because this run did not use a controlled trained benchmark encoder.

WDC Block evaluates candidate generation. It is not a pairwise classification or entity-clustering score. Do not combine its pair-completeness numbers with WDC Products F1/AUC metrics.

## Limitations that must remain visible

- The 99.5% validation target was not reached.
- Validation and test query populations are derived to remove left-query overlap; they are not untouched official populations.
- Pair-row overlaps remain in the source files and are recorded in the audit.
- Precision is conditional on explicit labels and cannot be interpreted as precision over the full Cartesian product.
- Dense retrieval has no empirical result in this run.
- The run does not measure live prices, marketplace price changes or cross-currency price equivalence.

## Reproduction and artifact

Reproduction command:

```bash
uv run --no-sync python scripts/run_wdc_block_small.py \
  --force-download \
  --validation-target 0.995 \
  --output reports/metrics/wdc_block_small.json \
  --manifest reports/metrics/wdc_block_small_manifest.json \
  --report reports/metrics/wdc_block_small.md
```

Inspect the workflow artifact and its result/provenance hashes before relying on the metrics. Artifact reference: [WDC Block small retrieval evidence](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48146543579/artifacts/16207319431).
