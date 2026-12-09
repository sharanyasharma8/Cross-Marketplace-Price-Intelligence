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

The original completed study searched through K=50 and did not meet the 99.5% validation target. Its results remain preserved in reports/metrics/wdc_block_dense_hybrid.md and artifact 16274294532. This follow-up expands the predeclared candidate-depth sweep to K=200, leaving the 99.5% target unchanged. The smallest K meeting the target is selected on the derived validation population; if no depth meets it, K=200 is reported as the fallback and the target remains unmet. RRF settings are selected using validation pair completeness, MRR and labelled precision at the maximum search depth of 200, with deterministic parameter ordering as the final tie-break.

After RRF parameters and K are frozen, each test method is retrieved once at search depth K=200; cutoffs, including the selected K, are computed from that single ranked result. The K=200 run is a predeclared protocol extension on the same derived query-disjoint population as the earlier K=50 study, not an independent test sample. Test metrics refer only to the derived population from the official source test partition, not to the untouched complete source test partition. Test metrics are not used to select K, RRF settings or a method.

## Metrics and limitations

Report pair completeness, recall, MRR, labelled-subset candidate precision, labelled coverage, candidate reduction, index construction time, retrieval latency, embedding time, vector/index memory bytes and process RSS. Unlabelled retrieved pairs remain unknown, not negatives. Process RSS is process-wide, not the incremental memory attributable to a single index.

The experiment compares candidate generation only. It does not measure cross-encoder reranking or downstream pairwise classification, and it does not mix WDC Block retrieval metrics with WDC Products pairwise metrics. All historical offer prices remain outside this retrieval experiment and must not be described as live marketplace prices.


## Expanded-depth follow-up

The workflow exposes `--max-k` and runs this follow-up with `--max-k 200`. It reuses the verified bi-encoder checkpoint and the same official WDC Block archive. The validation curve is evaluated for every cutoff from 1 through 200. Test retrieval is performed once per method at K=200 after validation-only selection; report cutoffs are computed from the stored ranking. The prior K=50 evidence is retained unchanged so the extension can be compared transparently.


## K=200 recovery result and reporting

The recovered K=200 result is published separately at `reports/metrics/wdc_block_dense_hybrid_k200.md`. Validation remains authoritative for cutoff and RRF selection: the 99.5% target was not reached (lexical and hybrid 130/131; dense 49/131), so all methods retain K=200 with target_reached=false. Derived-test metrics are reported only after selection was frozen and are explicitly labelled as results on the same derived query-disjoint population used by K=50, not a new independent official holdout.

Report regeneration uses the stored JSON only:

```bash
python scripts/render_wdc_block_dense_hybrid_report.py \
  --input reports/metrics/wdc_block_dense_hybrid_k200.json \
  --output reports/metrics/wdc_block_dense_hybrid_k200.md
```

The report renderer validates an optional explicit selection.max_k against the maximum saved cutoff and remains backward compatible with the recovered JSON, which contains cutoffs_evaluated but no max_k.


## K=200 recovery-run provenance

The original K=200 Actions run (48300822777) **did not conclude successfully**. Its runner completed validation selection, one test retrieval pass per method and metric calculation, wrote the result JSON, then failed in its inline Markdown renderer because the legacy output omitted `selection.max_k`. The `always()` artifact upload retained the result JSON, official archive and source-download manifest, but not the report or experiment provenance manifest because both were written after the failing step.

This is a report-generation failure after metric persistence, not a successful workflow conclusion. The report is regenerated from retained JSON using `scripts/render_wdc_block_dense_hybrid_report.py`; this path does not load the model or rerun retrieval. `reports/metrics/wdc_block_dense_hybrid_k200_recovery_manifest.json` is a post-hoc recovery audit that records the gap and immutable experiment commit. It is not represented as the missing original run manifest. The current runner also pins the official archive SHA-256 as well as URL, name and byte size; the JSON-only renderer remains backward-compatible with the recovered JSON, which has `cutoffs_evaluated` but no explicit `max_k`.
