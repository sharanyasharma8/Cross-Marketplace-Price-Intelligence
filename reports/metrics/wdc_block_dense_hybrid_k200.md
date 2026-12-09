# WDC Block dense and hybrid retrieval — K=200 supplementary report

Report-only recovery of the completed K=200 experiment. Regeneration reads the saved JSON only; it does not load a model, rebuild an index, or rerun retrieval.

- Workflow run: 48300822777
- Evidence artifact: 16285015934
- Experiment commit: 0f17ba157555908b5abb808e3371f1c33ebcb472
- Official archive: wdcproducts80cc20rnd050un_block_s_train_s.zip
- Archive SHA-256: dd18af229f14376c50dc63c67f44354bb05d9e7b1ddfde5efdedb85a0edefc88
- Validation cutoffs evaluated: K=1..200
- Validation pair-completeness target: 99.50% (unchanged from K=50)

## Validation result and selection

K and RRF parameters were selected on validation only. No method reached the 99.50% target by K=200; each retained K=200 with target_reached=false. The target was not reduced.

RRF selection maximized validation pair completeness at K=200, then MRR, then labelled-candidate precision, with deterministic ascending parameter order as the final tie-break. The nine predeclared combinations were assessed; derived-test metrics were not used.
- Selected RRF constant: 10
- Selected lexical weight: 2.0
- Selected dense weight: 1.0
- Configurations: word + character TF-IDF lexical; exact bi-encoder dense retrieval (NumPy and Faiss); hybrid lexical+dense reciprocal-rank fusion.

Validation population: 326 labelled pairs (131 positive, 195 negative) across 206 queries. Pair-completeness denominator: 131 labelled positive pairs. MRR denominator: all 206 queries, including misses.

### Validation metrics at K=200

| Method | K | Positive pairs found / denominator (pair completeness) | MRR (all queries) | Mean query recall | Labelled-candidate precision (positive / labelled retrieved) | Labelled share |
|---|---:|---:|---:|---:|---:|---:|
| Lexical word + character TF-IDF | 200 | 130/131 (99.24%) | 0.0903 | 0.9902 | 59.36% (130/219) | 0.53% |
| Dense NumPy exact | 200 | 49/131 (37.40%) | 0.0310 | 0.3897 | 51.04% (49/96) | 0.23% |
| Dense Faiss exact | 200 | 49/131 (37.40%) | 0.0310 | 0.3897 | 51.04% (49/96) | 0.23% |
| Hybrid RRF | 200 | 130/131 (99.24%) | 0.0825 | 0.9902 | 59.91% (130/217) | 0.53% |

Lexical and hybrid each recovered 130/131 validation positives (99.24%); both remain below the 99.5% threshold.

## Derived-test results (after selection was frozen)

Derived-test population: 4,469 labelled pairs (497 positive, 3,972 negative) across 993 queries. Pair-completeness denominator: 497 labelled positives. MRR denominator: all 993 derived-test queries.

| Method | K | Positive pairs found / denominator (pair completeness) | MRR (all queries) | Mean query recall | Labelled-candidate precision (positive / labelled retrieved) | Labelled share |
|---|---:|---:|---:|---:|---:|---:|
| Lexical word + character TF-IDF | 200 | 495/497 (99.60%) | 0.1389 | 0.9960 | 25.98% (495/1905) | 0.96% |
| Dense NumPy exact | 200 | 244/497 (49.09%) | 0.0447 | 0.4909 | 24.85% (244/982) | 0.49% |
| Dense Faiss exact | 200 | 244/497 (49.09%) | 0.0447 | 0.4909 | 24.85% (244/982) | 0.49% |
| Hybrid RRF | 200 | 495/497 (99.60%) | 0.1240 | 0.9960 | 26.07% (495/1899) | 0.96% |

Lexical and hybrid each recovered 495/497 derived-test positives (99.60%); dense recovered 244/497 (49.09%). This derived-test completeness does not establish that validation met its target and is not a new official holdout.
Lexical MRR was 0.1389, compared with 0.1240 for hybrid. Labelled-candidate precision was 25.98% lexical and 26.07% hybrid: a marginal hybrid advantage that does not offset lower MRR. Hybrid does not clearly outperform lexical retrieval.

## Original workflow recovery

The originating [GitHub Actions run](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48300822777) concluded with a failure during its inline Markdown-rendering step: the legacy runner accessed the absent `selection.max_k` field. The K=200 metrics JSON had already been written, and the always-run artifact upload retained that JSON, the official archive and its download manifest. The run stopped before writing its experiment provenance manifest.

This Markdown is a report-only recovery from the retained JSON. It does not load a model, build an index, encode queries or rerun retrieval. The separate `wdc_block_dense_hybrid_k200_recovery_manifest.json` is explicitly post-hoc and records the workflow failure and retained evidence; it is not represented as the missing original run manifest.

## Population, metric and provenance caveats

- Original source test file: 1,000 queries and 4,500 labelled pairs (500 positive).
- The 13 query IDs shared between raw validation and test were assigned by SHA-256 sorted alternation, producing 206 validation and 993 derived-test queries. This derived test is query-disjoint from derived validation, but is not the untouched complete official test split; it is the same derived population used by K=50.
- Pair completeness is pooled positive-pair recovery, not query recall. Mean query recall averages over queries with labelled positives. MRR averages reciprocal rank across all queries, including zero contribution for misses.
- Labelled-candidate precision counts only retrieved candidates with explicit pair labels. Its denominator differs by method; unlabelled candidates are unknown, not negatives. Labelled share is the fraction of returned candidates with an explicit label.
- Table B is the 5,000-offer candidate catalogue. Relevance comes from WDC Block pair-file labels; Table A/Table B cluster IDs are table-local and are not compared.
- Predictive model inputs are brand, title and description only. Offer IDs are lookup/self-match keys. Price, currency, category, specifications, labels and entity IDs are excluded.
- The checkpoint is the verified Transformer bi-encoder from training run 48116085488 / artifact 16198399535. The separate cross-encoder was not loaded. Saved provenance confirms approved train/validation hashes and test_loaded_during_training=false; the historical seen label in checkpoint metadata remains a caveat.
- ZIP member CRC verification: passed_all_members. The artifact retains the result JSON, official archive and download manifest.

## Why this is supplementary to K=50

K=200 extends the maximum search depth and validation curve only. It uses the same official archive, verified bi-encoder and derived query-disjoint validation/test populations as the original K=50 evidence; it does not supply an independent test sample. The original K=50 report remains unchanged at reports/metrics/wdc_block_dense_hybrid.md.

Dense-only retrieval is substantially weaker than lexical retrieval. Hybrid restores lexical-level pair completeness but does not demonstrate a clear ranking advantage. This is candidate-generation evidence only; it does not evaluate cross-encoder reranking, pairwise classification, clustering, or live marketplace prices.

## Regenerate from the saved JSON only

    python scripts/render_wdc_block_dense_hybrid_report.py --input reports/metrics/wdc_block_dense_hybrid_k200.json --output reports/metrics/wdc_block_dense_hybrid_k200.md
