# WDC Block small — Transformer dense and hybrid retrieval results (original K=50 study)

This is the preserved K=50 baseline. The expanded K=200 follow-up is reported separately as `wdc_block_dense_hybrid_k200.md` and its Actions artifact; the follow-up uses the same derived query-disjoint population, not an independent test sample.

**Workflow run:** [48286426679](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48286426679)  
**Evidence artifact:** [16274294532](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48286426679/artifacts/16274294532)  
**Research commit:** \`6f47a9825c03674a93cfb0623e0c8c8126f3154f\`

## Protocol and provenance

- Dataset: WDC Block small, official archive \`wdcproducts80cc20rnd050un_block_s_train_s.zip\`.
- Archive SHA-256: \`dd18af229f14376c50dc63c67f44354bb05d9e7b1ddfde5efdedb85a0edefc88\`.
- Source test population: 1,000 queries and 4,500 labelled pair rows (500 positive).
- Derived query-disjoint evaluation: 206 validation queries and 993 test queries. Thirteen overlapping query IDs were assigned using the benchmark's SHA-256 sorted-alternation policy. The derived test therefore is not the untouched full official test population; it contains 4,469 rows and 497 positive pairs.
- Table B was the candidate index corpus. Relevance came from explicit WDC Block pair-file labels. Table A/Table B cluster IDs remain table-local and were not compared.
- Only brand, title and description were predictive text. IDs were lookup-only. Price, currency, category, product type, specifications, labels and entity IDs were excluded from model inputs.
- The checkpoint is the **bi-encoder**, not the cross-encoder: training run 48116085488, artifact 16198399535. It passed train/validation source-hash, validation-PR-AUC checkpoint-selection, test-not-loaded provenance and exact weight-checksum verification. Bi-encoder weight SHA-256: \`d09abe00d07fd67d16f7003c9a2e562f8cef16b60d55a562f319e958af0a54c7\`.

## Candidate generation at K=50

| Method | Validation pair completeness | 99.5% target | Derived-test pair completeness | MRR@50 | Labelled candidate precision | Label coverage | Candidate reduction |
|---|---:|:---:|---:|---:|---:|---:|---:|
| Word + character TF-IDF | 96.95% | No | **96.58%** | **0.1387** | 28.64% | 3.38% | 99.00% |
| Dense NumPy exact | 26.72% | No | 35.21% | 0.0441 | 28.09% | 1.25% | 99.00% |
| Dense Faiss exact | 26.72% | No | 35.21% | 0.0441 | 28.09% | 1.25% | 99.00% |
| Hybrid RRF | 96.95% | No | 95.98% | 0.1106 | **28.77%** | 3.34% | 99.00% |

No method met the predeclared 99.5% validation target by K=50. K was therefore retained at 50 for every method; the target was not lowered.

## Validation-only RRF selection

The predeclared grid evaluated RRF constants 10, 30 and 60, with lexical/dense weights (1,1), (1,2) and (2,1). Selection maximized validation pair completeness@50, then MRR@50, then labelled candidate precision@50, with deterministic ascending parameter order as the final tie-break.

The selected configuration was:

- RRF constant: **30**
- Lexical weight: **2.0**
- Dense weight: **1.0**
- Validation pair completeness@50: **96.95%**

The selected RRF parameters and K were frozen before derived-test retrieval. Each test method was retrieved/scored once after selection. Test outcomes did not influence K or fusion weights.

## Latency and memory

| Measure | TF-IDF | Dense NumPy exact | Dense Faiss exact | Hybrid RRF |
|---|---:|---:|---:|---:|
| Catalogue index build / encoding total | 5.002 s | 343.005 s | 343.085 s | 348.007 s |
| Derived-test retrieval | 24.962 s | 3.669 s | 3.062 s | 28.632 s |
| Mean test query time | 25.138 ms | 3.695 ms | 3.083 ms | 28.833 ms |
| Index/vector memory | 40.61 MB | 5.12 MB | 5.12 MB | 45.73 MB |

Additional dense costs: catalogue embedding took 342.734 s, validation query encoding 13.969 s and test query encoding 67.566 s. The encoder had 256 dimensions and approximately 266.24 MB of model parameters. Process RSS after search was approximately 1,177 MiB; this is process-wide RSS, not incremental index memory.

Faiss exact produced the same ranked candidate IDs and scores as the NumPy exact backend for the evaluated queries. Its measured search was modestly faster, with a slightly slower index build in this run.

## Interpretation and limitations

Dense-only retrieval did not approach the lexical baseline on this WDC Block population. RRF substantially recovered lexical coverage, but the selected hybrid still had lower derived-test pair completeness (95.98% vs 96.58%) and MRR (0.1106 vs 0.1387) than lexical-only retrieval. Its labelled candidate precision was marginally higher (28.77% vs 28.64%), but this does not offset the coverage/ranking loss.

**Conclusion:** the current bi-encoder is not a replacement for the lexical candidate generator. Retain word+character TF-IDF as the WDC Block reference method; treat dense and RRF as research-only unless a new validation-controlled experiment demonstrates an improvement at the unchanged 99.5% target.

This is candidate-generation evidence only. It does not evaluate cross-encoder reranking or WDC Products pairwise classification. Observed offer prices remain separate historical marketplace observations, not live marketplace prices.
