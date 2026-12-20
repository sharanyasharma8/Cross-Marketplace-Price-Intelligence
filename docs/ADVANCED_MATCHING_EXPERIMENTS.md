# Advanced matching and compression experiments

This document describes a new experimental workflow added alongside the existing WDC benchmark. It does not rewrite, replace or reinterpret the historical Transformer and classical benchmark results.

## MiniLM retrieval, BERT reranking and distillation

The two-stage workflow is implemented in scripts/run_two_stage_matcher.py.

~~~bash
uv run --no-sync python scripts/download_wdc.py --dataset 80pair
uv pip install --python .venv/bin/python "faiss-cpu>=1.8,<2"
uv run --no-sync python scripts/run_two_stage_matcher.py \
  --manifest config/pairwise_manifest.json \
  --candidate-k 100 \
  --output-dir artifacts/two_stage
~~~

The workflow:

1. Fine-tunes sentence-transformers/all-MiniLM-L6-v2 as a bi-encoder using supervised contrastive loss. Positive product pairs form positive groups; explicit labelled negatives are the only negative constraints in the contrastive denominator. Unlabelled relationships are not assumed negative.
2. Fine-tunes google-bert/bert-base-uncased as a pairwise cross-encoder.
3. Distils the cross-encoder's pair scores into a second MiniLM student. Teacher provenance must match the exact train and validation partitions and prove that test was not loaded.
4. Builds a dense candidate index with FAISS exact search. The two-stage runner fails closed when FAISS is unavailable rather than silently measuring a NumPy fallback.
5. Compares the contrastive and distilled retrievers using validation Recall@K, selects one, calibrates the BERT reranker and selects its match/review thresholds on retrieved validation candidates.
6. Opens the test split only after retriever selection and validation-only calibration are frozen. The final report records query hit rate, positive-pair Recall@K, reranked MRR/nDCG and pairwise precision/recall/F1.

The candidate catalogue is the unique right-side offer population in each official pairwise partition, and queries are the unique left-side offers. Query hit rate is the proportion of eligible queries for which at least one known matching catalogue offer appears in the top K. Positive-pair recall is the fraction of all known positive query/catalogue pairs recovered in the top K. These definitions are recorded in the report and should accompany any Recall@K number.

The model backbones are pinned to immutable Hugging Face revisions:
- MiniLM: sentence-transformers/all-MiniLM-L6-v2, revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41.
- BERT: google-bert/bert-base-uncased, revision 86b5e0934494bd15c9632b12f734a8a67f723594.

## Category-aware hard negatives and attribute-aware sampling

src/product_resolution/models/advanced_methods.py includes category-aware hard-negative mining and an attribute-overlap sampler. The loader preserves optional structured metadata fields such as category and attributes in Offer.source_fields. When those fields are absent, the sampler can infer a conservative category and measurable attributes from brand, title and description using a fixed lexical taxonomy and regular expressions.

Only source-labelled negative pairs are eligible. A pair is selected when both offers have the same explicit or deterministically inferred category and their explicit or text-derived attribute sets meet the configured Jaccard-overlap threshold. These metadata are used for sampling only and are not added to the model-facing text representation. The training summary records the number of eligible mined pairs. The extraction is heuristic, so its coverage and usefulness must be assessed from that count and from the final held-out results; inferred categories are not ground-truth taxonomy labels.

## Representation ablations

The predeclared representation variants are all identity fields, brand+title, title only, brand only and description only. The ablation runner selects a variant using validation PR-AUC, then calibrates and evaluates only that selected variant on test:

~~~bash
uv run --no-sync python scripts/run_representation_ablations.py \
  --manifest config/pairwise_manifest.json \
  --output-dir artifacts/representation_ablations
~~~

The source records, labels, split metadata and optional structured sampling metadata are retained unchanged. Only the three model-facing identity fields are masked in each ablation view.

## Structured pruning and dynamic INT8

The compression workflow estimates attention-head importance from first-order Taylor scores on labelled training pairs, applies physical structured head pruning, and benchmarks dynamic INT8 quantisation of Linear layers. It chooses a candidate using validation F1 under a configurable maximum validation F1 drop. It then evaluates the uncompressed baseline and the selected compressed model on test with their validation-fitted calibration and decision policies:

~~~bash
uv run --no-sync python scripts/run_compression_experiment.py \
  --manifest config/pairwise_manifest.json \
  --checkpoint artifacts/two_stage/bert_cross_encoder/pairwise_scorer \
  --max-validation-f1-drop 0.01 \
  --output-dir artifacts/compression
~~~

The report includes parameter count where comparable, serialized state size, CPU batch latency, throughput, validation selection evidence, test F1 difference and failed variants. Latency is measured on a fixed sample of up to 64 validation pairs with one warmup and five timed repetitions; the report records the sample size. Dynamic INT8 packed weights do not expose a directly comparable floating-point parameter count, so the report leaves the INT8 parameter-count reduction undefined and reports serialized state size and latency separately. CPU latency is hardware- and runtime-dependent.

## Full reproducible evaluation

The Actions workflow `Advanced applied-science evaluation` runs the complete sequence on the pinned 80pair-small-unseen source: MiniLM retrieval and BERT reranking with distillation, identity-field ablations, and structured pruning/INT8 compression. It verifies the source SHA-256 values before training and uploads the three JSON reports plus the download manifest as a run artifact. It can be started from the GitHub Actions tab using the workflow's **Run workflow** control, or it runs automatically when the experiment workflow and implementation change on the research branch.

The workflow evaluates the same official test partition for separate, predeclared experiments. Each experiment freezes its own model/threshold choices on training and validation only; test results are diagnostic and must not be used to choose between workflows or tune later experiments. The WDC unseen sample is not a substitute for an independent marketplace-scale dataset.

## Evidence boundaries

These workflows add implementations and reproducible experiment runners; they do not manufacture empirical outcomes. No result such as 97.4% Recall@100, 93.1% F1, a 4.6 percentage-point TF-IDF improvement, 34% parameter reduction, 38% latency reduction or a 0.8 percentage-point F1 trade-off is established until the corresponding report is generated from the pinned source partitions and reviewed. The current 80pair-small-unseen WDC benchmark is a small pairwise sample and cannot substantiate a claim about 180K listings. Use the counts and metrics emitted by the actual run rather than transferring numbers from a different dataset or experiment.
