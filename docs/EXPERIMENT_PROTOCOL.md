# Experiment protocol

## Benchmark roles

Use the two official benchmarks for distinct questions.

- **WDC Products** evaluates pairwise and multiclass product entity matching. It is the source of training, validation and test examples for the matching model.
- **WDC Block** evaluates candidate generation across two offer tables. It is the source of blocking coverage, retrieval depth and comparison-reduction measurements.

Do not compare a WDC Block pair-completeness value with a WDC Products pairwise F1 value as though they measured the same task.

## Split discipline

1. Train model parameters using the official training partition only.
2. Use validation data for early stopping, model selection, calibration fitting and match/reject threshold selection.
3. Freeze the model, calibrator and decision policy.
4. Evaluate the final test partition once.
5. Never use product_entity_id / source cluster_id as a feature. It is ground truth for benchmark relevance, candidate recall and clustering metrics only.

The seen, half-seen and unseen configurations must be treated as distinct benchmark conditions; do not regenerate or silently resplit the official partitions.

## Candidate-generation protocol

For WDC Block, fit the index on the intended catalogue (Table B), search the validation queries and select the smallest K that reaches the configured pair-completeness target. If the target is not reached by the maximum configured K, report that fact and use the maximum K only as a declared fallback. Evaluate the selected K on test once.

Report Recall@K, mean query recall, MRR, candidate precision, pair completeness, reduction ratio, candidate counts, index build time, query time and memory measurements where available.

## Calibration and selective decisions

The pair scorer emits raw logits. Fit temperature scaling or isotonic calibration on validation predictions and labels. Select match_threshold and reject_threshold on validation using documented false-positive, false-negative and review costs. Preserve the resulting policy with its provenance.

Report validation and test Brier score, log loss, expected calibration error and reliability bins. Report the test automatic-match/manual-review/reject counts, selective precision/recall/F1 and decision coverage.

## Clustering and price intelligence

Construct predicted match edges only from automatic-match decisions. Resolve clusters using the selected clustering method and identity compatibility constraints. Compare predicted clusters with ground-truth product entities using B-cubed, pairwise precision/recall/F1, purity and completeness; retain representative false-merge and fragmentation examples.

Aggregate observed offer prices only within (resolved_entity_id, currency) groups. Do not infer price movement, live tracking, or seller-level comparisons unless reliable timestamps or seller identifiers are present in the source data.

## Reproducibility and provenance

For each run, record the benchmark configuration, split source paths and SHA-256 values, random seeds, model/checkpoint identifier, calibration method, threshold costs and selected thresholds, clustering algorithm, runtime and output paths.

Raw dataset files, generated embeddings, indexes, model checkpoints and large prediction dumps remain outside version control. Commit only code, small configuration files and reports needed to support reproducibility.
