# Experiment protocol

## Benchmark roles

Use the two official benchmarks for distinct questions.

- **WDC Products** evaluates pairwise and multiclass product entity matching. It provides train, validation and test examples for model development and resolution evaluation.
- **WDC Block** evaluates candidate generation across two offer tables. It measures blocking coverage, retrieval depth and comparison reduction.

Do not compare a WDC Block pair-completeness value with a WDC Products pairwise F1 value as though they measured the same task.

## WDC Products source-integrity gate

The official source-level audit examined the complete 27-cell pairwise configuration matrix:

- Nine `unseen` configurations passed offer/pair disjointness.
- Nine `seen` configurations failed.
- Nine `half-seen` configurations failed.
- No configuration was unavailable or incomplete in the completed audit.

The overlaps were confirmed in the original JSON archive members. Loader identity, pair-ID construction and archive integrity checks did not account for the defect.

**Current scoring policy: run only the nine unseen configurations.** The 18 seen/half-seen configurations must not be used for empirical claims until corrected source data or an authoritative source explanation is available. Do not remove, reassign, filter or regenerate official records to manufacture a pass. The full 27-cell matrix remains a description of the benchmark design, not permission to score all 27 cells.

## Split discipline

1. Fit model parameters using the official training partition only.
2. Use validation data for early stopping, model selection, checkpoint selection, calibration and match/reject threshold selection.
3. Freeze the model, calibrator and decision policy.
4. Open and evaluate the approved held-out test partition only after all preceding decisions are fixed.
5. Never use `product_entity_id` / source `cluster_id` as a predictive feature. It is ground truth for benchmark relevance and clustering metrics only.
6. Do not use the test partition to choose models, hyperparameters, feature representations, thresholds or methods.

The seen, half-seen and unseen configurations remain distinct benchmark conditions. The fact that two conditions are currently blocked does not authorise silently resplitting them.

## Identity-only prediction contract

Every predictive model and retrieval/reranking representation uses exactly brand, title and description. Offer IDs, entity IDs, pair labels, hard-negative flags, unseen flags, source metadata, prices and currencies must not enter predictive features. Price and currency are retained only for post-resolution observed-price reporting.

## Candidate-generation protocol

For WDC Block, fit the index on the intended catalogue (Table B), search validation queries and select the smallest K that reaches the configured pair-completeness target. If the target is not reached by the maximum configured K, report that fact and use the maximum K only as a declared fallback. Evaluate the frozen depth on the held-out query population once.

The completed small WDC Block run used a deterministic query-disjoint assignment for 13 left-query IDs repeated between the source validation and test pair files. Consequently, its reported validation/test numbers must be described as results on derived query-disjoint query populations, not as evaluation on the untouched original source splits. See `docs/WDC_BLOCK_EVALUATION_AUDIT.md`.

Report Recall@K, mean query recall, MRR, labelled-candidate precision, label coverage, pair completeness, reduction ratio, candidate counts, index build time, query time and memory measurements with their definitions and caveats.

## Calibration and selective decisions

The pair scorer emits raw logits. Fit temperature scaling or isotonic calibration on validation predictions and labels. Select `match_threshold` and `reject_threshold` on validation using documented false-positive, false-negative and review costs. These costs are experiment assumptions, not measured business costs.

Report validation and test Brier score, log loss, expected calibration error and reliability bins. Report test automatic-match/manual-review/reject counts, selective precision/recall/F1 and decision coverage. Never fit a calibrator or select thresholds using final test labels.

## Clustering and price intelligence

Construct predicted match edges only from automatic-match decisions. Resolve clusters using the selected clustering method and identity compatibility constraints. Compare predicted clusters with ground-truth product entities using B-cubed, pairwise precision/recall/F1, purity and completeness; retain representative false-merge and fragmentation examples.

Aggregate observed offer prices only within `(resolved_entity_id, currency)` groups. Do not combine currencies or describe historical observations as live prices. Report seller counts only when seller identity is actually present in the source data.

## Reproducibility and provenance

For each run, record the benchmark configuration, split source paths and SHA-256 values, archive URL/size/hash, random seeds, model and tokenizer identifiers/revisions, checkpoint hashes, calibration method, threshold costs and selected thresholds, clustering algorithm, code revision, runtime and output paths.

Raw dataset files, generated embeddings, indexes, model checkpoints and large prediction dumps remain outside version control. Commit code, small configuration files and evidence documents needed to support reproducibility.
