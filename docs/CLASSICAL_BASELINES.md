# Classical product-matching baselines

## Purpose and comparison boundary

This benchmark evaluates interpretable, non-Transformer pairwise matching baselines on the official WDC Products pairwise partitions. The primary leaderboard is designed to be comparable to the Transformer pairwise cross-encoder: **every primary learned baseline receives only brand, product title and product description**.

The shared Offer schema preserves prices, currency, IDs and source metadata for validation and downstream project uses. Primary feature construction explicitly projects through the identity offer profile. The primary models never use:

- Price or currency.
- Offer ID, pair ID, product/entity/cluster ID.
- Pair label or source labels.
- Split, evaluation or unseen metadata.
- Hard-negative flags or arbitrary source fields.

The primary input contract is exactly:

| Field | Use |
|---|---|
| Brand | Predictive text input |
| Title | Predictive text input |
| Description | Predictive text input |
| Price / currency | Excluded from primary; used only in the separate ablation |
| Offer/pair/entity IDs | Join, integrity checks and evaluation only |
| Labels | Training targets, validation selection and final metrics only |
| Split / hard-negative / source metadata | Integrity, grouping and post-evaluation diagnostics only |

A regression test changes price, currency, offer IDs, entity IDs, labels, hard-negative flags and arbitrary source fields while holding the three allowed text fields fixed. The primary structured vector must remain byte-for-byte equal.

## Baseline suite

### Fixed exact-match rules

The runner evaluates independent rules for normalized brand equality, extracted model-number equality, normalized full-title equality and combined brand-plus-title equality. Missing required values never match. These are fixed rules with a fixed 0.5 binary threshold; they do not learn or select parameters from test outcomes.

### Word TF-IDF

A field-specific word TF-IDF vectorizer is fitted on distinct **training-split offers only** for brand, title and description. Pair-level features are the cosine similarities between each corresponding field vector. A logistic-regression model is fitted to the training-pair similarities. Its regularization strength and match threshold are selected on validation only.

### Character TF-IDF

A separate character TF-IDF baseline uses character n-grams (default 3–5) over the same three fields. It has separate train-only vocabularies and a validation-selected logistic-regression head. Word and character results are separate leaderboard entries; a hybrid combination is not used to obscure their relative contribution.

### Interpretable identity feature logistic regression

This baseline fits logistic regression to a compact, explicit pair-feature allowlist:

- Exact and token similarity for brand.
- Token and normalized edit similarity for title and description.
- Character n-gram Jaccard similarity across allowed identity text.
- Agreement of model-number and numeric product-spec tokens parsed from title/description.
- Missingness indicators for brand, title, description and model-number signals.

The resulting 18 features are named in IDENTITY_FEATURE_NAMES. The model provides signed coefficients so the relationship between each feature and match probability can be inspected.

### Identity-only Random Forest and XGBoost

Both tree models consume the **same 18 identity-only features**. Random Forest uses training-derived balanced_subsample class weights. XGBoost derives scale_pos_weight = training_negative_count / training_positive_count from the training labels only. The XGBoost model uses one CPU worker and validation-only early stopping. Candidate parameters and thresholds are chosen using train/validation; the test split is not passed to fitting or selection functions.

### Supplementary price-aware ablation

The former 25-feature structured vector is preserved only as an explicitly named supplementary ablation. Its feature profile includes the same 18 identity features plus price missingness, currency missingness, currency compatibility and absolute/relative price differences. It is trained and evaluated separately as supplementary Random Forest and XGBoost models.

The ablation is written beneath supplementary_price_aware/ and summarized in a distinct report section and supplementary_price_aware_ablation_results.json. It is **never included in the primary identity-only leaderboard**. It is useful to measure how much price information can improve a non-Transformer model, but it is not a comparable primary baseline against an identity-only Transformer.

## Official 27-configuration matrix

The configuration is explicit in config/classical_baselines.json. The matrix is the Cartesian product:

| Dimension | Values |
|---|---|
| Corner-case proportion | 20%, 50%, 80% |
| Development size | small, medium, large |
| Test entity condition | seen, half-seen, unseen |

This gives 3 × 3 × 3 = **27 distinct pairwise configurations**, resolved through the shared BenchmarkConfig and canonical WDC load_benchmark_split loader. The empirical CLI requires the fixed ordered seeds 42, 123, 2026 for learned models. Raw source archives and extracted splits stay outside Git.

Download and extract all three official pairwise archives:

    python scripts/download_wdc.py --dataset 20pair
    python scripts/download_wdc.py --dataset 50pair
    python scripts/download_wdc.py --dataset 80pair

Run the complete classical matrix:

    python scripts/run_classical_benchmarks.py \
      --data-dir data/raw/wdc-products/extracted \
      --output-root reports/results/classical-identity \
      --seeds 42,123,2026

The --seeds argument is intentionally restricted to the required fixed seed set for a full matrix. For a small implementation test, call run_variant directly with a synthetic fixture and a one-seed tuple; such a run is not benchmark evidence.

## Experimental protocol

1. **Load the official partitions as supplied.** The runner does not reshuffle, regenerate, rebalance, delete or reassign official rows.
2. **Validate before fitting.** Shared split validation checks record schemas, pair IDs, labels against entity IDs, repeated offer consistency, pair/offer disjointness and seen/half-seen/unseen membership against the complete development split (train plus validation).
3. **Fit on training only.** Word and character vocabularies and IDF statistics are fitted on distinct training offers. All learned model coefficients/trees use training pair labels. Class-balancing weights are calculated from training labels only.
4. **Select using validation only.** TF-IDF regularization, structured model candidates, XGBoost early stopping and learned match thresholds are selected on validation. The threshold objective is positive-match F1. Exact ties choose the higher threshold.
5. **Freeze before test.** All primary and supplementary model fits, selected candidate parameters and validation thresholds are completed for every seed before any held-out test predictions or metrics are produced. Exact-match rules are fixed a priori and have no learned threshold.
6. **Evaluate every test pair once per fitted model.** Full-test predictions and outputs are retained. No test-driven model choice, feature change, hyperparameter search or threshold adjustment occurs.

The complete matrix requires the canonical three seeds. Per-seed values and the across-seed mean and sample standard deviation are both retained. The three-seed standard deviation describes seed sensitivity, not a confidence interval over products or entities. No significance or superiority claim is made without a paired, group-aware uncertainty analysis.

## Metrics and denominator definitions

The positive class is a true product-entity match (label=1).

| Metric | Definition | Denominator / notes |
|---|---|---|
| Precision | TP / (TP + FP) | Number predicted positive; 0 if none predicted |
| Recall | TP / (TP + FN) | Actual positive support |
| F1 | Harmonic mean of precision and recall | Positive-class F1 |
| PR-AUC | average_precision_score | Average precision; not trapezoidal integration |
| ROC-AUC | roc_auc_score | Null when the test data has only one class |
| False-positive rate | FP / (FP + TN) | Actual negative support; null if denominator is zero |
| False-negative rate | FN / (FN + TP) | Actual positive support; null if denominator is zero |

Metric JSON includes total examples, positive/negative supports, predicted positive/negative counts, every confusion-matrix cell and explicit denominators for precision, recall, FPR and FNR. For learned models, the report gives per-seed results and the mean/sample standard deviation for each metric. Exact rules have one deterministic full-test evaluation, not fabricated three-seed replicas.

## Diagnostics, manual review and cost

Each model/seed retains:

- Full-test predictions with pair ID, label, probability/score, decision and hard-negative flag.
- Hard-negative and random-negative negative counts, false-positive counts and false-positive rates, separately.
- All false-positive and false-negative examples.
- A short representative review file: highest-scoring false positives and lowest-scoring false negatives, with actual brand/title/description text.

The automatic diagnostic label is a navigation hint, not an explanation or adjudication. Reviewers should inspect the text pair and product identity context; the representative file deliberately retains the visible pair so lexical near-matches, model-number conflicts, title formatting changes, abbreviations and incomplete descriptions can be judged directly. Record the reviewer’s observed failure mechanism separately from the heuristic diagnostic label. Do not infer qualitative failure patterns from synthetic fixtures.

Fit time includes learned vectorizer/model training and validation candidate/threshold selection. Test inference time measures the frozen predict_scores pass across the full test split and reports milliseconds per pair and pairs per second. Exact-rule time is measured for the fixed rules together and is reported separately from learned model fit cost.

## Provenance and outputs

The root output directory contains:

- matrix_manifest.json: all 27 statuses, fixed seeds, feature policy, source split/archive evidence, and any incomplete/integrity-failed/execution-failed configurations.
- classical_comparison_report.md: primary identity-only leaderboard, separately labelled price-aware ablation and matrix status.
- exact_match.json: exact-rule full-test metrics for completed configurations.
- primary_identity_only_results.json: primary per-model per-seed metrics and mean/std.
- supplementary_price_aware_ablation_results.json: isolated ablation results, never merged into the primary table.
- per_seed_metrics.json: seed-level model/metric summaries, validation records, parameters, timings and diagnostics by configuration.
- Per-variant variant_results.json and dataset_provenance.json, plus model-specific validation/test metrics, plots, error review pairs and model configuration.

Split provenance captures input file paths, SHA-256 hashes, row/label/hard-negative counts and archive information resolved from download_manifest.json, including official source URL, retrieval timestamp, byte size, SHA-256 and ZIP CRC status when available. Each learned model config captures its selected parameters, threshold, seed, feature profile and feature names. Fitted model binaries are kept locally and excluded from source control.

The matrix runner distinguishes:
- incomplete: an official archive or split cannot be loaded;
- integrity_failed: splits load but shared split validation detects invalid or overlapping records;
- execution_failed: the model run itself fails after successful loading/validation;
- complete: all methods and seeds completed for that configuration.

It writes a matrix manifest and failure report before returning nonzero when fewer than 27 configurations complete. It does not silently omit a bad configuration, substitute fixture data, or rewrite official rows to force a pass.

## Known official-data integrity issue

Account 1 acquired and verified all three official pairwise archives on 2026-12-08. All archive ZIP CRC checks and download-manifest SHA-256 checks passed:

| Archive | Size (bytes) | SHA-256 |
|---|---:|---|
| 20pair | 20,500,888 | 7d23e706ed56d5e4ae53088251240725492a3b1e7425e3cee379c0edb1044d25 |
| 50pair | 22,112,083 | 57fca0c66bd1d7a09298dfb5df4ed6428251487517e9cfbce209aad99388359d |
| 80pair | 21,985,075 | b2044939cee5ea6f12148a2f3551508de3cb77660dfc91767c44daaf9d8a9c4a |

Account 1's official-data quality workflow loaded and profiled all **27/27** combinations. It found **9/27 integrity-passed**, **18/27 integrity-failed**, and **0 incomplete**. All nine unseen-mode configurations passed. All nine seen-mode and all nine half-seen-mode configurations failed offer/pair disjointness checks. The declared seen fraction still matched the requested membership mode (100% seen, approximately 50% half-seen, 0% unseen); that membership result does not make a partition with cross-split offer reuse safe.

Measured train/validation/test pair counts by development size were:

| Development size | Train | Validation | Test |
|---|---:|---:|---:|
| Small | 2,500 | 2,500 | 4,500 |
| Medium | 6,000 | 3,500 | 4,500 |
| Large, 20pair | 19,015 | 4,500 | 4,500 |
| Large, 50pair | 19,607 | 4,500 | 4,500 |
| Large, 80pair | 19,835 | 4,500 | 4,500 |

The small train/validation partitions each contain 500 positive and 2,000 negative pairs; small test contains 500 positive and 4,000 negative pairs. Medium train contains 1,500 positive / 4,500 negative, validation 500 / 3,000, test 500 / 4,000. Large train counts differ by archive; large validation and test each contain 500 positive / 4,000 negative. Negative sampling metadata is retained separately for hard and random negatives. The per-configuration JSON reports contain the exact distributions and missingness breakdown.

The observed overlap pattern is:
- All nine seen configurations have four offer IDs shared between validation and test. For small/seen, the exact examples are 20pair: 15396241, 29412015, 57644517, 83555610 (with repeated unordered pair 29412015#57644517); 50pair: 19015384, 28830600, 36532408, 51902182; 80pair: 40482961, 5700486, 82648755, 87668280.
- All nine half-seen configurations detect offer/pair overlaps across train/test and validation/test boundaries, including repeated pair IDs and unordered pairs.
- All nine unseen configurations have no cross-split offer/pair overlap and pass integrity checks.

The benchmark documentation guarantees that each offer belongs to exactly one of train, validation or test and that the partitions are disjoint. The measured reuse contradicts that guarantee. The classical runner calls the shared split validator before model fitting, so it will **skip the 18 failed configurations**, record their exact integrity errors and archive/split hashes in matrix_manifest.json, and evaluate only integrity-passing partitions. It will not delete, move, filter, reassign or regenerate source records to make the scores pass. A full-matrix attempt is therefore 27 configurations attempted, not 27 valid scorecards. Do not describe the resulting partial empirical set as a complete 27-configuration performance benchmark.

This report is linked from Account 1 PR #7: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/7. PR #7 is still a separate open, draft and unmerged data-foundation-hardening workstream. This classical branch is intentionally based on the latest current integration/end-to-end-v1 head and does not copy its shared loader, validation, download or profiling changes. Sync with any subsequently merged Account 1 changes before integration.
 
## Automated checks and limitations

The project CI workflow runs Ruff lint, Ruff formatting, strict mypy and pytest on Python 3.11 and 3.12. The empirical workflow runs the official archive download and 27-configuration matrix in a network-enabled GitHub Actions worker, then uploads only reports/provenance—not raw archives, extracted datasets or fitted model binaries.

Synthetic tests prove feature isolation, model interfaces and evaluation accounting. They do **not** constitute WDC benchmark evidence. No empirical conclusion should be published until the official-data workflow completes, its archive/split hashes and integrity status have been reviewed, every configuration is either completed or explicitly blocked, and representative real false-positive/false-negative pairs have been manually examined. If upstream partition integrity blocks configurations, report that limitation rather than claim a complete 27-cell benchmark.

## Exact-head CI evidence for this branch

GitHub Actions CI run 48135214099 passed on the workflow branch head for both supported Python versions:

| Check | Python 3.11 | Python 3.12 |
|---|---|---|
| Ruff lint | Passed | Passed |
| Ruff format | Passed | Passed |
| Strict mypy | Passed | Passed |
| Pytest | 127 passed | 127 passed |

The result is implementation verification using controlled synthetic/offline fixtures, not WDC Products performance evidence.

The empirical workflow run 48135220394 downloaded and extracted all three official pairwise archives successfully and entered the full 27-configuration matrix execution. Its matrix results and archive/split manifests are uploaded separately after the run completes.

