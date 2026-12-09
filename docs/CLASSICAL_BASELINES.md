# Classical pairwise matching baselines

This workstream provides fixed exact-match rules, TF-IDF plus logistic regression, a structured Random Forest, and a structured XGBoost classifier for the official WDC Products **pair-wise** task. Inputs are loaded through the shared `PairwiseExample` schema and the canonical WDC partition loader; this runner does not regenerate or reshuffle benchmark partitions.

## Official benchmark matrix

The matrix is configured in `config/classical_baselines.json` and validated by `benchmark_configs()` before the run starts. It contains exactly 27 unique variants:

| Dimension | Configured values | Meaning |
|---|---|---|
| Corner-case percentage | 20%, 50%, 80% | Share of selected products designated as difficult textual corner cases |
| Development size | small, medium, large | Official training/validation size setting |
| Test entity mode | seen, half-seen, unseen | 0%, 50%, or 100% unseen products in the test entities |

The Cartesian product is 3 × 3 × 3 = 27. In the WDC extracted partition names, the corner-case values map to `20cc80`, `50cc50`, and `80cc20` respectively. The corresponding official test tags are `rnd000un`, `rnd050un`, and `rnd100un`. The configuration also records the expected variant count, so an incomplete or accidentally altered matrix fails before any model training.

The source benchmark defines disjoint train, validation, and test offer populations. The canonical loader resolves the official `20pair`, `50pair`, and `80pair` archives and split metadata. The runner validates each selected partition and the train/validation/test boundaries before fitting.

## Feature-safety policy

The only predictive offer attributes permitted for every classical matcher are:

- `brand`
- `title`
- `description`

The exact rules, TF-IDF vectorizers, and structured Magellan-style feature builder all use the explicit `identity` offer profile. Prices and currency are not model features. The structured baselines no longer calculate price gaps, currency compatibility or price missingness.

The following fields are excluded from all predictive feature representations: offer IDs, pair IDs, pair labels, cluster/product entity IDs, source fields, source-file metadata, split/evaluation metadata, hard-negative flags, prices and currency, category/product type, and separately supplied model-number/specification/attribute fields. IDs and entity IDs are used only by the shared partition checks and audit outputs; labels are used only as targets and metrics. Hard-negative flags are used only for post-evaluation negative diagnostics.

TF-IDF vocabularies and IDF statistics are fitted on **training offers only**. Validation and test records are transformed using those frozen vectorizers. Structured feature construction is deterministic and stateless and consumes only the three permitted identity strings. Model-number and numeric-specification signals are derived by parsing title/description text, never from separate metadata columns.

## Model fitting and selection

- **Exact rules:** normalized brand equality, model-number equality, title equality, and combined brand/title equality. Rules are fixed in advance and have no learned threshold.
- **Word-only TF-IDF + logistic regression:** one word analyzer (default unigrams/bigrams) per identity field; pair features are field-wise cosine similarities. Vocabulary and IDF are fit on training offers only. Candidate `C` and threshold are selected on validation.
- **Character-only TF-IDF + logistic regression:** an independent character analyzer (default 3–5 grams) per identity field; it does not share a vocabulary with the word model. Vocabulary and IDF are fit on training offers only. Candidate `C` and threshold are selected on validation.
- **Random Forest:** deterministic structured pair features and the configured tree candidate set. `class_weight=balanced_subsample` is the default.
- **XGBoost:** same identity-only structured features; `scale_pos_weight` is calculated as negative/positive counts from the training labels only. CPU training uses one thread to reduce nondeterminism. Early stopping and candidate selection use validation only.

The learned models select their decision threshold by maximizing positive-class F1 on validation. Equal-F1 thresholds are resolved in favour of the higher threshold. The test split is not passed to vectorizer fitting, candidate search, early stopping or threshold selection. The runner fits every configured model/seed first; only after every model's parameters and thresholds are fixed does it compute test predictions and metrics.

All classifiers require both classes in train and validation. This is intentional: training needs both classes and threshold/hyperparameter selection must be evaluable on both classes. Imbalance handling is based only on training targets; validation is used for model/threshold selection, and test prevalence never determines class weights.

## Reproducible and resumable execution

Download/extract the official pairwise partitions outside source control:

```bash
python scripts/download_wdc.py --dataset 20pair
python scripts/download_wdc.py --dataset 50pair
python scripts/download_wdc.py --dataset 80pair
```

The approved empirical protocol uses exactly seeds `42, 123, 2026`. CI executes one independent job per unseen cell, with bounded parallelism and a cache keyed by that cell and the implementation/configuration inputs. A local single-cell execution is:

```bash
python scripts/run_classical_benchmark_cell.py --variant 20_small_unseen
```

The valid `--variant` values are the nine unseen combinations of 20/50/80 and small/medium/large. Each cell is stored below `reports/results/classical_unseen_shards/<variant>/`. A cell writes `variant_results.json`, `variant_progress.json`, the complete model/rule outputs and a `cell_manifest.json` containing SHA-256 and size records for every retained file.

To assemble downloaded cell directories after copying each artifact into its own child directory beneath `cell-artifacts/`:

```bash
python scripts/aggregate_classical_benchmarks.py \
  --shard-root cell-artifacts \
  --output-root reports/classical_unseen \
  --report-path reports/CLASSICAL_UNSEEN_RESULTS.md \
  --require-complete
```

The aggregator accounts for all nine expected cells and the 18 excluded cells. It verifies each cell's manifest signature, all retained file hashes, exact run signature, archive and partition lineage, three required seeds, four learned models, exact-rule outputs, test supports/denominators, validation/test metrics, hard/random-negative diagnostics, timing and representative error exports. It writes an incomplete matrix manifest and removes stale aggregate files/report when any cell is missing or invalid. It writes aggregate JSON and the final Markdown report only after all nine cells pass. A cached cell is reused only when the run signature, required outputs and file hashes validate; an incomplete or corrupt cell is rebuilt independently.

The command defaults to the same approved unseen-only scope. The complete 27-cell Cartesian product remains documented as the benchmark design, but only nine cells are currently eligible for scoring.

The runner writes a matrix manifest at `reports/results/matrix_manifest.json` and persists a completed `variant_results.json` only after a variant's artifacts and test metrics are complete. On restart, completed variants are reused only when the configuration, seeds and train/validation/test source-file hashes match. An interrupted in-progress variant is discarded and rerun; already completed variants remain reusable. Aggregate summary files and the Markdown report are written only after every cell selected for the current run scope finishes; a nine-cell unseen run has its own output root, scope-aware signature and manifest and does not set full-matrix completion.

Existing completed outputs from a different configuration or input-data hash are never silently overwritten. Review the output directory and pass `--overwrite` explicitly to replace those results:

```bash
python scripts/run_classical_benchmarks.py --overwrite
```

Use `--data-dir` and `--output-root` to change the default data and output directories. Do not commit the raw benchmark archives or extracted partitions.

## Persisted outputs

A completed matrix writes:

- `exact_match.json`
- `word_tfidf_results.json`
- `character_tfidf_results.json`
- `magellan_results.json`
- `xgboost_results.json`
- `matrix_manifest.json`
- `classical_comparison_report.md` (generated only when all nine selected unseen variants complete)

The comparison report provides an exact-rule and learned-model comparison table for every matrix cell, with per-seed mean and sample standard deviation for learned models. No report with estimated or partial test results is generated.

Each of the nine approved unseen cell directories also contains its dataset provenance (partition file names, SHA-256 hashes and row counts), exact-rule outputs, per-model/per-seed validation and test metrics, predictions, confusion matrices, precision-recall curve data and plots, all actual false-positive/false-negative pairs, bounded representative review examples, hard-vs-random negative diagnostics, model parameters, fit/inference timing, feature importances where supported, and fitted model artifacts. The independent TF-IDF models are named `word_tfidf` and `character_tfidf`; RF and XGBoost retain the same identity-only feature boundary. Keep generated artifacts out of source control unless a project owner specifically approves retaining a small summary report.

## Metric definitions and denominators

All classification metrics treat **match (label 1)** as the positive class.

| Metric | Definition | Denominator / interpretation |
|---|---|---|
| Precision | TP / (TP + FP) | Predicted positives; reports 0 when there are none |
| Recall | TP / (TP + FN) | Actual positive support |
| F1 | Harmonic mean of precision and recall | Positive-class F1 |
| PR-AUC | Average precision (`average_precision_score`) | Step-wise precision-recall summary; not trapezoidal integration |
| ROC-AUC | `roc_auc_score` | Null when the evaluated split has only one class |
| False-positive rate | FP / (FP + TN) | Actual negative support |
| False-negative rate | FN / (FN + TP) | Actual positive support |

The metric JSON includes example count, positive/negative support, predicted positive/negative counts, confusion-matrix cells and the explicit denominator counts for precision, recall, FPR and FNR. Mean and sample standard deviation across the configured seeds are reported for each learned-model metric; the number of contributing seeds is included.

## Verification and limitations

The tests under `tests/test_classical_baselines.py` use synthetic fixtures to check leakage invariance, training-only TF-IDF fitting, deterministic fitting, class balancing, threshold/metric arithmetic, split leakage rejection, matrix definitions and output resume/overwrite semantics. Synthetic tests establish implementation behaviour only; they are not official WDC benchmark results.

Only the nine unseen-mode configurations are approved for empirical scoring because the all-splits data-quality assessment found cross-partition offer/pair overlaps in all nine seen and all nine half-seen configurations. The subset runner independently revalidates all nine partitions and their archive/extraction hashes before fitting; the 18 blocked configurations remain unscored. Missing or ambiguous official partitions fail visibly rather than being replaced with synthetic data or a different task/profile.

## Approved unseen-mode empirical run

The default invocation and the only supported empirical scope are the nine unseen cells:

    python scripts/run_classical_benchmarks.py

The CLI defaults to unseen and intentionally accepts only unseen as an evaluation mode. The original 27-cell matrix definition remains unchanged as a record of the official benchmark design, but seen/half-seen scoring is blocked in the runner. The run is written to reports/results/classical_unseen with a scope-specific signature and manifest; its manifest records expected_variant_count=9, full_matrix_expected_variant_count=27, and full_matrix_complete=false. It cannot be treated as a completed 27-cell benchmark.

The unseen mode is selected because the independent official-data integrity report found all nine unseen partitions disjoint across train, validation and test. The nine seen and nine half-seen configurations fail cross-split offer/pair disjointness checks and remain blocked. No source rows are filtered, reassigned or regenerated.

Before fitting, the empirical CLI checks archive size and SHA-256 against the pinned acquisition record, ZIP CRC, download-manifest URL/hash/size/timestamp, extracted archive hash, extraction-manifest partition hashes and every selected train/validation/test file's path, row count and SHA-256. All nine configurations are loaded and pass pairwise, split-overlap and unseen-entity validation before the first fit.

Archive pins from the independent WDC data-quality acquisition:

- 20pair: 20,500,888 bytes; SHA-256 7d23e706ed56d5e4ae53088251240725492a3b1e7425e3cee379c0edb1044d25
- 50pair: 22,112,083 bytes; SHA-256 57fca0c66bd1d7a09298dfb5df4ed6428251487517e9cfbce209aad99388359d
- 80pair: 21,985,075 bytes; SHA-256 b2044939cee5ea6f12148a2f3551508de3cb77660dfc91767c44daaf9d8a9c4a

The empirical Markdown report includes the complete metric table, seed means and sample standard deviations, supports and predicted-class counts, confusion matrices, archive/partition provenance, hard-negative versus random-negative false-positive diagnostics, and representative actual test false-positive/false-negative pairs. Error labels are heuristic prompts for review rather than adjudicated root causes.

Subset machine-readable outputs and per-variant artifacts are kept in the dedicated output root. The report path is reports/CLASSICAL_UNSEEN_RESULTS.md. Three-seed spread is descriptive, not a significance test.
