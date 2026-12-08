# Classical pairwise matching baselines

The classical baseline suite consumes `PairwiseExample` records through the canonical WDC loader. It does not regenerate or reshuffle official partitions.

## Predictive feature policy

Every primary model uses exactly:

- Brand
- Title
- Description

This includes exact-match rules, TF-IDF with Logistic Regression, and structured Random Forest/XGBoost models. The structured feature matrix is derived only from the three allowed text fields (18 deterministic pairwise identity features). Price and currency are not available on `OfferFeatures` and cannot enter the primary feature matrix.

Also excluded are offer/pair/entity identifiers, labels as features, source fields, source-file metadata, split/evaluation metadata and hard-negative indicators. Labels are targets/metrics only. Hard-negative indicators may be used for post-evaluation error diagnostics only.

## Configured benchmark matrix versus approved scoring scope

The WDC Products pairwise design has 27 configurations:

- Corner-case percentage: 20, 50, 80.
- Development size: small, medium, large.
- Test entity mode: seen, half-seen, unseen.

The independent source-integrity investigation found that only the nine unseen-mode configurations pass offer/pair disjointness. All nine seen and all nine half-seen configurations contain source-level cross-partition offer/pair reuse and remain blocked. The full 27-cell matrix remains available as a description of the benchmark design, but current empirical scoring must be limited to the nine unseen cells.

Run the approved scope:

```bash
python scripts/download_wdc.py --dataset 20pair
python scripts/download_wdc.py --dataset 50pair
python scripts/download_wdc.py --dataset 80pair
python scripts/run_classical_benchmarks.py --evaluation-modes unseen
```

The run output is written under `reports/results/classical_unseen/`. Its matrix manifest must record nine expected/completed configurations and `full_matrix_complete=false`. Do not describe it as a completed 27-configuration matrix.

## Models and fitting

- **Exact rules:** deterministic normalized brand, title, combined brand/title and model-number rules.
- **TF-IDF + Logistic Regression:** word and character features; vocabularies and IDF statistics are fitted on training offers only. Candidate regularization is selected on validation.
- **Structured Random Forest:** consumes the 18 identity-only pairwise features.
- **Structured XGBoost:** consumes the same identity-only feature set. Imbalance weights are derived from training labels only; early stopping and candidate selection use validation.

The learned models select thresholds using validation match-class F1. All candidate choices and thresholds must be frozen before the test split is scored. The runner must reject any configuration that fails the shared train/validation/test integrity checks.

## Metrics and denominators

All classification metrics treat match (label 1) as positive. Reports should include precision, recall, positive-class F1, average precision (step-wise PR-AUC), ROC-AUC where defined, FPR/FNR, confusion counts, positive/negative supports and explicit denominator counts. When a metric is undefined because a class is absent, report null rather than inventing a value.

Report each seed separately and aggregate mean/sample standard deviation descriptively. Three seeds do not establish statistical significance. Include hard-negative versus random-negative error diagnostics and representative false-positive/false-negative identity text for review. Heuristic error tags are not adjudicated root causes.

## Reproducibility and limitations

Record the benchmark configuration, archive URL and SHA-256, train/validation/test source file hashes, code commit, dependency versions, seeds, model settings, selected validation parameters and output checksums. Preserve actual artifacts for later inspection.

Synthetic unit tests establish implementation behaviour only. They are not official WDC benchmark results. As of the evidence review recorded in `docs/PROJECT_EVIDENCE_STATUS.md`, the nine-cell Account 3 empirical run had passed its static/regression gate but was still in progress; no held-out classical result should be claimed until its artifact has been inspected.
