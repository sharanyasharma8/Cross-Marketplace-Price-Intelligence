# Classical pairwise matching baselines

The baseline suite consumes `PairwiseExample` objects through the WDC shared data contract and canonical `load_benchmark_split` loader. It does not regenerate official partitions. The exact rules and TF-IDF models use the `identity` offer profile. The structured Random Forest and XGBoost models use `official` so that compatible-currency price differences are available as structured features. Shared split validation runs before model fitting and checks pair/offer identity, disjoint partitions, and the requested seen/half-seen/unseen entity membership.

## Benchmark execution

The runner evaluates the 27 official pairwise combinations of corner-case proportions (20/50/80), development sizes (small/medium/large), and test entity settings (seen/half-seen/unseen). It uses the official train, validation, and test files under the extracted `20pair`, `50pair`, and `80pair` archive directories.

Download and extract the three pairwise archives (raw files remain outside Git):

```bash
python scripts/download_wdc.py --dataset 20pair
python scripts/download_wdc.py --dataset 50pair
python scripts/download_wdc.py --dataset 80pair
python scripts/run_classical_benchmarks.py
```

By default, the runner reads from `data/raw/wdc-products/extracted`; use `--data-dir` to select another extracted-data location. The model search spaces and default seeds are in `config/classical_baselines.json`. `--seeds 42,123,2026` explicitly selects the three required seeds. Each vectorizer is fitted only on training offers; model parameters and decision thresholds are selected with validation data. The test split is used only for final scoring.

## Outputs

The runner writes `exact_match.json`, `tfidf_results.json`, `magellan_results.json`, and `xgboost_results.json` under `reports/results/`, plus per-variant and per-seed validation/test metrics, predictions, confusion matrices, precision-recall curve data and PNGs, error examples, negative diagnostics, model configurations, feature importances, fitted models, and source-file SHA-256 provenance. Fitted models, predictions, and figures are excluded from source control; machine-readable summary JSON files can be retained with the experiment record.

All model comparisons use the same supplied test examples for each benchmark variant. The match-class F1, precision, recall, PR-AUC (average precision), ROC-AUC, false-positive rate, and false-negative rate are reported. Exact rules are evaluated independently without learned thresholds. Learned thresholds maximise validation match-class F1.

No benchmark score should be reported until the official input files have been loaded and the full runner has completed. Unit tests use small synthetic examples only and are not experimental benchmark evidence.
