# Classical pairwise matching baselines

The baseline suite consumes `PairwiseExample` objects from the WDC shared data contract. It does not read identifiers, source clusters, labels, pair IDs, split metadata, hard-negative flags, or arbitrary source columns as model features. The exact rules and TF-IDF models use the `identity` offer profile. The structured Random Forest and XGBoost models use `official` so that compatible-currency price differences are available as explicitly specified structured features.

## Benchmark execution

The runner evaluates the 27 pairwise combinations of corner-case proportions (20/50/80), development sizes (small/medium/large), and test entity settings (seen/half-seen/unseen). It uses the official train, validation, and test files referenced by the manifest; it does not create or resplit benchmark examples.

Create a manifest with one path for each official split:

```json
{
  "pairwise": {
    "20_small_seen": {
      "train": "path/to/official-train.json.gz",
      "validation": "path/to/official-validation.json.gz",
      "test": "path/to/official-test-seen.json.gz"
    }
  }
}
```

The manifest must contain all 27 variant keys. The default adapter is `product_resolution.loader:load_pairwise`, with the documented signature `load_pairwise(path, config, split=...)`. A different adapter may be supplied with `--loader package.module:function` if it returns the shared `PairwiseExample` contract without changing the official partitions.

Run from the repository root:

```bash
python scripts/run_classical_benchmarks.py --manifest config/wdc_pairwise_files.json
```

The model search spaces and default seeds are in `config/classical_baselines.json`. `--seeds 42,123,2026` may be used to explicitly select the three required seeds. Each vectorizer is fitted only on training offers; model parameters and decision thresholds are selected with validation data. The test split is used only for final scoring.

## Outputs

The runner writes `exact_match.json`, `tfidf_results.json`, `magellan_results.json`, and `xgboost_results.json` under `reports/results/`, plus per-variant and per-seed validation/test metrics, predictions, confusion matrices, precision-recall curve data and PNGs, error examples, negative diagnostics, model configurations, feature importances, fitted models, and source-file SHA-256 provenance. Fitted models, predictions, and figures are excluded from source control; result JSON files can be retained with the experiment record.

All model comparisons use the same supplied test examples for each benchmark variant. The match-class F1, precision, recall, PR-AUC, ROC-AUC, false-positive rate, and false-negative rate are reported. Exact rules are evaluated independently without learned thresholds. Learned thresholds maximise validation match-class F1.

No benchmark score should be reported until the official input files have been loaded and the full runner has completed. Unit tests use small synthetic examples only and are not experimental benchmark evidence.
