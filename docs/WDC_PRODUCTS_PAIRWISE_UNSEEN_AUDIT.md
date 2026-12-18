# WDC Products pairwise resolution — unseen-only repair audit

## Disposition

The failed pairwise workflow did not produce a valid test result. Workflow 48153629561 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48153629561) selected `evaluation="seen"`, resolved the test file to the official `rnd000un` seen partition, and failed strict split validation before any test scoring.

The repaired path is restricted to `evaluation="unseen"`. It resolves the official `rnd100un` test partition, keeps the validator's offer-ID, pair-ID, pair-overlap, entity-membership and source-snapshot rules, and selects calibration and decision policy on validation only. Test scoring is performed once after checkpoint verification and policy selection.

## Failure evidence

The failed run reported four train/test offer-ID overlaps:

- `40482961`
- `5700486`
- `82648755`
- `87668280`

The original workflow manifest and CLI both explicitly selected `seen`; the failure was not a Transformer fitting failure. The invalid seen partition is not scored and its metrics are not reused.

## Verified reusable training artifact

Training workflow: 48116085488 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48116085488)

Artifact: transformer-wdc-80-small-48116085488, ID 16198399535 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48116085488/artifacts/16198399535)

The artifact contains two distinct checkpoints: a bi-encoder for independent offer embeddings and a cross-encoder/pairwise scorer for pair scoring. Neither is substituted for the other.

| Provenance item | Verified value |
|---|---|
| Train pairs | 2,500 (500 positive, 2,000 negative) |
| Validation pairs | 2,500 (500 positive, 2,000 negative) |
| Train source SHA-256 | `1915a92de76ddbf63a6c4d7ff3162df98f505033a8ad12ee7072b78b083d77c6` |
| Validation source SHA-256 | `892e8d39cc8230dce5039a4bded16be1237d5c5c37b94a37404226d349ef3df8` |
| Training summary `test_split_loaded` | `false` |
| Both model provenance `test_loaded` | `false` |
| Checkpoint selection metric | `validation_pr_auc` |
| Bi-encoder best epoch | 1 |
| Pairwise scorer best epoch | 2 |
| Base model | `distilbert-base-uncased` at resolved revision `12040accade4e8a0f71eabdb258fecc2e7e948be` |
| Model inputs | Identity profile: brand, title, description |

The exact `train_small` and `valid_small` source files selected by the unseen configuration retain the two source hashes above. Only the test file selection changes from `rnd000un` to `rnd100un`. The old artifact's `benchmark_config.evaluation="seen"` is a historical configuration label; it does not make the weights a seen-test model. The train/validation byte hashes match the approved unseen development partitions and the saved training provenance and histories establish that neither test data nor test metrics entered fitting or checkpoint selection.

Verified checkpoint weight SHA-256:

| Checkpoint | SHA-256 |
|---|---|
| Bi-encoder `model_state.pt` | `d09abe00d07fd67d16f7003c9a2e562f8cef16b60d55a562f319e958af0a54c7` |
| Pairwise scorer `model_state.pt` | `a5bfa628e8dc289dfd668bd91c555307d792e901fcc653c4d46ea998dde01beb` |

The reusable-checkpoint code rechecks both file hashes, both model-level train/validation provenance records, model/training configuration equality, the validation-only checkpoint-selection metric and the `test_loaded=false` assertions before loading the pairwise scorer. Any mismatch fails closed and prevents test scoring. The bi-encoder is preserved separately for the follow-up dense retrieval experiment.

## Unseen-only implementation boundary

The following entry points now reject `seen` and `half-seen` for pairwise resolution:

- Transformer pairwise CLI: `--evaluation` accepts only `unseen`; the manifest must declare unseen and its test filename must contain `rnd100un`.
- Central pairwise split validation and the direct Transformer pairwise experiment API.
- Classical pairwise benchmark runner: only the nine combinations of corner-case percentage and development size with unseen evaluation are generated; direct `run_variant` rejects non-unseen.
- TF-IDF pairwise resolution runner: uses unseen and rejects cross-split offer-ID, pair-ID and unordered-pair reuse.

General `BenchmarkConfig` and multiclass benchmark schema remain expressive; this restriction is applied to pairwise-resolution paths, not to unrelated dataset types.

## Evaluation contract

- The train and validation partitions are loaded and integrity-checked before checkpoint reuse.
- The test partition is loaded only after the checkpoint and train/validation byte hashes have been verified.
- The scorer's calibration is fit from validation predictions only.
- Match/review/reject decision-policy selection is validation-only.
- After the policy is frozen, the unseen test split is evaluated once for pairwise classification and constrained entity clustering.
- Only accepted automatic-match predictions are sent to the graph; constrained union-find continues to reject hard identity contradictions.
- Historical observed offer prices remain aggregated by predicted entity and explicit currency. This does not imply live marketplace prices, FX conversion or estimated prices.

## Controlled unseen evaluation evidence

The model scoring and clustering stages completed using the unseen test partition. This is the reportable test evaluation:

- Workflow run: 48284757464 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48284757464)
- Evidence artifact: wdc-products-pairwise-resolution-evidence, ID 16274685675 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48284757464/artifacts/16274685675)
- Artifact SHA-256: `a20751b3f36610eb1adc5987f42cd7dddf357bade73c045fca105fc8e7dd221b`
- Code revision evaluated: `fa6f9eda99c6e42cf781a5e23920b63b102ca8a3`
- WDC Products 80pair archive: 21,985,075 bytes; SHA-256 `b2044939cee5ea6f12148a2f3551508de3cb77660dfc91767c44daaf9d8a9c4a`
- Pairwise task: 80% corner cases, small development set, unseen evaluation.
- Train / validation / test: 2,500 / 2,500 / 4,500 pair rows; test covers 1,000 distinct offers.

### Exact split provenance

| Partition | Source file | SHA-256 |
|---|---|---|
| Train | `wdcproducts80cc20rnd000un_train_small.json.gz` | `1915a92de76ddbf63a6c4d7ff3162df98f505033a8ad12ee7072b78b083d77c6` |
| Validation | `wdcproducts80cc20rnd000un_valid_small.json.gz` | `892e8d39cc8230dce5039a4bded16be1237d5c5c37b94a37404226d349ef3df8` |
| Test | `wdcproducts80cc20rnd100un_gs.json.gz` | `258f9b408e715410f07480bf4ad39788a10d5cee1512e322091de43dafae1297` |

The output JSON records the exact source hashes and file names. All train/test, validation/test and train/validation overlaps were zero for offer IDs, pair IDs and unordered pairs in the separate classical TF-IDF unseen audit. The Transformer loader's strict unseen split validator also ran before scoring.

### Validation-only calibration and policy selection

The reused pairwise scorer was calibrated with temperature scaling. The decision policy was selected using validation predictions only:

| Validation-selected item | Value |
|---|---:|
| Calibration method | Temperature |
| Validation Brier score | 0.16665 |
| Validation log loss | 0.49011 |
| Validation expected calibration error | 0.19737 |
| Reject threshold | 0.50817098 |
| Automatic-match threshold | 1.00000000 |
| Validation pairs | 2,500 |
| Validation false positives / false negatives | 0 / 70 |
| Validation manual-review count / rate | 995 / 39.8% |
| Validation policy cost per pair | 0.1275 |
| Threshold candidates tested | 101 |

Cost assumptions were false positive = 5.0, false negative = 1.0 and manual review = 0.25. The validation procedure selected an automatic-match threshold of 1.0 to avoid false positives. This is a deliberately conservative, high-review policy; it did not produce a useful automatic-match operating point on the held-out test.

### Held-out unseen test result

| Test measurement | Value |
|---|---:|
| Pair rows | 4,500 |
| Positive / negative pairs | 500 / 4,000 |
| Temperature-calibrated Brier score | 0.20150 |
| Temperature-calibrated log loss | 0.57433 |
| Expected calibration error | 0.30896 |
| Automatic matches | 0 |
| Manual-review decisions | 1,861 |
| Reject decisions | 2,639 |
| Selective precision / recall / F1 | 0 / 0 / 0 |
| Decision coverage (as reported by the evaluator) | 58.64% |

No test-set choice was used to change the calibration method, thresholds, cost assumptions or checkpoint. The policy selected on validation simply produced no accepted automatic matches on test. The zero selective metrics therefore mean there were no automatic matches to credit; they must not be presented as evidence of a high-performing matcher.

### Entity clustering

Only accepted automatic-match edges are passed to clustering. With zero automatic-match edges, constrained union-find retained all offers as singletons:

| Clustering measurement | Value |
|---|---:|
| Offers | 1,000 |
| True entities | 500 |
| Predicted clusters | 1,000 |
| B-cubed precision / recall / F1 | 1.0000 / 0.5000 / 0.6667 |
| Pairwise precision / recall / F1 | 0 / 0 / 0 |
| True-positive / false-positive / false-negative pairs | 0 / 0 / 500 |

The perfect B-cubed precision is a singleton-clustering consequence, not a successful resolution result. Recall is only 0.5 because duplicate offers were not merged. The pairwise clustering scores are zero.

### Observed-price output

The output contains 1,000 entity/currency summary groups and 42 explicit currency codes. This reflects the fact that every offer remained a singleton cluster, with each offer summarized only under its own declared currency. The aggregation reports observed marketplace offer prices, not live quotes; it does not perform FX conversion or infer prices.

### Workflow status and provenance correction

The test metrics JSON was written and uploaded. The Actions job subsequently failed in its post-evaluation provenance-enrichment step with `KeyError: 'test'`: that step read the archive download manifest as though it contained the pairwise split's test path and source hashes. The `test` path and `source_sha256` belong to `data/wdc_products_80_small_pairwise_manifest.json`, not the download manifest.

The workflow was corrected to read the unseen test path and all split hashes from that generated pairwise manifest (commit `90ba5f9c29deec4312ecb3b84bd1654973e48152`). This reporting correction does not rescore the test set. The downloaded artifact from run 48284757464 remains the primary scored evidence; duplicate workflow attempts caused by intervening source/style commits were not used for model selection or result selection.

### Interpretation

The unseen data partition and checkpoint provenance are valid. The evaluation is complete as an experiment, but its operational outcome is weak: the validation-only policy accepted zero test matches and entity resolution did not consolidate duplicates. The result demonstrates that the current trained pairwise scorer plus conservative policy is not ready to serve as an automatic product resolver. Do not tune from the test outputs; any subsequent operating-policy development must use validation or a new independent evaluation population.
