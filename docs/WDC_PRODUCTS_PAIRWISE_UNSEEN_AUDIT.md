# WDC Products pairwise resolution — unseen-only repair audit

## Disposition

The failed pairwise workflow did **not** produce a valid test result. Workflow [48153629561](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48153629561) selected `evaluation="seen"`, resolved the test file to the official `rnd000un` seen partition, and failed strict split validation before any test scoring.

The repaired path is restricted to `evaluation="unseen"`. It resolves the official `rnd100un` test partition, keeps the validator's offer-ID, pair-ID, pair-overlap, entity-membership and source-snapshot rules, and selects calibration and decision policy on validation only. Test scoring is performed once after checkpoint verification and policy selection.

## Failure evidence

The failed run reported four train/test offer-ID overlaps:

- `40482961`
- `5700486`
- `82648755`
- `87668280`

The original workflow manifest and CLI both explicitly selected `seen`; the failure was not a Transformer fitting failure. The invalid seen partition is not scored and its metrics are not reused.

## Verified reusable training artifact

Training workflow: [48116085488](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48116085488)

Artifact: [transformer-wdc-80-small-48116085488, ID 16198399535](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48116085488/artifacts/16198399535)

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

The corrected workflow writes its run ID, source archive manifest, exact train/validation/test source hashes, checkpoint reuse evidence, validation-selected calibration and decision policy, one-pass test results, clustering metrics and currency-separated observed-price summaries into the evidence artifact. This section is to be completed from that workflow artifact; the invalid seen run is not a substitute.
