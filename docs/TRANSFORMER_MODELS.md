# Transformer model layer

This package provides the Transformer bi-encoder and pairwise cross-encoder used by the integrated retrieval and resolution workflow.

## Model interfaces

- `TransformerBiEncoder.encode_offers(offers) -> np.ndarray` returns one finite, L2-normalized float32 embedding per offer in input order. It batches long catalogues and can be passed directly to `build_embedding_index`.
- `TransformerPairwiseScorer.score_pairs(pairs) -> list[float]` accepts pairs of `OfferFeatures` and returns finite raw binary match logits in input order. This is the interface consumed by `rerank_candidates`.

Both models load the configurable Hugging Face backbone and immutable revision in TransformerModelConfig. The supported controlled-comparison backbones are distilbert-base-uncased and FacebookAI/roberta-base. The bi-encoder uses a learned projection head and shared model weights to encode each offer; the cross-encoder tokenizes each pair as a sequence pair and applies the same masked-mean pooling and binary classification head. The tokenizer supplies architecture-native pair special tokens (including RoBERTa's double separator).

Inference switches the model to evaluation mode, uses `torch.inference_mode()`, processes batches, validates outputs and restores the model's prior training/evaluation state. Encodings are returned on CPU as normalized NumPy arrays; scorer results are returned as Python floats. Token tensors are moved to the model's current device.

## Identity and leakage boundary

Offer text is generated from the allow-listed brand, title and description fields only. The cross-encoder consumes `OfferFeatures`; the bi-encoder converts typed offers to the same identity representation before formatting text.

Offer IDs, entity IDs, pair IDs, labels, hard-negative flags, unseen flags, split metadata, price, currency and arbitrary source fields are not rendered into model text. Empty identity data maps to a fixed safe placeholder.

## Training protocol

The public training entry point is `train_transformer_models(train, validation, output_dir, ...)`. It deliberately has no test argument.

1. The train partition supplies gradient updates and the positive-class weight. The positive weight is increased only when positives are the minority class and the imbalance ratio reaches the configured threshold.
2. The validation partition supplies early stopping and checkpoint selection. The selection metric is validation PR-AUC.
3. The best validation epoch is restored and saved for each model.
4. The training API records `test_split_loaded: false`; it never opens or evaluates a test partition.

Training seeds Python, NumPy and PyTorch, sets deterministic backend options where supported, records the device and runtime versions, and saves the complete training and validation provenance. GPU kernels can still vary across hardware, drivers and library versions; those details are recorded rather than claiming bitwise reproducibility across all platforms.

## Install

The base development environment is installed from the checked-in `uv.lock`:

```bash
uv sync --locked --extra dev --extra monitoring
```

Install the pinned classical runtime and Transformer CPU runtime using the same source separation used by integration CI:

```bash
uv pip install --python .venv/bin/python -r requirements-runtime.lock
uv pip install --python .venv/bin/python --no-deps \
  --index-url https://download.pytorch.org/whl/cpu "torch==2.6.0+cpu"
uv pip install --python .venv/bin/python --index-url https://pypi.org/simple \
  -r requirements-transformer.lock
```

The WDC Products configuration pins distilbert-base-uncased to immutable commit `12040accade4e8a0f71eabdb258fecc2e7e948be`. RoBERTa comparison runs pin `FacebookAI/roberta-base` to `e2da8e2f811d1448a5b465c236feacd80ffbac7b`. Remote Hugging Face model loads require a lowercase 40-character commit SHA; missing revisions and moving tags are rejected. Local checkpoint-directory loads may omit a Hub revision. New checkpoints persist both requested and resolved revisions in `checkpoint_metadata.json`.

Verified legacy reuse is deliberately narrow. The historical WDC checkpoint's transformer_config.json records revision=null, while its checkpoint_metadata.json records requested_revision=null and the exact resolved commit above. Reuse accepts that legacy mismatch only when all non-revision model settings match exactly and the metadata independently proves the resolved commit. Missing, incomplete, or different revision metadata is rejected. A newly pinned checkpoint must have an exact saved-config match and must record the same pinned value as both requested and resolved revision. Training settings, source hashes, validation-based selection, model-state hashes, backbone configuration and tokenizer file hashes remain exact checks.

## Train the WDC 80pair-small models

Acquire and extract the official pairwise archive:

```bash
uv run --no-sync python scripts/download_wdc.py --dataset 80pair
```

Train both models. This command loads train and validation only:

```bash
uv run --no-sync python scripts/train_transformer_models.py \
  --config configs/models/transformer_wdc_80_small.json
```

The model configuration and training configuration are recorded in the run report. Batch size, learning rate, sequence length, number of epochs, patience, seed, model checkpoint and revision can be overridden using the command-line options shown by `--help`.

## Train, reload, calibrate and evaluate

Approved empirical population: The source-integrity audit permits the nine WDC Products pairwise `unseen` configurations: each of the 20/50/80 corner-case families crossed with small/medium/large development sizes. All seen and half-seen pairwise configurations remain blocked because the original source partitions contain cross-split offer/pair reuse. The current Transformer reports in this repository evaluate `80pair-small-unseen`; eligibility of the other eight cells is not evidence that they have already been scored. A run for any eligible cell needs its matching model config and a manifest whose train/validation files use that cell's `rnd000un` development members, whose test file uses the same corner/development cell's `rnd100un` gold-standard member, and whose three source SHA-256 values are supplied and verified. The Transformer bi-encoder and pairwise cross-encoder use the identity-only brand/title/description contract.

Create a JSON manifest pointing to the official train, validation and test partitions for the same WDC configuration. The CLI validates that all three filenames identify the same WDC Products corner-case family, that train/validation use `rnd000un` and the selected development size, and that test uses the matching `rnd100un` gold-standard member. It requires a valid SHA-256 for each of the three source files and rejects missing or malformed hashes before model fitting or checkpoint reuse.

```json
{
  "evaluation": "unseen",
  "train": "data/raw/wdc-products/extracted/80pair/wdcproducts80cc20rnd000un_train_small.json.gz",
  "validation": "data/raw/wdc-products/extracted/80pair/wdcproducts80cc20rnd000un_valid_small.json.gz",
  "test": "data/raw/wdc-products/extracted/80pair/wdcproducts80cc20rnd100un_gs.json.gz",
  "source_sha256": {
    "train": "1915a92de76ddbf63a6c4d7ff3162df98f505033a8ad12ee7072b78b083d77c6",
    "validation": "892e8d39cc8230dce5039a4bded16be1237d5c5c37b94a37404226d349ef3df8",
    "test": "258f9b408e715410f07480bf4ad39788a10d5cee1512e322091de43dafae1297"
  }
}
```

Run the complete experiment:

```bash
uv run --no-sync python scripts/run_pairwise_experiment.py \
  --manifest config/pairwise_manifest.json \
  --model-config configs/models/transformer_wdc_80_small.json \
  --corner-case-percent 80 \
  --development-size small \
  --evaluation unseen \
  --calibration temperature \
  --candidate-k 50 \
  --seed 2026
```

The runner follows this order:

1. Load and validate train and validation only. The CLI verifies their source hashes before fitting or checkpoint reuse.
2. Train the bi-encoder and cross-encoder, or verify existing checkpoint provenance; select/reuse checkpoints using validation PR-AUC only.
3. Save both checkpoints and reload both from their local directories. Local reload does not require Hub access.
4. Fit temperature scaling or isotonic calibration using validation predictions only.
5. Select match/review/reject thresholds using validation predictions and declared decision costs, then persist both validation-fitted sidecars (`calibrator.json` and `decision_policy.json`).
6. Only after both policy sidecars exist, invoke the deferred test loader. It opens the official unseen test partition, validates its source SHA-256 and split integrity, and returns rows for final evaluation.
7. Evaluate the official test pairs once with the frozen pair scorer, calibrator and thresholds.
8. Run dense retrieval on the test pair population, use the cross-encoder reranker, apply the same frozen validation policy, and construct accepted match edges.
9. Evaluate resolved test entities and aggregate observed prices by entity and currency.

Price-bearing resolution permits only constrained_union_find and complete_linkage. Plain connected_components ignores contradictory cross-cluster identity evidence and is rejected by the integrated pairwise and product-resolution pipelines. Only edges classified as automatic_match enter clustering; review/reject decisions do not. The constrained method checks compatibility across every pair in the two candidate clusters before merging, preventing a transitive path from bypassing an explicit model/capacity/dimension contradiction. Before scoring or aggregation, duplicate offer IDs must have consistent identity text, parsed observed price, currency and seller/merchant/store. For typed Offer records, seller metadata retained in source_fields is included in this consistency check; a conflicting snapshot fails closed even when the repeated ID is the query's own ID.

To reuse the verified WDC checkpoints instead of training again, provide the extracted artifact root:

~~~bash
--checkpoint-root artifacts/pretrained/artifacts/transformer/wdc_80_small
~~~

The runner verifies the training-summary digest and every pinned checkpoint file digest before reading checkpoint metadata or loading either model. It carries the verified `training_run_summary_sha256`, source run/commit and artifact IDs into checkpoint-reuse evidence. This includes model-state files, `checkpoint_metadata.json`, `transformer_config.json`, `training_config.json`, `dataset_provenance.json`, `training_history.json`, the backbone configuration and each required tokenizer file. It then checks the approved train/validation hashes, `test_loaded=false`, validation PR-AUC/best epoch, exact training/model settings and immutable resolved revision. The legacy `revision=null` exception is accepted only when both the saved config and `requested_revision` are null and the `resolved_revision` is the independently pinned commit, with every associated checkpoint and training-summary byte matching its pinned SHA-256. The separate DistilBERT/RoBERTa comparison reuse path applies the same historical file-hash allowlist and full configuration/validation-selection checks before parsing or loading its legacy DistilBERT checkpoint. Only after the validation-fitted calibrator and policy have been saved does the CLI open the unseen test partition and verify its source digest. Test predictions are evaluated with that frozen policy.

The retrieval experiment uses the left side of the official WDC pairwise test records as queries and the right side as the candidate catalogue. Its positive-pair recall and retrieved-pair metrics are reported as a pairwise-test retrieval experiment. This does not replace or claim to be the separate WDC Block benchmark.

The DistilBERT/RoBERTa comparison is a component-level cross-encoder classification comparison, not an end-to-end price-bearing resolution result. Every end-to-end product-resolution report must present direct pairwise metrics and automatic-match/coverage counts together with entity-clustering pairwise precision/recall/F1 and B-cubed metrics. The existing WDC Products unseen audit reports these outcomes on the same held-out population: zero automatic matches and zero pairwise clustering F1 remain explicit, while B-cubed F1 of 0.667 reflects singleton clusters and is not successful resolution. Do not infer clustering quality from the classifier-only comparison.

## Checkpoints and integrity

Each model checkpoint contains:

- `model_state.pt`: CPU state dictionary.
- `tokenizer/`: locally saved tokenizer files.
- `backbone_config/`: the architecture configuration required to reconstruct the backbone without downloading pretrained weights.
- `transformer_config.json`: model input and architecture settings.
- `checkpoint_manifest.json`: checkpoint format version, model class and SHA-256 hashes for all model, tokenizer, configuration, training and provenance sidecars written during training. The manifest is refreshed after those sidecars are complete.

`load_pretrained(path)` reconstructs the backbone from the local config, reloads the tokenizer from the local directory, verifies each manifest hash, then loads the state dictionary strictly. Missing, corrupted or incompatible files raise explicit errors. Remote Hub loading is separately guarded: a model identifier cannot be resolved using an unpinned default branch or moving tag. An optional injected backbone/tokenizer path remains available for tiny offline tests.

The WDC checkpoint-reuse runner also verifies the historical artifact's backbone-config and tokenizer-file SHA-256 values explicitly. Its historical per-model checkpoint predates the manifest file; the runner does not pretend that a manifest existed. It verifies the fixed model-state digest, exact model and training configuration (subject only to the revision exception above), train/validation provenance and validation PR-AUC/best-epoch evidence before loading the local backbone and tokenizer.

## Reports and provenance

Training writes:

- `training_run_summary.json`: benchmark config, runtime, training config, checkpoint selection results and validation metrics.
- `reproducibility_report.json`: training summary with execution settings and checkpoint manifest hashes.
- Per-model `training_history.json`, `training_config.json`, `dataset_provenance.json` and `checkpoint_metadata.json`.

The end-to-end experiment writes:

- A pairwise evaluation JSON report with direct test metrics, calibration metrics, selective decisions, error examples, clustering and price results.
- `calibrator.json` and `decision_policy.json`, both explicitly marked as validation-fitted.
- `reproducibility_manifest.json`, containing input split provenance, checkpoint file hashes, calibration/policy hashes and the report hash.

The pairwise report is finalized exactly once after training, checkpoint-reuse and workflow run provenance have been assembled. The WDC Actions workflow writes its archive, source and run metadata to a sidecar before invoking the runner; the runner adds verified checkpoint-reuse evidence and passes the complete object into report serialization. No post-run workflow step rewrites the report. Its UTF-8 bytes (including the final newline) are SHA-256 hashed, then the detached manifest is written with that digest and the source, checkpoint, calibrator and decision-policy evidence. The report stores only the manifest path; the manifest does not store its own digest or rewrite the report. A detached `reproducibility_index.json` records both the final report SHA-256 and the manifest SHA-256, without either file hashing the index or creating circular references. `verify_report_manifest(report_path, manifest_path)` checks the saved report bytes against the manifest; `verify_reproducibility_index(index_path, report_path, manifest_path)` additionally checks exact report/manifest paths and both digests recorded by the index. Regression tests fail on a changed report, a wrong report or manifest digest, a wrong index path, or a workflow rewrite after report finalization. These hashes prove byte identity, not that the report's claims, source data, model behaviour or evaluation methodology are scientifically correct.

The exact benchmark, artifact provenance, source hashes and recovery disposition are recorded in TRANSFORMER_REPRODUCIBILITY.md (Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/blob/main/docs/TRANSFORMER_REPRODUCIBILITY.md). The completed held-out DistilBERT/RoBERTa comparison is reported in TRANSFORMER_MODEL_COMPARISON.md (Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/blob/main/docs/TRANSFORMER_MODEL_COMPARISON.md), with a separately inspectable artifact audit (Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/blob/main/docs/TRANSFORMER_ARTIFACT_INSPECTION.md).

Raw datasets and model weights remain outside version control. Keep the JSON reports and manifests with the run artifacts; do not commit large checkpoints or raw archives.

## Historical WDC Products report-hash reconciliation

The original WDC Products pairwise evidence artifact is preserved exactly as uploaded. The report-only audit did not train models, fit calibration, choose thresholds, reopen the held-out test file or rescore test examples. Its detached reconciliation record is committed at `artifacts/wdc_products_pairwise_historical_hash_reconciliation.json`; it is an audit record, not a replacement for the original reproducibility manifest.

| Evidence | Preserved/actual value |
|---|---|
| Historical Actions run | 48295418480 (Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48295418480), commit `626c936d837cea4ef05d191d9cbce31b4f8baeea` |
| Original uploaded artifact | ID `16286186693`, `wdc-products-pairwise-resolution-evidence`, 1,501,240 bytes |
| Downloaded artifact ZIP SHA-256 | `7aeee17d8dc0a3c8f72453b9490a2c3706401e7f2ef92e2c5342504266b6bd0c` |
| Original report | 11,205,203 bytes; actual SHA-256 `9836ecfb008576cf758250ccbcf257e64828de0658c7cff79f7995af224f5be5` |
| Original manifest report digest | `4f7fdff934f099ce0841789df4b717bacb000b741ba58d91433a8ddf72f4dc7a` |
| Original manifest | 3,641 bytes; actual SHA-256 `5635cce7928a237ba9e5579051e6d21885a59a5189ca0a0b2b81eefa9ea20098` |
| Calibrator sidecar | Actual SHA-256 `6763f8d719e60f6d37e56f225b5d3a5184f9a89f05e98922a0c2b305fde1fa08`, matches original manifest |
| Decision-policy sidecar | Actual SHA-256 `6fbbdb703fd72f6254df4ca21342f4f8b410b7c9bc97708ef035fa7cbc4f1c0d`, matches original manifest |

The report's actual digest does not equal the digest in the original manifest. The report's embedded `reproducibility_manifest_sha256` does equal the actual hash of the original manifest, and the calibrator and decision-policy digests still match. Those are useful partial checks, but they do not repair the stale report digest.

The historical workflow identity and artifact bytes are independently corroborated. The referenced train/validation-only checkpoint artifact (run `48116085488`, artifact ID `16198399535`) carries a separately recorded ZIP digest `eca59dc85378d7676a96fc1d6d0c1c6f95e0c9dfbc461a8830b2687a02da717b`; its model-state digests are `d09abe00d07fd67d16f7003c9a2e562f8cef16b60d55a562f319e958af0a54c7` (bi-encoder) and `a5bfa628e8dc289dfd668bd91c555307d792e901fcc653c4d46ea998dde01beb` (pairwise scorer). Its metadata records resolved DistilBERT commit `12040accade4e8a0f71eabdb258fecc2e7e948be` even though the requested revision field is null; its historical summary records evaluation label `seen`, while the stored train/validation source hashes match the approved unseen development files and the training summary states that test was not loaded. The reconciliation JSON records these facts and the file-level digest evidence.

Disposition: historical, unreconciled evidence; excluded from reproducibility-verified acceptance. The historical report and manifest remain untouched and their mismatch remains visible. The JSON audit records the actual report digest separately without changing the original manifest. Archive and split hashes embedded in the historical report/run metadata were not recomputed from the dataset during this report-only audit. A SHA-256 digest cannot independently authenticate the truth of provenance claims. Do not use the historical artifact as a byte-integrity-passing release artifact, and do not attempt to repair it by replacing the original manifest or regenerating a report.

## Offline tests

Ordinary CI must not download pretrained model weights. The tests cover tiny local tokenizers/backbones, masked pooling, batching, deterministic inference, identity-feature isolation, training/validation separation, checkpoint corruption detection, incompatible/missing checkpoint failures and actual fresh-process reload using a tiny locally instantiated DistilBERT architecture and tokenizer. The local model uses randomly initialized tiny weights and is a software test fixture, not a benchmark result.

## Limitations

A successful offline test suite establishes implementation and interface correctness, not model quality on WDC. The controlled WDC 80pair-small-unseen DistilBERT/RoBERTa cross-encoder comparison uses one training seed only. Bootstrap intervals over test pairs do not measure training-seed variation; because pairs can share offer endpoints, pairwise bootstrap intervals may overstate precision. The comparison is not independent of repeated evaluations on the same official test population.

The observed operating point must be read plainly: zero automatic matches and zero selective pairwise F1 are not successful resolution results. B-cubed F1 must not obscure pairwise clustering failure; report pairwise precision, recall and F1 alongside B-cubed metrics. The completed evaluation recorded B-cubed F1 of 0.667 while pairwise precision, recall and F1 were all 0.0. No production champion or general backbone superiority is declared. Do not treat offline fixtures or repeated runs on the same test population as independent evidence.


## Controlled DistilBERT / RoBERTa comparison

The matched experiment is configured in configs/models/transformer_cross_encoder_comparison.json and run by:

    uv run --no-sync python scripts/run_transformer_model_comparison.py \
      --config configs/models/transformer_cross_encoder_comparison.json \
      --archive data/raw/wdc-products/80pair.zip \
      --data-dir data/raw/wdc-products/extracted/80pair \
      --distilbert-checkpoint artifacts/reused-distilbert/artifacts/transformer/wdc_80_small/pairwise_scorer \
      --output-dir artifacts/transformer-comparison \
      --report docs/TRANSFORMER_MODEL_COMPARISON.md

Only WDC 80pair-small-unseen is permitted. The runner verifies exact archive and train/validation/test SHA-256 values against Account 1's approved integrity evidence. It reuses the verified DistilBERT cross-encoder checkpoint and fine-tunes the RoBERTa cross-encoder using the same pairwise scorer and training controls. It fits temperature scaling and cost-based match/reject thresholds on validation for each model, freezes both policies, then opens the unseen test partition.

The comparison writes test metrics, calibration, confusion matrices, decision proportions, risk-coverage, hard/random-negative diagnostics, error pairs, checkpoint hashes and engineering costs. It does not evaluate or claim the separate WDC Block benchmark. The existing DistilBERT bi-encoder remains the dense retrieval model; no hybrid is selected from held-out test results.

The prior DistilBERT artifact lacks the checkpoint manifest referenced by its metadata. The comparison workflow strictly reloads the checkpoint, creates a new local SHA-256 manifest over the reused files and provenance sidecar, and verifies it through a second reload. See TRANSFORMER_REPRODUCIBILITY.md for the original artifact and dataset provenance disposition, and TRANSFORMER_MODEL_COMPARISON.md for the empirical comparison report.

