# Transformer reproducibility record

**Status:** controlled DistilBERT-versus-RoBERTa experiment evidence independently verified; report recovered without retraining or held-out test rescoring. The original experiment workflow (48152872502) remains recorded as failed during Markdown report rendering. Its 774 MB artifact (16218372871) passed the report-only inspection workflow (48285721601); the regenerated report and audit files are committed to PR #9.

**Record date:** 2026-12-09.

## Approved benchmark population

The comparison is restricted to **WDC Products / pairwise / 80% corner-case / small / unseen**. Account 1's all-splits quality matrix reports this configuration as integrity-passed. All seen and half-seen variants remain excluded because the official source files contain cross-split offer or pair overlap.

- Official 80pair archive SHA-256: b2044939cee5ea6f12148a2f3551508de3cb77660dfc91767c44daaf9d8a9c4a
- Archive size: 21,985,075 bytes; ZIP CRC check passed.
- Train SHA-256: 1915a92de76ddbf63a6c4d7ff3162df98f505033a8ad12ee7072b78b083d77c6
- Validation SHA-256: 892e8d39cc8230dce5039a4bded16be1237d5c5c37b94a37404226d349ef3df8
- Unseen test SHA-256: 258f9b408e715410f07480bf4ad39788a10d5cee1512e322091de43dafae1297
- Rows: 2,500 train, 2,500 validation, 4,500 held-out test.
- Test labels: 500 positive and 4,000 negative pairs.
- The approved matrix records 0 cross-split offer/pair overlaps and 100% unseen test entities.

The original matrix evidence is workflow run 48131520703, artifact 16197569805 (wdc-pairwise-data-quality-matrix-16), artifact SHA-256 beffb0f9b82cf47ae06dbb7cb8c5ef57814f38f30e906cb686235f2f62843596. Its 80pair-small-unseen/data_quality_report.json SHA-256 is 325070b68b2c355600c0e32789d0a654442f0df5c7497a51d2de527f301df607.

The comparison runner recomputes the source archive and all three partition hashes, verifies archive size and ZIP CRC, validates train/validation before model fitting, and validates all three splits using the canonical validator before opening the test partition.

## Existing DistilBERT artifact: audit and disposition

The previous successful training run is:

- Workflow run: 48116085488
- Training commit: 6c36b41d5f6e62c409ef3a6bd89b3b194c92a0ef
- Artifact ID: 16198399535
- Artifact name: transformer-wdc-80-small-48116085488
- Artifact size: 490,414,423 bytes
- Independently downloaded ZIP SHA-256: eca59dc85378d7676a96fc1d6d0c1c6f95e0c9dfbc461a8830b2687a02da717b
- ZIP CRC check: passed; 24 files present.

The pairwise cross-encoder checkpoint evidence is:

- Model: distilbert-base-uncased
- Resolved immutable backbone revision: 12040accade4e8a0f71eabdb258fecc2e7e948be
- Tokenizer class: DistilBertTokenizer
- model_state.pt SHA-256: a5bfa628e8dc289dfd668bd91c555307d792e901fcc653c4d46ea998dde01beb
- Tokenizer file hashes are recorded in configs/models/transformer_cross_encoder_comparison.json and rechecked by the comparison runner.
- Training seed: 42
- Epoch limit: 2; epochs completed: 2; best epoch: 2
- Batch size: 16
- Optimizer: AdamW
- Learning rate: 0.00002; weight decay: 0.01
- Early-stopping patience: 1; gradient clipping: 1.0
- Cross-encoder training duration: 1,371.14 seconds
- Best historical validation PR-AUC: 0.5211.

### Historical run label and split reconciliation

The original job was configured with the label seen, and that label is retained as historical run metadata. It is not an evaluation result for this comparison. The workflow loaded only:

- train: wdcproducts80cc20rnd000un_train_small.json.gz, SHA-256 1915a92de76ddbf63a6c4d7ff3162df98f505033a8ad12ee7072b78b083d77c6
- validation: wdcproducts80cc20rnd000un_valid_small.json.gz, SHA-256 892e8d39cc8230dce5039a4bded16be1237d5c5c37b94a37404226d349ef3df8

Those exact bytes are also the approved development partitions for unseen mode. The old training log and run summary both record test_split_loaded=false; the test partition was not loaded. Therefore the learned weights are reusable for unseen-mode evaluation because training and validation examples are identical, not because the old seen label is ignored without evidence.

The uploaded artifact contains both bi-encoder and pairwise-scorer checkpoint directories, tokenizer files, backbone configs, training configs/histories, checkpoint metadata, dataset provenance, the top-level training summary and the official archive download manifest. It does **not** contain the per-file checkpoint_manifest.json referenced by checkpoint metadata. The comparison workflow does not silently accept that missing manifest: it strictly reloads the checkpoint using the current code, creates a new SHA-256 manifest over the reused local files and provenance sidecar, then reloads a second time to verify each hash. The newly generated manifest is distinguished from the missing original manifest.

Disposition: **reuse the existing DistilBERT pairwise cross-encoder; do not retrain it**. The existing DistilBERT bi-encoder is preserved for dense retrieval and is not part of this cross-encoder backbone comparison.

## Controlled comparison protocol

The configurable TransformerModelConfig.model_checkpoint and revision select either:

- DistilBERT: distilbert-base-uncased at 12040accade4e8a0f71eabdb258fecc2e7e948be
- RoBERTa: FacebookAI/roberta-base at e2da8e2f811d1448a5b465c236feacd80ffbac7b

Both models use the same TransformerPairwiseScorer class, sequence-pair tokenizer call, masked-mean pooled sequence representation and one-logit binary classifier. RoBERTa uses the RoBERTa tokenizer's native pair-sequence special-token format. Predictive text is restricted to brand, title and description.

The primary matched seed is 42. Both models use max length 128, batch size 16, AdamW, constant learning rate 0.00002, weight decay 0.01, two-epoch limit, patience 1, gradient clipping 1.0, training-derived positive-class weighting, and validation PR-AUC checkpoint selection. The historical DistilBERT settings were inspected and matched before reuse.

Training uses train only for gradient updates and class-weight calculation. Validation is used for early stopping/checkpoint selection, temperature-scaling calibration and cost-based match/reject threshold selection. Both thresholds and calibrators are frozen before the held-out unseen test partition is opened. Test labels do not influence the model, epoch, calibration or threshold choices.

The experiment is intentionally one seed. A second seed is optional and is not represented as completed unless separately executed. Paired bootstrap intervals describe held-out pair-row sampling variability only, not training-seed variability.

## Execution and artifact locations

The workflow is .github/workflows/transformer-model-comparison.yml. It downloads the original DistilBERT Actions artifact by run ID, downloads the official 80pair archive, verifies all hashes, trains only RoBERTa's cross-encoder, evaluates both frozen models and uploads checkpoints plus machine-readable reports.

Run locally with the pinned runtime installed:

    uv run --no-sync python scripts/download_wdc.py --dataset 80pair

    uv run --no-sync python scripts/run_transformer_model_comparison.py \
      --config configs/models/transformer_cross_encoder_comparison.json \
      --archive data/raw/wdc-products/80pair.zip \
      --data-dir data/raw/wdc-products/extracted/80pair \
      --distilbert-checkpoint artifacts/reused-distilbert/artifacts/transformer/wdc_80_small/pairwise_scorer \
      --output-dir artifacts/transformer-comparison \
      --report docs/TRANSFORMER_MODEL_COMPARISON.md

The recovered report includes validation and held-out metrics, calibration, confusion matrices, selective decisions, risk-coverage curves, hard/random-negative false-positive rates, representative errors, parameter counts, checkpoint size, measured inference latency/throughput and paired bootstrap intervals. Exact per-example probabilities are retained in the workflow artifact, not Git. Both frozen match policies produced zero automatic matches on the unseen test sample; this operating-point limitation is called out separately from the ranking and calibration metrics.

Raw datasets and model weights remain outside version control. The run artifact contains both model checkpoints, file-hash manifests, provenance, test predictions and the comparison JSON. The original comparison workflow completed model training/evaluation and wrote its machine-readable result files, but its job conclusion is failure because the final Markdown step called `torch.__version()` instead of reading the attribute. The artifact was not presumed valid: the recovery workflow independently checked it before generating and committing the Markdown report. The historical workflow conclusion remains unchanged.

## Scope notes

WDC Products pairwise test matching is not the separate WDC Block retrieval benchmark. This experiment does not evaluate a DistilBERT-bi-encoder/RoBERTa-cross-encoder hybrid, and it does not select a production architecture from test metrics. The report describes the observed ranking, calibration, risk-coverage and engineering trade-offs without declaring general backbone superiority. The primary experiment uses one training seed, and paired row bootstrap intervals do not measure training-seed variability; shared offer endpoints may make row-level intervals optimistic.


## Recovered comparison artifact audit

- Experiment workflow run: 48152872502; original job conclusion: failure in report rendering.
- Uploaded artifact: 16218372871 (774,446,202 bytes).
- Exact experiment source commit: 8d8a50f08329b6eee7532ba25ebd20f076ea34a1.
- Config SHA-256: 1ee5a9b3e04f4bc72f614d466628b910a45febbcefaf69abfcb0decb1cae99c5.
- Config SHA was present in original summary: False.
- Config Git blob at source/current commit: 4bb3660dfa530c851f56b49cdd45f1731d55047e / 4bb3660dfa530c851f56b49cdd45f1731d55047e.
- Stored comparison summary SHA-256: 13d1e50af90941e8412fdf3177728a3feaaa3382250dfde6de4496a9bc2406a9.
- Pair-prediction SHA-256: 59ae85230e60a7e670f78a84181b5698d79a81b23b463dc9ed7867207c99ad27 (original summary field present: False).
- Independent checks: official archive and partition hashes; unseen split validation; exact 4,500-row pair-ID/label/flag alignment; both model weight/tokenizer/checkpoint-manifest hashes; validation-only calibrators and decision policies; paired bootstrap configuration; complete test metrics and engineering measurements.
- Recovery action: report-only. No training, model loading, calibration, threshold fitting or test scoring was rerun.


## Completed report-only recovery

- Latest recovery workflow run: 48285721601; conclusion: success.
- Compact inspection artifact: 16273938069.
- Report/evidence commit produced by the workflow: 9932fe84cb39f4261d8bd248ea4928e0d9c8b20e.
- Formatter commit for the independently tested renderer and regression test: 88ca3908f8ff2101a2d41d3649bf58a6a2f93724.
- Recovered report: docs/TRANSFORMER_MODEL_COMPARISON.md.
- Inspection narrative: docs/TRANSFORMER_ARTIFACT_INSPECTION.md.
- Machine-readable audit: docs/TRANSFORMER_ARTIFACT_INSPECTION.json.
- The latest recovery run passed Ruff lint, Ruff format, strict mypy and the complete test suite: 139 passed in 14.76 seconds.
- The original comparison summary did not contain config or pair-predictions SHA-256 fields. The config hash was reconstructed only after source-commit and current Git blob IDs matched exactly; the predictions hash was computed from the downloaded file bytes. Both omissions are disclosed rather than attributed to the original run.
- The recovery script did not load model weights, retrain either model, refit calibrators, retune thresholds or rescore the held-out test set.
