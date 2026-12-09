# Transformer comparison artifact inspection

**Disposition:** verified for report-only recovery; no model training or held-out test scoring was rerun.

## Artifact and workflow

- Experiment workflow run: 48152872502 (the run's final job conclusion was failure during report rendering).
- Uploaded artifact ID: 16218372871.
- GitHub-reported artifact size: 774,446,202 bytes.
- Experiment source commit recorded in comparison_summary.json: 8d8a50f08329b6eee7532ba25ebd20f076ea34a1.
- Comparison summary SHA-256: 13d1e50af90941e8412fdf3177728a3feaaa3382250dfde6de4496a9bc2406a9.
- Comparison configuration SHA-256: 1ee5a9b3e04f4bc72f614d466628b910a45febbcefaf69abfcb0decb1cae99c5.
- Config SHA-256 present in original summary: False.
- Config Git blob at experiment source commit: 4bb3660dfa530c851f56b49cdd45f1731d55047e.
- Config Git blob at recovery checkout: 4bb3660dfa530c851f56b49cdd45f1731d55047e.
- Pair-prediction SHA-256 present in original summary: False.
- The model-training and test-evaluation script wrote comparison_summary.json and test_pair_predictions.json before entering the report-rendering block. The original exception was caused by calling torch.__version as a function.

## Dataset and population verification

- Official archive SHA-256: b2044939cee5ea6f12148a2f3551508de3cb77660dfc91767c44daaf9d8a9c4a.
- Archive size: 21,985,075 bytes; ZIP CRC: passed.
- Train/validation/test hashes: 1915a92de76ddbf63a6c4d7ff3162df98f505033a8ad12ee7072b78b083d77c6 / 892e8d39cc8230dce5039a4bded16be1237d5c5c37b94a37404226d349ef3df8 / 258f9b408e715410f07480bf4ad39788a10d5cee1512e322091de43dafae1297.
- Rows: 2,500 train, 2,500 validation, 4,500 unseen test.
- Test labels: 500 positive, 4,000 negative.
- The canonical split validator passed for train, validation and unseen test.

## Held-out prediction verification

- Prediction rows: 4,500; unique pair IDs: 4,500.
- Pair IDs and row order exactly match the approved unseen test file: True.
- Labels and hard-negative flags match the source test file: True.
- Both model probabilities are present, finite and in [0, 1]: True.
- Prediction file SHA-256: 59ae85230e60a7e670f78a84181b5698d79a81b23b463dc9ed7867207c99ad27.

## Checkpoint and calibration verification

### distilbert

- Model-state SHA-256: a5bfa628e8dc289dfd668bd91c555307d792e901fcc653c4d46ea998dde01beb.
- Checkpoint-manifest SHA-256: 2873e30a85e73e3b68c88b39ef18dacba3e4f3e5ec5c143da05d0bedb6738dcd.
- Tokenizer class: DistilBertTokenizer; tokenizer files verified: 4.
- Manifest file hashes verified: 14.
- Calibration: temperature_scaling; validation-only; validation rows: 2,500.
- Test rows covered by confusion matrix and risk-coverage evidence: 4,500.
- Strict local checkpoint reload recorded: True.

### roberta

- Model-state SHA-256: cf61ae926493592dbed183f894e3900b1a2ebef8d3fa23bf1939b38b0bcb6bfe.
- Checkpoint-manifest SHA-256: d50c8e2661bc71e84d9c5bad1c06976d821ff64db05ec863c401836d8e207b5c.
- Tokenizer class: RobertaTokenizerFast; tokenizer files verified: 5.
- Manifest file hashes verified: 14.
- Calibration: temperature_scaling; validation-only; validation rows: 2,500.
- Test rows covered by confusion matrix and risk-coverage evidence: 4,500.
- Strict local checkpoint reload recorded: True.

## Failure classification and recovery boundary

- The original comparison run is still recorded as a failed Actions run. This audit does not rewrite its workflow conclusion.
- The failure occurred during Markdown report generation after summary and pair-prediction JSON writes; the artifact contents were then inspected rather than assumed valid.
- The recovery path verifies data provenance, test-pair alignment, validation-only calibration and threshold sidecars, checkpoint manifests, model weights, tokenizer hashes and stored metric consistency. It renders Markdown from the verified summary.
- No model training, model loading, calibration fitting, threshold selection or held-out test scoring is performed by the recovery script.
