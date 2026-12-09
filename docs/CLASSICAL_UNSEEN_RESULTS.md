# Classical unseen benchmark results

> **Status: INCOMPLETE — no empirical performance results are released from the current run.**

This file records the execution and evidence state of the approved unseen-mode experiment. It is deliberately not a substitute for the final nine-configuration results report.

## Approved experiment

The only integrity-approved empirical scope is the nine configurations formed by:

- Corner-case levels: 20%, 50%, and 80%.
- Development sizes: small, medium, and large.
- Test entity mode: unseen only.
- Random seeds: 42, 123, and 2026.

The nine seen and nine half-seen configurations remain excluded because the independent source-quality audit found cross-partition offer/pair overlap in all 18. No rows are removed, reassigned, or regenerated to make those cells eligible.

The primary predictive inputs remain brand, title, and description. Price/currency, IDs, labels, partition metadata, source metadata, and hard-negative flags are excluded from predictive features. Model selection and thresholds are validation-only; test data are held out from fitting and selection.

## Official-data provenance

The benchmark job successfully downloaded and extracted all three pinned official pairwise archives before the model runner started:

| Archive | Bytes | SHA-256 |
|---|---:|---|
| 20pair | 20,500,888 | `7d23e706ed56d5e4ae53088251240725492a3b1e7425e3cee379c0edb1044d25` |
| 50pair | 22,112,083 | `57fca0c66bd1d7a09298dfb5df4ed6428251487517e9cfbce209aad99388359d` |
| 80pair | 21,985,075 | `b2044939cee5ea6f12148a2f3551508de3cb77660dfc91767c44daaf9d8a9c4a` |

The workflow's download step passed for all three archives. The workflow invoked the official benchmark runner with `--evaluation-modes unseen`.

## Execution record

| Item | Evidence |
|---|---|
| Empirical workflow | [Run 48143529296](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48143529296) |
| Job | Official nine-configuration unseen benchmark |
| Source commit used | `3159ca6bb7cadbbdc4f5193df861f13e44488b0a` |
| Job limit | 360 minutes |
| Outcome | Cancelled at the six-hour job limit during the nine-configuration runner step |
| Uploaded artifact | `classical-wdc-unseen-16`, artifact ID `16239210573` |
| Artifact size | 20,697,037 bytes |
| Artifact ZIP SHA-256 | `d032a7a20d68eff3b1307edba5ed26fa3a77449a60cc41e5a3a7e6196798f8d0` |
| Uploaded files | 290 files matched the workflow's report/JSON artifact paths |

The six-hour cancellation is not evidence of a model or data-integrity failure. It is also not evidence that all nine configurations completed. The runner's aggregate report and matrix manifest are written only after the selected run scope completes. The artifact upload ran after cancellation and preserved whatever matching files existed at that point.

## Completed audit of the previous artifact

The exact requested legacy artifact was inspected by the completed-run review workflow:

- Source empirical run: [48143529296](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48143529296)
- Source artifact: 16239210573 (20,697,037 bytes; ZIP SHA-256 `d032a7a20d68eff3b1307edba5ed26fa3a77449a60cc41e5a3a7e6196798f8d0`)
- Inspection workflow: [48283890962](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48283890962)
- Audit artifact: 16272398102 (2,100 bytes; ZIP SHA-256 `df2efd058e8ccd38cc09928fdf30fe9f9ae65eb91c378cc22a95c7835b47dd5c`)

The uploaded `matrix_manifest.json` was present and had `status="running"`, `expected_variant_count=9`, and three names in `completed_variants`. The audit found that three result JSONs were internally complete at the result-contract level, while six cells had no complete result JSON:

| Cell | Run signature | Archive SHA-256 | Train partition SHA-256 | Validation partition SHA-256 | Test partition SHA-256 |
|---|---|---|---|---|---|
| `20_small_unseen` | `239e60435b71cf3747be4e62a0a732067995e18c8b98dd5cfe13e8f8de717cbd` | `7d23e706ed56d5e4ae53088251240725492a3b1e7425e3cee379c0edb1044d25` | `a35844ffea515ec50e9447523f8cb41d336eaeb651a9386c31cc96c8de8821b7` | `0dc43fadc5754e18c3fbaaf34977e0b91d8cc825e664039e0f527c617df0fdfe` | `dffda1d118e43609c6f63ba843f44d431b901f79dfc4354e7f255e941a7b8dc8` |
| `20_medium_unseen` | `bdfecde49286330fb9b7f72f3a3a9a8f7791c78de1c9764c7cdb0366e14fe4a1` | `7d23e706ed56d5e4ae53088251240725492a3b1e7425e3cee379c0edb1044d25` | `0eeb6d98bf0917c867bc8cc91a03fe2346e4c611cf36557604a24516d35f6313` | `aa42500c744431439bb01f4756b5ef5067275f2c75e06c888a18ac73fef11eda` | `dffda1d118e43609c6f63ba843f44d431b901f79dfc4354e7f255e941a7b8dc8` |
| `20_large_unseen` | `2d82c8b212b75babe41da3f9f4107677ca5327f56c898a625b422ecd9fb41c46` | `7d23e706ed56d5e4ae53088251240725492a3b1e7425e3cee379c0edb1044d25` | `e97cc0d6e97db9e4541c416828b99fa548feb3578d2887dd95e79fbfb429afba` | `216f72296e1619632bad145b5924b0272a73ff358fded3c6cd7b7e54d1e2501c` | `dffda1d118e43609c6f63ba843f44d431b901f79dfc4354e7f255e941a7b8dc8` |

For these three records, the audit matched result/progress run signatures, confirmed the required seeds `42, 123, 2026`, checked the pinned archive and partition lineage, and found no result-level test-support/denominator or inline error-record contract failures. The audit nevertheless marked **all three as evidence-incomplete** because the JSON-only upload omitted each exact-rule's prediction JSONL and diagnostic PNGs, and each learned-model/seed directory's fitted `.joblib`, prediction JSONL, PR-curve PNG and confusion-matrix PNG. The legacy artifact also has no per-file SHA-256 manifest or cell-level signed output manifest.

The six cells `50_small_unseen`, `50_medium_unseen`, `50_large_unseen`, `80_small_unseen`, `80_medium_unseen`, and `80_large_unseen` did not have completed variant result JSONs in this artifact.

**Disposition: 3 result JSONs internally complete, 0 fully verifiable/reproducible cells, 6 incomplete result JSONs.** No legacy scores are admitted to the new report or used to select a baseline. Even the three internally complete result records are not reused as accepted baseline results: their required per-seed model and held-out prediction artifacts were not retained, and their hybrid TF-IDF implementation is not the separate word/character baseline protocol now required.

## Artifact inspection status

The separate [artifact-inspection workflow, run 48144473564](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48144473564), failed in its wait step before it could download or inspect the artifact. Its four-hour polling window ended before the empirical job uploaded its artifact at the six-hour limit.

The artifact ZIP has been downloaded and its GitHub artifact metadata/digest verified. The file reader available in this session cannot extract ZIP contents. The one-day local-analysis execution restriction is being respected; no alternate executor has been used to unpack or process the archive. Consequently, the following remain **unverified**:

- The count and names of completed variant result files.
- Whether any individual variant has a complete `variant_results.json` and all required prediction/metric/model artifacts.
- Per-seed metrics, summary statistics, model settings, and held-out result denominators.
- Actual false-positive/false-negative identity pairs and their suitability for human review.
- A complete nine-of-nine manifest and final Markdown comparison report.

**No precision, recall, F1, PR-AUC, ROC-AUC, FPR/FNR, ranking, model winner, or manual error interpretation is reported here.** The presence of 290 uploaded files must not be interpreted as a nine-cell completion count.

## Source-version comparison

The current PR #10 head is `9de0ef6641b13a18a18fe3d8b139f178202b73a9`; the empirical job checked out `3159ca6bb7cadbbdc4f5193df861f13e44488b0a`.

The intervening changes were limited to the safe unseen-only selection/default, expanded forbidden-field policy checks, documentation, regression coverage, and the artifact-review workflow. The configured seed list and model candidates did not change, and the model implementation files were unchanged. The run explicitly passed `--evaluation-modes unseen`, so its requested cell scope matches the current safe scope. Its older source SHA is nevertheless retained in the provenance record above.

## Remaining acceptance work

The task is not complete until all of the following have evidence:

1. Inspect the uploaded artifact and verify each completed variant against its run signature, archive/partition hashes, three seeds, and required outputs.
2. Complete the missing unseen configurations without scoring the 18 blocked cells. The single-job six-hour limit was insufficient; execution needs a resumable/sharded design or another approved way to complete within the hosted-job limit.
3. Selectively port the three unique improvements reviewed in PR #11: separate word-only and character-only TF-IDF Logistic Regression baselines; per-seed fit and inference timing including milliseconds per pair/throughput; and bounded representative FP/FN exports for each learned model and exact rule.
4. Add tests for those additions and verify Ruff, formatting, strict mypy, and the relevant classical regression suite on the exact PR head.
5. Re-run the approved nine-cell experiment on the resulting implementation, inspect the complete artifact and actual review pairs, and replace this status report with the measured nine-cell report.
6. Keep PR #10 in draft until the empirical and implementation acceptance evidence above is complete.

The three PR #11 improvements are not yet claimed as implemented in PR #10. Its additional structured-feature Logistic Regression estimator, price-aware ablation, and blocked 27-cell scoring are out of scope and are not to be ported.
