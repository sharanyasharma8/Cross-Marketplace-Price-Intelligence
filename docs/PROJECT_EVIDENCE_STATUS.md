# Project evidence and integration status

**Evidence snapshot:** 9 December 2026. This page separates implementation and offline CI, source-integrity profiling, artifact inspection and empirical benchmark completion. A passing CI run is not itself an empirical result.

## Integration target and ownership

- Shared integration branch: `integration/end-to-end-v1`, head `e9d243e15a922ba1fae25c403f17dbf093811482`.
- PR #2 is the final integration PR targeting `main`: open, draft and unmerged; head `e9d243e15a922ba1fae25c403f17dbf093811482`.
- `main` remains at `0eb1532f21bf63e092b3b8befd8193f3527fe5e1`. No direct merge to `main` or movement of the integration branch was performed in this work.
- Account 1 retains final integration and merge ownership.

## Account 1 — WDC Products data foundation (PR #7)

- PR #7: [Harden WDC data integrity and add reproducible quality reporting](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/7). Branch `integration/account1-data-quality`; head `b18b299d0521baa6dfc359f34ebcc07fbae9ebe1`; open, ready for review, unmerged.
- Exact-head CI [run 48151317498](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48151317498) passed on Python 3.11.18 and 3.12.16, including Ruff lint/format, mypy and 153 tests per runtime.
- Full official source investigation [run 48144220917](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48144220917) inspected the 20pair, 50pair and 80pair archives and profiled all 27 configurations: three corner-case levels × three development sizes × three evaluation modes.
- Nine unseen configurations passed offer-ID, pair-ID and unordered-pair disjointness. All nine seen and all nine half-seen configurations failed due to source-level overlap already present in the original archive members. Zero cells were incomplete. The investigation found no archive/member-selection, source-to-loader ID, pair-ID construction or partition-hash defect.
- No source records were deleted, filtered, regenerated, rewritten or reassigned. The 27-cell grid remains the documented source-integrity design; only its nine unseen cells are approved for empirical model scoring. The other 18 remain blocked.
- Archive URL, local size, local SHA-256 and ZIP CRC are recorded. The SHA values are local provenance checks, not publisher-authenticated checksums; no signed upstream checksum was available.
- Original focused real-data acceptance [run 48150769037](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48150769037) passed on the earlier PR #7 implementation for 80pair/small/unseen. The stricter three-field schema is independently checked by the PR #12 focused acceptance listed below.

## Shared contract and documentation foundation (PR #12)

- PR #12: [Enforce identity-only matching and reconcile benchmark evidence](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/12). Branch `maintenance/identity-and-docs-audit`; head `f190baace8bc269cf97dafd05a9ecd1ef4a33c00`; open, ready for review, unmerged; base `integration/end-to-end-v1`.
- PR #12 contains two-parent reconciliation commit `ed290d307d095cb551168fe4d64e7a081d9b0d71`, with PR #7 head `b18b299d0521baa6dfc359f34ebcc07fbae9ebe1` as its second parent. The reconciled branch preserves PR #7's enhanced archive manifest, download/CRC validation, strict loader and split provenance, partition hashes, three-split quality reports, 27-cell investigation and supporting tests.
- `OfferFeatures` contains exactly `brand`, `title` and `description`. The only feature profile is `identity`; price and currency are not representable in the predictive feature object. Offer/pair/entity IDs, labels, source data and split metadata remain outside model inputs. The source `Offer` record still retains observed price/currency and provenance for auditing and post-resolution summaries.
- Pairwise empirical selection and the profile CLI default to `unseen`; seen and half-seen WDC Products configurations remain selectable for source-integrity profiling only, not model scoring.
- `config/pairwise_manifest.json` records the verified 80pair/small/unseen members: `wdcproducts80cc20rnd000un_train_small.json.gz`, `wdcproducts80cc20rnd000un_valid_small.json.gz`, and `wdcproducts80cc20rnd100un_gs.json.gz`. README examples download the official archive first and use this manifest; unsafe seen-mode examples were removed.
- Strict-schema real-data acceptance [run 48283357320](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48283357320) passed on head `89a6e3dc518c23ca7079ea253721599b33905826`: official 80pair archive and CRC, all three unseen splits, source/partition hashes, zero offer/pair overlaps, exact three-field schema and absence of price/currency feature attributes. It checked 19,000 offer-endpoint occurrences and did not train or score a model.
- Latest exact-head PR #12 CI [run 48284987097](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48284987097) passed on `f190baace8bc269cf97dafd05a9ecd1ef4a33c00` for Python 3.11.18 and 3.12.16. Both jobs passed Ruff lint, Ruff formatting, mypy (47 source files) and 156 tests.
- Documentation added or reconciled: this evidence ledger, [integration discrepancy report](INTEGRATION_DISCREPANCY_REPORT.md), and [integration sequence](INTEGRATION_SEQUENCE.md).

## Account 2 — retrieval, entity resolution and WDC Block (PR #8)

- PR #8: [Harden retrieval, entity resolution and observed-price intelligence](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/8). Branch `account2/retrieval-resolution-hardening-v2`; current head `a48043c81cedc03b7437e8fc010b1c19dc316bc9`; open, ready for review, unmerged; base `integration/end-to-end-v1`.
- Current exact-head CI [run 48285298704](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48285298704) fails Ruff `E501` in `scripts/run_pairwise_experiment.py:214` (101 characters against the configured 100). The other three E501 findings in the previous head have been cleared. The optional FAISS-vs-NumPy exactness job passed. Format/type/tests were skipped after lint failed.
- The WDC Products unseen pairwise evaluation [run 48285289559](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48285289559) was still in progress at this snapshot. Do not report it as completed or infer metrics.
- The current retrieval helper was reviewed: model text is built from brand/title/description only, and its identity projection removes identifiers and price. Preserve this newer Account 2 implementation when rebasing to PR #12's public three-field schema; do not replace it with older snapshots.
- WDC Block earlier passing evidence [run 48159109622](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48159109622) used the derived query-disjoint population. It reported 96.95% validation and 96.58% derived held-out pair completeness at K=50; the 99.5% validation target was not met. Thirteen left-query IDs shared by source validation/test were separated into distinct derived query populations. This is not an untouched official query-test result.
- The earlier WDC Products seen-mode attempt [run 48153629561](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48153629561) was rejected by split validation because original source partitions reused offer IDs. It is a data-integrity failure, not a model-performance result.

## Account 4 — Transformer comparison (PR #9)

- PR #9: [Strengthen Transformer training, checkpoints and end-to-end evaluation](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/9). Branch `integration/account-4-transformer-workflow`; current head `b0b04d782c269514b3717bc3e6e64daa45959d79`; open, draft, unmerged; base `integration/end-to-end-v1`.
- CI [run 48285035660](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48285035660) passed on predecessor head `c93e2c3786c25a1cde5f4652d4e4478b21ecb484` for both Python versions. The subsequent report-recovery workflow committed the new report and inspection evidence as `b0b04d7`; an independent full CI run on that exact new commit was not present at this snapshot.
- The original comparison experiment [run 48152872502](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48152872502) produced the existing model/checkpoint, comparison summary and 4,500-row approved-unseen-test prediction artifact, then failed during Markdown report generation. Recovery [run 48285035760](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48285035760) succeeded in report-only mode and committed the recovered report. It performed no model training, calibration fitting, threshold selection or held-out test scoring.
- Recovered report SHA-256: `f24981ad386e0c9e3ad2320d230fb9e6c2d8d535a2e8db6db7be3b75520be3c1`. Inspection artifact [16272678687](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48285035760/artifacts/16272678687) reports verified source archive/split hashes, model-state and manifest hashes, validation-only calibration, 4,500 prediction rows aligned to the approved unseen test, and 1,000 paired bootstrap repetitions.
- Provenance nuance: the original comparison summary did not itself record the comparison-config SHA or prediction-file SHA. The recovery inspection recomputed these, verified the same configuration Git blob at the experiment source commit and recovery checkout, and checked prediction row/order/label alignment. Keep this inspection note visible when citing the recovered report.
- The older `torch.__version()` report-rendering failure and a subsequent config-hash mismatch recovery attempt are superseded by successful report recovery. Do not repeat them as current blockers. Do not call the recovery a new experiment or claim a backbone winner merely from successful report rendering.

## Account 3 — classical baselines (PR #10)

- PR #10: [Strengthen classical baselines and resumable benchmark evaluation](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/10). Branch `evaluation/classical-baselines-audit`; current head `9c6a549b154ab8d86c3ec88d2598a4fb592afec1`; open, draft, unmerged; base `integration/end-to-end-v1`.
- Latest CI [run 48284724921](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48284724921) fails Ruff `I001` import sorting in `scripts/inspect_classical_artifact.py`. Both Python versions stop at lint; type checks and tests do not run.
- The current unseen empirical baseline [run 48284724932](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48284724932) fails the aggregate completion gate. Its uploaded matrix manifest artifact [16273177499](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48284724932/artifacts/16273177499) records `status: incomplete`, `completed_variant_count: 0`, all nine unseen variants missing, and all 18 seen/half-seen variants blocked. The manifest explicitly records `test_used_for_model_selection: false`. No classical empirical scorecard or metrics are verified.
- Preserve the current resumable/provenance-aware runner and its `select_benchmark_configs()` guard, which defaults to unseen and rejects seen/half-seen empirical scoring.

## Older pull requests and branch hygiene

- PR #1 closed as superseded by PR #8, unmerged.
- PR #3 closed as superseded by PR #10, unmerged. This does not imply classical empirical benchmark completion.
- PR #5 closed as superseded by PR #8, unmerged. The WDC Block derived-population caveat and unmet 99.5% target remain.
- PR #6 remains open and draft because `.github/workflows/train-transformer.yml` is still unique relative to PR #9's current CI/comparison workflow set. Do not close until that train-only workflow is explicitly migrated or retired.

## Evidence interpretation and remaining dependencies

- WDC Products: nine unseen configurations are eligible for empirical scoring; 18 seen/half-seen configurations remain blocked. The 27-cell matrix is source-integrity profiling, not 27 valid model-performance results.
- WDC Block: results use a derived query-disjoint population, not the untouched original held-out query population; the 99.5% validation target was not reached.
- Transformer: the existing unseen comparison report is recovered and provenance-inspected; the recovery did not train or score. An independent CI run on the latest report-recovery commit is still required.
- Classical: current nine-cell unseen aggregate is incomplete (0/9 completed); no scorecard is verified.
- Offline tests establish code contracts, interfaces and deterministic fixture behavior. They do not establish official-data benchmark performance.

## Integration sequence

1. Integrate PR #7's official data foundation into `integration/end-to-end-v1`.
2. Integrate PR #12's three-field feature contract, unseen-only safeguards and reconciled PR #7 data history.
3. Rebase PR #8, preserve its newer retrieval implementation, fix its remaining E501 and rerun exact-head CI plus WDC Products/WDC Block checks.
4. Rebase PR #9, preserve recovered report provenance, run full exact-head CI on `b0b04d7` and review the recovered evidence without running a new model experiment.
5. Rebase PR #10, fix I001, retain its unseen-only resumable runner, and complete all nine unseen variants with complete provenance-backed artifacts before publishing empirical results.
6. PR #2 performs final consolidated verification. Account 1 retains final integration and merge ownership.

No model retraining, new empirical scoring, source-row modification or direct merge to `main` was performed by this integration/documentation work.