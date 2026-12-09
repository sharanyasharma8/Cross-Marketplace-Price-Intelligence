# Integration discrepancy report

**Snapshot:** 9 December 2026. Findings are ordered by scientific validity, regression risk and evidence completeness.

## P0 — WDC Products source partition overlap — disposition established

The completed official-data investigation profiled all 27 pairwise configurations. Nine unseen configurations passed offer-ID, pair-ID and unordered-pair disjointness; nine seen and nine half-seen configurations failed due to reuse already present in the original source archive members. No loader/member-selection or local pair-ID projection defect was identified. No rows were modified.

**Required disposition:** Only the nine unseen cells may be used for empirical scoring. Keep the other 18 blocked. The full 27-cell matrix remains useful for documenting source integrity and must not be presented as a valid 27-cell performance matrix.

Evidence: [PR #7 source investigation run 48144220917](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48144220917) and [PR #7 exact-head CI 48151317498](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48151317498).

## P1 — PR #12 contract and data-foundation reconciliation — resolved

PR #12 now contains PR #7's data-foundation history as the second parent of reconciliation commit `ed290d307d095cb551168fe4d64e7a081d9b0d71`. The enhanced archive manifest, CRC and partition provenance, strict split validation, full quality reports, 27-cell investigation and tests are retained. The public `OfferFeatures` type is exactly brand/title/description, and the only feature profile is identity. Price/currency, IDs, labels and metadata remain outside model inputs.

PR #12 head `f190baace8bc269cf97dafd05a9ecd1ef4a33c00` passed exact-head CI [run 48284987097](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48284987097) on Python 3.11/3.12 with Ruff lint/format, mypy and 156 tests per runtime. The strict-schema real-data focused acceptance [run 48283357320](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48283357320) passed on the approved 80pair/small/unseen configuration.

## P1 — PR #8 remaining Ruff line-length defect

Current PR #8 head `a48043c81cedc03b7437e8fc010b1c19dc316bc9` has CI failure [run 48285298704](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48285298704): one remaining E501 at `scripts/run_pairwise_experiment.py:214` (101 characters vs. 100). The previous three line-length findings have been fixed. The optional FAISS exactness test passed. The current WDC Products pairwise workflow [run 48285289559](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48285289559) was in progress at snapshot time.

**Action:** Fix only the overlong expression, keep the configured line limit/rules, and rerun both Python CI jobs on the new exact head. Preserve the current Account 2 retrieval implementation and reapply the three-field schema contract without reverting it.

## P1 — PR #9 report-generation failure recovered; latest-head CI remains

The original Transformer comparison run `48152872502` wrote its model/checkpoint evidence, comparison summary and held-out prediction JSON, then failed while rendering Markdown due to `torch.__version()` being called as a function. Report recovery [run 48285035760](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48285035760) succeeded in report-only mode, verified the stored artifacts and committed a recovered comparison report. The recovery made no training, calibration fitting, threshold selection or held-out test scoring.

The inspection verifies source archive/partition hashes, model state and checkpoint manifests, validation-only calibration, prediction alignment for 4,500 unseen rows, and paired bootstrap metadata. The original summary lacked explicit config and prediction SHA fields; recovery recomputed them and verified the configuration Git blob matches the experiment source commit. Recovered report SHA-256 is `f24981ad386e0c9e3ad2320d230fb9e6c2d8d535a2e8db6db7be3b75520be3c1`.

**Action:** Current PR #9 head is `b0b04d782c269514b3717bc3e6e64daa45959d79`; exact-head CI after the report-recovery commit is still required. Do not repeat the superseded config mismatch as a live blocker, and do not describe report recovery as a new experiment.

## P1 — PR #10 classical lint and incomplete nine-cell evidence

Current PR #10 head `9c6a549b154ab8d86c3ec88d2598a4fb592afec1` fails Ruff I001 import sorting in `scripts/inspect_classical_artifact.py` in [CI run 48284724921](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48284724921). Type-check and regression test steps are skipped after lint failure.

Current empirical baseline [run 48284724932](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48284724932) failed aggregation. Its manifest artifact records 0/9 unseen variants completed, all nine unseen variants missing, all 18 seen/half-seen variants blocked, and `test_used_for_model_selection: false`. There is no valid classical scorecard.

**Action:** Correct import ordering without changing rules, rerun exact-head CI, preserve the current resumable runner and unseen-only selector, and do not report empirical metrics until all nine unseen cells have complete seed/model/prediction/report evidence with matching run provenance.

## P2 — WDC Block query-disjoint caveat

The earlier PR #8 WDC Block result was evaluated on a deterministic derived query-disjoint population after resolving 13 overlapping left-query IDs between source validation and test. Word + character TF-IDF reached 96.95% validation and 96.58% derived held-out pair completeness at K=50; the 99.5% target was not achieved. Do not describe the derived test as untouched official test.

## P2 — README and evidence-ledger drift — corrected on PR #12

The root README now uses a committed official 80pair/small/unseen manifest and downloads the archive before running the example. No seen-mode empirical command or seen-test filename is presented. `PROJECT_EVIDENCE_STATUS.md` distinguishes the 27-cell integrity design from nine eligible score cells, CI from empirical runs, and recovered Transformer evidence from new training.

## P2 — older PRs — disposition

- PR #1 closed as superseded by PR #8, unmerged.
- PR #3 closed as superseded by PR #10, unmerged; classical empirical completion remains separate.
- PR #5 closed as superseded by PR #8, unmerged; WDC Block caveat and unmet target remain.
- PR #6 remains open/draft because its standalone `train-transformer.yml` workflow is not represented by PR #9's current workflow set.

## Integration sequence

PR #7 data foundation → PR #12 shared contract/reconciliation → PR #8 retrieval rebase and checks → PR #9 exact-head verification/recovered report review → PR #10 lint repair and complete unseen matrix → PR #2 final integration verification. Account 1 retains ownership of the final integration decision and merge.