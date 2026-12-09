# Project evidence and integration status

**Snapshot:** 9 December 2026. Integration branch snapshot before this refresh: `c7d6f4ff46f033da8c45122417387620d4333466`. Its exact-head push CI [48291832199](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48291832199) and PR CI [48291843881](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48291843881) both passed on Python 3.11 and 3.12. The evidence-only refresh commit `3903f0a4093b0637ead029a3772b88fa26ed3c82` was verified by exact-head push CI [48292621843](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292621843) and PR CI [48292631285](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292631285), both successful on Python 3.11 and 3.12.

This project distinguishes four kinds of evidence:
- **Implementation:** code and workflow definitions exist.
- **Offline verification:** unit/integration tests using synthetic records or lightweight local model fixtures pass.
- **Official-data integrity checks:** real archive members and split relationships are inspected.
- **Empirical benchmark results:** an official or explicitly derived population is actually scored and the complete run evidence is retained.

A passing offline test suite is not an empirical benchmark result. A report-recovery workflow is not a new model experiment.

## Shared integration state

- Shared branch: `integration/end-to-end-v1`.
- PR #12 merge commit: `3cd0351fc98627040ee987e0033c9d2d8badd761`. Its parents are PR #7 merge commit `ceb7a7d77f1dfbb65f66c96134e284808549712a` and PR #12 head `90faef3824159009c169e69fb15949f7bfc39313`.
- Integration snapshot before this refresh: `326acc5c1d978a1bec55eb3f45cac5da86b0184d`. Its exact-head push CI [48292904905](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292904905) and PR CI [48292917346](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292917346) passed on Python 3.11 and 3.12.
- PR #2 remains **open and draft**, with `integration/end-to-end-v1` as head and `main` as base. It has not been merged.
- `main` remains at `0eb1532f21bf63e092b3b8befd8193f3527fe5e1`. No direct merge to `main` has been performed.

## PR #7 — WDC Products data foundation

[PR #7](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/7) is **merged** into `integration/end-to-end-v1`.

- Branch: `integration/account1-data-quality`.
- Head: `b18b299d0521baa6dfc359f34ebcc07fbae9ebe1`.
- Merge commit: `ceb7a7d77f1dfbb65f66c96134e284808549712a`.
- Exact-head CI [run 48151317498](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48151317498) passed on Python 3.11 and 3.12, including Ruff lint/format, mypy and 153 tests per runtime.

The official source investigation [run 48144220917](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48144220917) examined all 27 pairwise configurations: three corner-case percentages (20/50/80), three development sizes (small/medium/large) and three test modes (seen/half-seen/unseen). The inspection completed 27/27 configurations, with zero incomplete configurations, zero partition-selection errors, zero source-to-loader identifier mismatches and zero pair-ID construction mismatches.

- **Nine unseen configurations passed** offer-ID, pair-ID and unordered-pair disjointness.
- **Eighteen configurations were blocked:** all nine seen and all nine half-seen cells contain source-level cross-partition overlap already present in the original archive members.
- No source records were deleted, filtered, regenerated, rewritten or reassigned.
- The investigation artifact is [16207807777](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48144220917/artifacts/16207807777).

The investigation workflow itself has a **failure conclusion** because its integrity gate reports the 18 source-overlap cells. The job log nevertheless confirms that all 27 cells were inspected and that the source-overlap classification and row-level report were uploaded. Do not present that workflow as a green run; equally, do not misrepresent the expected integrity rejection as a failed or incomplete investigation.

A separate attempted WDC Products seen-mode model workflow [run 48153629561](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48153629561) was rejected before training/scoring. The selected source partitions shared four offer IDs across train and test (`40482961`, `5700486`, `82648755`, `87668280`). This is a data-integrity failure, not a model-performance result.

**Scoring policy:** the full 27-cell grid remains the documented source-integrity design. Only its nine unseen cells are eligible for empirical model scoring. Seen and half-seen remain blocked unless authoritative corrected source data or an upstream explanation becomes available.

Archive URL, retrieval metadata, local sizes, local SHA-256 hashes and ZIP CRC evidence are recorded in the data-foundation docs. Local hashes document the inspected bytes; they are not publisher-authenticated signed checksums.

## PR #12 — shared contract and leakage safeguards

[PR #12](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/12) is **merged** into `integration/end-to-end-v1`.

- Branch: `maintenance/identity-and-docs-audit`.
- Current head at merge: `90faef3824159009c169e69fb15949f7bfc39313`.
- Merge commit: `3cd0351fc98627040ee987e0033c9d2d8badd761`.
- Exact-head CI [run 48286025321](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48286025321) passed on Python 3.11 and 3.12. Both jobs passed Ruff lint, Ruff formatting, strict mypy (47 source files) and 156 tests.
- Strict-schema official-data acceptance [run 48283357320](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48283357320) passed on the approved 80pair/small/unseen configuration. It verified the archive/CRC and split provenance, all three unseen splits, zero offer/pair overlap and the exact feature allow-list. It checked 19,000 offer-endpoint occurrences; it did not train or score a model.

The live merged contract is:
- `OfferFeatures` has exactly `brand`, `title` and `description`.
- The only supported predictive profile is `identity`.
- Price and currency are not fields on `OfferFeatures`; offer/pair/entity IDs, labels, source fields and split metadata are not model inputs.
- The source `Offer` record retains price/currency and provenance for auditing, validation and downstream observed-price aggregation.
- `BenchmarkConfig` defaults evaluation to `unseen`; pairwise empirical evaluation rejects `seen` and `half-seen`.
- `config/pairwise_manifest.json` pins official 80pair/small/unseen train, validation and test members. The README workflow uses these official names and unseen mode.

The initial Ruff formatting failure on `tests/test_leakage.py` is not a live blocker. The current PR #12 exact-head CI succeeded without relaxing the Ruff rules or changing the configured line-length limit.

## PR #8 — retrieval, resolution and price intelligence

[PR #8](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/8) remains **open** on `account2/retrieval-resolution-hardening-v2`.

- Current head at snapshot: `3f27a6225ebb78f0b7ada49360343a368f779f1f`. Its recent history includes the Account 2 merge/reconciliation commit `abd6413a05261ed4b81501dd286349f9cd4a9984`, which merged the updated integration line into the retrieval branch while preserving the account-owned domain implementation.
- Compared with integration snapshot `326acc5c1d978a1bec55eb3f45cac5da86b0184d`, the branch is 126 commits ahead and 2 behind, with merge base `c7d6f4ff46f033da8c45122417387620d4333466`. It is substantially reconciled; the remaining behind commits are the integration documentation tail after that merge point.
- Current exact-head CI push [48293145319](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48293145319) and PR [48293157009](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48293157009) failed Ruff formatting on `src/product_resolution/validation.py` and `tests/test_validation.py`. Ruff lint passed and FAISS exactness passed; type checks and tests were skipped. The immediately preceding rebase head `abd6413...` had five E501 lint errors in the same shared validation code/tests; those were reduced through style-only commits, but two files still need `ruff format`.
- WDC Products unseen-only evaluation [48292826420](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292826420) is in progress on head `abd6413...`; another current-branch evaluation [48292996003](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292996003) is in progress on head `d2bcfc9d704bd1e48244500261cbf0826d7f6b2f`. Neither has a completed verified report at this snapshot. Do not assign their eventual results to current head `3f27a6...` without checking provenance.

### Completed earlier official-data run — 80pair / small / unseen

The WDC Products pairwise run [48289422999](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48289422999) completed successfully on predecessor code head `ea4f3732875205582aa1a5fe9ace97d2d3b84cac` and uploaded artifact [16276876453](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48289422999/artifacts/16276876453). ZIP SHA-256: `3b4071696c3e58feb7d7c3e263244d6e49b30b8111e5b9c4f7d2fd4320ccb32e`; report JSON SHA-256: `c629821b1287b4de5a19f45c13b6b223458516cfd799e0733167dec442b6223e`.

- Configuration: 80pair / small / unseen; 2,500 train pairs, 2,500 validation pairs, 4,500 held-out test pairs; TransformerPairwiseScorer, identity profile, seed 42.
- Source hashes: official archive `b2044939cee5ea6f12148a2f3551508de3cb77660dfc91767c44daaf9d8a9c4a`; train `1915a92de76ddbf63a6c4d7ff3162df98f505033a8ad12ee7072b78b083d77c6`; validation `892e8d39cc8230dce5039a4bded16be1237d5c5c37b94a37404226d349ef3df8`; unseen test `258f9b408e715410f07480bf4ad39788a10d5cee1512e322091de43dafae1297`.
- Calibration/thresholds were selected on validation. Test Brier score 0.2015, log loss 0.5743, ECE 0.309.
- Test selective pairwise precision, recall and F1 were all 0. The policy made zero automatic matches, routed 1,861 pairs to manual review and rejected 2,639; decision coverage was 0.5864. Match threshold was 1.0.
- Clustering produced 1,000 predicted clusters for 500 true entities. B-cubed precision 1.0, recall 0.5, F1 0.6667; pairwise precision, recall and F1 were all 0. This is severe over-segmentation, not a successful resolution result.
- Checkpoints were reused from workflow 48116085488 / artifact 16198399535. Historical checkpoint metadata carried a `seen` training label; evidence records matching train/validation hashes, validation PR-AUC selection and `test_loaded_during_training=false`. The unseen workflow separately verified the test source before opening/scoring it.
- This is one of nine eligible unseen configurations, not full-matrix completion. Workflow success means evidence generation completed, not acceptable performance.

Do not generalize the single 80pair/small/unseen result to the other eight unseen cells. Preserve the archive/checkpoint provenance caveat and the poor measured resolution outcome.

**Rebase/CI requirement:** Account 2 has reconciled its branch history with the integration line. Finish the two-file Ruff formatting correction and rerun exact-head CI; preserve all account-owned retrieval, blocking, resolution, clustering and price-intelligence modules. Validate the two running unseen evaluations against their exact code SHAs before using their reports.

## PR #9 — Transformer training and comparison

[PR #9](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/9) remains **open** on `integration/account-4-transformer-workflow`.

- Current head: `fbccbbec7ce6a9be1259463e053579629d10001d`.
- Compared with the integration head `3cd0351fc98627040ee987e0033c9d2d8badd761`, the branch is diverged: 50 commits ahead, 100 behind, merge base `e9d243e15a922ba1fae25c403f17dbf093811482`. It requires rebase/reconciliation.
- Exact-head CI [run 48286143432](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48286143432) passed on Python 3.11 and 3.12, including lint, format, type checks and offline tests.

The original comparison run [48152872502](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48152872502) produced existing checkpoint/comparison/prediction artifacts but failed during Markdown report generation. The report-only recovery [run 48285035760](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48285035760) succeeded in inspecting those artifacts and regenerating the report. Its inspection artifact is [16272678687](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48285035760/artifacts/16272678687); the recovered report SHA-256 is `f24981ad386e0c9e3ad2320d230fb9e6c2d8d535a2e8db6db7be3b75520be3c1`.

Recovery checked source archive/split hashes, model-state and checkpoint manifests, validation-only calibration, alignment of 4,500 prediction rows with the approved unseen test, and 1,000 paired bootstrap repetitions. The recovery did **not** train a model, fit calibration, select thresholds or rescore held-out test data. The original report-generation failure and the later successful report-only recovery are both part of the evidence history. Do not describe recovery as a new model experiment or infer a winner solely from successful report rendering.

## PR #10 — classical baseline integration

[PR #10](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/10) remains **open and draft** on `evaluation/classical-baselines-audit`.

- Current head: `48f98111814156afd970c16333fa89bbcba517a1`.
- Compared with integration snapshot `326acc5c1d978a1bec55eb3f45cac5da86b0184d`, the branch is 112 commits ahead and 108 behind; merge base `e9d243e15a922ba1fae25c403f17dbf093811482`.
- Exact-head CI [run 48292182518](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182518) passed Python 3.11 and 3.12, including Ruff lint/format, strict mypy and all lightweight tests.
- Current unseen-only classical workflow [run 48292182515](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515) passed its regression/static checks on both versions and launched all nine eligible unseen-cell jobs. Three jobs were running and six queued at last observation; overall run remains queued/in progress with no aggregate or empirical metrics yet.
- Prior completed aggregates on older heads failed before full scoring and reported 0/9 unseen variants, all 18 seen/half-seen blocked and `test_used_for_model_selection: false`. These are historical results, not the current in-progress run.

Preserve the current resumable/provenance-aware runner, shard integrity, artifact inspection and unseen-only selector. Rebase after PR #9 without replacing the newer implementation. Report scores only when the active nine-cell run completes and verifies all hash-linked artifacts. The 18 seen/half-seen cells remain blocked.

## WDC Block evidence — derived-population caveat

The completed WDC Block small benchmark is separate from WDC Products pairwise matching. The cited retrieval results use a **derived query-disjoint** population: 13 left-query IDs shared by the original source validation/test were separated into derived populations. They are not measurements on the untouched official held-out query population.

At K=50, word plus character TF-IDF reported 96.95% validation pair completeness and 96.58% derived held-out pair completeness. The configured 99.5% validation target was not met. The benchmark covers four candidate generators and is a candidate-generation result, not pairwise classification or final entity-clustering performance. Read its report and audit alongside the derived-population caveat.

## Older pull requests and branch hygiene

- PR #1 is closed and unmerged; its retrieval/resolution functionality is represented in the newer Account 2 implementation and current integration.
- PR #3 is closed and unmerged; its original classical baseline foundation is represented in the newer Account 3 implementation. This does not imply completion of the empirical classical scorecard.
- PR #5 is closed and unmerged; its WDC Block runner and related functionality are represented in current integration and the newer retrieval work.
- PR #6 remains open. Its branch contains the unique `.github/workflows/train-transformer.yml` workflow, which is not present in PR #9's current workflow set. Do not close it as superseded until that workflow is explicitly migrated or intentionally retired.

## Remaining integration work

1. PR #7 and PR #12 are already integrated in the shared branch. Preserve their data provenance and three-field unseen-only contracts.
2. Rebase PR #8, resolve only the two fixture/evaluation-contract test failures, then pass exact-head CI and review WDC Block/Products evidence without weakening guards.
3. Rebase PR #9 and retain its exact-head green CI and recovered-report provenance. No new model experiment is required for this integration pass.
4. Rebase PR #10, format the six listed files, pass exact-head CI, and keep empirical completion reported as 0/9 until complete artifacts exist.
5. Review PR #6's unique training workflow and decide explicitly whether it is migrated or retained.
6. Run final consolidated verification on the resulting integration head and refresh PR #2's release description. PR #2 stays draft until the empirical and integration blockers are resolved.

No blocked WDC Products mode was scored, no empirical metric was changed, no new model experiment was run and no change was made directly to `main`.
