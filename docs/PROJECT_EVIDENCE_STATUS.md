# Project evidence and integration status

**Snapshot:** 9 December 2026. This ledger records the repository state at the integration audit and the documentation refresh that follows it. Commit references and workflow links identify the evidence being described.

This project distinguishes four kinds of evidence:
- **Implementation:** code and workflow definitions exist.
- **Offline verification:** unit/integration tests using synthetic records or lightweight local model fixtures pass.
- **Official-data integrity checks:** real archive members and split relationships are inspected.
- **Empirical benchmark results:** an official or explicitly derived population is actually scored and the complete run evidence is retained.

A passing offline test suite is not an empirical benchmark result. A report-recovery workflow is not a new model experiment.

## Shared integration state

- Shared branch: `integration/end-to-end-v1`.
- The pre-documentation-refresh integration head was `3cd0351fc98627040ee987e0033c9d2d8badd761`, the PR #12 merge commit.
- That merge commit has two parents: PR #7 merge commit `ceb7a7d77f1dfbb65f66c96134e284808549712a` and PR #12 head `90faef3824159009c169e69fb15949f7bfc39313`. This preserves both data-foundation and shared-contract history.
- PR #2 remains **open and draft**, with `integration/end-to-end-v1` as head and `main` as base. It has not been merged.
- At this audit, `main` remained at `0eb1532f21bf63e092b3b8befd8193f3527fe5e1`. No direct merge to `main` was performed.
- PR #2's latest pre-refresh integration CI was [run 48286866003](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48286866003), successful on Python 3.11 and 3.12. The post-PR #12 focused unseen-data acceptance [run 48286855975](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48286855975) also succeeded on the integration branch. The documentation-only refresh is a subsequent commit and must be judged by its own exact-head CI.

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

[PR #8](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/8) remains **open** and ready for rebase review on `account2/retrieval-resolution-hardening-v2`.

- Current head: `1ab9da356914ec751ed4cf3c34894859a5d1f46e`.
- The latest commit adds a deterministic BM25 tie-breaking and conflicting duplicate-ID regression in `tests/test_retrieval.py`; it does not alter the model/evaluation implementation.
- Compared with the immediately preceding integration head `b7b224b56d8d411e665b9c23442b8f3fe318793f`, the branch is diverged: 120 commits ahead, 102 behind, merge base `e9d243e15a922ba1fae25c403f17dbf093811482`. It still requires rebase/reconciliation before integration.
- Latest exact-head CI [run 48290050761](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48290050761) has passed Ruff lint/format, mypy and lightweight tests on both Python 3.11 and 3.12; the FAISS-vs-NumPy exactness job also passed. At the time of this snapshot GitHub was still completing the overall run/cleanup, so this record does not promote its run conclusion beyond the reported job results.
- Exact-head CI on the immediately preceding implementation head `ea4f3732875205582aa1a5fe9ace97d2d3b84cac` [run 48289422895](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48289422895) completed successfully on Python 3.11 and 3.12.
- The official WDC Products pairwise evaluation [run 48289422999](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48289422999) is **in progress on the predecessor head `ea4f373...`**, not on the current PR head. The archive was downloaded, the split manifest generated and the train/validation-only Transformer checkpoints downloaded. Checkpoint verification and unseen-only calibration/evaluation are still running; no metric is yet verified. The later `1ab9da3...` change is confined to a retrieval regression test, but any empirical claim must still cite the exact run head and its artifact provenance.

The earlier fixture failures from the superseded `19c9fca61aec03877b39fddebe862c7eec063ab5` head are no longer current.

**Rebase requirement:** preserve Account 2's newer retrieval, blocking, resolution, clustering and price-intelligence implementations. Rebase onto the current integration branch, then rerun exact-head CI. Review the in-progress unseen-only evaluation and its source/checkpoint hashes before making any empirical claim. Do not weaken the production unseen guard or replace the derived-query-disjoint interpretation of WDC Block results.

## PR #9 — Transformer training and comparison

[PR #9](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/9) remains **open** on `integration/account-4-transformer-workflow`.

- Current head: `fbccbbec7ce6a9be1259463e053579629d10001d`.
- Compared with the integration head `3cd0351fc98627040ee987e0033c9d2d8badd761`, the branch is diverged: 50 commits ahead, 100 behind, merge base `e9d243e15a922ba1fae25c403f17dbf093811482`. It requires rebase/reconciliation.
- Exact-head CI [run 48286143432](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48286143432) passed on Python 3.11 and 3.12, including lint, format, type checks and offline tests.

The original comparison run [48152872502](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48152872502) produced existing checkpoint/comparison/prediction artifacts but failed during Markdown report generation. The report-only recovery [run 48285035760](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48285035760) succeeded in inspecting those artifacts and regenerating the report. Its inspection artifact is [16272678687](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48285035760/artifacts/16272678687); the recovered report SHA-256 is `f24981ad386e0c9e3ad2320d230fb9e6c2d8d535a2e8db6db7be3b75520be3c1`.

Recovery checked source archive/split hashes, model-state and checkpoint manifests, validation-only calibration, alignment of 4,500 prediction rows with the approved unseen test, and 1,000 paired bootstrap repetitions. The recovery did **not** train a model, fit calibration, select thresholds or rescore held-out test data. The original report-generation failure and the later successful report-only recovery are both part of the evidence history. Do not describe recovery as a new model experiment or infer a winner solely from successful report rendering.

## PR #10 — classical baseline integration

[PR #10](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/10) remains **open and draft** on `evaluation/classical-baselines-audit`.

- Current head: `1700a5c8d17428a1710c0e72333e7a51f8189331`.
- Compared with the integration head `02ed0c4d5ac9824d9767e72536a9ec6e9109cde9`, the branch is diverged: 104 commits ahead, 103 behind, merge base `e9d243e15a922ba1fae25c403f17dbf093811482`. It requires rebase/reconciliation.
- Exact-head CI [run 48290278704](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48290278704) passes Ruff lint but fails Ruff formatting in four files: `scripts/inspect_classical_artifact.py`, `src/product_resolution/classical/runner.py`, `src/product_resolution/classical/shards.py` and `tests/test_classical_baselines.py`. Type checks and tests are skipped after the formatting failure. The preceding commit's formatting changes removed two files from the earlier six-file list.
- Current empirical workflow [run 48290278406](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48290278406) failed its completeness gate. Its aggregate artifact [16275589259](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48290278406/artifacts/16275589259) records 0/9 eligible unseen variants complete, all nine unseen variants missing, all 18 seen/half-seen variants blocked, and `test_used_for_model_selection: false`. No empirical classical scorecard is available.

Retain the current resumable/provenance-aware runner, artifact inspection and unseen-only selector. Format the four remaining files, rebase without replacing the current domain implementation, then rerun exact-head CI. Do not report classical performance until all nine eligible unseen variants have complete provenance-backed artifacts.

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
