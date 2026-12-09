# Integration discrepancy report

**Snapshot:** 9 December 2026. Findings are prioritized by scientific validity, correctness and cross-branch integration risk. Each status below is based on current branch heads and recorded workflow evidence.

## P0 — WDC Products source-level partition overlap: disposition established

The official investigation inspected 27/27 pairwise configurations. Nine unseen configurations passed offer-ID, pair-ID and unordered-pair disjointness; all nine seen and all nine half-seen configurations failed due to overlap in the original archive partitions. No source-to-loader ID mismatch, member-selection error or pair-ID construction defect was identified. No source records were modified.

- [Source investigation run 48144220917](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48144220917) produced row-level and matrix artifacts, but its integrity workflow conclusion is failure because it correctly flags the 18 overlapping cells. All 27 configurations were inspected; zero were incomplete.
- [PR #7 exact-head CI run 48151317498](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48151317498) passed.
- [Seen-mode empirical attempt 48153629561](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48153629561) was rejected before model training/scoring due to four train/test offer-ID overlaps.

**Disposition:** retain the complete 27-cell integrity design, approve only the nine unseen cells for model scoring, and continue blocking the other 18. Do not filter, rewrite, regenerate or reassign the original source rows.

## P1 — PR #8 current CI green; unseen empirical evaluation remains in progress

PR #8 is open at `1ab9da356914ec751ed4cf3c34894859a5d1f46e`. Its latest commit adds only a deterministic BM25 tie/duplicate-ID regression test. Compared with the immediately preceding integration head `b7b224b56d8d411e665b9c23442b8f3fe318793f`, the PR branch is 120 commits ahead and 102 behind; merge base is `e9d243e15a922ba1fae25c403f17dbf093811482`.

[Exact-head CI run 48290050761](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48290050761) has completed Ruff lint/format, mypy and lightweight tests successfully on Python 3.11 and 3.12; FAISS-vs-NumPy parity also passed. At the audit snapshot, GitHub had not yet marked the overall run completed, so the run conclusion is left pending.

The WDC Products unseen pairwise workflow [run 48289422999](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48289422999) is still running on the immediately preceding implementation head `ea4f3732875205582aa1a5fe9ace97d2d3b84cac`. It completed official archive download, manifest resolution and train/validation-only checkpoint download; checkpoint verification and unseen-only calibration/evaluation remain in progress. The newer `1ab9da3...` commit changes only a retrieval test. No metric is verified until the empirical run completes and its artifacts/source hashes are inspected.

The fixture failures previously reported on `19c9fca...` were superseded by the green `ea4f373...` CI; they are not current blockers.

**Action:** rebase this branch onto the current integration head while preserving its newer Account 2 domain implementation. Rerun exact-head CI after rebase and review the already-running unseen-only evaluation using its recorded code head and provenance. Do not weaken the production split guard.

## P1 — PR #10 four remaining formatting failures and incomplete empirical matrix

PR #10 is open/draft at `1700a5c8d17428a1710c0e72333e7a51f8189331`. It is 104 commits ahead and 103 behind the integration head `02ed0c4d5ac9824d9767e72536a9ec6e9109cde9`; merge base is `e9d243e15a922ba1fae25c403f17dbf093811482`.

[Exact-head CI run 48290278704](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48290278704) passes Ruff lint but fails Ruff formatting in four files:
- `scripts/inspect_classical_artifact.py`
- `src/product_resolution/classical/runner.py`
- `src/product_resolution/classical/shards.py`
- `tests/test_classical_baselines.py`

Type checks and tests are skipped after the formatting failure. Two files from the earlier six-file list have been corrected; the four listed here remain.

The latest unseen empirical workflow [run 48290278406](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48290278406) failed the completeness gate. Artifact [16275589259](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48290278406/artifacts/16275589259) reports 0/9 eligible unseen variants completed, all nine missing, all 18 seen/half-seen blocked, and `test_used_for_model_selection: false`. The workflow did not produce a valid classical scorecard.

**Action:** format the four remaining files, rebase while preserving the current resumable/provenance-aware runner, rerun exact-head CI, and keep empirical results marked incomplete until the nine eligible unseen cells have complete hash-linked artifacts.

## P1 — PR #9 recovered report, integration rebase still needed

PR #9 is open at `fbccbbec7ce6a9be1259463e053579629d10001d`, 50 commits ahead and 100 behind the integration baseline, with merge base `e9d243e15a922ba1fae25c403f17dbf093811482`.

Its current exact-head CI [run 48286143432](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48286143432) passed on both Python versions. The earlier comparison [run 48152872502](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48152872502) generated model/checkpoint and comparison/prediction artifacts but failed in report generation. Report-only recovery [run 48285035760](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48285035760) recovered the report and inspected provenance; it did not train, calibrate, select thresholds or rescore test data.

**Action:** rebase and preserve the recovered report and its provenance. No additional model comparison is part of this integration task.

## P2 — PR #12 stale formatting snapshot: resolved

PR #12 has already merged at head `90faef3824159009c169e69fb15949f7bfc39313`, merge commit `3cd0351fc98627040ee987e0033c9d2d8badd761`. The latest exact-head CI [run 48286025321](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48286025321) passed Ruff lint, Ruff format, mypy and 156 tests on Python 3.11 and 3.12. The previously reported Ruff formatting failure in `tests/test_leakage.py` is no longer a blocker.

The integrated contract contains exactly brand/title/description in `OfferFeatures`, excludes price/currency/IDs/labels/source and split metadata from predictive inputs, and defaults pairwise empirical evaluation to unseen.

## P2 — WDC Block result needs derived-population qualification

The WDC Block benchmark reports results on a derived query-disjoint population after 13 overlapping left-query IDs were separated from source validation/test. At K=50, word plus character TF-IDF reached 96.95% validation and 96.58% derived held-out pair completeness; the 99.5% validation target was not met. These are not untouched official query-test figures and are candidate-generation metrics, not WDC Products pairwise/classification or final cluster metrics.

## P2 — README and evidence-ledger claims: corrected in this refresh

The ledger now records actual merged PR states and current branch heads; reports the PR #8 test-stage failure, PR #9 current green CI, PR #10 formatting failure and 0/9 empirical disposition; and separates official-source integrity, offline CI, empirical scoring and report recovery. README examples use the committed unseen manifest and explicitly qualify the existing WDC Block and Transformer evidence.

## P3 — superseded PRs

PR #1, #3 and #5 are already closed unmerged. Their unique retrieval, classical foundation and WDC Block functionality is represented by current integration and the newer PR #8/#10 implementations. PR #6 remains open because its `.github/workflows/train-transformer.yml` workflow is not present in PR #9; it is not yet safe to close as superseded.

## Integration order

PR #7 (complete) → PR #12 (complete) → PR #8 (rebase and tests) → PR #9 (rebase; CI currently green) → PR #10 (rebase, formatting and empirical completion) → PR #2 (final consolidated verification). Do not merge to `main` until the dependent integration checks and evidence review are complete.
