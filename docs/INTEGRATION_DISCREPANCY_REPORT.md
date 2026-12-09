# Integration discrepancy report

**Snapshot:** 9 December 2026. Findings are prioritized by scientific validity, correctness and cross-branch integration risk. Each status below is based on current branch heads and recorded workflow evidence.

## P0 — WDC Products source-level partition overlap: disposition established

The official investigation inspected 27/27 pairwise configurations. Nine unseen configurations passed offer-ID, pair-ID and unordered-pair disjointness; all nine seen and all nine half-seen configurations failed due to overlap in the original archive partitions. No source-to-loader ID mismatch, member-selection error or pair-ID construction defect was identified. No source records were modified.

- [Source investigation run 48144220917](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48144220917) produced row-level and matrix artifacts, but its integrity workflow conclusion is failure because it correctly flags the 18 overlapping cells. All 27 configurations were inspected; zero were incomplete.
- [PR #7 exact-head CI run 48151317498](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48151317498) passed.
- [Seen-mode empirical attempt 48153629561](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48153629561) was rejected before model training/scoring due to four train/test offer-ID overlaps.

**Disposition:** retain the complete 27-cell integrity design, approve only the nine unseen cells for model scoring, and continue blocking the other 18. Do not filter, rewrite, regenerate or reassign the original source rows.

## P1 — PR #8 rebased near integration; Ruff formatting still fails

PR #8 current head is `3f27a6225ebb78f0b7ada49360343a368f779f1f`. Its reconciliation commit `abd6413...` merged the shared integration line into the Account 2 branch. It is now 126 commits ahead and only 2 behind integration snapshot `326acc5...`, with merge base `c7d6f4...`.

Current exact-head push/PR CI [48293145319](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48293145319) / [48293157009](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48293157009) fails Ruff formatting in `src/product_resolution/validation.py` and `tests/test_validation.py`; Ruff lint and FAISS parity passed, while mypy/tests were skipped. Earlier five E501 errors at the preceding merge head were reduced; two files remain to format.

Two WDC Products unseen-only evaluations are in progress on predecessor code heads `abd6413...` and `d2bcfc9...` (runs [48292826420](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292826420) and [48292996003](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292996003)). No completed report from these runs is verified yet.

An earlier completed 80pair/small/unseen evaluation [48289422999](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48289422999) on `ea4f373...` had all test selective P/R/F1=0, zero auto-matches, 1,861 manual-review pairs, 2,639 rejects, 1,000 predicted clusters for 500 true entities, B-cubed F1 0.6667 and pairwise F1 0. The historical checkpoint `seen` label is qualified by matching train/validation hashes and `test_loaded_during_training=false`. This is poor performance and a single cell, not nine-cell completion.

**Action:** finish Ruff formatting on the two shared validation files; rerun CI; inspect ongoing unseen run artifacts against their exact SHA. Do not weaken source overlap validation or Account 2's newer model safeguards.

## P1 — PR #10 CI green; nine unseen classical cells running

PR #10 current head `48f98111814156afd970c16333fa89bbcba517a1` is 112 commits ahead and 108 behind integration snapshot `326acc5...`, merge base `e9d243e...`.

Exact-head CI [48292182518](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182518) passed Ruff lint/format, strict mypy and lightweight tests on Python 3.11/3.12. Current unseen-only empirical workflow [48292182515](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515) passed both static/regression checks and launched nine unseen-cell jobs. Three were running and six queued at last check; no completed metrics or aggregate report are available yet. Prior aggregate gates at 0/9 are historical and must not be misrepresented as the current run result.

Preserve current resumable runner and provenance-aware artifact validation. Rebase after PR #9. The 18 seen/half-seen cells remain excluded; only report current metrics after all nine unseen artifacts verify.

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
