# Integration sequence and dependency report

**Shared branch:** `integration/end-to-end-v1`.  
**Foundation merge commit:** `3cd0351fc98627040ee987e0033c9d2d8badd761` (PR #12). **Current integration snapshot before this evidence refresh:** `326acc5c1d978a1bec55eb3f45cac5da86b0184d`; exact-head push and PR CI [48292904905](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292904905) and [48292917346](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292917346) passed.  
**Final integration PR:** #2, open and draft, targeting `main`. No direct merge to `main`.

## Completed foundation

### 1. PR #7 — official WDC data foundation — complete

PR #7 is merged. Its head `b18b299d0521baa6dfc359f34ebcc07fbae9ebe1` passed exact-head CI run [48151317498](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48151317498). Its source investigation inspected all 27 configurations and established nine eligible unseen cells and 18 blocked seen/half-seen cells. The source investigation workflow reports failure because its integrity gate flags the 18 source-overlap cells; the run still completed the 27-cell inspection and uploaded the investigation evidence. Preserve all original archive records and hashes.

### 2. PR #12 — shared contracts and safeguards — complete

PR #12 is merged. Head `90faef3824159009c169e69fb15949f7bfc39313`, merge commit `3cd0351fc98627040ee987e0033c9d2d8badd761`. Exact-head CI [48286025321](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48286025321) passed on Python 3.11 and 3.12, including Ruff lint/format, mypy and 156 tests per runtime. Focused official unseen-data acceptance [48283357320](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48283357320) also passed.

The merged public model-facing schema is exactly `OfferFeatures(brand, title, description)`. Price, currency, identifiers, labels and source/split metadata remain outside predictive inputs. Pairwise empirical selection defaults to unseen and rejects seen/half-seen.

## Downstream integration sequence

### 3. PR #8 — retrieval, resolution and price intelligence — next

Current branch `account2/retrieval-resolution-hardening-v2`, head `3f27a6225ebb78f0b7ada49360343a368f779f1f`. The Account 2 reconciliation merge `abd6413...` merged the updated integration line. Compared with integration snapshot `326acc5...`, the PR is 126 commits ahead and 2 behind, merge base `c7d6f4...`.

- Current exact-head CI [48293145319](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48293145319) and PR CI [48293157009](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48293157009) fail Ruff formatting in `src/product_resolution/validation.py` and `tests/test_validation.py`. Ruff lint and FAISS parity passed; mypy/tests were skipped. Format those two files, then rerun exact-head CI.
- WDC Products unseen-only workflows [48292826420](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292826420) and [48292996003](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292996003) are running on predecessor code SHAs `abd6413...` and `d2bcfc9...`. No final reports have been verified yet.
- Earlier one-cell unseen evaluation [48289422999](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48289422999) on `ea4f373...` was poor: test selective pairwise P/R/F1=0, zero automatic matches, 1,861 review, 2,639 rejects, 1,000 predicted clusters/500 true entities, B-cubed F1 .6667 and pairwise F1 0. The reused checkpoint's historical `seen` label is accompanied by matching train/validation hashes and `test_loaded_during_training=false`. Do not overstate this as successful resolution or nine-cell completion.
- Finish format-only changes and validate exact-head CI. Preserve Account 2's newer domain implementation and unseen training guard; do not weaken integrity checks.

### 4. PR #9 — Transformer implementation and comparison — after PR #8

Current branch `integration/account-4-transformer-workflow`, head `fbccbbec7ce6a9be1259463e053579629d10001d`; 50 commits ahead and 100 behind integration, merge base `e9d243e...`.

- Rebase after the retrieval/shared interfaces are settled. Preserve the Transformer model/training modules, comparison workflow, report-recovery workflow and provenance artifacts.
- Current exact-head CI [48286143432](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48286143432) passed on Python 3.11 and 3.12.
- The original comparison workflow [48152872502](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48152872502) failed during report generation after producing existing run artifacts. Report-only recovery [48285035760](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48285035760) succeeded and inspected existing artifacts. It did not run training, calibration fitting, threshold selection or held-out test scoring.
- Require exact-head CI after rebase. Do not launch a new model experiment as part of this integration step.

### 5. PR #10 — classical baseline integration — after PR #9

Current branch `evaluation/classical-baselines-audit`, head `48f98111814156afd970c16333fa89bbcba517a1`; 112 commits ahead and 108 behind integration snapshot `326acc5...`, merge base `e9d243e...`.

- Exact-head CI [48292182518](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182518) passed Ruff, strict mypy and tests on Python 3.11/3.12.
- Current empirical workflow [48292182515](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515) passed static/regression jobs and launched all nine unseen cells. Three were running and six queued at last snapshot; no final aggregate or verified metrics yet.
- Preserve resumable runners, sharding and signed artifacts. Rebase after PR #9; keep all 18 seen/half-seen variants blocked. Only publish a scorecard after all nine unseen artifacts verify.

### 6. PR #2 — final consolidated verification

PR #2 is open and draft, with `integration/end-to-end-v1` targeting `main`. Before marking release-ready:
1. Integrate the rebased PR #8, #9 and #10 changes in the sequence above.
2. Run exact-head CI after each rebase and final integrated verification on the resulting branch tip.
3. Confirm unseen-only safeguards and source provenance remain intact.
4. Review WDC Block derived-population limitations, Transformer report-recovery provenance and the classical 0/9 status.
5. Refresh the final evidence ledger and PR #2 description from the measured state.

Keep PR #2 draft until blockers are resolved and final evidence supports readiness. No merge to `main` is authorized by this sequence.

## Older PR disposition and branch hygiene

- PR #1: closed unmerged; retrieval/resolution functionality is represented by the newer Account 2 implementation.
- PR #3: closed unmerged; classical foundation is represented by PR #10, but empirical classical completion remains outstanding.
- PR #5: closed unmerged; WDC Block runner/functionality is represented in current integration and PR #8.
- PR #6: remains open because `.github/workflows/train-transformer.yml` is unique to its branch and is not present in PR #9. Migrate or explicitly retire that workflow before closing PR #6 as superseded.

## Evidence rules

- Green offline tests establish interfaces and fixture behaviour; they do not establish official benchmark performance.
- The WDC Products 27-cell matrix is source-integrity profiling, not a 27-cell performance matrix. Only nine unseen cells are eligible for scoring.
- WDC Block figures are from a derived query-disjoint population, not the untouched official query-test population.
- Report-only Transformer recovery is not training or test scoring.
- No empirical metric may be changed or inferred from a failed/incomplete workflow.
