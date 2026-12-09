# Integration sequence and dependency report

**Shared branch:** `integration/end-to-end-v1`.  
**Pre-documentation-refresh head:** `3cd0351fc98627040ee987e0033c9d2d8badd761`, the merge commit for PR #12.  
**Final integration PR:** #2, open and draft, targeting `main`. No direct merge to `main`.

## Completed foundation

### 1. PR #7 — official WDC data foundation — complete

PR #7 is merged. Its head `b18b299d0521baa6dfc359f34ebcc07fbae9ebe1` passed exact-head CI run [48151317498](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48151317498). Its source investigation inspected all 27 configurations and established nine eligible unseen cells and 18 blocked seen/half-seen cells. The source investigation workflow reports failure because its integrity gate flags the 18 source-overlap cells; the run still completed the 27-cell inspection and uploaded the investigation evidence. Preserve all original archive records and hashes.

### 2. PR #12 — shared contracts and safeguards — complete

PR #12 is merged. Head `90faef3824159009c169e69fb15949f7bfc39313`, merge commit `3cd0351fc98627040ee987e0033c9d2d8badd761`. Exact-head CI [48286025321](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48286025321) passed on Python 3.11 and 3.12, including Ruff lint/format, mypy and 156 tests per runtime. Focused official unseen-data acceptance [48283357320](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48283357320) also passed.

The merged public model-facing schema is exactly `OfferFeatures(brand, title, description)`. Price, currency, identifiers, labels and source/split metadata remain outside predictive inputs. Pairwise empirical selection defaults to unseen and rejects seen/half-seen.

## Downstream integration sequence

### 3. PR #8 — retrieval, resolution and price intelligence — next

Current branch `account2/retrieval-resolution-hardening-v2`, head `1ab9da356914ec751ed4cf3c34894859a5d1f46e`. Its latest commit adds only a BM25 deterministic tie/duplicate-ID regression test in `tests/test_retrieval.py`. Relative to the immediately preceding integration head `b7b224b56d8d411e665b9c23442b8f3fe318793f`, the PR is 120 commits ahead and 102 behind, diverged from merge base `e9d243e15a922ba1fae25c403f17dbf093811482`.

- Rebase onto the current integration branch while preserving Account 2's newer retrieval, rule blocking, resolution, clustering and price-intelligence modules.
- Latest exact-head CI [48290050761](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48290050761) has passed lint, formatting, type checks and all lightweight tests on Python 3.11 and 3.12; FAISS parity passed. At snapshot time GitHub was still finalizing the overall workflow conclusion.
- The official WDC Products unseen pairwise evaluation [48289422999](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48289422999) is running on the previous implementation head `ea4f3732875205582aa1a5fe9ace97d2d3b84cac`. Archive download, manifest resolution and train/validation-only checkpoint download succeeded; checkpoint verification and unseen-only calibration/evaluation remain in progress. Do not report metrics until its evidence artifacts and exact source provenance are complete.
- The predecessor CI [48289422895](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48289422895) passed fully. The older fixture failures from `19c9fca...` are superseded.
- Keep WDC Block figures labelled derived query-disjoint. Do not change the production unseen guard or scientific scoring eligibility.

### 4. PR #9 — Transformer implementation and comparison — after PR #8

Current branch `integration/account-4-transformer-workflow`, head `fbccbbec7ce6a9be1259463e053579629d10001d`; 50 commits ahead and 100 behind integration, merge base `e9d243e...`.

- Rebase after the retrieval/shared interfaces are settled. Preserve the Transformer model/training modules, comparison workflow, report-recovery workflow and provenance artifacts.
- Current exact-head CI [48286143432](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48286143432) passed on Python 3.11 and 3.12.
- The original comparison workflow [48152872502](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48152872502) failed during report generation after producing existing run artifacts. Report-only recovery [48285035760](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48285035760) succeeded and inspected existing artifacts. It did not run training, calibration fitting, threshold selection or held-out test scoring.
- Require exact-head CI after rebase. Do not launch a new model experiment as part of this integration step.

### 5. PR #10 — classical baseline integration — after PR #9

Current branch `evaluation/classical-baselines-audit`, head `1700a5c8d17428a1710c0e72333e7a51f8189331`; 104 commits ahead and 103 behind integration head `02ed0c4d5ac9824d9767e72536a9ec6e9109cde9`, merge base `e9d243e...`.

- Rebase while retaining the current resumable runner, shard/provenance logic, artifact inspector, and unseen-only selector. Do not overwrite this implementation with PR #3 or older PR #12 snapshots.
- Latest exact-head CI [48290278704](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48290278704) passes Ruff lint but fails Ruff formatting in four files: `scripts/inspect_classical_artifact.py`, `src/product_resolution/classical/runner.py`, `src/product_resolution/classical/shards.py` and `tests/test_classical_baselines.py`. Type checks/tests are skipped.
- Latest empirical aggregate [48290278406](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48290278406) reports 0/9 eligible unseen variants complete, all nine missing, all 18 seen/half-seen blocked. Artifact [16275589259](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48290278406/artifacts/16275589259) is an incomplete disposition, not a scorecard. Test data was not used for model selection.
- Apply formatting without changing rules, rerun exact-head CI, and keep empirical completion marked incomplete until all nine eligible variants have complete source- and artifact-provenance.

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
