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

Current branch `account2/retrieval-resolution-hardening-v2`, head `1ebfc0e3ab06e4cf641b5536f012b3407aa5eb16`; 122 commits ahead and 104 behind integration head `f9d9fb50644fee661f06d02193b696ca30328241`, merge base `e9d243e15a922ba1fae25c403f17dbf093811482`.

- Latest exact-head CI [48290985477](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48290985477) passed on Python 3.11/3.12, including Ruff lint/format, mypy, tests and FAISS parity.
- Latest code adds explicit unseen-only Transformer training guards. Preserve these checks during rebase.
- Official WDC Products run [48289422999](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48289422999) completed on predecessor head `ea4f373...`, one 80pair/small/unseen configuration. It verified the archive, split hashes and reused train/validation-only checkpoints before opening the unseen test. Artifact [16276876453](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48289422999/artifacts/16276876453) preserves the report. Results are poor: test selective pairwise P/R/F1=0, 0 automatic matches, 1,861 review, 2,639 rejects, 1,000 predicted clusters for 500 true entities, B-cubed F1 0.6667, pairwise F1 0. The report's checkpoint source had historical training label `seen`, but its manifest records the same train/validation hashes and `test_loaded_during_training=false`; keep this caveat with the evidence.
- The run is not all nine unseen configurations. Keep all claims limited to this cell and preserve exact report/archive/checkpoint hashes.
- Rebase and rerun exact-head CI without weakening the unseen guard. WDC Block results remain derived query-disjoint.

### 4. PR #9 — Transformer implementation and comparison — after PR #8

Current branch `integration/account-4-transformer-workflow`, head `fbccbbec7ce6a9be1259463e053579629d10001d`; 50 commits ahead and 100 behind integration, merge base `e9d243e...`.

- Rebase after the retrieval/shared interfaces are settled. Preserve the Transformer model/training modules, comparison workflow, report-recovery workflow and provenance artifacts.
- Current exact-head CI [48286143432](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48286143432) passed on Python 3.11 and 3.12.
- The original comparison workflow [48152872502](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48152872502) failed during report generation after producing existing run artifacts. Report-only recovery [48285035760](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48285035760) succeeded and inspected existing artifacts. It did not run training, calibration fitting, threshold selection or held-out test scoring.
- Require exact-head CI after rebase. Do not launch a new model experiment as part of this integration step.

### 5. PR #10 — classical baseline integration — after PR #9

Current branch `evaluation/classical-baselines-audit`, head `079c532c4c39211a09751bf95a11587a236320ca`; 108 commits ahead and 104 behind integration head `f9d9fb50644fee661f06d02193b696ca30328241`, merge base `e9d243e...`.

- Keep the current resumable runner, shard/provenance logic, artifact inspector and unseen-only selector. Do not restore older snapshots from PR #3/#12.
- Current exact-head CI [48291314169](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48291314169) and empirical aggregate [48291314423](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48291314423) are in progress.
- The immediately preceding head `b93c469...` failed strict mypy; seven diagnostics were reported across `evaluation.py`, `runner.py` and `shards.py`. The latest commit revises the review-error return typing; verify current CI rather than assuming resolution.
- The latest completed empirical aggregate on predecessor `84f5104...` [48290867390](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48290867390) remained at 0/9 eligible unseen variants; artifact [16277181218](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48290867390/artifacts/16277181218). The current run must be inspected on completion. No classical scorecard is currently verified.
- Rebase after the type and formatting checks are green. Keep the empirical matrix incomplete until all nine unseen variants have complete hash-linked artifacts; the 18 seen/half-seen cells remain blocked.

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
