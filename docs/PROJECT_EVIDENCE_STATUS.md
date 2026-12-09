# Project evidence and integration status

**Snapshot:** 9 December 2026. The reviewed integration baseline was commit 626c936d837cea4ef05d191d9cbce31b4f8baeea. The follow-up README, evidence, manifest and workflow refresh is commit e759addeeb7a698c3764d2fe6932dd191b11f235; exact-head CI [run 48296981536](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48296981536) passed on Python 3.11 and 3.12, including Ruff lint/format, strict mypy, lightweight tests and FAISS exactness. Earlier integration-head CI [run 48295418450](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48295418450) also passed. The WDC Products unseen evaluation [run 48295418480](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48295418480) remains in progress on the earlier integration head 626c936...; archive download, manifest resolution and checkpoint download passed, while unseen evaluation and report upload remain in progress.

This project distinguishes four kinds of evidence:
- **Implementation:** code and workflow definitions exist.
- **Offline verification:** unit/integration tests using synthetic records or lightweight local fixtures pass.
- **Official-data integrity checks:** real archive members and split relationships are inspected.
- **Empirical benchmark results:** an official or explicitly derived population is scored and complete run evidence is retained.

A passing offline test suite is not an empirical benchmark result. A report-recovery workflow is not a new model experiment. A successful workflow status means that the job completed, not that model performance was acceptable.

## Shared integration state

- Shared branch: integration/end-to-end-v1.
- Reviewed branch head: 626c936d837cea4ef05d191d9cbce31b4f8baeea, the PR #9 merge commit.
- PR #2 is **open and draft**, with integration/end-to-end-v1 as head and main as base. It has not been merged.
- Main remains at 0eb1532f21bf63e092b3b8befd8193f3527fe5e1. No direct merge to main has been performed.
- PR #7, #12, #8 and #9 are merged into the shared integration branch. PR #6 is closed unmerged as superseded after its unique manual training workflow was migrated. PR #10 remains open/draft and is the remaining owned downstream integration.
- The branch CI above is green. The WDC Products evaluation on the same head is still in progress and is not yet an empirical result.

## PR #7: WDC Products data foundation

[PR #7](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/7) is merged.

- Branch: integration/account1-data-quality.
- Head at merge: b18b299d0521baa6dfc359f34ebcc07fbae9ebe1.
- Merge commit: ceb7a7d77f1dfbb65f66c96134e284808549712a.
- Exact-head CI [run 48151317498](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48151317498) passed.

The official source investigation [run 48144220917](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48144220917) inspected all 27 pairwise configurations: three corner-case percentages (20/50/80), three development sizes (small/medium/large) and three evaluation modes (seen/half-seen/unseen). All 27 were inspected with no incomplete configurations, no partition-selection errors, no source-to-loader identifier mismatch and no pair-ID construction mismatch.

- **Nine unseen configurations passed** offer-ID, pair-ID and unordered-pair disjointness.
- **Eighteen configurations are blocked:** all nine seen and all nine half-seen cells contain source-level cross-partition overlap already present in the official archive members.
- No source records were deleted, filtered, regenerated, rewritten or reassigned.
- Investigation artifact: [16207807777](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48144220917/artifacts/16207807777).

The investigation workflow itself has a failure conclusion because its integrity gate correctly reports the 18 source-overlap cells. The investigation still completed all 27 cells and uploaded row-level evidence. Do not describe the workflow as green, but do not misrepresent its expected integrity rejection as an incomplete investigation.

A separate seen-mode WDC Products attempt [run 48153629561](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48153629561) was rejected before training/scoring because train and test shared four offer IDs: 40482961, 5700486, 82648755 and 87668280. This is a data-integrity rejection, not a model-performance result.

The complete 27-cell grid remains the documented source-integrity design. Only the nine unseen cells are eligible for empirical scoring. The original source records remain unchanged.

## PR #12: shared schema and leakage safeguards

[PR #12](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/12) is merged.

- Branch: maintenance/identity-and-docs-audit.
- Head at merge: 90faef3824159009c169e69fb15949f7bfc39313.
- Merge commit: 3cd0351fc98627040ee987e0033c9d2d8badd761.
- Exact-head CI [run 48286025321](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48286025321) passed on Python 3.11 and 3.12, including Ruff lint/format, strict mypy and 156 tests per runtime.
- Strict official-data acceptance [run 48283357320](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48283357320) passed for 80pair/small/unseen. It verified archive/CRC and split provenance, unseen splits, zero offer/pair overlap and the feature allow-list; it checked 19,000 offer-endpoint occurrences and did not train or score a model.

The current contract was rechecked in the merged tree:
- OfferFeatures has exactly brand, title and description.
- Only the identity predictive feature profile is supported.
- Price/currency remain on source Offer for audit and observed-price analysis, not on OfferFeatures.
- IDs, entity IDs, labels, source fields and split metadata are outside the predictive representation.
- canonicalize.serialize_features, classical structured features and retrieval identity features use the same three-field allow-list.
- WDC Products pairwise evaluation defaults to unseen and rejects seen/half-seen evaluation.

The original Ruff formatting issue in tests/test_leakage.py is resolved. The live PR #12 exact-head CI passed; its old failed formatting snapshot is not a current blocker.

The checked-in config/pairwise_manifest.json was also hardened in this refresh to carry the explicit evaluation: unseen value and source SHA-256 values required by the current pairwise CLI.

## PR #8: retrieval, resolution and price intelligence

[PR #8](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/8) is **merged**.

- Branch: account2/retrieval-resolution-hardening-v2.
- Head at merge: d2b79007d6bc393f021e1c709054eaf9db7c3686.
- Merge commit: babf4e6f47e0f9b1f2120b8b73c356445f520425.
- Exact-head CI [run 48294162442](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48294162442) passed on Python 3.11 and 3.12, including lint, formatting, mypy, lightweight tests and FAISS exactness.

### Completed official-data evidence

Two runs completed the same eligible WDC Products 80pair/small/unseen cell on predecessor code revisions:
- [Run 48292826420](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292826420), code head abd6413a05261ed4b81501dd286349f9cd4a9984, artifact [16279374492](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292826420/artifacts/16279374492), artifact ZIP SHA-256 6b8495ed8916d5f78ec946093998f4ab0033e77fce5b56512151c3261926b3a9, report JSON SHA-256 7c5aff4d666c83f43818aef77034126a664f66b067dd26688ee7ef315c79bf7f.
- [Run 48292996003](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292996003), code head d2bcfc9d704bd1e48244500261cbf0826d7f6b2f, artifact [16279193629](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292996003/artifacts/16279193629), artifact ZIP SHA-256 d7c5d59e43a5ef0153387bbeaf1a9ef28a0117fa04dccb1332f85768394fdb0b, report JSON SHA-256 7e0386be0e3d638d87005a7aa42db5a844560b2fbd738838d11ed1c182b8ba85.

Both artifacts report the same measured result:
- Configuration: 80pair/small/unseen; 2,500 train pairs, 2,500 validation pairs and 4,500 held-out test pairs.
- Official archive SHA-256: b2044939cee5ea6f12148a2f3551508de3cb77660dfc91767c44daaf9d8a9c4a.
- Train SHA-256: 1915a92de76ddbf63a6c4d7ff3162df98f505033a8ad12ee7072b78b083d77c6.
- Validation SHA-256: 892e8d39cc8230dce5039a4bded16be1237d5c5c37b94a37404226d349ef3df8.
- Unseen test SHA-256: 258f9b408e715410f07480bf4ad39788a10d5cee1512e322091de43dafae1297.
- Test selective pairwise precision, recall and F1 were all **0**. The decision policy produced zero automatic matches, 1,861 manual-review pairs and 2,639 rejects.
- Clustering produced 1,000 predicted clusters for 500 true entities. B-cubed precision/recall/F1 were 1.0/0.5/0.6667; pairwise precision/recall/F1 were all 0. This is a severe over-segmentation outcome, not a successful resolution result.

The reused checkpoints came from workflow 48116085488 / artifact 16198399535. Their historical training metadata carried the label seen, but the evidence preserves matching approved train/validation source hashes and test_loaded_during_training=false; checkpoint selection used validation PR-AUC. The later unseen workflows independently verified the unseen test hash and opened/scored it only after checkpoint verification. Keep the historical label caveat visible. These duplicate runs represent one configuration, not two cells and not completion of the nine unseen configurations.

## PR #9: Transformer integration and comparison

[PR #9](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/9) is **merged**.

- Branch: integration/account-4-transformer-workflow.
- Head at merge: b5b7fccc0dcc359b383474ec18cafd8adda94563.
- Merge commit: 626c936d837cea4ef05d191d9cbce31b4f8baeea.
- Exact-head CI [run 48294623051](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48294623051) passed on Python 3.11 and 3.12, including lint, format, mypy, lightweight tests and FAISS exactness.

The original Transformer comparison [run 48152872502](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48152872502) produced model/checkpoint and comparison/prediction artifacts but failed during Markdown report generation. Report-only recovery [run 48285035760](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48285035760) inspected the existing artifacts and regenerated the report. It did not train a model, fit calibration, select thresholds or rescore held-out test data. Retain both the initial report-generation failure and the later report-only recovery in the evidence chain.

## PR #10: classical baseline integration

[PR #10](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/10) remains **open and draft**.

- Branch: evaluation/classical-baselines-audit.
- Head at the latest verified snapshot: 48f98111814156afd970c16333fa89bbcba517a1.
- Exact-head CI [run 48292182518](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182518) passed on Python 3.11 and 3.12, including Ruff lint/format, strict mypy and lightweight regression tests.
- The nine-cell unseen empirical workflow [run 48292182515](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515) passed its static/regression jobs and launched the nine unseen cells. At the last check, three cells were running and six queued; no final aggregate or complete scorecard is available.
- Relative to integration head 626c936d837cea4ef05d191d9cbce31b4f8baeea, the branch is 112 commits ahead and 246 behind, with merge base e9d243e15a922ba1fae25c403f17dbf093811482. GitHub currently reports the PR as not mergeable.
- Preserve the current resumable runner, sharding, artifact integrity checks and unseen-only selector. Do not overwrite it with PR #3 or older snapshots. The 18 seen/half-seen cells remain blocked. No classical empirical scorecard is verified until all nine unseen cell artifacts pass aggregation.

## Older PRs and branch hygiene

- PR #1 is closed unmerged. All of its changed paths are represented in the current integration tree through the newer retrieval/resolution and price-intelligence implementation.
- PR #3 is closed unmerged. All of its changed paths are represented in the current integration tree, including the newer classical implementation. This does not imply classical empirical completion.
- PR #5 is closed unmerged. All of its changed paths are represented in the current integration tree, including the WDC Block runner and evaluation.
- PR #6's model/config/script/test paths are represented by the merged Transformer implementation. Its only unique file, .github/workflows/train-transformer.yml, was migrated in commit e759addeeb7a698c3764d2fe6932dd191b11f235 as a manual-dispatch-only workflow. It does not automatically start training on pushes. Exact-head CI [48296981536](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48296981536) passed, and PR #6 is now closed unmerged as superseded.

## Remaining release work

1. Reconcile PR #10 with the latest integration head without replacing the newer classical implementation. Re-run exact-head CI after reconciliation.
2. Complete the already-started nine-cell unseen classical workflow and verify every cell artifact hash before publishing an aggregate.
3. Review the in-progress integration-head WDC Products run [48295418480](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48295418480) after it finishes; do not infer its outcome from the currently running status.
4. Run final consolidated CI and focused unseen-data acceptance on the resulting integration head.
5. Update PR #2's draft description and evidence links from the final measured state. Keep PR #2 open/draft until release criteria are satisfied.

No seen or half-seen WDC Products model result was produced. No source record was deleted or reassigned. No empirical metric was changed by this integration/documentation refresh.
