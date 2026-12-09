# Project evidence and integration status

**Snapshot:** 9 December 2026. Latest code integration commit: `4da0181d5e324d0a252b85b1fe63b783fa8da8a1`. Exact-head integration CI [run 48299033688](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48299033688) passed on Python 3.11 and 3.12, including Ruff lint/format, strict mypy, lightweight tests and FAISS exactness. Latest evidence/documentation commit: `0c2c9ce2f8bd0a10c032cc7d7e1f4343d48f6f9d`; its exact-head CI [run 48299323791](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48299323791) also passed on Python 3.11 and 3.12. PR #10 merged at `430e625117f688b886eee5c1fe4b308f8b178f3e`; the first integration CI on that merge commit caught one invalid synthetic fixture marked seen. The fixture was changed to truly unseen entity membership in `4da0181`; production validators were not relaxed. The existing classical empirical run [48292182515](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515) remains attached to pre-merge code head `48f98111814156afd970c16333fa89bbcba517a1`: three unseen cells were running and six queued at last inspection. The integrated WDC Products unseen evaluation [48295418480](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48295418480) remains in progress on predecessor integration head `626c936d837cea4ef05d191d9cbce31b4f8baeea`; no result is inferred.

This project distinguishes four kinds of evidence:
- **Implementation:** code and workflow definitions exist.
- **Offline verification:** unit/integration tests using synthetic records or lightweight local fixtures pass.
- **Official-data integrity checks:** real archive members and split relationships are inspected.
- **Empirical benchmark results:** an official or explicitly derived population is scored and complete run evidence is retained.

A passing offline test suite is not an empirical benchmark result. A report-recovery workflow is not a new model experiment. A successful workflow status means that the job completed, not that model performance was acceptable.

## Shared integration state

- Shared branch: integration/end-to-end-v1.
- Code integration head: 4da0181d5e324d0a252b85b1fe63b783fa8da8a1, following PR #10's two-parent merge and an unseen-test fixture correction. Latest documentation/evidence branch head: 0c2c9ce2f8bd0a10c032cc7d7e1f4343d48f6f9d.
- PR #2 is **open and draft**, with integration/end-to-end-v1 as head and main as base. It has not been merged.
- Main remains at 0eb1532f21bf63e092b3b8befd8193f3527fe5e1. No direct merge to main has been performed.
- PR #7, #12, #8, #9 and #10 are merged into the shared integration branch. PR #6 is closed unmerged as superseded after its unique manual training workflow was migrated.
- Exact-head CI for the code integration head passed in run 48299033688, and exact-head CI for the subsequent docs/status commit passed in run 48299323791. The WDC Products evaluation on predecessor head 626c936 is still in progress and is not yet an empirical result.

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

[PR #10](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/10) is **merged into integration/end-to-end-v1**.

- Branch: `evaluation/classical-baselines-audit`.
- Head at merge: `48f98111814156afd970c16333fa89bbcba517a1`.
- Merge commit: `430e625117f688b886eee5c1fe4b308f8b178f3e`, with prior integration head `290af9e04a5eae69ab058ab345d9003de9e6a17d` as first parent and PR #10 head as second parent.
- PR #10 exact-head CI [run 48292182518](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182518) passed Python 3.11 and 3.12, including Ruff lint/format, strict mypy and lightweight regression tests.
- The initial integration-merge CI [48298557976](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48298557976) failed because one synthetic test fixture was marked seen. The fixture was corrected to unseen with disjoint test entity IDs in commit `4da0181d5e324d0a252b85b1fe63b783fa8da8a1`; production split validation was unchanged. Current exact-head CI [48299033688](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48299033688) passed on both Python versions.

The merged changes include the full 27-variant benchmark design, configuration validation, the nine-cell unseen-only selector, pinned archive/partition provenance verification, resumable per-cell execution, signed manifests and hash-checked artifact aggregation, per-cell workflows, artifact-review tooling, metrics/report generation and expanded regression tests.

**Scoring remains restricted to nine unseen variants.** The 27-cell design includes all seen/half-seen/unseen modes for documentation and integrity review, but the CLI selector requires exactly unseen. Shared pairwise validation also rejects seen/half-seen scoring. The 18 overlapping seen/half-seen variants remain blocked.

The existing empirical workflow [run 48292182515](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515) belongs to PR #10 head `48f98111814156afd970c16333fa89bbcba517a1`. Its regression/static jobs passed and its nine unseen cell jobs were launched. The last observed state was three cells in progress and six queued; no complete aggregate, verified nine-cell scorecard or empirical classical result is available. The workflow's top-level state remained queued even though three matrix jobs were active. Do not treat a partial run as completion or change empirical metrics.

The integration preserves the current retrieval/Transformer work from PRs #8/#9; the classical files were integrated as a two-parent merge, with the PR #10 branch supplying its 17 owned file changes. No direct merge to `main` was performed.

## Older PRs and branch hygiene

- PR #1 is closed unmerged. All of its changed paths are represented in the current integration tree through the newer retrieval/resolution and price-intelligence implementation.
- PR #3 is closed unmerged. All of its changed paths are represented in the current integration tree, including the newer classical implementation. This does not imply classical empirical completion.
- PR #5 is closed unmerged. All of its changed paths are represented in the current integration tree, including the WDC Block runner and evaluation.
- PR #6's model/config/script/test paths are represented by the merged Transformer implementation. Its only unique file, .github/workflows/train-transformer.yml, was migrated in commit e759addeeb7a698c3764d2fe6932dd191b11f235 as a manual-dispatch-only workflow. It does not automatically start training on pushes. Exact-head CI [48296981536](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48296981536) passed, and PR #6 is now closed unmerged as superseded.

## Remaining release work

1. Complete exact-head CI for the PR #10 merge commit 430e625117f688b886eee5c1fe4b308f8b178f3e and fix any integration-only regression without weakening the contracts.
2. Complete the already-started nine-cell unseen classical workflow and verify every cell artifact hash before publishing an aggregate.
3. Review the in-progress integration-head WDC Products run [48295418480](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48295418480) after it finishes; do not infer its outcome from its current status.
4. Run final focused unseen-data acceptance on the final integration tip.
5. Keep PR #2 open/draft until the CI, empirical evidence and release review are complete.

No seen or half-seen WDC Products model result was produced. No source record was deleted or reassigned. No empirical metric was changed by this integration/documentation refresh.


## Account 2 — WDC Block dense/hybrid K=200 supplementary recovery

PR [#13](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/13) recovers the completed experiment from workflow run [48300822777](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48300822777), artifact [16285015934](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48300822777/artifacts/16285015934). The job reached report generation after retrieval and saved its machine-readable K=200 JSON. The only experiment-step failure was a report renderer KeyError: the renderer requested selection.max_k although the saved selection contained cutoffs_evaluated=[1,...,200]. The JSON, source archive and source download manifest were retained.

- Artifact ZIP SHA-256: `9c8b09823b56c10814fadd0eb97690049eef11be6d5b96c56b25bd54b62e1d58`.
- Saved result JSON SHA-256: `9479fd089d09ffb9a534b37d4873da58d05010fe0a8954f84049b9a0e2a7c8dd`.
- Source WDC Block archive SHA-256: `dd18af229f14376c50dc63c67f44354bb05d9e7b1ddfde5efdedb85a0edefc88`. Its byte size matches the sidecar manifest, the manifest and result JSON agree on the digest, and all ZIP member CRC checks pass.
- The original K=50 report and dense/hybrid implementation are retained separately; K=200 is an extension, not a replacement.

Validation selection remains target-unmet: at K=200 lexical and hybrid each recovered 130/131 positives (99.24%), below the 99.5% target; dense recovered 49/131 (37.40%). The selected hybrid RRF is constant 10, lexical weight 2.0 and dense weight 1.0, selected on validation-only pair completeness, MRR and labelled precision. Every method retained the maximum evaluated K=200 because no validation cutoff met the target.

Derived-test reporting is separate and is not an independent new official holdout. On the same derived query-disjoint population as K=50, lexical and hybrid each recovered 495/497 positives (99.60%); dense recovered 244/497 (49.09%). Lexical MRR (0.1389) exceeded hybrid MRR (0.1240), while hybrid labelled-candidate precision was only marginally higher. The result does not establish validation acceptance or a clear hybrid advantage.

The renderer is recoverable from the JSON alone using `scripts/render_wdc_block_dense_hybrid_report.py`; this does not load the encoder, rebuild Faiss/NumPy indexes or rerun retrieval. The expensive K=200 workflow now runs only on explicit manual dispatch. Existing `.github/workflows/ci.yml` continues lint, formatting, type checks, unit tests and optional exact-Faiss checks on PRs and routine pushes, including `research/**` branches.
