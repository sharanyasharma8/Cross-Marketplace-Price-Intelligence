# Project evidence status and release acceptance

**Audit date:** 2026-12-09  
**Repository:** sharanyasharma8/Cross-Marketplace-Price-Intelligence  
**Integration branch:** integration/end-to-end-v1  
**Audited integration HEAD:** 31ae0044990c7ea72ecb0f9b108b4a38357e65dc  
**Final integration PR:** [#2](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/2), open/draft, targeting main  
**Release recommendation:** **NOT READY for final release review**

This register distinguishes implementation/CI evidence from empirical benchmark evidence. A green workflow confirms only the checks it actually ran. It does not imply useful matching quality, complete benchmark coverage, or production readiness.

## Executive status

| Area | Verified state | Release interpretation |
|---|---|---|
| Integration code and contracts | Five core workstreams merged; latest integration exact-head CI passed | Software integration is in good shape |
| Source integrity | Nine WDC Products unseen configurations accepted; 18 seen/half-seen configurations blocked | The restriction must remain |
| WDC Block lexical/rule retrieval | K=50 evidence exists on a derived query-disjoint population; 99.5% validation target unmet | Report with source-population caveat and negative target result |
| WDC Products Transformer | A completed 80pair/small/unseen end-to-end run has 42.6% candidate recall, zero automatic matches, zero selective F1 and zero pairwise clustering F1 | Negative result; predecessor code HEAD, not final-tip acceptance |
| Transformer backbone comparison | DistilBERT and RoBERTa comparison report recovered from stored evidence; both have zero test automatic matches | Report as a negative operating-point result |
| Classical baselines | Static/regression jobs passed; 2/9 empirical cells complete at last audit, no complete aggregate | Empirical acceptance incomplete |
| WDC Block dense/hybrid extension | Separate K=50 evidence exists in open PR #13; proposed K=200 run and branch CI fail | Valuable, unintegrated research; not release-accepted |
| Clean-checkout reproduction | Documented dependency install and quality commands match CI configuration | Local full empirical rerun still requires network/data and long-running execution |

## Integrated workstreams

The following workstreams are present in integration/end-to-end-v1:

| Workstream | PR | Source head | Integration merge commit | Recorded exact-head CI |
|---|---:|---|---|---|
| Official WDC data foundation and integrity investigation | #7 | b18b299d0521baa6dfc359f34ebcc07fbae9ebe1 | ceb7a7d77f1dfbb65f66c96134e284808549712a | [48151317498](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48151317498) |
| Shared identity-only schema and unseen safeguards | #12 | 90faef3824159009c169e69fb15949f7bfc39313 | 3cd0351fc98627040ee987e0033c9d2d8badd761 | [48286025321](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48286025321) |
| Retrieval, resolution and price intelligence | #8 | d2b79007d6bc393f021e1c709054eaf9db7c3686 | babf4e6f47e0f9b1f2120b8b73c356445f520425 | [48294162442](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48294162442) |
| Transformer implementation and comparison/recovery | #9 | b5b7fccc0dcc359b383474ec18cafd8adda94563 | 626c936d837cea4ef05d191d9cbce31b4f8baeea | [48294623051](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48294623051) |
| Classical baselines, provenance and resumable unseen evaluation | #10 | 48f98111814156afd970c16333fa89bbcba517a1 | 430e625117f688b886eee5c1fe4b308f8b178f3e | [48292182518](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182518) |

PR #10 was integrated with a two-parent merge preserving the prior retrieval/Transformer tree and adding its classical-owned files. An integration test initially failed because one synthetic fixture was marked seen despite the production pairwise contract being unseen-only. The fixture was corrected to genuinely unseen with disjoint test entities in commit 4da0181d5e324d0a252b85b1fe63b783fa8da8a1. The production validator was not relaxed.

## Current integration CI

At the audited HEAD, both GitHub Actions event runs are completed successfully:

- Push CI: [48299682336](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48299682336) — success.
- Pull-request CI: [48299694206](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48299694206) — success.
- The PR run contains passing Python 3.11 and 3.12 quality jobs: locked environment installation, Ruff lint, Ruff formatting check, strict mypy and lightweight tests.
- FAISS exact retrieval parity against the NumPy fallback passed in the Python 3.12 FAISS job.

The preceding code integration head 4da0181d5e324d0a252b85b1fe63b783fa8da8a1 also passed [48299033688](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48299033688) on Python 3.11/3.12, including FAISS exact parity.

These are code-quality and regression checks. They do not certify that the empirical matrices completed or that the models achieved useful matching quality.

## Data and evaluation contract

### WDC Products

The official source investigation inspected all 27 pairwise configurations: 20%, 50% and 80% corner-case settings × small, medium and large development sizes × seen, half-seen and unseen evaluation modes.

- All nine unseen configurations passed the checked offer-ID, pair-ID and unordered-pair disjointness rules.
- All nine seen and all nine half-seen configurations were blocked because their original source archive partitions contain cross-split overlap.
- No source rows were deleted, filtered, reassigned, regenerated or rewritten to bypass the overlap.
- Only the nine unseen configurations may be scored in the pairwise evaluation path.

The failed seen-mode attempt [48153629561](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48153629561) stopped before training/scoring after four offer IDs overlapped between train and test. It is a rejected integrity run, not an empirical result.

The canonical pairwise predictive contract is exactly brand, title and description. Offer/pair/entity identifiers, labels, split/evaluation data, hard-negative flags, price, currency and arbitrary source metadata are excluded from predictive features. The tracked pairwise manifest fixes evaluation to unseen and pins the approved train, validation and unseen test SHA-256 values. Validation-only fitting/selection and frozen-test scoring remain mandatory.

See [WDC partition integrity investigation](WDC_PARTITION_INTEGRITY_INVESTIGATION.md), [data contract](DATA_CONTRACT.md) and [unseen pairwise audit](WDC_PRODUCTS_PAIRWISE_UNSEEN_AUDIT.md).

### WDC Block

WDC Block is a query-to-catalogue candidate retrieval task. It is not the WDC Products pairwise classification or clustering task. The source validation/test files share 13 left-query IDs. The integrated K=50 benchmark uses a deterministic SHA-256-sorted alternating assignment to form derived query-disjoint validation and test query populations. The evaluated populations contain 206 validation queries / 326 pairs and 993 test queries / 4,469 pairs (497 positive test pairs). These are not the untouched original source partitions.

For the integrated lexical/rule benchmark, the validation target was 99.5% pair completeness and the maximum depth was K=50. No method reached the target; K=50 was retained as the declared fallback. Reported pair precision is conditional on the subset of retrieved candidates with explicit labels; unlabelled candidates are unknown, not negatives.

See [WDC Block evaluation audit](WDC_BLOCK_EVALUATION_AUDIT.md), [benchmark report](WDC_BLOCK_BENCHMARK_REPORT.md) and [retrieval methodology](RETRIEVAL_METHODOLOGY.md).

## Empirical evidence and negative results

### WDC Block integrated lexical/rule K=50 run

The completed small benchmark used the official archive whose SHA-256 is recorded in the WDC Block audit. Results at K=50 were:

| Method | Validation pair completeness | Derived-test pair completeness |
|---|---:|---:|
| Word + character TF-IDF | 96.95% | 96.58% |
| BM25 | 90.08% | 91.15% |
| BM25 + character trigrams | 80.92% | 84.51% |
| Rule blocking | 46.56% | 29.58% |

The 99.5% validation target was not reached by any evaluated method. The derived-test values are not scores on the untouched complete official test population. Candidate precision is restricted to labelled candidates and must be read alongside labelled-candidate coverage.

### WDC Products Transformer 80pair/small/unseen run

Two predecessor-code runs, [48292826420](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292826420) and [48292996003](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292996003), completed the same single 80pair/small/unseen configuration. They are repetitions of one configuration, not two matrix cells and not completion of the nine unseen configurations.

Both reports recorded:

- Test selective pairwise precision, recall and F1: **0**.
- Automatic matches: **0**; manual review: **1,861**; rejects: **2,639**.
- Predicted clusters: **1,000** for **500** true entities.
- B-cubed precision/recall/F1: **1.0 / 0.5 / 0.6667**.
- Pairwise clustering precision/recall/F1: **0 / 0 / 0**.

This is severe over-segmentation and not successful product resolution. The source archive, train, validation and unseen test hashes are pinned in the run reports and pairwise manifest. Reused Transformer checkpoints have a historical training metadata label of seen; the evidence reconciles their train/validation hashes with the approved unseen development partitions and records test_loaded_during_training=false. Retain this caveat; do not omit the historical label.

The later end-to-end WDC Products workflow [48295418480](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48295418480) subsequently completed successfully on predecessor code HEAD `626c936d837cea4ef05d191d9cbce31b4f8baeea`, not the audited current integration HEAD. Its evidence artifact is [16286186693](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48295418480/artifacts/16286186693), artifact ZIP SHA-256 `7aeee17d8dc0a3c8f72453b9490a2c3706401e7f2ef92e2c5342504266b6bd0c`; this digest was independently recomputed after download. The delivered `reports/metrics/wdc_products_pairwise_resolution.json` SHA-256 is `9836ecfb008576cf758250ccbcf257e64828de0658c7cff79f7995af224f5be5`. The reproducibility-manifest file SHA-256 is `5635cce7928a237ba9e5579051e6d21885a59a5189ca0a0b2b81eefa9ea20098`. The manifest's `report_sha256` value (`4f7fdff934f099ce0841789df4b717bacb000b741ba58d91433a8ddf72f4dc7a`) is calculated before the final report is enriched with wrapper/workflow provenance fields; it is not the digest of the delivered final JSON. Both hashes are retained here to avoid presenting the intermediate digest as the final report hash.

The run verified the official 80pair archive SHA-256 `b2044939cee5ea6f12148a2f3551508de3cb77660dfc91767c44daaf9d8a9c4a`, train SHA-256 `1915a92de76ddbf63a6c4d7ff3162df98f505033a8ad12ee7072b78b083d77c6`, validation SHA-256 `892e8d39cc8230dce5039a4bded16be1237d5c5c37b94a37404226d349ef3df8`, and unseen test SHA-256 `258f9b408e715410f07480bf4ad39788a10d5cee1512e322091de43dafae1297`. The report states calibration and threshold selection were validation-only and `test_used_for_selection=false`. Reused checkpoints match the approved train/validation hashes and explicitly record `test_loaded_during_training=false`; their historical training metadata label remains `seen`, and that caveat remains material.

Measured end-to-end retrieval at K=50 used 991 queries, a 995-offer catalogue and 49,550 candidates. It retrieved 213 of 500 positive test pairs: pair recall@50 = **42.6%**. Retrieval/index build took 71.21 seconds; query retrieval and reranking took 3,569.85 seconds in this run. The 1,306 labelled candidate pairs evaluated after retrieval had precision/recall/F1 of 0. The pairwise test policy produced **0 automatic matches, 1,861 manual-review pairs and 2,639 rejects**; selective pairwise precision/recall/F1 were all **0**, with decision coverage 58.64% (2,639/4,500). The final model policy's match threshold was 1.0 and reject threshold was approximately 0.5082, both selected using validation data.

Clustering accepted zero match edges and produced **1,000 predicted clusters for 500 true entities**. B-cubed precision/recall/F1 were 1.0/0.5/0.6667; pairwise precision/recall/F1 were 0/0/0, with 500 false-negative pairs. The pipeline emitted 1,000 observed-price summaries, one per singleton predicted entity; this run therefore does not demonstrate useful cross-offer price aggregation. This is a completed negative end-to-end outcome, not successful product resolution. The run is not a final-tip acceptance run; repeat focused unseen-only acceptance on the final integration HEAD before release.

### Transformer DistilBERT / RoBERTa comparison

The original comparison workflow [48152872502](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48152872502) generated model and prediction artifacts but failed while rendering the Markdown report. Report-only recovery [48285035760](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48285035760) inspected the stored artifacts and regenerated the report. It did not retrain, fit calibration, select thresholds or rescore test data.

On the single 80pair/small/unseen test population, both models recorded zero precision, recall and F1 at their frozen validation-selected match thresholds, zero automatic matches and 500 false negatives. Their nonzero ranking metrics do not alter that operating-point result. See [Transformer model comparison](TRANSFORMER_MODEL_COMPARISON.md) and [reproducibility record](TRANSFORMER_REPRODUCIBILITY.md).

### Classical nine-cell unseen matrix

The canonical workflow [48292182515](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515) runs on PR #10's source head 48f98111814156afd970c16333fa89bbcba517a1, not the audited integration HEAD. At the latest job inspection:

| Cell | State |
|---|---|
| 20_small_unseen | Completed |
| 20_medium_unseen | Completed |
| 20_large_unseen | Running |
| 50_small_unseen | Running |
| 50_medium_unseen | Running |
| 50_large_unseen | Queued |
| 80_small_unseen | Queued |
| 80_medium_unseen | Queued |
| 80_large_unseen | Queued |

The workflow's Python 3.11 and 3.12 static/regression jobs passed. Two complete cell artifacts were uploaded:

| Cell artifact | Artifact ID | SHA-256 |
|---|---:|---|
| 20_small_unseen | 16284015614 | 39646a55d56ca9f0fe72c35eab8eeb7da8639baa8eb75da0429a20d38ab6bc28 |
| 20_medium_unseen | 16283319000 | eb12287a7945fea8f69396dec110fa643f7b8c2816797c21840866c430039e57 |

The uploaded artifact ZIP hashes are recorded here as transfer/integrity metadata; the cell contents have not been independently inspected as part of this documentation audit, and no cell metrics are published here. No complete nine-cell aggregate or signed all-cell report is available. The historical cancelled experiment [48143529296](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48143529296) yielded three structurally complete legacy result JSONs but zero fully evidence-complete reusable cells; those old metrics are not admitted to the current report.

The nine-cell matrix must finish, each artifact must pass the current cell verifier, and the aggregator must prove all nine signatures/provenance/hashes before any aggregate scorecard is accepted.

## Other open or superseded PRs

### PR #11 — closed as superseded

PR #11 was reviewed against the integrated PR #10 code and is now closed unmerged with an explanatory comment. Its optional structured-feature Logistic Regression is a distinct model idea, but not a required component of the agreed baseline scope. Its supplementary price-aware ablation is outside the strict identity-only predictive feature contract. PR #10 is the canonical implementation for the release; it supplies unseen-only execution, resumable per-cell workflows, signed manifests, provenance/hash verification and a complete-matrix aggregation gate. Closing #11 does not mean its optional unique experiment was integrated.

### PR #13 — valuable separate research contribution, not integrated

[PR #13](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/13) contains a distinct WDC Block dense/hybrid retrieval study and a proposed K=200 extension. It must not be described as part of integration/end-to-end-v1.

Its completed K=50 study is documented on the PR branch in [reports/metrics/wdc_block_dense_hybrid.md](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/blob/research/wdc-block-dense-hybrid-k200/reports/metrics/wdc_block_dense_hybrid.md) and backed by run [48286426679](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48286426679), artifact 16274294532. On the same derived query-disjoint population, validation pair completeness for dense NumPy/Faiss was 26.72% and derived-test completeness 35.21%; hybrid RRF recorded 96.95% validation and 95.98% derived-test pair completeness. No method met the unchanged 99.5% validation target at K=50. The hybrid underperformed lexical TF-IDF on derived-test pair completeness and MRR. These results are a separate experiment, not a WDC Products score and not a result on untouched official WDC Block test queries.

The proposed K=200 run [48300822777](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48300822777) failed with KeyError: max_k. It uploaded artifact 16285015934 (SHA-256 9c8b09823b56c10814fadd0eb97690049eef11be6d5b96c56b25bd54b62e1d58), but that artifact does not establish a completed K=200 evaluation. PR exact-head CI [48300832609](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48300832609) also failed on Python 3.11 and 3.12: the test expecting fallback K=50 received (3, true), while 216 other tests passed and 2 were skipped. Its FAISS exact parity job passed. Keep PR #13 open as a separate research extension, but do not integrate or accept its K=200 work until the test and workflow failures are repaired and the resulting evidence is independently reviewed.

## Repository integrity and reproducibility audit

The PR #2 integration diff contains source code, tests, configuration, workflows, lockfiles, documentation and small provenance/evidence metadata. The inspected 139-file patch did not show raw CSV/JSONL/ZIP benchmark data, model checkpoints, fitted model binaries, predictions or generated output directories. The repository uses placeholder .gitkeep files for data, artifacts and reports.

The current .gitignore excludes local virtual environments, Python/test/type/lint caches, .env files (except .env.example), raw/processed benchmark data, generated JSON/JSONL/ZIP data files and generated reports/artifacts (except placeholders). The patch-content scan found no common token/key/private-key patterns or machine-specific absolute paths. This is a targeted content scan, not a claim of an external credential-scanner certification.

The README clean-checkout installation sequence matches Makefile and the CI pinned dependency installation: uv.lock, requirements-runtime.lock, pinned CPU PyTorch and requirements-transformer.lock. Python 3.11 and 3.12 are CI-tested; Python 3.13 is permitted by package metadata but not CI-verified. Full empirical reproduction additionally requires downloading official data, acquiring the approved Transformer checkpoint where applicable, network access and running the relevant benchmark workflows. Raw data and large outputs are deliberately not source-controlled.

No documentation or configuration inspected for this audit authorizes production deployment, live price claims, foreign-exchange conversion or automatic product-resolution deployment.

## Release acceptance checklist

### Verified

- [x] PRs #7, #12, #8, #9 and #10 are merged into integration/end-to-end-v1.
- [x] Shared predictive input contract is identity-only: brand, title and description.
- [x] Pairwise test scoring is restricted to nine unseen configurations.
- [x] Original source overlap findings for the 18 seen/half-seen configurations are preserved; source partitions are not rewritten.
- [x] Latest integration exact-head CI passes on Python 3.11 and 3.12.
- [x] FAISS exact retrieval parity passes on the latest integration CI.
- [x] WDC Block K=50 source-population caveats and unmet 99.5% target are documented.
- [x] Negative WDC Products Transformer matching/clustering outcome and Transformer report-only recovery are documented.
- [x] PR #11 is closed unmerged as superseded, with its optional unique components explicitly acknowledged.
- [x] Raw benchmark files, generated artifacts, common secrets and machine-specific paths were checked in the PR #2 diff.

### Still required before final release review

- [ ] Complete all nine unseen classical cells from the canonical current implementation; verify every cell signature, provenance record and file hash. At the latest recheck, 2/9 cells were complete, 3 were running and 4 were queued.
- [ ] Produce and inspect the complete nine-cell aggregate. Publish metrics only after the full artifact audit; retain negative/poor scores.
- [ ] Resolve the report-manifest hashing convention in a future provenance hardening change: retain both the pre-enrichment report payload digest and final delivered report digest, or provide a detached manifest for the latter.
- [ ] Run focused unseen-data acceptance against the final integration tip and preserve its source hashes and CI evidence.
- [x] Resolve and inspect the completed predecessor-head WDC Products end-to-end workflow and artifact; its negative results and provenance caveats are recorded above.
- [ ] Run focused unseen-only acceptance on the final integration tip and compare its source/code provenance with the inspected predecessor-head result.
- [ ] Decide whether PR #13's separate dense/hybrid WDC Block K=50 study belongs in project scope. Keep K=200 excluded until its CI/workflow failures are fixed and its evidence is reviewed.
- [ ] Refresh this register and the PR #2 description from the completed, inspected empirical evidence after the other workstreams finish.
- [ ] Recheck PR #2 remains draft and do not merge to main until release acceptance is complete.

**Final recommendation: NOT READY for final release review.** The integration code and current CI are green, and the documentation/provenance foundation is substantially complete. The decisive empirical gate is still open: the classical unseen matrix is incomplete, the integrated-tip focused acceptance is outstanding, and the in-progress WDC Products run has no completed result at the audited time. Poor Transformer results and the WDC Block target miss must remain visible as research findings, not be reinterpreted as release success.
