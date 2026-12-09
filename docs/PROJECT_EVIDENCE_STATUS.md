# Project evidence status and release acceptance

**Audit timestamp:** 2026-12-09 20:32:37 IST (UTC+05:30)  
**Repository:** sharanyasharma8/Cross-Marketplace-Price-Intelligence  
**Integration branch:** integration/end-to-end-v1  
**Audited integration HEAD:** 31ae0044990c7ea72ecb0f9b108b4a38357e65dc  
**Final integration PR:** [#2](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/2), open/draft, targeting main  
**Release recommendation:** **NOT READY for final release review**

This register distinguishes implementation/CI evidence from empirical benchmark evidence. A green workflow confirms only the checks it actually ran. It does not imply useful matching quality, complete benchmark coverage, or production readiness.

## Executive status

| Area | Verified state | Release interpretation |
|---|---|---|
| Integration tip | `31ae0044990c7ea72ecb0f9b108b4a38357e65dc`; exact-head push and PR CI passed on Python 3.11/3.12, including FAISS parity | Current integration software checks are green; rerun after any accepted code changes |
| Source integrity | Nine unseen WDC Products configurations are eligible; 18 seen/half-seen configurations remain blocked for source overlap | Preserve original partitions; do not rewrite, filter or reassign source rows |
| WDC Block K=50 | Integrated lexical/rule methods missed the 99.5% validation target; best word+character TF-IDF validation pair completeness was 96.95% on derived query-disjoint data | Keep the validation-target miss visible |
| WDC Block K=200 | PR #13's report was recovered from saved JSON; lexical/hybrid validation was 99.24%, still below 99.5%. The 99.60% derived-test figure is not a new official holdout | Separate, unintegrated retrieval research; no target achievement |
| WDC Products Transformer | Predecessor-head run measured 42.6% retrieval pair recall@50, zero automatic matches, zero selective pairwise F1 and zero pairwise clustering F1 | Negative result; not final integration-tip acceptance |
| Transformer reproducibility | PR #15 CI passed, but the stored manifest report digest does not match the final enriched JSON digest | Account 4 must resolve and verify detached reproducibility-manifest hashes |
| Classical baselines | 6/9 cell jobs complete, 3 running, 0 queued; six ZIP artifacts uploaded, 0 accepted until independent signature/provenance/hash verification | Account 3 owns cell verification and aggregate evidence; technical report still needs synchronization to run 48292182515 |
| Archive extraction | PR #16 CI passed; independent review found a temporary marker filename collision with a possible archive member | Fix and regression test required before approval |
| Documentation ownership | Project files are maintained by release/integration; current PR #13 diff no longer includes either overlapping project-level file | Ownership overlap resolved; keep Account 2/3/4 technical reports under their respective owners |
| Final release | All-nine evidence, detached hash verification, conservative clustering, archive review and final-tip acceptance remain open | **NOT READY** for final release review |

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

The current integration-tip CI above is tied to `31ae0044990c7ea72ecb0f9b108b4a38357e65dc`. Additional PR-head CI checks are green but apply to separate, unmerged branches:

| PR | Head | Exact-head CI | Review interpretation |
|---|---|---|---|
| [#13](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/13) | `bcbd66cf5f99ca7c36fcfbfdbef12158b85b28b1` | [48326719971](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48326719971) — Python 3.11/3.12 quality and FAISS exact parity passed | K=200 report recovered; separate WDC Block research, not integrated |
| [#15](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/15) | `904cbf427fa13b7469999a3467d641d43f810810` | [48331893355](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48331893355) — in progress at audit (prior head [48327879924](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48327879924) passed all jobs) | New external reproducibility index records report and detached-manifest digests; current-head CI and new empirical artifact pending |
| [#16](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/16) | `e28ed633818b513ab08e8b4034f92c064abd4849` | [48315445410](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48315445410) — Python 3.11, Python 3.12 and FAISS exact parity passed | Independent source review found an extraction-marker collision; requested fix |

These are code-quality and regression checks for their respective revisions. They do not certify empirical completion, useful matching quality or release acceptance. None of PRs #13, #15 or #16 is part of the audited integration HEAD.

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

The separate K=200 WDC Block report is available in open PR #13; it is a report-only recovery from the saved JSON, not a benchmark rerun. The experiment commit was `0f17ba157555908b5abb808e3371f1c33ebcb472`; run [48300822777](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48300822777) produced artifact [16285015934](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48300822777/artifacts/16285015934), reported ZIP SHA-256 `9c8b09823b56c10814fadd0eb97690049eef11be6d5b96c56b25bd54b62e1d58`, and saved result JSON SHA-256 `9479fd089d09ffb9a534b37d4873da58d05010fe0a8954f84049b9a0e2a7c8dd`. The K=200 Markdown is regenerated from that saved JSON on PR #13; its [technical report](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/blob/research/wdc-block-dense-hybrid-k200/reports/metrics/wdc_block_dense_hybrid_k200.md) records the selection and caveats.

At K=200, lexical and hybrid each recovered 130/131 labelled validation positives (99.24%); dense NumPy/Faiss recovered 49/131 (37.40%). No method reached the unchanged 99.5% validation target. After validation selection was frozen, lexical and hybrid each recovered 495/497 derived-test positives (99.60%), but this is the same derived query-disjoint population used by K=50, not a new official holdout. The derived-test lexical MRR (0.1389) exceeded hybrid MRR (0.1240), so the results do not establish a clear hybrid advantage. The 13-query original validation/test overlap and labelled-candidate denominator limitations remain material.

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

The canonical workflow [48292182515](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515) runs on PR #10 source head `48f98111814156afd970c16333fa89bbcba517a1`, not the audited integration HEAD. It remains in progress. Live job inspection at **2026-12-09 20:32:37 IST** showed:

| Cell | State | Uploaded artifact |
|---|---|---:|
| 20_small_unseen | Complete | [16284015614](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515/artifacts/16284015614) |
| 20_medium_unseen | Complete | [16283319000](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515/artifacts/16283319000) |
| 20_large_unseen | Complete | [16292867942](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515/artifacts/16292867942) |
| 50_small_unseen | Complete | [16289254282](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515/artifacts/16289254282) |
| 50_medium_unseen | Complete | [16291804230](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515/artifacts/16291804230) |
| 80_small_unseen | Complete | [16299090953](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515/artifacts/16299090953) |
| 50_large_unseen | Running | — |
| 80_medium_unseen | Running | — |
| 80_large_unseen | Running | — |

**Six of nine cell jobs are complete, three are running and none are queued.** Python 3.11/3.12 static and regression jobs passed. The six artifact ZIPs are currently uploads associated with completed jobs, not six accepted cells: Account 3 must independently verify each signed result manifest, source/split provenance, file inventory, per-file hashes and expected outputs. No complete nine-cell aggregate or scorecard is currently available. Do not infer empirical performance from job completion or artifact existence.

**Technical-report synchronization note:** the current integration copy of `docs/CLASSICAL_UNSEEN_RESULTS.md` still describes the earlier cancelled workflow [48143529296](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48143529296), whose package had three structurally complete legacy result JSONs but zero reproducible/evidence-complete cells. Those legacy summaries remain correctly excluded; they are not the six current artifacts from run 48292182515. Account 3 owns that technical report, cell verification and aggregate. A synchronization request was posted on [PR #10](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/10#issuecomment-7555369012). This project-level register does not rewrite Account 3's report or claim the six new artifacts have passed verification.

The 18 seen/half-seen configurations remain ineligible because the original source partitions overlap. Preserve all source rows and do not rewrite or reassign partitions to manufacture eligibility.


## Other open or superseded PRs

### PR #11 — closed as superseded

PR #11 was reviewed against the integrated PR #10 code and is now closed unmerged with an explanatory comment. Its optional structured-feature Logistic Regression is a distinct model idea, but not a required component of the agreed baseline scope. Its supplementary price-aware ablation is outside the strict identity-only predictive feature contract. PR #10 is the canonical implementation for the release; it supplies unseen-only execution, resumable per-cell workflows, signed manifests, provenance/hash verification and a complete-matrix aggregation gate. Closing #11 does not mean its optional unique experiment was integrated.

### PR #13 — recovered K=200 WDC Block research; separate and not integrated

[PR #13](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/13) remains open and separate from integration. Its current head is `bcbd66cf5f99ca7c36fcfbfdbef12158b85b28b1`; exact-head run [48326719971](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48326719971) passed Python 3.11 and 3.12 quality plus FAISS exact parity. The immediately preceding head `e79c20a6ca01f4b80fbfd76bd68c5f3fa18c3d07` had a formatting-only failure in run [48326432633](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48326432633); commit `bcbd66cf5f99ca7c36fcfbfdbef12158b85b28b1` corrected it. Account 2 has also refreshed the PR description to identify current head and passing CI.

The K=200 study result was recovered from saved JSON (run [48300822777](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48300822777), artifact [16285015934](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48300822777/artifacts/16285015934)); no retrieval rerun was performed to regenerate the report. The saved experiment records ZIP SHA-256 `9c8b09823b56c10814fadd0eb97690049eef11be6d5b96c56b25bd54b62e1d58` and JSON SHA-256 `9479fd089d09ffb9a534b37d4873da58d05010fe0a8954f84049b9a0e2a7c8dd`. See Account 2's [WDC Block dense/hybrid protocol](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/blob/research/wdc-block-dense-hybrid-k200/docs/WDC_BLOCK_DENSE_HYBRID_PROTOCOL.md), [K=50 report](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/blob/research/wdc-block-dense-hybrid-k200/reports/metrics/wdc_block_dense_hybrid.md) and [K=200 report](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/blob/research/wdc-block-dense-hybrid-k200/reports/metrics/wdc_block_dense_hybrid_k200.md). These technical documents remain under Account 2 ownership.

The 99.5% validation target remains missed at K=200: lexical/hybrid each recovered 130/131 positives (99.24%); dense NumPy/Faiss recovered 49/131 (37.40%). The 495/497 (99.60%) derived-test result is from the same 993-query derived population as K=50, not a new independent official holdout. Lexical MRR 0.1389 exceeded hybrid MRR 0.1240; no clear hybrid advantage is demonstrated.

Documentation ownership overlap is resolved. The current PR #13 diff contains 11 research/technical paths only; it no longer contains `README.md` or `docs/PROJECT_EVIDENCE_STATUS.md`.

### PR #15 — Transformer revision, checkpoint, clustering and report-provenance safeguards

[PR #15](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/15) remains open, based on integration HEAD `31ae0044990c7ea72ecb0f9b108b4a38357e65dc`; current head is `904cbf427fa13b7469999a3467d641d43f810810`. Its ten changed paths include a WDC Products evaluation workflow, pinned Transformer config, Account 4-owned `docs/TRANSFORMER_MODELS.md`, checkpoint reuse verification, report-finalization/detached-manifest verification, an external reproducibility index, pairwise and price-bearing clustering guards, and regression tests. The implementation pins DistilBERT to an immutable revision, permits only metadata-proven legacy null-revision checkpoints, verifies backbone/tokenizer hashes, rejects unconstrained connected-components in price-bearing flows, and detects conflicting duplicate-offer snapshots.

Current exact-head CI [48331893355](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48331893355) was in progress at the latest live audit. The immediately preceding head `10e6946458050df26a35f89679d0d1dc7295e142` passed Python 3.11/3.12 quality and FAISS parity in [48327879924](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48327879924), with 226 tests passed and one optional FAISS test skipped per Python version. The latest code finalizes run provenance before report hashing and adds an external `reproducibility_index.json` with the finalized report SHA-256 and manifest SHA-256. This is a software change, not fresh empirical evidence; the WDC Products workflow has not yet produced a new report artifact on the current head.

The already-generated predecessor-head WDC Products artifact remains unresolved: embedded manifest digest `4f7fdff934f099ce0841789df4b717bacb000b741ba58d91433a8ddf72f4dc7a` differs from final enriched report JSON SHA-256 `9836ecfb008576cf758250ccbcf257e64828de0658c7cff79f7995af224f5be5`. The corrected report writer and external index do not retroactively authenticate that archived report. Account 4 must reconcile it through report-only recovery or publish a new provenance-complete artifact with unchanged test protocol, independently verify report/manifest/index hashes, and preserve test non-use and validation-only selection. No test-based tuning is permitted. The prior WDC Products outcome remains visible: zero automatic matches, zero selective pairwise F1 and zero pairwise clustering F1.


### PR #16 — archive extraction and cache integrity hardening

[PR #16](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/16) remains open, targeting integration HEAD `31ae0044990c7ea72ecb0f9b108b4a38357e65dc`; its head is `e28ed633818b513ab08e8b4034f92c064abd4849`. It changes only `src/product_resolution/download.py` and `tests/test_download.py`. Its implementation validates archive paths, portable collisions and entry types before extraction, rejects encrypted/special entries, and checks a complete per-file-hash cache marker before reusing an extraction. Exact-head CI [48315445410](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48315445410) passed Python 3.11/3.12 quality and FAISS parity.

Independent source review found a correctness flaw: the temporary marker uses `marker.with_suffix(".tmp")`, which resolves to `.extracted.tmp` under the extraction directory, but only `.extracted.json` is reserved against archive members. An archive containing `.extracted.tmp` can have that member overwritten by the temporary marker; the returned file list then contains a missing path and cache validation will fail/rebuild. A review comment [#7554433954](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/16) requests reserving the temporary name or writing it outside the extracted tree, plus a regression test. PR #16 is not approved and the hardening is not yet accepted.

## Documentation ownership

The integration/release owner maintains `README.md`, `docs/PROJECT_EVIDENCE_STATUS.md` and `docs/INTEGRATION_SEQUENCE.md`. Account 2 owns `docs/WDC_BLOCK_DENSE_HYBRID_PROTOCOL.md`, `reports/metrics/wdc_block_dense_hybrid.md` and `reports/metrics/wdc_block_dense_hybrid_k200.md`. Account 3 owns `docs/CLASSICAL_UNSEEN_RESULTS.md`, all nine cell verifications and the classical aggregate. Account 4 owns `docs/TRANSFORMER_MODELS.md`, Transformer reproducibility implementation and tests. These project-level documents summarize and link to the technical evidence rather than independently rewriting it.

## Repository integrity and reproducibility audit

The PR #2 integration diff contains source code, tests, configuration, workflows, lockfiles, documentation and small provenance/evidence metadata. The inspected 139-file patch did not show raw CSV/JSONL/ZIP benchmark data, model checkpoints, fitted model binaries, predictions or generated output directories. The repository uses placeholder .gitkeep files for data, artifacts and reports.

The current .gitignore excludes local virtual environments, Python/test/type/lint caches, .env files (except .env.example), raw/processed benchmark data, generated JSON/JSONL/ZIP data files and generated reports/artifacts (except placeholders). The patch-content scan found no common token/key/private-key patterns or machine-specific absolute paths. This is a targeted content scan, not a claim of an external credential-scanner certification.

The README clean-checkout installation sequence matches Makefile and the CI pinned dependency installation: uv.lock, requirements-runtime.lock, pinned CPU PyTorch and requirements-transformer.lock. Python 3.11 and 3.12 are CI-tested; Python 3.13 is permitted by package metadata but not CI-verified. Full empirical reproduction additionally requires downloading official data, acquiring the approved Transformer checkpoint where applicable, network access and running the relevant benchmark workflows. Raw data and large outputs are deliberately not source-controlled.

No documentation or configuration inspected for this audit authorizes production deployment, live price claims, foreign-exchange conversion or automatic product-resolution deployment.

## Release acceptance checklist

All ten technical/release gates below are required before final release review. A checked software or policy invariant does not substitute for empirical evidence.

1. [ ] **Nine eligible classical unseen cells complete.** Current state: six job completions, three running and none queued on workflow 48292182515. Completion is not artifact acceptance.
2. [ ] **All nine classical artifacts independently verified.** Each artifact must pass signature, inventory, source/split provenance and per-file hash checks.
3. [ ] **Complete classical report and aggregate accepted.** Include partition-dependence caveats, label/coverage limits and all measured outcomes; publish no aggregate until all nine cells pass.
4. [ ] **Transformer report and detached reproducibility-manifest hashes verified.** Account 4 must reconcile the pre-enrichment manifest digest with the final report and verify the detached manifest.
5. [x] **Identity-only predictive feature contract preserved.** Brand, title and description remain the only predictive offer fields; price/currency and identifiers are not model inputs.
6. [x] **No source-partition modification or test-based tuning.** The original overlapping seen/half-seen splits remain blocked; calibration, threshold and model selection stay validation-only, with test opened only after policies are frozen.
7. [ ] **Currency-safe observed-price aggregation and conservative clustering verified.** Verify explicit-currency grouping, duplicate-offer snapshot conflict handling, and that only contradiction-aware clustering of automatic-match edges feeds price summaries. PR #15's safeguards are not yet integrated.
8. [ ] **Archive extraction hardening independently reviewed.** PR #16 must fix the `.extracted.tmp` collision and pass a regression test as well as CI.
9. [ ] **Exact-head CI on the final integration tip.** The current tip `31ae0044990c7ea72ecb0f9b108b4a38357e65dc` passed runs 48299682336/48299694206, but rerun exact-head CI after any accepted code changes and before release.
10. [ ] **All documentation and PR #2 description match the evidence.** The owned project docs and PR #2 were refreshed at this audit. Account 2 and Account 4 must synchronize their PR descriptions to current heads/CI and complete report recovery; keep PR #2 open/draft until every gate is closed.

## Current release blockers and owners

| Blocker | Owner | Exit evidence |
|---|---|---|
| Remaining three classical cells, independent verification of all nine artifacts, report synchronization and complete aggregate | Account 3 | All nine signed cells pass current verifier; Account 3 report matches workflow 48292182515; full report and aggregate hash-verified |
| Transformer report/manifest hash mismatch and detached manifest verification | Account 4 | Corrected report and detached reproducibility manifest with matching independently recomputed hashes |
| Conservative clustering enforcement and currency-safe price-path verification | Account 4 / Transformer implementation owner | PR #15 reviewed/integrated; conflict and clustering tests pass; price aggregation evidence uses explicit currency |
| Temporary extraction-marker collision in archive hardening | PR #16 implementer | Reserved temporary name or external temp marker, regression tests and successful review |
| Duplicate README/project-status edits in PR #13 | Account 2 | PR #13 diff no longer changes the two project-level documents |
| Final integration-tip unseen acceptance and post-change exact-head CI | Release/integration owner | Focused unseen-only run and CI tied to the final integration commit |
| PR #2 description refresh after all empirical evidence is accepted | Release/integration owner | Description agrees with the final evidence register; PR #2 remains draft until final approval |

**Recommendation: NOT READY for final release review.** The current integration tip's software CI is green, but the nine-cell classical evidence is unfinished (six jobs complete, zero cells yet accepted and three still running), the Transformer report hash is unresolved, conservative price-path clustering is not yet integrated and archive extraction hardening has an independent review finding. The WDC Block 99.5% validation-target miss and the WDC Products zero-automatic-match / zero-selective-F1 result remain visible and must not be reframed as success.
