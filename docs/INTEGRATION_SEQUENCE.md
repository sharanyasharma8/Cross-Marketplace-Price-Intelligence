# Integration sequence and release dependency report

**Repository:** sharanyasharma8/Cross-Marketplace-Price-Intelligence  
**Integration branch:** integration/end-to-end-v1  
**Audited base HEAD:** 31ae0044990c7ea72ecb0f9b108b4a38357e65dc  
**Final integration PR:** [#2](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/2), open/draft, targeting main  
**Audit timestamp:** 2026-12-09 20:37:18 IST (UTC+05:30)

This document records what was integrated, which checks were run against which revisions, which work remains separate, and the order of release acceptance. CI, source-integrity checks and empirical benchmark results are different evidence classes and are tracked separately.

## Integration architecture and sequence

The integrated dependency order is:

1. **Official data foundation.** Download and hash official WDC Products and WDC Block source archives, preserve the source partition layout and record provenance.
2. **Shared schema and integrity boundary.** Canonical loaders and typed records keep identity text, labels, identifiers, source metadata and observed prices distinct. Strict validation checks source membership and partition overlap before scoring.
3. **Retrieval and resolution.** Candidate generators feed pairwise scorers; frozen selective decisions form graph edges; constrained clustering and price aggregation operate downstream.
4. **Transformer implementation and comparison.** Train/validation-only checkpoints, validation-selected policies, unseen-only pairwise evaluation and report recovery are maintained as separate evidence steps.
5. **Classical baselines and reproducible empirical execution.** Independent word/character TF-IDF and structured tree baselines run only on the nine approved unseen configurations. Cell execution is resumable; signed manifests, provenance and hashes are required before aggregation.
6. **Final project documentation and release acceptance.** The README describes the full workflow, while PROJECT_EVIDENCE_STATUS records current run states, negative findings and the explicit release gate.

## Integrated PRs

| PR | Workstream | Disposition | Merge commit |
|---|---|---|---|
| [#7](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/7) | Official WDC data acquisition, source manifests, partition integrity | Merged | ceb7a7d77f1dfbb65f66c96134e284808549712a |
| [#12](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/12) | Shared identity-only schema, unseen-only pairwise safeguards | Merged | 3cd0351fc98627040ee987e0033c9d2d8badd761 |
| [#8](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/8) | Retrieval, selective decisions, entity resolution, observed-price aggregation | Merged | babf4e6f47e0f9b1f2120b8b73c356445f520425 |
| [#9](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/9) | Transformer models, comparison and report-recovery tooling | Merged | 626c936d837cea4ef05d191d9cbce31b4f8baeea |
| [#10](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/10) | Classical baselines, unseen-only resumable matrix, signed cell evidence | Merged | 430e625117f688b886eee5c1fe4b308f8b178f3e |

PR #10 was integrated with a two-parent merge that preserves the preceding retrieval/Transformer integration while incorporating its 17 classical-owned files. The first integration CI exposed one test fixture incorrectly labelled seen. Commit 4da0181d5e324d0a252b85b1fe63b783fa8da8a1 corrected the fixture to use genuinely unseen entities. Production split validation was not weakened.

## Exact-head software verification

The audited base HEAD is 31ae0044990c7ea72ecb0f9b108b4a38357e65dc.

| Revision / scope | Workflow | Result |
|---|---|---|
| PR #7 source head | [48151317498](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48151317498) | Passed |
| PR #12 source head | [48286025321](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48286025321) | Passed on Python 3.11/3.12 |
| PR #8 source head | [48294162442](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48294162442) | Passed on Python 3.11/3.12, including FAISS parity |
| PR #9 source head | [48294623051](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48294623051) | Passed on Python 3.11/3.12 |
| PR #10 source head | [48292182518](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182518) | Passed on Python 3.11/3.12 |
| Code integration after fixture correction | [48299033688](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48299033688) | Passed on Python 3.11/3.12, including FAISS exact parity |
| Evidence/documentation revision | [48299323791](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48299323791) | Passed on Python 3.11/3.12 |
| Audited integration HEAD — push | [48299682336](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48299682336) | Completed successfully |
| Audited integration HEAD — pull request | [48299694206](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48299694206) | Completed successfully |

The latest integration PR CI contains passing Python 3.11 and 3.12 quality jobs for Ruff lint, formatting, strict mypy and lightweight tests, plus a passing Python 3.12 FAISS exact-vs-NumPy parity job. The successful exact-head CI does not certify empirical benchmark completion or performance.

The following are separate open PR heads, not commits on the integration branch:

| PR | Current head | Exact-head CI | Review outcome |
|---|---|---|---|
| [#13](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/13) | `bcbd66cf5f99ca7c36fcfbfdbef12158b85b28b1` | [48326719971](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48326719971) — Python 3.11/3.12 quality and FAISS exact parity passed | K=200 report recovered from saved JSON; 99.5% validation target still missed |
| [#15](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/15) | `41b9d754629e4fe2347ba5b0e5e058e01517ebc4` | [48332073746](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48332073746) — in progress (Python 3.11 and FAISS passed; Python 3.12 running) | External reproducibility index added; prior-head format check failed; current-head CI and new empirical artifact pending |
| [#16](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/16) | `e28ed633818b513ab08e8b4034f92c064abd4849` | [48315445410](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48315445410) — Python 3.11/3.12 and FAISS passed | Independent review found a temporary extraction-marker collision; fix requested |

The current integration HEAD remains `31ae0044990c7ea72ecb0f9b108b4a38357e65dc`. These PR-head checks do not change or certify that branch.

## Research tasks and evaluation boundaries

### WDC Products

WDC Products is the pairwise entity-matching task. Official train, validation and test pairs are checked for offer and pair overlap and for seen/half-seen/unseen entity membership. The data investigation covered all 27 nominal configurations; only the nine unseen configurations passed the required split-integrity checks. The 18 seen/half-seen configurations are blocked, not missing scores to be imputed.

The only predictive offer fields are brand, title and description. Price, currency, IDs, labels and split/source metadata are not predictive. Training fits and vectorizer vocabularies use train only; model selection, early stopping, calibration and thresholds use validation only; test data is scored after freezing the model and policy.

### WDC Block

WDC Block is candidate retrieval from a catalogue, not pairwise WDC Products classification. The integrated lexical/rule K=50 benchmark has a documented 13-query source overlap and uses derived query-disjoint validation/test populations. No evaluated method met its 99.5% validation pair-completeness target. The detailed audit preserves the row/query exclusions and limits interpretation to the derived population.

The separate dense/hybrid WDC Block study on PR #13 is not part of this integration. Its K=200 supplementary report has since been recovered from its saved experiment JSON (no retrieval rerun). At K=200 lexical and hybrid each recovered 130/131 validation positives (99.24%), below the unchanged 99.5% validation target; dense NumPy/Faiss recovered 49/131 (37.40%). The derived-test lexical/hybrid result was 495/497 positives (99.60%) on the same derived query-disjoint population used by K=50, not a new official holdout. Lexical MRR (0.1389) exceeded hybrid MRR (0.1240), so the K=200 evidence does not establish a clear hybrid advantage.

## Empirical workflow status at audit time

### Classical unseen matrix

Canonical workflow: [48292182515](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515), attached to PR #10 source head `48f98111814156afd970c16333fa89bbcba517a1`, not the integration tip. The workflow remains in progress.

Live job status at **2026-12-09 20:37:18 IST**:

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

**Six cells are complete at the workflow-job level, three are running and none are queued.** Static/regression jobs passed on Python 3.11/3.12. The six uploaded artifacts have not been accepted as cells: Account 3 must independently verify signatures, inventories, split provenance and per-file hashes for all nine, then publish the complete caveated aggregate. No nine-cell aggregate is currently available.

The current Account 3-owned `docs/CLASSICAL_UNSEEN_RESULTS.md` still documents the older cancelled run [48143529296](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48143529296), including its three structurally complete but non-reusable legacy JSON results and zero evidence-complete cells. Those historical results are distinct from the six new uploads in 48292182515. Account 3 has been asked to synchronize its report and verifier disposition; see [PR #10 comment](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/10#issuecomment-7555369012). The project-level sequence deliberately does not rewrite that technical report or count uploaded artifacts as verified evidence.


### WDC Products Transformer evaluation

Workflow [48295418480](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48295418480) subsequently completed successfully on predecessor code HEAD `626c936d837cea4ef05d191d9cbce31b4f8baeea`, not the audited current integration HEAD. Its evidence artifact is [16286186693](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48295418480/artifacts/16286186693), with artifact ZIP SHA-256 `7aeee17d8dc0a3c8f72453b9490a2c3706401e7f2ef92e2c5342504266b6bd0c` independently recomputed after download.

The run used the approved WDC Products 80pair/small/unseen data. It reports 991 queries, 995 catalogue offers and 49,550 candidates at K=50; 213/500 positive test pairs were retrieved (42.6% candidate pair recall). Of the 4,500 test pairs, there were 0 automatic matches, 1,861 manual-review pairs and 2,639 rejects; selective pairwise precision/recall/F1 were all zero. The downstream clustering accepted zero edges and produced 1,000 singleton clusters for 500 true entities; B-cubed F1 was 0.6667 and pairwise F1 was zero. The pipeline produced 1,000 observed-price summaries, one per singleton predicted entity, so it did not demonstrate useful cross-offer price aggregation.

The archive and split hashes were verified, calibration and thresholds were validation-only, and test was not used for selection. Reused checkpoint evidence reconciles the train/validation hashes with approved unseen development partitions and records test-not-loaded-during-training; the historical `seen` training metadata label remains a caveat. The manifest SHA-256 is `5635cce7928a237ba9e5579051e6d21885a59a5189ca0a0b2b81eefa9ea20098`; its `report_sha256` (`4f7fdff934f099ce0841789df4b717bacb000b741ba58d91433a8ddf72f4dc7a`) covers the pre-enrichment payload, whereas the final delivered JSON SHA-256 is `9836ecfb008576cf758250ccbcf257e64828de0658c7cff79f7995af224f5be5`. This is a completed negative end-to-end result on a predecessor code head, not final integration-tip acceptance; focused unseen-only acceptance on the final tip remains required.

The previously completed 80pair/small/unseen reports [48292826420](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292826420) and [48292996003](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292996003) are repetitions of the same pairwise configuration, not additional cells. They also recorded zero test selective pairwise F1, zero automatic matches and zero pairwise clustering F1; they must not be counted as nine-cell completion.

### Transformer comparison report recovery

The original comparison run [48152872502](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48152872502) failed during report rendering after producing model and comparison artifacts. Report-only recovery [48285035760](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48285035760) inspected and rendered the existing evidence; it did not train, calibrate, select thresholds or rescore test data.


The inspected operating-point result remains negative and must stay visible: DistilBERT and RoBERTa both recorded zero automatic matches and zero pairwise selective F1 on the same WDC Products unseen test population. The separate 80pair/small/unseen end-to-end run also recorded zero automatic matches, zero selective pairwise F1 and zero pairwise clustering F1, with 1,000 singleton predicted clusters for 500 true entities. The K=200 WDC Block retrieval numbers do not change or improve these WDC Products results.

## Older PR disposition

- PR #1: closed unmerged; its paths are represented by the later retrieval/resolution integration.
- PR #3: closed unmerged; its classical implementation paths are superseded by PR #10.
- PR #5: closed unmerged; its WDC Block implementation is represented in the integrated K=50 retrieval work.
- PR #6: closed unmerged; its Transformer model/config/script/test changes are represented by PR #9. Its unique training workflow was migrated as manual-dispatch-only in commit e759addeeb7a698c3764d2fe6932dd191b11f235; it is not push-triggered.
- PR #11: closed unmerged as superseded by PR #10 after file-by-file review. The PR contains an optional structured identity-feature Logistic Regression idea not present in the canonical baseline and a price-aware ablation. Those optional elements were not needed for the approved current scope; the price-aware ablation is outside the primary identity-only predictive boundary. The closure comment explains this rather than claiming every optional idea was copied.

## Open PR review and ownership

### PR #13 — K=200 WDC Block research and latest branch checks

[PR #13](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/13) remains open and not integrated. Current head `bcbd66cf5f99ca7c36fcfbfdbef12158b85b28b1`; exact-head run [48326719971](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48326719971) passed Python 3.11/3.12 quality and FAISS parity. The immediately preceding head had a formatting-only failure in [48326432633](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48326432633); the current commit corrected it, and Account 2 refreshed the PR description to cite the current successful run.

The K=200 report was recovered from saved experiment JSON; retrieval was not rerun to regenerate Markdown. Validation misses the 99.5% target: lexical/hybrid each recovered 130/131 positives (99.24%), dense 49/131 (37.40%). Derived-test lexical/hybrid 495/497 (99.60%) comes from the same query-disjoint derived population as K=50, not a new official holdout. Lexical MRR 0.1389 exceeds hybrid 0.1240. Account 2's protocol and K=50/K=200 reports remain authoritative.

Documentation ownership overlap is resolved. PR #13's current 11-file changed-path list contains Account 2 technical/research files only and no `README.md` or `docs/PROJECT_EVIDENCE_STATUS.md`.

### PR #15 — Transformer revision, checkpoint, clustering and report-provenance safeguards

[PR #15](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/15) current head `41b9d754629e4fe2347ba5b0e5e058e01517ebc4` changes ten paths, including the WDC Products evaluation workflow, pinned model config, Account 4's Transformer technical document, checkpoint reuse validation, report finalization, detached-manifest verification, an external reproducibility index, conservative clustering restrictions and regression tests. It pins an immutable model revision, permits only evidence-backed legacy checkpoint reuse, validates backbone/tokenizer hashes, rejects connected-components from price-bearing paths and catches conflicting duplicate-offer snapshots.

Exact-head CI [48332073746](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48332073746) was in progress at 2026-12-09 20:37:18 IST: Python 3.11 and FAISS parity passed, while Python 3.12 quality was still running. The immediately previous head `904cbf427fa13b7469999a3467d641d43f810810` failed only formatting in [48331893355](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48331893355). The new report writer finalizes run/source/checkpoint provenance before writing the report and detached manifest; the external index records both final digests. The new workflow has not yet produced a benchmark artifact from the current head.

The historical predecessor-head artifact still has a manifest digest `4f7fdff9...` different from final report JSON digest `9836ecfb...`. The new code and index fix future report generation but do not retroactively authenticate that artifact. Account 4 must reconcile it through report-only recovery or produce a new provenance-complete artifact, verify report/manifest/index hashes and preserve the frozen test policy. No test-based tuning is permitted. The observed WDC Products result remains zero automatic matches, zero selective pairwise F1 and zero pairwise clustering F1.


### PR #16 — independent archive extraction review

[PR #16](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/16), head `e28ed633818b513ab08e8b4034f92c064abd4849`, changes only `src/product_resolution/download.py` and `tests/test_download.py`. It validates ZIP paths, file types, collisions and encryption before extraction, and rehashes all cached files before reuse. Exact-head CI [48315445410](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48315445410) passed on Python 3.11/3.12 and FAISS parity.

Independent review found that the temporary marker path `.extracted.tmp` can collide with a regular archive member because only `.extracted.json` is reserved. The marker replaces the extracted data member; the returned path is then missing and cache reuse fails. Comment [#7554433954](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/16) requests a reserved temp name or an external temp marker plus a regression test. PR #16 is not approved until fixed.

## Final integration PR and release boundary

PR #2 remains open/draft, with integration/end-to-end-v1 targeting main. The current main base SHA recorded in PR #2 is 0eb1532f21bf63e092b3b8befd8193f3527fe5e1. The integration branch is ahead of main and has no commits missing from main at the audited comparison. No direct push to main or merge of PR #2 has been performed.

The release/documentation audit is being submitted as a separate focused PR targeting integration/end-to-end-v1. It is documentation-only. It does not change model behaviour, feature selection, source partitions, benchmark code or empirical results.

Do not update PR #2's final evidence description until the other empirical workstreams finish and their results/artifacts have been independently verified. Keep #2 in draft until the checklist below is met.

## Final integration PR and release boundary

PR #2 remains open and draft, with `integration/end-to-end-v1` targeting `main`. The audited integration head remains `31ae0044990c7ea72ecb0f9b108b4a38357e65dc`; no direct push to `main` or merge of PR #2 has been performed. Its description is being refreshed with the same current evidence and blockers recorded here. Keep PR #2 in draft until all ten acceptance gates are closed.

The documentation PR [#14](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/14) remains a focused three-file documentation change targeting the integration branch. It does not modify model code, source partitions or benchmark implementation.

## Documentation ownership

- Integration/release owner: `README.md`, `docs/PROJECT_EVIDENCE_STATUS.md`, `docs/INTEGRATION_SEQUENCE.md`.
- Account 2: `docs/WDC_BLOCK_DENSE_HYBRID_PROTOCOL.md`, `reports/metrics/wdc_block_dense_hybrid.md`, `reports/metrics/wdc_block_dense_hybrid_k200.md`.
- Account 3: `docs/CLASSICAL_UNSEEN_RESULTS.md`, cell verification and the classical aggregate.
- Account 4: `docs/TRANSFORMER_MODELS.md`, Transformer reproducibility implementation and tests.

Project-level documentation links to owned technical reports rather than rewriting them. The duplicate project-document edits have been removed from PR #13; its current diff contains only Account 2-owned technical/research files.

## Final release acceptance checklist

All ten gates are mandatory:

1. [ ] All nine eligible classical unseen cells completed. Current status: 6 cell jobs completed, 3 running, 0 queued; Account 3 verification is still outstanding.
2. [ ] All nine classical artifacts independently verified, including signatures, inventories, split provenance and per-file hashes.
3. [ ] Complete classical report and aggregate accepted, with partition-dependence, labelled-candidate and coverage caveats.
4. [ ] Transformer report and detached reproducibility-manifest hashes verified. The current report-hash mismatch is still assigned to Account 4.
5. [x] Identity-only predictive feature contract preserved: only brand, title and description enter the predictive representation.
6. [x] No source-partition modifications or test-based tuning: all original rows are preserved, invalid seen/half-seen configurations stay blocked, and selection/calibration/thresholds remain validation-only.
7. [ ] Currency-safe observed-price aggregation and conservative clustering verified in the price-bearing path. PR #15 safeguards are not yet merged.
8. [ ] Archive extraction hardening independently reviewed; the PR #16 temporary-marker collision must be fixed and regression-tested.
9. [ ] Exact-head CI rerun on the final integration tip after accepted code changes. Current tip 31ae passed runs 48299682336 and 48299694206.
10. [ ] All documentation and PR #2 description consistent with current evidence. Project docs and PR #2 are refreshed; Account 3 must synchronize the classical report to workflow 48292182515, while Account 4 must complete the historical Transformer artifact hash reconciliation before final review.

**Recommendation: NOT READY for final release review.** CI is green on the current integration tip and on the three separate PR heads, but those branch checks do not close the empirical and review blockers. Keep the WDC Block 99.5% validation-target miss and the WDC Products zero-automatic-match / zero-selective-pairwise-F1 result visible. Do not merge PR #2 into `main`.
