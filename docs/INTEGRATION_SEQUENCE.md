# Integration sequence and release dependency report

**Repository:** sharanyasharma8/Cross-Marketplace-Price-Intelligence  
**Integration branch:** integration/end-to-end-v1  
**Audited base HEAD:** 31ae0044990c7ea72ecb0f9b108b4a38357e65dc  
**Final integration PR:** [#2](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/2), open/draft, targeting main  
**Audit date:** 2026-12-09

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

## Research tasks and evaluation boundaries

### WDC Products

WDC Products is the pairwise entity-matching task. Official train, validation and test pairs are checked for offer and pair overlap and for seen/half-seen/unseen entity membership. The data investigation covered all 27 nominal configurations; only the nine unseen configurations passed the required split-integrity checks. The 18 seen/half-seen configurations are blocked, not missing scores to be imputed.

The only predictive offer fields are brand, title and description. Price, currency, IDs, labels and split/source metadata are not predictive. Training fits and vectorizer vocabularies use train only; model selection, early stopping, calibration and thresholds use validation only; test data is scored after freezing the model and policy.

### WDC Block

WDC Block is candidate retrieval from a catalogue, not pairwise WDC Products classification. The integrated lexical/rule K=50 benchmark has a documented 13-query source overlap and uses derived query-disjoint validation/test populations. No evaluated method met its 99.5% validation pair-completeness target. The detailed audit preserves the row/query exclusions and limits interpretation to the derived population.

The separate dense/hybrid WDC Block study on PR #13 is not part of this integration. See its disposition below.

## Empirical workflow status at audit time

### Classical unseen matrix

Canonical workflow: [48292182515](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515), from PR #10 source head 48f98111814156afd970c16333fa89bbcba517a1.

- Regression/static checks passed on Python 3.11 and 3.12.
- 2 of 9 empirical cells completed and uploaded their full cell artifacts.
- 3 cells were running and 4 were queued.
- Complete cell artifacts present at audit: 20_small_unseen (ID 16284015614) and 20_medium_unseen (ID 16283319000).
- No complete nine-cell aggregate or accepted scorecard was available.

This run is attached to the PR #10 source branch, not to the audited integration HEAD. After the matrix finishes, its evidence must be verified; final acceptance also requires focused evaluation against the final integration tip. No performance figures are inferred from the status of the running jobs.

The cancelled older classical run [48143529296](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48143529296) is not reusable. Its three structurally complete JSON result summaries did not have the fitted models, predictions, signed manifests and file inventory required by the current evidence contract.

### WDC Products Transformer evaluation

Workflow [48295418480](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48295418480) subsequently completed successfully on predecessor code HEAD `626c936d837cea4ef05d191d9cbce31b4f8baeea`, not the audited current integration HEAD. Its evidence artifact is [16286186693](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48295418480/artifacts/16286186693), with artifact ZIP SHA-256 `7aeee17d8dc0a3c8f72453b9490a2c3706401e7f2ef92e2c5342504266b6bd0c` independently recomputed after download.

The run used the approved WDC Products 80pair/small/unseen data. It reports 991 queries, 995 catalogue offers and 49,550 candidates at K=50; 213/500 positive test pairs were retrieved (42.6% candidate pair recall). Of the 4,500 test pairs, there were 0 automatic matches, 1,861 manual-review pairs and 2,639 rejects; selective pairwise precision/recall/F1 were all zero. The downstream clustering accepted zero edges and produced 1,000 singleton clusters for 500 true entities; B-cubed F1 was 0.6667 and pairwise F1 was zero. The pipeline produced 1,000 observed-price summaries, one per singleton predicted entity, so it did not demonstrate useful cross-offer price aggregation.

The archive and split hashes were verified, calibration and thresholds were validation-only, and test was not used for selection. Reused checkpoint evidence reconciles the train/validation hashes with approved unseen development partitions and records test-not-loaded-during-training; the historical `seen` training metadata label remains a caveat. The manifest SHA-256 is `5635cce7928a237ba9e5579051e6d21885a59a5189ca0a0b2b81eefa9ea20098`; its `report_sha256` (`4f7fdff934f099ce0841789df4b717bacb000b741ba58d91433a8ddf72f4dc7a`) covers the pre-enrichment payload, whereas the final delivered JSON SHA-256 is `9836ecfb008576cf758250ccbcf257e64828de0658c7cff79f7995af224f5be5`. This is a completed negative end-to-end result on a predecessor code head, not final integration-tip acceptance; focused unseen-only acceptance on the final tip remains required.

The previously completed 80pair/small/unseen reports [48292826420](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292826420) and [48292996003](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292996003) are repetitions of the same pairwise configuration, not additional cells. They also recorded zero test selective pairwise F1, zero automatic matches and zero pairwise clustering F1; they must not be counted as nine-cell completion.

### Transformer comparison report recovery

The original comparison run [48152872502](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48152872502) failed during report rendering after producing model and comparison artifacts. Report-only recovery [48285035760](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48285035760) inspected and rendered the existing evidence; it did not train, calibrate, select thresholds or rescore test data.

## Older PR disposition

- PR #1: closed unmerged; its paths are represented by the later retrieval/resolution integration.
- PR #3: closed unmerged; its classical implementation paths are superseded by PR #10.
- PR #5: closed unmerged; its WDC Block implementation is represented in the integrated K=50 retrieval work.
- PR #6: closed unmerged; its Transformer model/config/script/test changes are represented by PR #9. Its unique training workflow was migrated as manual-dispatch-only in commit e759addeeb7a698c3764d2fe6932dd191b11f235; it is not push-triggered.
- PR #11: closed unmerged as superseded by PR #10 after file-by-file review. The PR contains an optional structured identity-feature Logistic Regression idea not present in the canonical baseline and a price-aware ablation. Those optional elements were not needed for the approved current scope; the price-aware ablation is outside the primary identity-only predictive boundary. The closure comment explains this rather than claiming every optional idea was copied.

## PR #13 — separate valuable research, not integrated

[PR #13](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/13) is open and contains a genuinely separate WDC Block dense/hybrid candidate retrieval study plus a K=200 protocol extension and an exact-Faiss deep-K parity change. Its branch differs from the current integration (19 commits ahead, 1 behind at the time of comparison); its unique changes are not part of integration/end-to-end-v1.

Its completed K=50 dense/hybrid study is supported by [run 48286426679](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48286426679), artifact 16274294532, and its PR-branch report. It used the same derived query-disjoint WDC Block population. Dense NumPy/Faiss pair completeness was 26.72% on validation and 35.21% on derived test; hybrid RRF was 96.95% on validation and 95.98% on derived test. No method met the 99.5% validation target at K=50, and hybrid derived-test completeness/MRR were below lexical TF-IDF. This is useful separate retrieval evidence, but not evidence for WDC Products pair matching or an untouched WDC Block test.

The follow-on K=200 run [48300822777](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48300822777) failed with KeyError: max_k. PR #13 exact-head CI [48300832609](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48300832609) failed the same unit test on Python 3.11 and 3.12 (the expected fallback K=50 disagreed with the returned K=3/target-met result); its Ruff, formatting, mypy and FAISS parity jobs passed. Keep the PR open as separate research. Do not merge it as part of the current release until its failing test/workflow are repaired and the new evidence is inspected.

## Final integration PR and release boundary

PR #2 remains open/draft, with integration/end-to-end-v1 targeting main. The current main base SHA recorded in PR #2 is 0eb1532f21bf63e092b3b8befd8193f3527fe5e1. The integration branch is ahead of main and has no commits missing from main at the audited comparison. No direct push to main or merge of PR #2 has been performed.

The release/documentation audit is being submitted as a separate focused PR targeting integration/end-to-end-v1. It is documentation-only. It does not change model behaviour, feature selection, source partitions, benchmark code or empirical results.

Do not update PR #2's final evidence description until the other empirical workstreams finish and their results/artifacts have been independently verified. Keep #2 in draft until the checklist below is met.

## Release checklist

- [x] Core workstreams #7, #12, #8, #9 and #10 integrated.
- [x] Current integration HEAD exact-head CI passed on Python 3.11 and 3.12.
- [x] Identity-only predictive contract and unseen-only pairwise scoring documented.
- [x] WDC Block and WDC Products tasks and metrics separated.
- [x] Negative results and source-population caveats retained.
- [x] PR #11 closed with a transparent supersession explanation.
- [x] PR #13 recorded as valuable but separate, unintegrated research with failing K=200 acceptance.
- [ ] Complete and verify all nine classical unseen cell artifacts and the final aggregate. At the latest recheck, 2/9 cells were complete, 3 were running and 4 were queued.
- [ ] Run final focused unseen-data acceptance on the final integration tip.
- [x] Resolve and inspect the predecessor-head WDC Products evaluation; its verified negative results are documented.
- [ ] Run focused unseen-only acceptance on the final integration tip.
- [ ] Decide whether the separate WDC Block dense/hybrid study belongs in a later scoped integration; repair PR #13 failures before acceptance.
- [ ] Once the classical matrix and final-tip acceptance are complete, refresh this register and PR #2 description with the final inspected evidence. The WDC Products predecessor-head outcome is already recorded; PR #2 remains draft.
- [ ] Complete release review before changing PR #2 from draft or merging it to main.

**Recommendation: not ready for final release review.** Software integration and current exact-head CI are green, but the all-nine classical evidence package and final-tip empirical acceptance are incomplete. The documented Transformer result is poor, the integrated WDC Block target was missed, and PR #13 has valuable but separately scoped work with current K=200 failures.
