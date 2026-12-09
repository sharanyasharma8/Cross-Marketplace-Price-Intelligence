# Integration discrepancy report

**Snapshot:** 9 December 2026. Findings are prioritized by scientific validity, correctness and cross-branch integration risk. Each status below is based on current branch heads and recorded workflow evidence.

## P0 — WDC Products source-level partition overlap: disposition established

The official investigation inspected 27/27 pairwise configurations. Nine unseen configurations passed offer-ID, pair-ID and unordered-pair disjointness; all nine seen and all nine half-seen configurations failed due to overlap in the original archive partitions. No source-to-loader ID mismatch, member-selection error or pair-ID construction defect was identified. No source records were modified.

- [Source investigation run 48144220917](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48144220917) produced row-level and matrix artifacts, but its integrity workflow conclusion is failure because it correctly flags the 18 overlapping cells. All 27 configurations were inspected; zero were incomplete.
- [PR #7 exact-head CI run 48151317498](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48151317498) passed.
- [Seen-mode empirical attempt 48153629561](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48153629561) was rejected before model training/scoring due to four train/test offer-ID overlaps.

**Disposition:** retain the complete 27-cell integrity design, approve only the nine unseen cells for model scoring, and continue blocking the other 18. Do not filter, rewrite, regenerate or reassign the original source rows.

## P1 — PR #8 exact-head CI green; completed unseen run has poor resolution performance

PR #8 is open at `1ebfc0e3ab06e4cf641b5536f012b3407aa5eb16`. It is 122 commits ahead and 104 behind integration head `f9d9fb50644fee661f06d02193b696ca30328241`, with merge base `e9d243e15a922ba1fae25c403f17dbf093811482`.

[Exact-head CI run 48290985477](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48290985477) passed on Python 3.11 and 3.12, including lint, formatting, mypy, lightweight tests and FAISS parity. The latest implementation now explicitly rejects seen/half-seen Transformer training.

The official WDC Products 80pair/small/unseen workflow [48289422999](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48289422999) completed successfully on predecessor code head `ea4f3732875205582aa1a5fe9ace97d2d3b84cac`; evidence artifact [16276876453](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48289422999/artifacts/16276876453), ZIP digest `3b4071696c3e58feb7d7c3e263244d6e49b30b8111e5b9c4f7d2fd4320ccb32e`, report digest `c629821b1287b4de5a19f45c13b6b223458516cfd799e0733167dec442b6223e`. Official archive, train, validation and unseen-test SHA-256 values are retained in the report and evidence ledger.

**Measured result:** on 4,500 unseen test pairs, selective pairwise precision/recall/F1 were all 0; the policy made zero automatic matches, sent 1,861 pairs to manual review and rejected 2,639. Clustering yielded 1,000 predicted clusters for 500 true entities; B-cubed F1 was 0.6667 but pairwise F1 was 0. The output therefore reflects severe over-segmentation and is not a successful resolution result. Test calibration Brier/log-loss/ECE were 0.2015/0.5743/0.309.

The reused checkpoint manifest records a historical `seen` training label but also records matching approved train/validation hashes and `test_loaded_during_training=false`; checkpoint selection used validation PR-AUC. The unseen workflow independently verified test-source SHA before the test was opened/scored. Keep this distinction explicit: it is a provenance caveat, not evidence that the unseen test was used for training.

This is one unseen configuration, not a complete nine-cell result. Do not infer broader benchmark performance from a green workflow conclusion.

**Action:** rebase while preserving Account 2's newer domain implementation, rerun exact-head CI, and retain both the poor empirical result and checkpoint provenance qualification.

## P1 — PR #10 strict typing and empirical matrix still unresolved

PR #10 remains open/draft at `079c532c4c39211a09751bf95a11587a236320ca`. It is 108 commits ahead and 104 behind integration head `f9d9fb50644fee661f06d02193b696ca30328241`; merge base is `e9d243e15a922ba1fae25c403f17dbf093811482`.

- Current exact-head CI [48291314169](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48291314169) and current empirical aggregate [48291314423](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48291314423) are in progress at the time of this snapshot.
- The immediately preceding head `b93c46983829149c4d452e764cb6fcaddf9e8f29` failed strict mypy in seven places across `evaluation.py`, `runner.py` and `shards.py`. The newest commit changes the representative-error return type to `dict[str, Any]`; current exact-head CI must confirm whether the other type issues are fixed. Do not label the latest head green until run 48291314169 completes.
- The prior empirical aggregate on head `84f5104e9f4cb58973ecc544ba66a745882335e3`, run [48290867390](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48290867390), remained incomplete at 0/9 eligible unseen variants; the nine unseen cells were missing and the aggregate gate did not publish a scorecard. Artifact [16277181218](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48290867390/artifacts/16277181218), ZIP digest `sha256:5627d626a7a28680cbaffc9a25b1f42e3a19c912bef3a9503571c96ec0c6bd6f`. The current head's run 48291314423 must be reviewed separately when it completes.

Preserve the current resumable/provenance-aware runner, sharding, artifact inspection and unseen-only selector. Rebase without replacing domain code, pass exact-head CI and complete all nine eligible unseen cells before publishing any empirical classical scorecard. The 18 seen/half-seen cells remain blocked.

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
