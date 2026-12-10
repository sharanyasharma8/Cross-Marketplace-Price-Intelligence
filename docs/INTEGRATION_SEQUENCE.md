# Integration sequence and release acceptance

**Audit date:** 10 December 2026  
**Integration branch:** `integration/end-to-end-v1`  
**Release PR:** [#2](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/2), merged on 10 December 2026.  
**PR #2 release merge commit:** `30f0af93794faf019f63d56968422183ec60ef47`.  
**Pre-merge integration HEAD:** `8b325f174f772db6545f4a336956a6cc0d28b66e`.

PR #2 was merged into `main` on 10 December 2026. The default branch now contains the full research implementation and evidence. PR #25 subsequently updated the public release-status documents; the current `main` HEAD is therefore a newer documentation commit. The integration branch remains as the pre-merge lineage.

## Dependency order and integrated work

The implementation was integrated in dependency order: official source/split integrity; shared identity-only data contracts; retrieval and pairwise-resolution interfaces; clustering and observed-price safeguards; Transformer and classical baselines; archive/cache and model provenance hardening; then independent empirical artifact audit and release documentation.

The integration contains:
- **PR #7:** official WDC Products source investigation and data integrity.
- **PR #12:** shared identity-only feature contract and unseen-mode safeguards.
- **PR #8:** retrieval, resolution, clustering and observed-price foundation.
- **PR #9:** Transformer models, comparison and report recovery.
- **PR #10:** classical baselines and resumable nine-cell unseen benchmark.
- **PR #16:** atomic archive-extraction marker and exact cache integrity.
- **PR #15:** immutable Transformer revision/checkpoint and report finalization; validation-only policy; price-clustering safeguards.
- **PR #18:** fail-closed handling of conflicting duplicate-offer snapshots.
- **PR #19:** additional Transformer source/partition provenance and legacy checkpoint reuse protections.
- **PR #17:** final nine-cell independent classical artifact audit and core evidence report.
- **PR #14:** project-level README, evidence-status and integration-sequence documentation.
- **PR #20:** complete generated classical scorecard, per-seed/runtime/error diagnostics, expanded independent artifact audit and metadata regression tests.
- **PR #21:** final consistency pass replacing superseded release-status snapshots.
- **PR #22:** compare all populated seller and currency aliases during duplicate-offer snapshot validation.
- **PR #23:** evaluate downstream clustering and observed same-currency price grouping from frozen classical predictions without model/test rescoring.
- **PR #24:** refresh the release documentation with the post-hoc price-grouping results and limitations.

PR #13 was closed unmerged at Account 2's recommendation because its supplementary K=200 WDC Block result remained below the 99.5% validation target. PR #6 was closed as superseded; its unique Transformer training workflow remains manual-dispatch-only. No implementation PR listed above was merged directly into `main`.

## Scientific and data-integrity boundaries

WDC Products pairwise matching and WDC Block retrieval are separate tasks. Their metrics are not combined.

The WDC Products source investigation examined all 27 configurations. Nine unseen configurations passed offer-ID, pair-ID, unordered-pair and unseen-entity disjointness. The 18 seen/half-seen configurations remain blocked due cross-partition overlap in the original source archives. Source rows have not been removed, filtered, reassigned or regenerated to create eligibility.

Predictive features are exactly brand, title and description. Identifiers, entity IDs, pair IDs, labels, hard-negative flags, source/split metadata, price and currency remain outside predictive inputs.

## Classical nine-cell evidence

Canonical run [48292182515](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515) completed all nine selected unseen cells and the final `--require-complete` aggregate. Aggregate artifact ID `16307568445`, SHA-256 `fcb3d7067d4582c62c26d51388b27b5e3593c48b5a94c4ad3a820ebe45e3b716`.

The final report and independent audit are committed:
- `docs/CLASSICAL_UNSEEN_RESULTS.md`
- `reports/validation/classical_unseen_final_artifact_audit.json`
- `reports/validation/classical_unseen_final_artifact_audit.md`
- `config/classical_unseen_expected_partition_provenance.json`

All nine cell artifacts passed ZIP/GitHub metadata checks, safe-path and duplicate-member checks, exact 216-member inventory, per-file hash/size verification, canonical manifest self-digest, source/split provenance pins, approved model/seed/rule inventory, 16 prediction bundles per cell, frozen validation-threshold reuse and independent test-metric recomputation. There are 144 bundles total: 108 learned-model/seed bundles and 36 exact-rule bundles.

The nine cells form three paired test populations, not nine independent samples: all 20% cells share a population, all 50% cells share another, and all 80% cells share a third. Seeds 42, 123 and 2026 provide descriptive variability only. The 18 blocked cells remain unscored and `full_matrix_complete=false`.

The manifest's `artifact_signature` is a canonical SHA-256 self-digest, not a cryptographic signature. The original 20pair and 50pair source archive ZIP bytes were not independently re-downloaded during the final cell audit; their hashes/sizes are provenance pins cross-checked with separate source-integrity evidence, not publisher-authenticated signatures. The focused final data acceptance freshly downloaded and checked 80pair.

## WDC Block result — target not met

WDC Block evaluates candidate generation, not final WDC Products resolution. Thirteen left-query IDs overlapped between the original validation and test sets, so the held-out comparisons use a derived query-disjoint population rather than an untouched official test.

- K=50 word+character TF-IDF: 96.95% validation pair completeness and 96.58% derived held-out completeness.
- K=200 lexical/hybrid supplementary result: 130/131 = 99.24% validation completeness and 495/497 on the same derived held-out population.

Both miss the 99.5% validation target. K=200 does not constitute a new independent holdout or fix the target miss.

## Transformer, clustering and price disposition

The Transformer uses pinned model revisions, strict checkpoint and provenance verification, and validation-only calibration/decision selection before test access. Its historical report/manifest digest mismatch remains preserved and excluded from reproducibility-verified acceptance; neither original file was rewritten and the held-out test was not reopened to repair it.

The historical WDC Products result is negative: 42.6% candidate recall at K=50, zero automatic matches, zero selective pairwise F1, zero pairwise clustering F1, and 1,000 singleton clusters for 500 true entities. B-cubed F1 0.6667 does not change the pairwise clustering failure.

Price analysis uses observed offer prices only, aggregates separately by explicit currency, and applies no FX conversion. It does not invent seller counts, historical prices or live price movements. Only automatic-match edges enter the price-bearing clustering path; unconstrained connected components are rejected; conflicting duplicate offer snapshots fail closed.

## Frozen downstream observed-price evaluation

The post-hoc workflow [48563373122](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48563373122) passed using the fixed 80pair/small/unseen cell artifact [16299090953](https://api.github.com/repos/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/artifacts/16299090953). It validated all 215 payload files and the canonical manifest, then checked every saved pair prediction against the freshly downloaded official test split. All 16 learned-model/seed and exact-rule bundles were evaluated from frozen predictions.

The test population has 1,000 unique offers, 500 true entities and 4,500 labeled pairs. Only 803 offers have valid positive observed prices and explicit three-letter currency. These yield 120 gold same-product/same-currency pairs. Mean price-pair precision across the learned models is 0.211–0.237, with price-pair F1 0.315–0.340. The model-number rule reaches 0.423 precision but only 0.183 recall. No model winner is supported.

This evaluates pair grouping for potential same-currency aggregation; it does not evaluate numerical price-summary accuracy. It uses the same held-out test population already used by the classical benchmark, so it is not an independent holdout. No test rescoring, model training, calibration, threshold or model selection occurred. Marketplace identifiers are absent, so cross-marketplace coverage cannot be inferred. See `docs/FROZEN_PRICE_INTELLIGENCE_EVALUATION.md` and `reports/price_intelligence/frozen_80_small_summary.json`.

## Final focused source acceptance

The focused WDC source acceptance [run 48552458099](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48552458099) passed from a clean GitHub Actions checkout.

- Official 80pair archive: 21,985,075 bytes, SHA-256 `b2044939cee5ea6f12148a2f3551508de3cb77660dfc91767c44daaf9d8a9c4a`; CRC passed.
- Train/validation/test rows: 2,500 / 2,500 / 4,500.
- Negative/positive labels: 2,000/500 for train and validation; 4,000/500 for test.
- All partition hashes matched the pinned configuration.
- Cross-split offer-ID, pair-ID and unordered-pair overlap: zero.
- Unseen test entities: 500; development-entity overlap: zero.
- Identity-only feature/schema checks covered 19,000 offer endpoint occurrences.
- No training and no test scoring.

Report artifact [16407349908](https://api.github.com/repos/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/artifacts/16407349908), ZIP SHA-256 `add1e5a16c957b1ee7824ad7d974616875c4ce301fb5a5fe9d9d1d8692cb0218`.

## Software acceptance

The PR #20 exact-head workflow [48554890560](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48554890560) passed Python 3.11 and 3.12 quality jobs (Ruff lint/format, strict mypy and lightweight tests) and dedicated FAISS/NumPy exact parity. The live PR #2 records the current integration-tip checks after the latest merge and this documentation refresh.

Clean-checkout, lockfile validation and locked dependency installation are exercised by CI; the focused WDC acceptance additionally proves the official 80pair acquisition/profile/partition path. A fresh full three-archive 20/50/80 reproduction was not run, and the 20pair/50pair byte-level provenance limitation remains explicit.

## Repository governance

The repository is public but has no `LICENSE` file, so public visibility alone does not grant reuse permissions. The `main` and integration branches are not protected by required review/status-check rules. PR #2 had passing exact-head CI and an evidence audit, but no independent human review approval or inline comments. Treat this as a governance limitation and arrange peer review/branch protection for future changes.

## Release disposition and remaining decision

**Research release candidate:** ready for technical review.  
**Production matcher / automated product merge:** not approved.  
**WDC Block 99.5% validation target:** not met.  
**Transformer product-resolution outcome:** negative.
**Downstream observed-price grouping:** negative; frozen model outputs yield only 21–24% precision for same-currency price-offer pairs on the tested population.  
**27-cell classical matrix:** not complete; 18 configurations remain blocked.  
**PR #2 release merge commit:** `30f0af93794faf019f63d56968422183ec60ef47`; the current main HEAD is the later docs-only reconciliation.

PR #2 has been merged into `main`. The source code, tests, workflows, reports and release documentation are available on the default branch. The release is a reproducible research prototype, not a production-ready matcher. No independent human approval was recorded on the large integration PR; CI and the evidence audit passed, but further peer review remains valuable.
