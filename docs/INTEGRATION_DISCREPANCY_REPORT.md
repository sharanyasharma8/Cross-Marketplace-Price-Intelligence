# Integration discrepancy report

**Snapshot:** 9 December 2026. Findings are prioritised by their effect on scientific validity, integration safety and publication accuracy.

## P0 — WDC Products source partition overlap

**Finding:** The official 27-configuration source investigation found nine unseen configurations that pass offer/pair disjointness and 18 seen/half-seen configurations that fail because the original source archive members reuse offer/pair identities across partitions.

**Evidence:** PR #7 source investigation [run #40](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48144220917); focused unseen acceptance [run #1](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48150769037).

**Required action:** Keep only the nine unseen configurations eligible for empirical scoring. Continue to profile the 27-cell design for integrity documentation, but do not train, calibrate or score seen/half-seen cells as leakage-free. Preserve the exact upstream records and failures; do not repair source rows locally.

## P1 — Shared schema migration requires downstream revalidation

**Finding:** PR #12 tightens OfferFeatures to exactly brand, title and description, removes price/currency feature profiles and makes unseen the safe default. The current PR #8 retrieval helper is already identity-only: identity_features projects the three allowed attributes and offer_text uses only brand/title/description. However, PR #8 still carries the pre-hardening schema and needs to rebase so the public type contract is physically limited to those three fields. Preserve its newer retrieval, indexing, clustering and price-aggregation modules.

**Evidence:** PR #8 exact-head CI [run #586](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48159121275); its current retrieval helper blob is 5b4162f5b146b9066d3da6c9ebf1ce11cb103cd3.

**Required action:** Rebase PR #8 after PR #12, preserve its current domain code and rerun its exact-head CI and WDC Block checks. Ensure all current and future retrieval model inputs remain confined to the three-field contract; IDs remain record lookup keys, not model text.

## P1 — PR #7 data-foundation changes must not be reverted by PR #12

**Finding:** PR #12's original profiler, loader/downloader and validation snapshots are older than PR #7's enhanced archive-manifest verification, CRC and partition hashing, full three-split report, strict identifier checks and full 27-cell profiler.

**Required action:** Preserve PR #7 versions of those data-foundation components and tests. Use the shared three-field OfferFeatures contract on top of them. The safe default for a one-configuration profile command should be unseen, while seen/half-seen remain selectable only when explicitly profiling source integrity.

## P1 — Empirical experiment completion is not established

**Transformer:** PR #9 exact-head CI passed, but DistilBERT/RoBERTa comparison run #3 failed during report metadata generation at torch.__version(); no comparison report or backbone winner was produced.

**Classical:** PR #10 exact-head CI passed. Its current 51 KB resumable runner already contains select_benchmark_configs, defaults to unseen and rejects evaluation modes other than unseen; it selects the nine eligible configurations. The known unseen empirical attempt #21 was cancelled on an older code head, so no current-head empirical metrics are verified.

**Required action:** Preserve PR #10's current selector and resumable/provenance implementation when rebasing. Resolve the Transformer report-generation typo and complete the controlled workflow only under the unseen allowlist. Do not change empirical metrics or infer missing results.

## P2 — WDC Block interpretation caveat

**Finding:** The WDC Block run passed on a deterministic derived query-disjoint population after resolving 13 overlapping left-query IDs between source validation and test. Word + character TF-IDF reported 96.95% validation and 96.58% derived held-out pair completeness at K=50. The 99.5% validation target was not met.

**Required action:** Continue to label the held-out population as derived query-disjoint. Do not present it as untouched official test performance, and do not describe the target as achieved.

## P2 — Documentation and branch-status drift

**Finding:** The integration README contains a seen-test manifest and --evaluation seen example. The older evidence-status document uses stale PR heads, in-progress CI descriptions and stale experiment status.

**Required action:** Use unseen in empirical examples. Keep source-membership modes in documentation only as integrity and evaluation-design distinctions. Update branch and run identifiers from GitHub Actions before publishing any new evidence snapshot.

## P2 — Older PR supersession and branch hygiene

**Finding:** PR #1 retrieval/resolution, PR #3 classical, and PR #5 WDC Block changes have evolved replacements in PRs #8 and #10. PR #6 contains a separate Transformer-training workflow file absent from PR #9's tree.

**Required action:** Close #1, #3 and #5 only after confirming the replacement branch retains their unique paths and checks. Keep #6 open until its standalone train-only workflow is explicitly migrated or intentionally retired.