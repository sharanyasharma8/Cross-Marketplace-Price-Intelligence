# Integration sequence and dependency report

**Shared base:** integration/end-to-end-v1. **Final integration owner:** Account 1. No work in this sequence merges directly to main.

## Required sequence

1. **PR #7 — data foundation.** Integrate official archive provenance, strict loader and split-integrity checks, all 27 source-integrity reports, focused unseen acceptance and the nine-approved / 18-blocked disposition. Preserve original source records.
2. **PR #12 — shared contracts and safeguards.** Reconcile its schema and leakage tests on top of PR #7. Keep OfferFeatures to brand/title/description only, remove price/currency feature profiles, make unseen the safe default and reject seen/half-seen WDC Products pairwise empirical scoring. Preserve PR #7's enhanced data-quality scripts and evidence.
3. **PR #8 — retrieval and entity resolution.** Rebase on the shared contract. Its current retrieval helper already builds model text from brand/title/description only; preserve the newer retrieval, indexing, rule-blocking, clustering, price-aggregation and provenance implementations. Align its schema to the new three-field OfferFeatures contract. Keep WDC Block interpretation tied to the derived query-disjoint query population.
4. **PR #9 — Transformer integration.** Rebase after PR #8 and run exact-head CI. Fix and rerun the DistilBERT/RoBERTa comparison report generation (the failed run called torch.__version() instead of reading the torch.__version__ attribute). Do not claim a comparison winner until report and provenance artifacts are present and inspected.
5. **PR #10 — classical integration.** Rebase after shared safeguards while retaining the newer resumable runner and its existing select_benchmark_configs guard, which already defaults to and accepts only unseen. Preserve feature manifests, split/provenance records and artifact recovery logic. Run only the nine eligible configurations and inspect current-head artifacts before reporting metrics.
6. **PR #2 — final integration verification.** Reconcile the complete branch, remove stale or contradictory examples and verify complete offline CI plus the source-data, WDC Block, Transformer and classical evidence referenced by the integrated documentation. Account 1 makes the final readiness decision and performs any final PR #2 integration to main.

## Rebase and acceptance conditions

Each downstream PR must be refreshed onto the latest integration/end-to-end-v1 after the preceding step. A green earlier-head CI does not validate the rebased head. Require exact-head CI for every PR, then the relevant empirical workflow and reviewed report/artifact where an empirical result is claimed.

The 27 WDC Products cells remain a source-integrity design matrix. Only its nine unseen cells are approved for model scoring. Seen and half-seen cells can be profiled to document upstream defects; they must remain blocked from performance evaluation.

## Older PR dispositions

- **PR #1:** retrieval/resolution replacement is present in PR #8 with evolved code and tests; eligible to close as superseded.
- **PR #3:** classical baseline replacement is present in PR #10 with evolved code and tests; eligible to close as superseded. The empirical benchmark remains incomplete separately.
- **PR #5:** WDC Block runner/data/tests are present in PR #8 with newer implementation and a passing current WDC Block workflow; eligible to close as superseded.
- **PR #6:** keep open until its unique train-transformer workflow is explicitly migrated or retired. PR #9 currently has CI and model-comparison workflows but no equivalent standalone train-only workflow.

## Out-of-scope

Do not merge a workstream into main directly, do not train new models as part of the integration audit, do not change reported empirical metrics, do not score blocked WDC Products cells, and do not infer empirical performance from offline tests.