# Integration sequence and dependency report

**Shared base:** `integration/end-to-end-v1` at `e9d243e15a922ba1fae25c403f17dbf093811482`. **Final integration owner:** Account 1. No direct merge to `main`.

## Required sequence

1. **PR #7 — data foundation.** Integrate exact-head-ready WDC archive provenance, strict loader/split integrity, full 27-cell source investigation, focused unseen acceptance and the 9-approved/18-blocked disposition. Preserve original source records. PR #7 head `b18b299d0521baa6dfc359f34ebcc07fbae9ebe1`; exact-head CI run `48151317498` passed.
2. **PR #12 — shared contracts and safeguards.** Integrate after PR #7. Reconciled head `f190baace8bc269cf97dafd05a9ecd1ef4a33c00` includes PR #7 as the second parent and passed exact-head CI `48284987097` on Python 3.11/3.12. Preserve the three-field OfferFeatures type, identity-only profile, unseen-only empirical selection and verified official unseen manifest.
3. **PR #8 — retrieval and WDC Block.** Rebase on PR #12. Keep the current Account 2 retrieval, indexing, clustering, blocking and price aggregation code; its model-text helper already uses brand/title/description. Align the public schema without reverting domain modules. Fix the remaining Ruff E501 at `scripts/run_pairwise_experiment.py:214` on head `a48043c81cedc03b7437e8fc010b1c19dc316bc9`, then rerun exact-head CI and current WDC Products/WDC Block checks. Keep WDC Block interpretation derived-query-disjoint.
4. **PR #9 — Transformer integration.** Rebase after PR #8. Preserve checkpoint/provenance and report recovery. The original report was recovered from the existing run artifact in workflow `48285035760` without training or held-out test scoring. Current head `b0b04d782c269514b3717bc3e6e64daa45959d79` still needs independent exact-head CI after the automated recovery commit. Inspect recovered report/provenance; do not run a new model comparison as part of this integration step.
5. **PR #10 — classical integration.** Rebase while retaining the newer resumable runner, seed/shard provenance, artifact inspector and unseen-only selector. Current head `9c6a549b154ab8d86c3ec88d2598a4fb592afec1` needs Ruff I001 repair in `scripts/inspect_classical_artifact.py` and exact-head CI. The current nine-cell empirical matrix is incomplete (0/9); do not claim scores until all nine eligible unseen cells have complete provenance-backed artifacts.
6. **PR #2 — final integration.** After PRs #7, #12, #8, #9 and #10 are reconciled, rerun the integrated suite and inspect the evidence/artifact lineage referenced by the project documentation. Refresh the release report. PR #2 remains open/draft and targets `main`; Account 1 owns the final readiness and merge decision.

## Acceptance and rebase rules

- Rebase each downstream PR after the preceding contract dependency is integrated on `integration/end-to-end-v1`. Green checks on older heads do not validate rebased heads.
- Require exact-head CI after each rebase. Require empirical workflow evidence plus complete artifact/provenance inspection before reporting benchmark results.
- Only the nine WDC Products unseen configurations may be scored. Seen/half-seen may be profiled for source integrity but remain blocked from performance evaluation.
- Keep WDC Block metrics labelled as derived query-disjoint; do not present them as untouched original test results or state that the 99.5% validation target was met.
- Treat test execution, data profiling, empirical model evaluation, report recovery and artifact inspection as distinct evidence types.

## Superseded PRs

- PR #1 closed as superseded by PR #8.
- PR #3 closed as superseded by PR #10; the classical scorecard remains incomplete.
- PR #5 closed as superseded by PR #8.
- PR #6 remains open/draft until its unique train-only Transformer workflow is migrated or intentionally retired.

## Boundaries

No work in this sequence changes empirical metrics, retrains models, modifies source rows, scores blocked WDC Products cells, merges directly to `main`, or treats offline tests as empirical evidence.