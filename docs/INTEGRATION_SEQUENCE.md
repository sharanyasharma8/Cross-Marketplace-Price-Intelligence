# Integration sequence and dependency report

**Shared integration base:** `integration/end-to-end-v1` (`e9d243e15a922ba1fae25c403f17dbf093811482`). **Final integration owner:** Account 1. No PR in this sequence merges directly to `main`.

## Required integration sequence

1. **PR #7 — data foundation.** Integrate official archive provenance, strict loader/split integrity, the complete 27-cell source investigation, focused unseen acceptance and the nine-approved / 18-blocked disposition. Keep original source records unchanged. PR #7 is open, ready for review and exact-head CI passed on `b18b299d0521baa6dfc359f34ebcc07fbae9ebe1` (run `48151317498`).
2. **PR #12 — shared contract and safeguards.** Integrate the reconciliation branch based on PR #7 and its identity-only schema hardening. `OfferFeatures` contains only brand/title/description; empirical WDC Products pairwise selection is unseen-only; the full 27-cell source-integrity matrix remains documented but 18 cells stay blocked. Code head `0da4aef5b33a1790a44a64125efecf935e864333` passed exact-head CI run `48284339508` on Python 3.11 and 3.12 (Ruff lint/format, mypy, 156 tests each). PR #12 is open/draft at the time of this snapshot.
3. **PR #8 — retrieval and entity resolution.** Rebase after the shared contract is integrated. Preserve the current retrieval helper, indexing, clustering, rule-blocking and observed-price logic. Its current model-text helper already uses brand/title/description only; align the public OfferFeatures type to the strict schema without overwriting the newer Account 2 modules. Then rerun exact-head CI, WDC Block and any WDC Products checks under unseen-only.
4. **PR #9 — Transformer integration.** Rebase after PR #8. Preserve the current training/checkpoint and comparison artifact controls. Current latest CI fails Ruff formatting in three files (`48283788823`). The report-recovery workflow (`48283789212`) fetched the prior artifact but rejects it because the stored comparison configuration SHA-256 does not match the current configuration. Reconcile exact config provenance, fix formatting, and rerun exact-head CI/recovery. There is no verified DistilBERT/RoBERTa report or backbone winner yet.
5. **PR #10 — classical integration.** Rebase while preserving the newer resumable runner, artifact inspector, shard provenance, feature manifest and existing unseen-only `select_benchmark_configs()` guard. Current latest CI fails import sorting (`I001`) in `scripts/inspect_classical_artifact.py` and `src/product_resolution/classical/shards.py` (`48283974927`). The completed artifact inspection (`48283890962`) reports 0/9 fully verifiable cells, three internally complete result JSONs but missing required per-seed artifacts, and a producer matrix manifest still marked `running`. Fix imports, rerun exact-head CI, and do not claim empirical completion until all nine unseen cells have complete, provenance-matched outputs.
6. **PR #2 — final integration verification.** After PRs #7, #12, #8, #9 and #10 are reconciled on `integration/end-to-end-v1`, verify the full offline suite and every referenced empirical artifact against its exact source commit and dataset lineage. Refresh the project evidence status and release documentation. Account 1 retains final integration and merge ownership.

## Rebase and acceptance conditions

- Rebase each downstream branch only after its upstream contract dependency is accepted on `integration/end-to-end-v1`.
- A passing CI run on an old head does not validate a rebased head. Require an exact-head run for every PR after its rebase.
- Keep source-integrity profiling separate from empirical model scoring. Only the nine WDC Products unseen configurations may be scored; seen/half-seen remain blocked.
- Keep WDC Block results labelled as derived query-disjoint; do not present them as untouched official test performance or claim the 99.5% validation target was met.
- Keep offline tests, artifact inspection, and empirical benchmark completion as separate evidence categories.

## Older PR dispositions

- **PR #1:** closed as superseded by PR #8; its evolved retrieval/resolution paths and tests are present in the newer implementation.
- **PR #3:** closed as superseded by PR #10; its evolved classical implementation is present. Its empirical benchmark is still incomplete separately.
- **PR #5:** closed as superseded by PR #8; the WDC Block implementation is present and its workflow passed, with the derived query-disjoint caveat preserved.
- **PR #6:** remains open/draft because `.github/workflows/train-transformer.yml` is still unique relative to PR #9's current workflows. Close it only after that train-only workflow is explicitly migrated or retired.

## Explicit boundaries

Do not merge any workstream directly to `main`; do not retrain models or change empirical metrics as part of integration; do not score blocked WDC Products cells; do not infer empirical performance from offline tests; do not promote incomplete or provenance-mismatched artifacts into results.