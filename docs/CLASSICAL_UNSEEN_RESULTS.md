# Classical unseen baseline execution and legacy-artifact audit

**Status: empirical acceptance incomplete. No scores from the cancelled run are admitted to the current report.**

## Approved evaluation scope

Only the nine unseen configurations are eligible: 20%, 50%, and 80% corner-case levels crossed with small, medium, and large development splits. Every eligible cell uses exactly seeds 42, 123, and 2026.

The 18 seen and half-seen configurations remain excluded because the source-integrity audit found cross-partition offer/pair overlap in all 18. No source rows are removed, filtered, reassigned, or regenerated to make those cells eligible. Predictive inputs remain identity-only: brand, title, and description. IDs, labels, source/split metadata, hard-negative flags, price, currency, and other non-identity metadata are excluded. Vocabularies and model parameters are fit on training data only; candidate selection, early stopping, and thresholds are validation-only. Models and policies are frozen before held-out test scoring. No significance claim is based on three seeds.

## Legacy experiment and artifact

- Empirical workflow: [run 48143529296](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48143529296), cancelled at its 360-minute job limit during the nine-cell execution step.
- Source commit: 3159ca6bb7cadbbdc4f5193df861f13e44488b0a.
- Uploaded artifact: classical-wdc-unseen-16, artifact ID 16239210573, 20,697,037 bytes.
- ZIP SHA-256: d032a7a20d68eff3b1307edba5ed26fa3a77449a60cc41e5a3a7e6196798f8d0; 290 members.
- Follow-up inspection workflow: [run 48283890962](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48283890962); audit artifact ID 16272398102.

The ZIP digest was independently recomputed and matched the artifact metadata. The top-level matrix_manifest.json reports status running, 9 expected unseen variants, and only these 3 completed variants:

| Cell | Result/progress run signature | Train partition SHA-256 | Validation partition SHA-256 | Test partition SHA-256 |
|---|---|---|---|---|
| 20_small_unseen | 239e60435b71cf3747be4e62a0a732067995e18c8b98dd5cfe13e8f8de717cbd | a35844ffea515ec50e9447523f8cb41d336eaeb651a9386c31cc96c8de8821b7 | 0dc43fadc5754e18c3fbaaf34977e0b91d8cc825e664039e0f527c617df0fdfe | dffda1d118e43609c6f63ba843f44d431b901f79dfc4354e7f255e941a7b8dc8 |
| 20_medium_unseen | bdfecde49286330fb9b7f72f3a3a9a8f7791c78de1c9764c7cdb0366e14fe4a1 | 0eeb6d98bf0917c867bc8cc91a03fe2346e4c611cf36557604a24516d35f6313 | aa42500c744431439bb01f4756b5ef5067275f2c75e06c888a18ac73fef11eda | dffda1d118e43609c6f63ba843f44d431b901f79dfc4354e7f255e941a7b8dc8 |
| 20_large_unseen | 2d82c8b212b75babe41da3f9f4107677ca5327f56c898a625b422ecd9fb41c46 | e97cc0d6e97db9e4541c416828b99fa548feb3578d2887dd95e79fbfb429afba | 216f72296e1619632bad145b5924b0272a73ff358fded3c6cd7b7e54d1e2501c | dffda1d118e43609c6f63ba843f44d431b901f79dfc4354e7f255e941a7b8dc8 |

Each of these three cells points to the pinned 20pair archive (20,500,888 bytes; SHA-256 7d23e706ed56d5e4ae53088251240725492a3b1e7425e3cee379c0edb1044d25; ZIP CRC passed). Result and progress signatures match. Each result lists exactly the three required seeds for each legacy learned model: combined tfidf, magellan_random_forest, and xgboost.

For each completed legacy cell, 13 test metric records were checked (four exact-match rules plus three seeds for each of three learned models). Every record reported 4,500 test pairs, 500 positives, and 4,000 negatives; confusion totals, class supports, precision/recall/FPR/FNR denominators, and the number of listed FP/FN error records were internally consistent. This is a structural audit only; old model scores are not accepted for reporting.

The remaining cell disposition is:

| Cell | Legacy artifact state |
|---|---|
| 50_small_unseen | variant_progress.json only; status running, stage started; no completed result bundle |
| 50_medium_unseen | no cell files |
| 50_large_unseen | no cell files |
| 80_small_unseen | no cell files |
| 80_medium_unseen | no cell files |
| 80_large_unseen | no cell files |

**Disposition: 3 result JSONs structurally complete; 0 fully reproducible/evidence-complete cells; 6 cells without a completed result JSON.** The 290-file count is not a cell-completion count.

### Why the three completed legacy cells are not reusable

The legacy upload retained JSON summaries but omitted fitted joblib models, full test-prediction predictions.jsonl files, and PR-curve/confusion-matrix PNG diagnostics for each exact rule and learned-model seed. It also had no signed per-cell artifact manifest or per-file SHA-256 inventory. Its models have one combined word/character TF-IDF baseline rather than the separately fit word-only and character-only baselines now required, and the old files have no per-seed timing or bounded representative FP/FN export. They therefore cannot be reused in the new nine-cell report, even though their result JSON metrics pass the structural denominator/error-count audit.

## Current canonical implementation

PR #10 remains the canonical branch; PR #11 is only a reference for the three specifically requested changes. The current PR #10 implementation contains:
1. Independent word-only and character-only TF-IDF + Logistic Regression models, with vocabularies fitted from training data only.
2. Per-seed fit time including validation selection, test inference time, milliseconds per pair, and pairs per second.
3. Bounded representative false-positive and false-negative examples for each learned model and exact-match rule, while retaining the complete raw error record separately.

The feature boundary remains identity-only. PR #11's structured-feature Logistic Regression leaderboard model and price-aware ablation are not part of PR #10.

The benchmark workflow shards the nine approved cells into independent matrix jobs (at most three concurrently), signs per-cell result files, uploads each cell's full directory, and aggregates only verified complete cells. The aggregate records missing/invalid cells and cannot emit the final report unless all nine unseen cells verify. The cache uses a content-derived restore prefix and unique run/attempt save key so partial or completed state can be restored and then re-verified without relying on immutable cache keys. The per-cell Actions artifacts retain complete outputs for 90 days.

The artifact-review workflow uses a completed-workflow trigger or an explicit manual run_id, validates that the selected run is completed and belongs to the canonical empirical workflow/branch, and performs no arbitrary polling or hardcoded historical-run selection.

## Current verification and release gate

The supplied CI run [48273413140](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48273413140) passed the two Python quality jobs on the supplied earlier SHA 3a9103d9546ac21bf2b220951bd595cdc71cf632; that SHA is not the current PR #10 head. At the actual PR head before this closeout (ed58989dc27984046e46ae8334683826a82d3a0f), the latest CI run [48286695646](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48286695646) passed lint but failed the formatter check in six files, preventing mypy and pytest from running. The empirical workflow [48286695711](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48286695711) therefore skipped all nine cell jobs and its aggregator correctly recorded 0/9 current-run cells.

No final nine-cell empirical report is published here. The 18 ineligible configurations remain unscored. PR #10 must remain draft until the updated exact head passes Ruff lint/format, strict mypy, classical regression tests on Python 3.11 and 3.12, and all nine newly signed cell artifacts pass the current verifier. No statistical significance claim will be made from three seeds.
