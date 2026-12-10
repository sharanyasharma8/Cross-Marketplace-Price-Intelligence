# Integration sequence and release dependency report

**Repository:** `sharanyasharma8/Cross-Marketplace-Price-Intelligence`  
**Integration branch:** `integration/end-to-end-v1`  
**Integration HEAD at this audit:** `fd04f90fbfd78a7714ad521be7bc1195337e996e`  
**Release PR:** [#2](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/2), open/draft, integration head against `main`.  
**Main HEAD:** `0eb1532f21bf63e092b3b8befd8193f3527fe5e1`; unchanged.

## Integration decision and ordering

The integration branch is assembled in dependency order: official source and split integrity first; shared identity-only contracts next; retrieval/resolution and price safeguards; Transformer and classical benchmark implementations; archive/cache and model-provenance hardening; finally independent classical artifact audit and evidence publication.

Only changes reviewed against the current integration tip are integrated. Account-specific technical reports remain with their owners. Account 1 owns only the README and project-level release documents; this file does not replace WDC Block, classical benchmark, or Transformer technical reports.

## Integrated PR chronology

| PR | Workstream and integration scope | Merge commit | Acceptance note |
|---|---|---|---|
| #7 | Official WDC Products source investigation, data download/validation and source integrity | `ceb7a7d77f1dfbb65f66c96134e284808549712a` | Nine unseen cells pass source integrity; 18 seen/half-seen cells blocked. |
| #12 | Shared identity-only feature contract and unseen-only evaluation safeguards | `3cd0351fc98627040ee987e0033c9d2d8badd761` | Brand/title/description only; IDs/labels/price/currency/source metadata excluded from predictive features. |
| #8 | Retrieval, pairwise resolution, clustering and observed-price analysis foundation | `babf4e6f47e0f9b1f2120b8b73c356445f520425` | Conservative resolution/price architecture and retrieval implementations integrated. |
| #9 | Transformer implementation, model comparison and report recovery | `626c936d837cea4ef05d191d9cbce31b4f8baeea` | Historical empirical result is negative; report recovery is not a new model experiment. |
| #10 | Classical baselines, resumable nine-cell unseen workflow and artifact output | `430e625117f688b886eee5c1fe4b308f8b178f3e` | Benchmark implementation and workflow integrated; final evidence audit was completed later by PR #17. |
| #16 | Archive extraction marker collision and cache integrity hardening | `c55faee0ade137038bb00a46bd209d3d17a99159` | Atomic sibling marker, exact cache inventory/hash checks and extraction boundary regressions. |
| #15 | Transformer immutable revision/checkpoint, validation-policy and report-finalization hardening; conservative price clustering | `9e44fee7ab183f661150f57d6df299dd46def8c9` | Revision/checkpoint hashes, validation-only policy, report-manifest integrity and cluster conflict checks. |
| #19 | Additional Transformer partition/source provenance and legacy checkpoint reuse hardening | `5687fb1fbf477445eb076ffed890450bf9c29240` | Requires source hashes and partition identity; strict revision and checkpoint compatibility. |
| #17 | Final independent classical nine-cell artifact audit, dependence analysis, and Account 3 report | `fd04f90fbfd78a7714ad521be7bc1195337e996e` | Final nine unseen-cell report and machine-readable/Markdown audit integrated after exact-head CI and review. |

PR #13 was closed unmerged at Account 2's recommendation. Its K=200 WDC Block result is supplementary research and below the 99.5% validation target. PR #6 was closed unmerged as superseded; its unique Transformer training workflow remains manual-dispatch-only. Other earlier account branches/PRs were closed or superseded by the above integrated paths. None was merged directly to `main`.

## Dependencies and scientific boundaries

### 1. WDC Products source and shared identity contract

WDC Products and WDC Block are distinct benchmark tasks. WDC Products pairwise matching evaluates identity-based product matching; WDC Block evaluates retrieval/candidate generation.

The WDC Products source-integrity investigation examined all 27 configurations across 20/50/80 corner-case proportions, small/medium/large development splits, and seen/half-seen/unseen evaluation modes. Only nine unseen configurations passed offer-ID, pair-ID, unordered-pair and unseen membership checks. Eighteen configurations (all seen and half-seen) remain blocked because the original source archives contain cross-split overlap. The source records have not been deleted, filtered, rewritten, reassigned or regenerated to obtain eligibility.

The canonical predictive allow-list is brand, title and description. Price/currency, IDs, product entity IDs, labels, hard-negative flags, source fields and partition metadata are retained only for data integrity, evaluation or price-analysis purposes, not as predictive features.

### 2. Classical nine-cell evidence

The canonical empirical workflow is [48292182515](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515), source revision `48f98111814156afd970c16333fa89bbcba517a1`.

Final aggregate:
- Artifact ID `16307568445`.
- ZIP SHA-256 `fcb3d7067d4582c62c26d51388b27b5e3593c48b5a94c4ad3a820ebe45e3b716`.
- Matrix signature `65c4ad6e2a08e73462ace5954c7f97c3a959a8511cfb8555d8800f2827d7eac0`.
- Nine of nine selected unseen cells, no missing/invalid selected cells.
- The aggregate explicitly records `full_matrix_complete=false`, because the 18 seen/half-seen configurations remain excluded.

The nine cell ZIPs were independently downloaded and verified for GitHub artifact hash and ZIP CRC, duplicate/safe member paths, exact 216 member count, manifest inventory, canonical manifest self-digest, per-file size/SHA-256, run/result/progress identity, source/archive and partition provenance pins, all prediction bundles, validation-threshold reuse and recomputed test metrics. Every cell contains 4,500 test pairs (500 positive and 4,000 negative) and 16 bundles.

The aggregate has 108 learned-model/seed bundles (word TF-IDF, character TF-IDF, Magellan Random Forest and XGBoost × nine cells × three seeds) and 36 deterministic exact-rule bundles (brand, brand-and-title, model number, title). The total is 144 bundles; test and validation scorecards are both retained.

The nine cells do not form nine independent test samples. They share three held-out populations:
- The 20% small, medium and large configurations share test partition SHA `dffda1d118e43609c6f63ba843f44d431b901f79dfc4354e7f255e941a7b8dc8` and ordered pair-ID/label digest `d2a89013281ce13e2d9e461ec3a1b0cd6925c42749eb95ac9c465a6ec5f1c6ee`.
- The three 50% configurations share test partition SHA `b928d8c5dfe87b6e5a3791387adfa4cb2553bfadaa27340a90521c923825413e` and ordered population digest `4d3ecb4a6e892f49ec6a9cd5094b33e603a2600617112d54ccd8819074baeee2`.
- The three 80% configurations share test partition SHA `258f9b408e715410f07480bf4ad39788a10d5cee1512e322091de43dafae1297` and ordered population digest `5eb2cf3340d7804d4eb303605952ba855d53246f8279aa1f42a77756e943b86a`.

These are paired comparisons within each percentage family. Three seeds provide descriptive variability only. No significance test or inference from independent replications is claimed.

The final Account 3 technical report is `docs/CLASSICAL_UNSEEN_RESULTS.md`; final audit records are `reports/validation/classical_unseen_final_artifact_audit.json` and `reports/validation/classical_unseen_final_artifact_audit.md`. The older interim audit files were removed.

**Source provenance limitation:** the original three WDC source archive ZIP bytes were not independently re-downloaded and rehashed during this cell-artifact audit. Their byte-size and SHA pins are cross-checked against the separate source-integrity investigation and cell provenance, but are not publisher-authenticated signatures. The manifest's `artifact_signature` is a canonical SHA-256 self-digest, not a cryptographic signature.

### 3. WDC Block candidate generation

WDC Block is evaluated separately. Thirteen left-query IDs overlapped between original validation and test files, so the held-out results use a derived query-disjoint population and must not be presented as untouched official-test measurements.

At K=50, word plus character TF-IDF achieved 96.95% validation pair completeness and 96.58% derived held-out pair completeness. The 99.5% validation target was not met. The supplementary K=200 lexical/hybrid result was 130/131 validation pairs (99.24%), also below target; 495/497 on the derived test population is not a new independent official holdout. PR #13 remains closed unmerged. K=200 does not solve the K=50 validation target failure.

### 4. WDC Products Transformer and price-resolution pipeline

The WDC Products Transformer pins `distilbert-base-uncased` to immutable commit `12040accade4e8a0f71eabdb258fecc2e7e948be`; model-comparison RoBERTa uses immutable revision `e2da8e2f811d1448a5b465c236feacd80ffbac7b`. Checkpoint reuse checks model/training configuration, requested/resolved revision, training summary digest, checkpoint state, tokenizer and backbone files, and source partition hashes. Calibration and match/review/reject policy selection use validation data only and are persisted before test loading.

The historical Transformer report digest mismatch remains preserved and explicitly excluded. Actual report SHA-256 is `9836ecfb008576cf758250ccbcf257e64828de0658c7cff79f7995af224f5be5`; the original manifest recorded `4f7fdff934f099ce0841789df4b717bacb000b741ba58d91433a8ddf72f4dc7a`. The original report and manifest were not rewritten. `artifacts/wdc_products_pairwise_historical_hash_reconciliation.json` says `historical_unreconciled_excluded_from_reproducibility_verified_acceptance`. There was no retraining, recalibration, retuning or test reopening to mask the mismatch.

The historical empirical result is negative: 213/500 positive pairs retrieved at K=50 (42.6%), zero automatic matches, selective pairwise precision/recall/F1 all zero, 1,861 review and 2,639 reject, 1,000 singleton clusters for 500 true entities, B-cubed F1 0.6667, pairwise clustering F1 zero. No successful product-resolution claim is made.

Price aggregation uses observed offers only, separated by currency. No FX conversion, fabricated seller counts, inferred historical prices or live marketplace price claims are permitted. Duplicate offer snapshots with inconsistent identity/price/currency/seller fail closed. Price-bearing clustering uses constrained union-find or complete linkage and rejects unconstrained connected components.

## Archive extraction and cache review

PR #16's extraction fix creates the completion marker atomically using a unique temporary file beside the output, so a legitimate archive member named `.extracted.tmp` is preserved. Cache reuse verifies exact file and directory inventory and per-file hashes. Regressions cover marker collisions, file/directory prefix conflicts, case-insensitive/Unicode collisions, unexpected files, duplicate marker JSON keys, injected symlinks and partial extraction cleanup. The fix was integrated at `c55faee0...`.

## Exact integration-tip software acceptance

Final integration push CI: [48550938912](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48550938912), exact HEAD `fd04f90...`.

| Job | Python | Result |
|---|---|---|
| Quality | 3.11 | Ruff lint/format pass; strict mypy pass; 332 passed, 1 skipped |
| Quality | 3.12 | Ruff lint/format pass; strict mypy pass; 332 passed, 1 skipped |
| FAISS exact parity | 3.12 | 1 passed against NumPy fallback |

Both quality jobs performed fresh checkout, lockfile verification, locked install, pinned runtime installs, lint, formatting, type check and lightweight tests. The one skip in each quality suite is optional FAISS test coverage; the separate FAISS job installed the backend and passed exact parity.

The PR #17 rebased exact-head checks also passed on its six-file Account 3 delta before merge: run [48550490823](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48550490823).

## Remaining acceptance sequence

1. Run `.github/workflows/wdc-focused-data-acceptance.yml` against current final integration HEAD. The workflow downloads 80pair and checks archive hash/CRC, rows/labels, partition provenance, unseen entity membership, zero cross-split offer/pair overlap, canonical Offer schema and identity feature allow-list. No successful run on `fd04f90...` has yet been verified.
2. Run the README's documented clean-checkout official-data acquisition/profile smoke on that same tip. Current CI verifies clean checkout, locked install and offline suite but not this full source-data reproduction.
3. Review the three project-level Account 1 documents in PR #14 against the just-integrated technical evidence and ensure all paths resolve.
4. Run exact PR #14 head CI (Python 3.11/3.12 and FAISS), merge PR #14 into integration only, then rerun CI on the resulting new integration head.
5. Refresh PR #2 description to that resulting integration SHA and its exact final acceptance; leave it draft while any final gate remains. Never merge it to `main` without explicit authorization.

**Release status: implementation and current software CI pass; eligible unseen empirical artifacts are complete and audited; final focused data acceptance and full clean-checkout reproduction remain open.** No production matcher, successful Transformer resolution, WDC Block target pass, 27-cell benchmark completion, or live marketplace price service is claimed.


---

## Final closeout sequence — 10 December 2026

This section supersedes the earlier pending-gate snapshots above.

### Completed in dependency order

1. **PR #17 final classical evidence**: Account 3's final nine-cell audit JSON/Markdown and owned `docs/CLASSICAL_UNSEEN_RESULTS.md` were updated and reviewed. The PR was rebased onto integration `5687fb1fbf477445eb076ffed890450bf9c29240`, its exact six-file tree delta and CI run [48550490823](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48550490823) passed, then merged into integration at `fd04f90fbfd78a7714ad521be7bc1195337e996e`.
2. **PR #14 project-level documentation**: the README, project evidence status and integration sequence were rebased onto the PR #17 merge, refreshed, and reviewed as exactly three documentation paths. PR CI [48551958840](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48551958840) passed Python 3.11/3.12 quality and FAISS parity. PR #14 was merged into integration at `fcee5a860274e49ed1d8e697c3dd8f59defe7f18`.
3. **Final WDC focused acceptance trigger**: the focused workflow received a display-only `run-name` so its existing push-on-workflow-file-change path could be exercised. No validation condition or test assertion was changed. The focused run [48552458099](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48552458099) passed on source revision `f157167e51415ceaf42b385be18dc49496b13d3c`.
4. **Final exact-head software CI**: run [48552458268](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48552458268) passed on the same revision: Python 3.11 and 3.12 each passed Ruff lint/format, strict mypy and 332 tests with one optional FAISS-dependent skip; dedicated FAISS/NumPy parity passed one test.

### Focused WDC source acceptance detail

Run 48552458099 used a fresh GitHub Actions checkout and Python 3.11.18. It installed the locked runtime, downloaded and extracted the official 80pair archive, ran the approved 80pair/small/unseen profile, and asserted source identity, split provenance, unseen membership, canonical schema and identity-only features.

- Downloaded archive: 21,985,075 bytes; SHA-256 `b2044939cee5ea6f12148a2f3551508de3cb77660dfc91767c44daaf9d8a9c4a`; ZIP CRC passed. The downloaded bytes matched the pinned SHA and size; publisher authentication is not claimed.
- Rows: 2,500 train, 2,500 validation, 4,500 test.
- Labels (negative/positive): train 2,000/500; validation 2,000/500; test 4,000/500.
- All partition source hashes matched the pinned configuration.
- Cross-split offer-ID, pair-ID and unordered-pair overlap: zero.
- Entity membership: zero of 500 test entities overlapped the development entities.
- Identity feature checks: 19,000 offer endpoint occurrences.
- Canonical Offer fields and three-field OfferFeatures allow-list passed.
- No model training or test scoring was run.

Report-only acceptance artifact: ID `16407349908`, name `wdc-focused-acceptance-7`, ZIP SHA-256 `add1e5a16c957b1ee7824ad7d974616875c4ce301fb5a5fe9d9d1d8692cb0218`. It contains `acceptance_summary.json`, `data_quality_report.json` and `data_quality_report.md`.

### Final integration status and unresolved empirical findings

The final software, clean-checkout installation, focused source acceptance, independent artifact audit, and project documentation gates have passed. The remaining negative empirical findings are part of the final release evidence and are not represented as green acceptance:
- WDC Block K=50 validation pair completeness is 96.95%; K=200 supplementary lexical/hybrid validation is 99.24%. Both miss the 99.5% validation target. The held-out comparisons use a derived query-disjoint population and are not untouched original official-test results.
- The Transformer historical WDC Products run achieved 42.6% candidate recall at K=50, zero automatic matches, zero selective pairwise F1 and zero pairwise clustering F1. The report/manifest digest mismatch remains preserved and excluded from reproducibility-verified acceptance.
- Only the nine unseen classical cells are eligible. Eighteen seen/half-seen configurations remain source-integrity blocked. The nine eligible cells share three paired test populations, not nine independent samples; three seeds support descriptive variability only.
- The original three WDC source archive ZIPs were not all independently re-downloaded during the classical cell audit. The focused workflow subsequently downloaded and rehashed the 80pair ZIP, but does not re-download the 20pair and 50pair ZIPs. The archive hashes are not publisher-authenticated signatures.
- Observed prices are only those present on offer records, summarised separately by currency, with no FX conversion or live-price inference.

### Release disposition

The integration is a documented and reproducible **research release candidate for technical review**. It is not a production-ready matcher or a performance-approved product-resolution system. The WDC Block target miss and negative Transformer result remain visible.

PR #2 is open and draft against `main`. Main remains at `0eb1532f21bf63e092b3b8befd8193f3527fe5e1` and has not been modified by these integration merges. Do not merge PR #2 to main without explicit authorization.
