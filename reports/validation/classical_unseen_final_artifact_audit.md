# Final independent classical unseen artifact audit

**Status: PASS — 9 of 9 approved unseen artifacts independently verified.** This audit does not claim completion of the 27-cell design.

- Canonical workflow: [48292182515](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515)
- Source branch revision: `48f98111814156afd970c16333fa89bbcba517a1`
- Final aggregate artifact: `16307568445`, ZIP SHA-256 `fcb3d7067d4582c62c26d51388b27b5e3593c48b5a94c4ad3a820ebe45e3b716`
- Aggregate matrix signature: `65c4ad6e2a08e73462ace5954c7f97c3a959a8511cfb8555d8800f2827d7eac0`
- Selected scope: nine unseen cells; 18 seen/half-seen cells remain blocked; `full_matrix_complete=false`.

## Cell artifact inventory

| Cell | Artifact ID | ZIP bytes | ZIP SHA-256 | Test pairs | Verified bundles | Result |
|---|---:|---:|---|---:|---:|---|
| 20_small_unseen | 16284015614 | 30,182,824 | `39646a55d56ca9f0fe72c35eab8eeb7da8639baa8eb75da0429a20d38ab6bc28` | 4,500 | 16 | PASS |
| 20_medium_unseen | 16283319000 | 48,217,583 | `eb12287a7945fea8f69396dec110fa643f7b8c2816797c21840866c430039e57` | 4,500 | 16 | PASS |
| 20_large_unseen | 16292867942 | 114,552,193 | `cb639dee610e9964377f16033c7c9b6b4318f631bae071e1badafcb0674804fd` | 4,500 | 16 | PASS |
| 50_small_unseen | 16289254282 | 35,637,035 | `3fad35cebcd57e971e149c3374bd776da24aeae5618d29106fd7a1e183a8063d` | 4,500 | 16 | PASS |
| 50_medium_unseen | 16291804230 | 49,018,306 | `eb25271f0756f38484adadebe838855c42b0f1e0aecbf57c83e9e4b55ea013e9` | 4,500 | 16 | PASS |
| 50_large_unseen | 16304121793 | 122,983,913 | `587197b5b848f873229b9c41a2e90ec98ddf553cc9af6d79c63397668580afea` | 4,500 | 16 | PASS |
| 80_small_unseen | 16299090953 | 40,479,891 | `bcbc75e573a5358303bfabe919a277975960bac143eceb0583a33bf08b18298d` | 4,500 | 16 | PASS |
| 80_medium_unseen | 16303595902 | 53,246,268 | `090088abf52c61c574bdeb802de27fbc1e06eb80df3fcfe9817b1b36d8a8e975` | 4,500 | 16 | PASS |
| 80_large_unseen | 16309785189 | 129,797,124 | `00048785e267afacd7ea7f6ec29888ee8f1b840b5f88ecbba24768f4ab8af0a6` | 4,500 | 16 | PASS |

Each test partition contains 500 positive and 4,000 negative pairs. Each cell contains the four approved learned baselines at seeds 42, 123 and 2026 plus four deterministic exact-match rules.

## Independently checked conditions

For every cell, Account 1 checked:
- Downloaded ZIP SHA-256 against the GitHub artifact metadata; ZIP CRC; duplicate member and unsafe path rejection.
- Exact 216-member inventory (215 manifest-listed payload files plus root manifest).
- Manifest canonical SHA-256 self-digest, and every payload file size and SHA-256.
- Cell, mode, archive identity, partition paths/hashes/counts, run/progress/result identity and approved configuration identity.
- Identity-only brand/title/description feature contract; exact model/rule/seed inventory.
- Sixteen prediction bundles, binary labels, finite [0,1] scores, pair-ID order and within-cell label consistency.
- Validation-selected threshold exactly reused for test; threshold/prediction consistency.
- Recomputed test support, confusion matrix, precision, recall, F1, average precision, ROC-AUC, false-positive rate and false-negative rate.
- Cross-check of the aggregate scorecard against 108 learned-model/seed bundles and 36 exact-rule bundles (144 bundles total), including test and validation metric records.

The manifest field `artifact_signature` is a canonical SHA-256 self-digest. It is not a cryptographic signature.

## Held-out population dependence

The nine cells correspond to **three** held-out test populations. Within each percentage group, all three development sizes have the same test partition hash and identical ordered pair-ID/label digest. They are paired comparisons, not independent test samples.

| Group | Cells | Test partition SHA-256 | Ordered pair-ID/label SHA-256 |
|---|---|---|---|
| 20% | 20_small, 20_medium, 20_large | `dffda1d118e43609c6f63ba843f44d431b901f79dfc4354e7f255e941a7b8dc8` | `d2a89013281ce13e2d9e461ec3a1b0cd6925c42749eb95ac9c465a6ec5f1c6ee` |
| 50% | 50_small, 50_medium, 50_large | `b928d8c5dfe87b6e5a3791387adfa4cb2553bfadaa27340a90521c923825413e` | `4d3ecb4a6e892f49ec6a9cd5094b33e603a2600617112d54ccd8819074baeee2` |
| 80% | 80_small, 80_medium, 80_large | `258f9b408e715410f07480bf4ad39788a10d5cee1512e322091de43dafae1297` | `5eb2cf3340d7804d4eb303605952ba855d53246f8279aa1f42a77756e943b86a` |

Do not pool across these populations or treat the nine configurations as nine independent test samples. Three seeds provide descriptive variability only; no significance test is supported.

## Source provenance and limitations

The independent WDC source-integrity reference is workflow `48144220917`, artifact `16207807777` (`wdc-pairwise-investigation-40`), SHA-256 `ae7aa744894768a31c1123e071694f3ce756233bcd390ee60d203fb3070237bc`, 21,342,847 bytes, CRC passed. Its source investigation found nine unseen cells integrity-passed and 18 seen/half-seen cells blocked.

**Archive re-download limitation:** the three original WDC source archive ZIP bytes were not independently re-downloaded and rehashed during this audit. Archive digests/sizes were cross-checked against the separate source-integrity artifact and cell provenance. These are provenance pins, not publisher-authenticated signatures.

No test tuning, source-row filtering/reassignment, threshold modification, champion selection or rerun of completed cells was performed to make the audit pass. The nine-cell report is descriptive; the 18 blocked configurations remain unscored.