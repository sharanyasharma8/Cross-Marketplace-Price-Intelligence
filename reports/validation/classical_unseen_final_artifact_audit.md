# Final independent audit — WDC unseen classical benchmark

Status: PASS — 9/9 cells passed; failures: 0; missing: 0.

- Canonical workflow: 48292182515 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515) — success.
- Aggregate artifact: 16307568445 (Link: Link: https://api.github.com/repos/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/artifacts/16307568445) — SHA-256 `fcb3d7067d4582c62c26d51388b27b5e3593c48b5a94c4ad3a820ebe45e3b716`.
- Final aggregation job: `148479811211` — success.
- Source partition reference: workflow `48144220917`, artifact `16207807777`.

## Acceptance checks

- PASS — aggregate manifest and summary files cross checked
- PASS — all 16 prediction bundles per cell
- PASS — canonical manifest sha256 self digest
- PASS — cell identity and official archive provenance
- PASS — checkpoint and feature schema
- PASS — duplicate zip members rejected
- PASS — exact manifest inventory and all file hashes
- PASS — finite scores binary labels and thresholds
- PASS — independent source partition reference
- PASS — per seed summary mean and sample sd recomputed
- PASS — recomputed confusion supports denominators precision recall f1 ap roc fpr fnr
- PASS — seeds models and rules
- PASS — threshold prediction consistency
- PASS — validation selected threshold reused on test
- PASS — zip crc and path safety
- PASS — zip size and github digest

## Cell artifact inventory

| Cell | Artifact | ZIP bytes | ZIP SHA-256 | Bundles | CRC | Audit |
|---|---:|---:|---|---:|---|---|
| `20_large_unseen` | 16292867942 (Link: Link: https://api.github.com/repos/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/artifacts/16292867942) | 114,552,193 | `cb639dee610e9964377f16033c7c9b6b4318f631bae071e1badafcb0674804fd` | 16 | PASS | PASS |
| `20_medium_unseen` | 16283319000 (Link: Link: https://api.github.com/repos/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/artifacts/16283319000) | 48,217,583 | `eb12287a7945fea8f69396dec110fa643f7b8c2816797c21840866c430039e57` | 16 | PASS | PASS |
| `20_small_unseen` | 16284015614 (Link: Link: https://api.github.com/repos/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/artifacts/16284015614) | 30,182,824 | `39646a55d56ca9f0fe72c35eab8eeb7da8639baa8eb75da0429a20d38ab6bc28` | 16 | PASS | PASS |
| `50_large_unseen` | 16304121793 (Link: Link: https://api.github.com/repos/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/artifacts/16304121793) | 122,983,913 | `587197b5b848f873229b9c41a2e90ec98ddf553cc9af6d79c63397668580afea` | 16 | PASS | PASS |
| `50_medium_unseen` | 16291804230 (Link: Link: https://api.github.com/repos/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/artifacts/16291804230) | 49,018,306 | `eb25271f0756f38484adadebe838855c42b0f1e0aecbf57c83e9e4b55ea013e9` | 16 | PASS | PASS |
| `50_small_unseen` | 16289254282 (Link: Link: https://api.github.com/repos/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/artifacts/16289254282) | 35,637,035 | `3fad35cebcd57e971e149c3374bd776da24aeae5618d29106fd7a1e183a8063d` | 16 | PASS | PASS |
| `80_large_unseen` | 16309785189 (Link: Link: https://api.github.com/repos/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/artifacts/16309785189) | 129,797,124 | `00048785e267afacd7ea7f6ec29888ee8f1b840b5f88ecbba24768f4ab8af0a6` | 16 | PASS | PASS |
| `80_medium_unseen` | 16303595902 (Link: Link: https://api.github.com/repos/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/artifacts/16303595902) | 53,246,268 | `090088abf52c61c574bdeb802de27fbc1e06eb80df3fcfe9817b1b36d8a8e975` | 16 | PASS | PASS |
| `80_small_unseen` | 16299090953 (Link: Link: https://api.github.com/repos/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/artifacts/16299090953) | 40,479,891 | `bcbc75e573a5358303bfabe919a277975960bac143eceb0583a33bf08b18298d` | 16 | PASS | PASS |

Every cell had 216 ZIP members: 215 manifest-listed files plus `cell_manifest.json`. The GitHub artifact byte size and SHA-256 digest matched the downloaded bytes. Duplicate member names were rejected; archive paths were checked for absolute/traversal/backslash paths; CRC passed. The manifest `artifact_signature` was checked as a canonical SHA-256 self-digest, not a cryptographic signature. Every payload file size and SHA-256 was rechecked.

Every cell passed all 16 prediction bundles: four deterministic exact-match rules and four learned models over three seeds (12 model/seed bundles). Pair IDs and labels agreed across bundles within each cell; 4,500 test rows (500 positive / 4,000 negative) were verified. Labels and predictions are binary; scores and thresholds finite in [0,1]; validation-selected thresholds are reused for test and predictions equal the frozen threshold rule. Confusion matrices, supports, denominators, precision, recall, F1, AP, ROC-AUC, FPR/FNR and saved seed mean/sample-SD summaries were independently recomputed.

## Shared held-out test populations

| Test partition SHA-256 | Cells sharing population | Ordered pair-ID/label digest |
|---|---|---|
| `258f9b408e715410f07480bf4ad39788a10d5cee1512e322091de43dafae1297` | `80_large_unseen`, `80_medium_unseen`, `80_small_unseen` | `5eb2cf3340d7804d4eb303605952ba855d53246f8279aa1f42a77756e943b86a` |
| `b928d8c5dfe87b6e5a3791387adfa4cb2553bfadaa27340a90521c923825413e` | `50_large_unseen`, `50_medium_unseen`, `50_small_unseen` | `4d3ecb4a6e892f49ec6a9cd5094b33e603a2600617112d54ccd8819074baeee2` |
| `dffda1d118e43609c6f63ba843f44d431b901f79dfc4354e7f255e941a7b8dc8` | `20_large_unseen`, `20_medium_unseen`, `20_small_unseen` | `d2a89013281ce13e2d9e461ec3a1b0cd6925c42749eb95ac9c465a6ec5f1c6ee` |

All three development-size configurations in each 20%, 50%, and 80% unseen family share the same test partition path/hash and identical ordered pair-ID/label digest. This is what the downloaded artifact evidence shows, extending the earlier partial interpretation before large-size artifacts were available. Comparisons within these groups are paired on the same test observations. Do not treat nine configurations or three seeds as independent test populations, and do not pool test rows across populations.

## Aggregate reconciliation

- Aggregate status: `complete`; selected unseen cells: `9/9`; missing: `0`; invalid: `0`.
- Matrix manifest SHA-256: `2423754d5b7bec1aea0cd9bee26b895ef81f0ed4f70ccf8e1d0980a2dc73df27`.
- All five generated aggregate JSONs contain exactly the nine expected variants and were reconciled to the individual cell run signatures and partition hashes.
- The aggregate artifact retains the canonical generated Markdown, matrix manifest and five model/rule aggregate summaries. The final scorecard in `docs/CLASSICAL_UNSEEN_RESULTS.md` is taken from those generated files; the per-seed appendix uses the same aggregate records.

## Source archive provenance limitation

The separate PR #7 source-integrity artifact and the nine cell artifacts agree on official archive SHA-256 and byte-size pins, and all nine cell partition paths/hashes/row counts match the independently retained PR #7 source investigation. However, the three original WDC Products archive ZIP files (20pair, 50pair, 80pair) could not be independently re-downloaded in this execution environment. Their source archive byte-level hashes and ZIP CRCs are therefore not re-verified from a fresh publisher download. These are provenance digests cross-checked across separate workflow evidence, not publisher-authenticated signatures. Official download index: Link: https://webdatacommons.org/largescaleproductcorpus/wdc-products/index.html.

## Scientific and interpretation constraints

- Only the nine unseen configurations are eligible for this report. The 18 seen/half-seen configurations remain blocked by cross-partition offer/pair overlap in the source integrity investigation; they are not repaired or scored.
- Seeds remain 42, 123 and 2026. No test tuning, retuning, retraining or benchmark rerun occurred during this audit.
- The aggregate explicitly marks `test_used_for_model_selection=false` and `full_matrix_complete=false`; the selected unseen subset is not the full 27-cell matrix.
- The manifest self-digest is not a cryptographic signature; source archive digests are not publisher-authenticated signatures.
- Representative FP/FN records and hard-negative diagnostics are heuristic diagnostics from the benchmark artifact, not adjudicated failure labels or production outcomes.
- No model is designated a universal champion. These outputs do not establish production-safe automatic matching or safe automatic merge decisions.

## Per-cell metric / seed detail

Detailed model/rule metrics, per-seed results, fit and test-inference timing, error examples, hard-negative diagnostics and aggregate comparative scorecards are retained in `docs/CLASSICAL_UNSEEN_RESULTS.md`, which incorporates the generated aggregate Markdown.