# WDC Products classical unseen benchmark — interim independent artifact audit

**Status: PARTIAL — seven of nine cells independently audited.** This is not the final scorecard.

Canonical matrix workflow: [48292182515](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515).

## Approved design

Only the nine unseen configurations (20%, 50%, 80% corner-case levels × small, medium, large) are eligible. Seeds are exactly 42, 123, and 2026. Models are separate word-TF-IDF + Logistic Regression, character-TF-IDF + Logistic Regression, Magellan Random Forest, and XGBoost, with the four deterministic exact-match rules. Predictive features remain brand/title/description only. Training fit is train-only; candidate selection and threshold selection are validation-only; test is frozen. The 18 seen/half-seen configurations stay blocked. No test tuning or three-seed significance claims.

## Independently audited artifacts

| Cell | Artifact | ZIP bytes | ZIP SHA-256 (prefix) | Bundles |
|---|---:|---:|---|---:|
| 20_small_unseen | 16284015614 | 30,182,824 | `39646a55d56c…` | 16 |
| 20_medium_unseen | 16283319000 | 48,217,583 | `eb12287a7945…` | 16 |
| 20_large_unseen | 16292867942 | 114,552,193 | `cb639dee610e…` | 16 |
| 50_small_unseen | 16289254282 | 35,637,035 | `3fad35cebcd5…` | 16 |
| 50_medium_unseen | 16291804230 | 49,018,306 | `eb25271f0756…` | 16 |
| 80_small_unseen | 16299090953 | 40,479,891 | `bcbc75e573a5…` | 16 |
| 80_medium_unseen | 16303595902 | 53,246,268 | `090088abf52c…` | 16 |

All seven ZIPs were downloaded and SHA-256 matched to GitHub artifact metadata; CRC and duplicate-member checks passed. Each has 216 ZIP members (215 manifest-listed payloads plus the root cell manifest), all file sizes and per-file hashes pass, and all 16 prediction bundles per cell were recomputed. Each has 4,500 test pairs (500 positive, 4,000 negative). Partition paths, hashes and counts match the separately audited PR #7 source-integrity artifact.

The manifest's `artifact_signature` is explicitly treated as a canonical SHA-256 self-digest, not a cryptographic signature. The original three WDC archive ZIPs were not re-downloaded and rehashed in this environment; their digests and byte sizes were cross-checked against the independent source-integrity artifact and each cell's provenance.

## Cross-cell test dependence

| Test partition SHA-256 | Cells | Pair-ID/label order |
|---|---|---|
| `dffda1d118e43609c6f63ba843f44d431b901f79dfc4354e7f255e941a7b8dc8` | 20_small, 20_medium, 20_large | Identical |
| `b928d8c5dfe87b6e5a3791387adfa4cb2553bfadaa27340a90521c923825413e` | 50_small, 50_medium | Identical |
| `258f9b408e715410f07480bf4ad39788a10d5cee1512e322091de43dafae1297` | 80_small, 80_medium | Identical |

The 20% development-size comparisons share one held-out population; the 50% small/medium comparison shares another; 80_small and 80_medium share a third. These are paired comparisons, not independent test samples. Do not pool test rows across populations or treat the nine configurations/three seeds as independent observations.

## Remaining matrix jobs

`50_large_unseen` and `80_large_unseen` are still running in canonical workflow 48292182515. They have not failed. No retry, duplicate experiment, final scorecard, macro summary or champion recommendation has been issued. The final two artifacts must pass the same byte-level and metric-recomputation gate first.

The 18 seen/half-seen cells remain blocked.