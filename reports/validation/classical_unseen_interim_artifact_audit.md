# WDC Products classical unseen benchmark — interim independent artifact audit

**Status: PARTIAL — six of nine cells independently audited.** This file is not a final empirical scorecard.

Matrix workflow: [48292182515](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515)

Source-partition reference: PR #7 investigation artifact 16207807777, downloaded and independently SHA-256 checked as `ae7aa744894768a31c1123e071694f3ce756233bcd390ee60d203fb3070237bc`; ZIP CRC passed. That artifact covers all 27 source configurations: nine unseen cells individually passed the partition checks; all seen and half-seen cells remain blocked by source offer-overlap findings.

## Verified cells

| Cell | Artifact | ZIP bytes | Prediction bundles |
|---|---:|---:|---:|
| 20_small_unseen | 16284015614 | 30,182,824 | 16 |
| 20_medium_unseen | 16283319000 | 48,217,583 | 16 |
| 20_large_unseen | 16292867942 | 114,552,193 | 16 |
| 50_small_unseen | 16289254282 | 35,637,035 | 16 |
| 50_medium_unseen | 16291804230 | 49,018,306 | 16 |
| 80_small_unseen | 16299090953 | 40,479,891 | 16 |

Each downloaded ZIP's SHA-256 matches the GitHub Actions artifact metadata; ZIP CRC passes; duplicate member names = 0; ZIP contains 216 files and the manifest accounts for 215 payload files. Per-file size/hash checks passed. The auditor checked exact cell identity, approved archive and partition identity, checkpoints, feature schemas, all three seeds, 12 model/seed bundles and four exact-match bundles, validation/test threshold equality, threshold/prediction consistency and recomputed test metrics/denominators.

The test support in every verified cell is 4,500 pairs (500 positive, 4,000 negative).

## Shared held-out populations

| Test partition SHA-256 | Cells sharing this test set | Pair IDs and labels |
|---|---|---|
| `dffda1d118e43609c6f63ba843f44d431b901f79dfc4354e7f255e941a7b8dc8` | 20_small, 20_medium, 20_large | Identical ordered population |
| `b928d8c5dfe87b6e5a3791387adfa4cb2553bfadaa27340a90521c923825413e` | 50_small, 50_medium | Identical ordered population |
| `258f9b408e715410f07480bf4ad39788a10d5cee1512e322091de43dafae1297` | 80_small | Distinct observed population |

Thus, the 20% cells are paired comparisons on one held-out sample; the 50% small and medium cells are paired comparisons on another. These are not independent test samples. Do not treat the nine configurations as nine independent test populations or pool test rows across different populations.

## Limitations and remaining work

The original WDC archive ZIP bytes were not re-downloaded and rehashed in this environment. Archive provenance digests match the independent approved pins and the cell metadata, but this interim audit does not claim an independent second download of the source archives. The WDC digests are provenance hashes, not publisher-authenticated signatures.

Still pending: `50_large_unseen`, `80_medium_unseen`, and `80_large_unseen`. No full nine-cell scorecard, macro summary, champion recommendation or release acceptance is made until each passes the same audit.