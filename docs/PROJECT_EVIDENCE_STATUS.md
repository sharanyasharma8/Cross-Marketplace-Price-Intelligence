# Project evidence status and release acceptance

Audit date: 10 December 2026  
Repository: `sharanyasharma8/Cross-Marketplace-Price-Intelligence`  
Integration branch: `integration/end-to-end-v1`  
Release PR: #2 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/2), merged on 10 December 2026.  
PR #2 release merge commit: `30f0af93794faf019f63d56968422183ec60ef47`.  
Pre-merge integration HEAD: `8b325f174f772db6545f4a336956a6cc0d28b66e`.

The published default branch is `main`; its current release merge commit is recorded above. The integration branch remains available as the pre-release integration lineage.

## Executive decision

The implementation, approved empirical evidence, independent classical artifact audit, focused official-source acceptance, downstream frozen price-grouping diagnostic and release documentation are published on `main` as a reproducible applied-science research prototype.

It is not a production-ready matcher or a performance-approved product-resolution system. Two key empirical goals remain unmet: WDC Block did not reach its predeclared 99.5% validation target, and the historical WDC Products Transformer produced no automatic matches and zero pairwise clustering F1. These results are retained as findings, not hidden by changing the evaluation protocol.

## Requirement-to-evidence matrix

| Acceptance area | Implementation and evidence | Status | Limitation / interpretation |
|---|---|---|---|
| Official WDC Products source integrity | PR #7; `src/product_resolution/download.py`, `loader.py`, `validation.py`; source investigation workflow 48144220917 | Pass for eligibility decisions | All 27 configurations were inspected. Nine unseen configurations pass disjointness and unseen-membership checks; 18 seen/half-seen configurations remain blocked by original cross-partition overlap. No source rows were deleted, filtered, reassigned or rewritten. |
| Archive extraction and cache integrity | PR #16; atomic completion marker, exact cache inventory and per-file hashes; regression suite | Pass | Handles marker collisions, path conflicts, duplicate entries, unsafe archive paths, symlinks and partial extraction. |
| Identity-only feature contract | PR #12; canonical `OfferFeatures` and retrieval/feature builders | Pass | Predictive inputs are exactly brand, title and description. IDs, entity IDs, pair IDs, labels, negative flags, source/split metadata, price and currency are excluded. |
| Classical unseen benchmark | Workflow 48292182515 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515); final report and audit from PRs #17 and #20 | Pass for nine eligible cells | Nine of nine eligible unseen cells completed; 18 seen/half-seen cells remain blocked. The full 27-cell matrix is not complete. |
| Classical artifact verification | `scripts/audit_classical_cell_artifacts.py`; `reports/validation/classical_unseen_final_artifact_audit.json` and `.md` | Pass | All nine ZIPs pass GitHub artifact ID/name/size/digest checks, SHA-256, CRC, safe unique paths, exact 216-member inventory, payload hashes, self-digest, source/partition provenance, 16 prediction bundles per cell, frozen threshold and recomputed metric checks. |
| Classical scientific interpretation | `docs/CLASSICAL_UNSEEN_RESULTS.md` | Pass with explicit limits | 144 bundles total (108 learned-model/seed and 36 exact-rule). Three shared paired test populations (20%, 50%, 80%); seeds are descriptive, not independent replications. No universal champion or significance claim. |
| WDC Block candidate generation | `docs/WDC_BLOCK_EVALUATION_AUDIT.md`; K=50 and supplementary K=200 evidence | Target not met | K=50 validation completeness 96.95%; derived query-disjoint test completeness 96.58%. K=200 lexical/hybrid validation is 130/131 = 99.24%; its 495/497 derived-test result is not a new untouched official holdout. Both miss 99.5%. WDC Block is retrieval, not WDC Products pairwise resolution. |
| Transformer revision/checkpoint and evaluation safeguards | PRs #15 and #19; `docs/TRANSFORMER_MODELS.md`; reconciliation JSON | Implementation pass | Immutable revisions, strict checkpoint/config/source provenance, validation-only calibration and frozen decision policy before test loading are implemented. |
| Transformer empirical resolution | Historical WDC Products run 48295418480 and retained reconciliation record | Negative result | 213/500 positive pairs retrieved at K=50 (42.6%); zero automatic matches; zero selective pairwise precision/recall/F1; 1,861 review and 2,639 reject decisions; 1,000 singleton clusters for 500 true entities; B-cubed F1 0.6667 but pairwise clustering F1 0. |
| Transformer historical artifact integrity | `artifacts/wdc_products_pairwise_historical_hash_reconciliation.json` | Excluded, mismatch preserved | Actual report SHA-256 `9836ecfb008576cf758250ccbcf257e64828de0658c7cff79f7995af224f5be5` differs from the original manifest digest `4f7fdff934f099ce0841789df4b717bacb000b741ba58d91433a8ddf72f4dc7a`. Original files remain unchanged and excluded from reproducibility-verified acceptance. |
| Retrieval, clustering and observed-price safeguards | PR #8; PR #15; PR #18; retrieval, pipeline, clustering and price-intelligence modules | Pass for implementation safeguards | Only automatic-match edges enter clustering; constrained union-find or complete linkage is required for price-bearing analysis; conflicting duplicate-offer snapshots fail closed. Prices are observed only and separated by currency, with no FX, invented seller counts or inferred history. |
| Frozen downstream price-grouping evaluation | PR #23; `scripts/evaluate_frozen_price_intelligence.py`; `docs/FROZEN_PRICE_INTELLIGENCE_EVALUATION.md`; `reports/price_intelligence/frozen_80_small_summary.json` | Completed diagnostic; outcome is negative for automated use | All 16 frozen 80pair/small/unseen bundles were evaluated using saved decisions and constrained union-find. Mean price-pair precision is 0.211–0.237 for the learned models; no model/threshold selection or rescoring occurred. This is the same held-out test population, not an independent evaluation. No marketplace identity is available. |
| Focused official-source acceptance | Workflow 48552458099 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48552458099); report artifact 16407349908 (Link: Link: https://api.github.com/repos/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/artifacts/16407349908) | Pass | Clean Actions checkout downloaded 80pair (21,985,075 bytes; SHA-256 `b2044939cee5ea6f12148a2f3551508de3cb77660dfc91767c44daaf9d8a9c4a`), validated 2,500/2,500/4,500 rows, labels, partition hashes, zero cross-split overlap, zero unseen entity overlap and 19,000 offer endpoint feature checks. No training or test scoring. |
| Software quality and reproducibility | `.github/workflows/ci.yml`; PR #20 exact-head CI 48554890560 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48554890560) | Pass on verified PR heads | Python 3.11/3.12 Ruff, format, strict mypy and tests passed; separate FAISS/NumPy exact parity passed. Current integration-tip checks are linked from PR #2. |
| Release documentation | README, this document, `docs/INTEGRATION_SEQUENCE.md`, and technical reports | Pass after this refresh | Project-level status is maintained here; benchmark-specific details remain in their owner-maintained reports. |

## Classical unseen matrix and dependence

Canonical workflow 48292182515 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515) completed all nine eligible unseen configurations and the `--require-complete` aggregation. Aggregate artifact ID `16307568445`, SHA-256 `fcb3d7067d4582c62c26d51388b27b5e3593c48b5a94c4ad3a820ebe45e3b716`.

Each cell has 4,500 held-out pairs (500 positive, 4,000 negative) and 16 prediction bundles. The final audit verifies all 144 bundles, artifact metadata, file inventories and hashes, source/partition pins, threshold reuse and recomputed metrics. The aggregate marks `test_used_for_model_selection=false` and `full_matrix_complete=false`.

There are three shared held-out populations:
- 20%: `20_small_unseen`, `20_medium_unseen`, `20_large_unseen`.
- 50%: `50_small_unseen`, `50_medium_unseen`, `50_large_unseen`.
- 80%: `80_small_unseen`, `80_medium_unseen`, `80_large_unseen`.

Comparisons within each group are paired on the same test records. Do not treat nine configurations or three seeds as independent test samples, pool across the groups, or claim statistical significance. The complete per-cell/per-seed scorecard, runtime, throughput, hard-negative diagnostics and held-out error examples are in `docs/CLASSICAL_UNSEEN_RESULTS.md`.

## Frozen downstream observed-price evaluation

PR #23 adds a post-hoc diagnostic over the canonical 80pair/small/unseen test population. It verifies the original cell artifact and all 16 saved prediction bundles, then uses only frozen positive decisions with the existing `constrained_union_find` clustering method. There was no model training, test rescoring, recalibration, threshold adjustment, or model selection.

The population contains 4,500 test pairs, 1,000 unique offers and 500 true product entities. Of the offers, 803 have a positive parseable observed price and explicit three-letter currency; 197 are excluded for missing/invalid price or currency. The eligible offers yield 120 gold same-product/same-currency offer pairs.

Unweighted means over the three saved seeds (descriptive only):

| Baseline | Cluster pairwise F1 | Price-pair precision | Price-pair recall | Price-pair F1 |
|---|---:|---:|---:|---:|
| Word TF-IDF | 0.2824 | 0.2114 | 0.6167 | 0.3149 |
| Character TF-IDF | 0.2976 | 0.2214 | 0.7250 | 0.3392 |
| Magellan-style Random Forest | 0.3241 | 0.2366 | 0.6028 | 0.3398 |
| XGBoost | 0.3230 | 0.2279 | 0.6417 | 0.3363 |

Price-pair precision is only 21–24%; roughly 76–79% of predicted same-cluster/same-currency offer pairs are false at these frozen operating points. Differences between the learned baselines are small and do not support a champion claim. The model-number exact rule has 0.423 price-pair precision but only 0.183 recall; exact title and brand-plus-title make no positive decisions.

These are offer-grouping metrics for potential same-currency aggregation, not numerical price-summary accuracy. The same 80pair/small/unseen test set was used by the original pairwise benchmark, so this is a post-hoc diagnostic, not a new holdout. The WDC Products records contain no verified marketplace/site identifier; marketplace coverage, seller diversity and cross-marketplace spread cannot be measured. Full interpretation is in `docs/FROZEN_PRICE_INTELLIGENCE_EVALUATION.md`; compact machine-readable results are in `reports/price_intelligence/frozen_80_small_summary.json`.

## Source provenance limitations

The focused final acceptance downloaded and rehashed the official 80pair archive, but the original 20pair and 50pair source ZIP bytes were not independently re-downloaded during the classical cell audit. Their archive byte-size and hash pins are cross-checked against the separate source-integrity investigation and cell provenance, not a fresh publisher download. None of the stored hashes is presented as a publisher-authenticated signature. The classical manifest's `artifact_signature` is a canonical SHA-256 self-digest, not a cryptographic signature.

## Integrated workstreams

The current integration branch includes the accepted work from PRs #7 (source integrity), #12 (identity-only contracts), #8 (retrieval/resolution/clustering/price foundation), #9 (Transformer implementation and comparison), #10 (classical benchmark implementation), #16 (archive/cache integrity), #15 (Transformer/report/price-clustering hardening), #18 (duplicate-offer conflict handling), #19 (Transformer provenance gates), #17 (final nine-cell independent audit), #14 (project documentation), #20 (complete classical scorecard and expanded artifact audit), #22 (all-alias duplicate-offer integrity), and #23 (frozen downstream price-grouping evaluation), and #24 (post-evaluation release documentation). PR #13 was closed unmerged because its supplementary K=200 result did not meet the target; PR #6 was closed as superseded with its unique workflow retained for manual dispatch. These integrations target `integration/end-to-end-v1`, not `main`.

## Repository governance

The repository is public but currently has no `LICENSE` file; public visibility alone does not grant others permission to reuse the code. The `main` and integration branches are not protected by required review or status-check rules. PR #2 was merged after exact-head CI and this evidence review, but it had no independent human review approval or inline review comments. These are governance limitations, not software-test failures.

## Release disposition

- Research release candidate: ready for technical review.
- Production matcher / automated product merge: not approved or supported by the observed performance.
- Downstream same-currency price grouping: negative diagnostic; learned-model price-pair precision is only 21–24% on the tested population. No automated price comparisons are approved.
- WDC Block 99.5% validation goal: not met.
- Transformer resolution: negative historical result; no successful product-resolution claim.
- 27-cell classical matrix: incomplete by design because 18 configurations are blocked.
- Source archive provenance: 80pair freshly checked in focused acceptance; 20pair/50pair original ZIP bytes not freshly re-downloaded for the final cell audit.

PR #2 merged the integration candidate into `main` on 10 December 2026 at `30f0af93794faf019f63d56968422183ec60ef47`. The default branch now contains the source implementation, tests, workflows and evidence. This publication is a research release, not production approval. No independent human review approval was recorded on PR #2; the final CI and evidence review passed, but the large integration remains a substantial change set that should receive ongoing peer review.
