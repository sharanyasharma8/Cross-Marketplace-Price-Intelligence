# Project evidence status and release acceptance

**Audit date:** 10 December 2026  
**Repository:** `sharanyasharma8/Cross-Marketplace-Price-Intelligence`  
**Integration branch:** `integration/end-to-end-v1`  
**Integration HEAD:** `fd04f90fbfd78a7714ad521be7bc1195337e996e`  
**Final integration PR:** [#2](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/2), open and draft against `main`.  
**Main HEAD:** `0eb1532f21bf63e092b3b8befd8193f3527fe5e1` (unchanged; no merge to main).

## Executive acceptance decision

The integration branch contains the accepted data foundation, shared contracts, retrieval/resolution implementation, classical benchmark and its final nine-cell evidence audit, Transformer provenance hardening, conservative observed-price safeguards, and archive extraction/cache hardening.

The nine source-integrity-passed WDC Products unseen configurations have completed empirical artifact verification. The 18 seen/half-seen configurations remain blocked by source-level overlap. This does **not** complete the 27-cell design and does not justify a production matcher claim.

Exact integration-tip CI [48550938912](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48550938912) passed on HEAD `fd04f90...`:
- Python 3.11: lockfile validation and install, pinned classical/PyTorch/Transformer runtimes, Ruff lint, Ruff format check, strict mypy, **332 passed, 1 skipped**.
- Python 3.12: the same checks, **332 passed, 1 skipped**.
- Dedicated FAISS/NumPy retrieval parity: **1 passed**.

The skip is the optional FAISS-dependent test within the lightweight suite; the separate FAISS parity job installed the backend and passed. The duplicate-ZIP regression test intentionally emits one warning while creating a duplicate member.

**Release decision: NOT READY for a final product/release claim.** The remaining gate is a successful focused WDC unseen-data acceptance run on this exact integration HEAD, plus a documented clean-checkout/data reproduction smoke test. The empirical evidence also contains material negative results and scope limits that must remain explicit. PR #2 remains draft; main is untouched.

## Requirement-to-evidence matrix

| Original acceptance area | Implementation / workflow | Tests and empirical evidence | Current status | Remaining limitation / exact acceptance |
|---|---|---|---|---|
| Official source integrity and approved evaluation modes | PR #7; `src/product_resolution/download.py`, `loader.py`, `validation.py`; `config/pairwise_manifest.json`; source investigation workflow 48144220917 | All 27 configuration definitions inspected. Nine unseen passed offer-ID, pair-ID, unordered-pair disjointness and unseen membership. Eighteen seen/half-seen were rejected for original cross-split overlap. | **Pass for the nine unseen eligibility decision.** | The 18 blocked configurations remain ineligible and unscored. No source rows were deleted, filtered, reassigned, regenerated or rewritten. Original archive source bytes are not publisher-authenticated by the pinned hashes. |
| Archive extraction and cache integrity | PR #16; `src/product_resolution/download.py`; `tests/test_download.py` | Atomic sibling marker creation; exact cache file/directory inventory and SHA verification; regressions for a legitimate `.extracted.tmp` member, file/directory conflicts, casefold/Unicode collisions, extra files, duplicate marker JSON keys, symlink injection and partial extraction cleanup. PR #16 exact CI 48341290877 passed on Python 3.11/3.12 and FAISS parity. | **Pass.** | The focused official-source acceptance is separately required on final integration HEAD; an older source acceptance is not substituted for it. |
| Shared identity-only feature contract | PR #12; schema, canonicalization, retrieval and feature builders | `OfferFeatures` is exactly brand, title and description; identifiers, labels, price/currency, source/split metadata and other leakage fields remain outside predictive features. Focused 80pair/small/unseen acceptance 48283357320 passed on an earlier exact configuration. | **Implementation and earlier focused acceptance pass.** | Repeat focused data acceptance on final integration HEAD after all merges. |
| Classical nine-cell unseen benchmark | PR #10 implementation; `.github/workflows/classical-unseen-benchmark.yml`; workflow 48292182515; final audit/report in this repository | Nine cell ZIPs independently audited; every ZIP hash/CRC, 216-member / 215-payload inventory, manifest self-digest, payload hashes, provenance, run signatures, 16 bundles, frozen thresholds and recomputed metrics passed. Final aggregate has 9/9 selected cells, zero missing/invalid and 27-cell `full_matrix_complete=false`. | **Pass for empirical artifact verification of the nine approved unseen cells.** | Full 27-cell design is not complete because 18 cells remain blocked. Original WDC archive ZIP bytes were not independently re-downloaded/rehashed during the cell-artifact audit. |
| Classical scorecard and scientific interpretation | `docs/CLASSICAL_UNSEEN_RESULTS.md`; `reports/validation/classical_unseen_final_artifact_audit.json` and `.md` | 108 learned-model/seed bundles (4 models × 9 cells × 3 seeds) plus 36 exact-rule bundles = 144. Test observations are grouped into three shared paired populations (20%, 50%, 80%). | **Pass; final audit integrated in PR #17.** | Do not treat nine cells or three seeds as independent test samples. No statistical significance claim is supported. Descriptive variability only. |
| WDC Block candidate generation | `.github/workflows/wdc-block-benchmark.yml`; `docs/WDC_BLOCK_EVALUATION_AUDIT.md`; supplementary PR #13 research disposition | K=50 word+character TF-IDF: 96.95% validation and 96.58% derived query-disjoint held-out pair completeness. K=200 lexical/hybrid: 130/131 validation pairs = 99.24%; derived-test 495/497. | **Measured outcome documented; target not met.** | Both K=50 and K=200 miss the 99.5% validation target. K=200's derived test uses the same query-disjoint population as K=50, not a new untouched official holdout. PR #13 is closed unmerged. WDC Block is candidate generation, not WDC Products resolution. |
| Transformer revision/checkpoint and evaluation safeguards | PRs #15 and #19; `docs/TRANSFORMER_MODELS.md`; `artifacts/wdc_products_pairwise_historical_hash_reconciliation.json` | DistilBERT immutable revision `12040accade4e8a0f71eabdb258fecc2e7e948be`; RoBERTa comparison revision `e2da8e2f811d1448a5b465c236feacd80ffbac7b`. Checkpoint/model/tokenizer/config and source hashes are verified. Calibration and decision thresholds are validation-only and persisted before deferred test load. | **Implementation and regression checks pass.** | Historical report/manifest hash mismatch is preserved and excluded from reproducibility-verified acceptance; do not claim that the old report is reproducibility verified. |
| Transformer product-resolution performance | WDC Products pairwise historical run 48295418480 and reconciliation artifact | Candidate retrieval found 213/500 positive test pairs at K=50 (42.6%). Zero automatic matches; selective pairwise precision/recall/F1 zero; 1,861 review and 2,639 reject decisions; 1,000 singleton clusters for 500 true entities; B-cubed F1 0.6667, pairwise clustering F1 zero. | **Negative finding, not a successful match.** | No successful product resolution, production readiness, or generalisation to the other eight unseen cells can be claimed from this historical 80pair/small run. |
| Observed-price intelligence | `src/product_resolution/price_intelligence/`, `src/product_resolution/pipeline.py`, PR #15 clustering safeguards | Currency-safe aggregation downstream of conservative constrained clustering; duplicate offer snapshots must agree on identity text, observed price, currency and seller. Price-bearing pipelines reject unconstrained connected-components clustering. | **Safeguards integrated and regression-tested.** | Uses observed offer snapshots only. No FX conversion, fabricated seller counts, inferred historical prices, or claim of a live marketplace price feed. |
| Exact-head software acceptance | `.github/workflows/ci.yml`; integration workflow 48550938912 | Fresh checkout, lockfile validation, locked install, pinned classical/PyTorch/Transformer runtimes, Ruff lint/format, strict mypy, lightweight pytest and separate FAISS/NumPy parity. Python 3.11: 332 passed, 1 skipped. Python 3.12: 332 passed, 1 skipped. FAISS parity: 1 passed. | **Pass on exact integration HEAD `fd04f90...`.** | Green offline CI verifies software behaviour, not model quality, source authenticity, or full data reproduction. |
| Focused official unseen-data acceptance | `.github/workflows/wdc-focused-data-acceptance.yml` | Workflow asserts 80pair/small/unseen archive hash/CRC, row counts, label counts, partition hashes, split disjointness, unseen entity membership, canonical schema and identity-only features. | **Pending on final integration HEAD.** | No successful run on `fd04f90...` is verified. Do not substitute workflow existence or older-run evidence. |
| Clean-checkout reproduction and documentation audit | README, Makefile, `pyproject.toml`, lockfiles, workflow scripts and report paths | CI proves clean checkout, locked environment installation and offline checks. README gives install, test, acquisition, validation and workflow commands. | **Partially verified.** | The separate documented official-data acquisition/profile/reproduction smoke has not been run end-to-end on the final integration HEAD. |
| Project release documentation and integration sequence | PR #14: `README.md`, this file, `docs/INTEGRATION_SEQUENCE.md` | Documentation update is restricted to these three Account 1-owned paths; workstream technical reports remain with their owners. | **In final update on PR #14.** | PR #14 exact-head CI and integration merge follow the final file revisions. |

## Integrated workstream chronology

| PR | Scope | Merge commit on integration |
|---|---|---|
| #7 | Official WDC Products data investigation and data integrity | `ceb7a7d77f1dfbb65f66c96134e284808549712a` |
| #12 | Shared identity-only contract and unseen safeguards | `3cd0351fc98627040ee987e0033c9d2d8badd761` |
| #8 | Retrieval, resolution, clustering and observed-price foundation | `babf4e6f47e0f9b1f2120b8b73c356445f520425` |
| #9 | Transformer implementation, comparison and report recovery | `626c936d837cea4ef05d191d9cbce31b4f8baeea` |
| #10 | Classical baselines, resumable nine-cell unseen benchmark and artifacts | `430e625117f688b886eee5c1fe4b308f8b178f3e` |
| #16 | Archive extraction marker collision and cache integrity hardening | `c55faee0ade137038bb00a46bd209d3d17a99159` |
| #15 | Immutable Transformer revision/checkpoint, validation policy and price-clustering safeguards | `9e44fee7ab183f661150f57d6df299dd46def8c9` |
| #19 | Additional Transformer source provenance and legacy checkpoint protections | `5687fb1fbf477445eb076ffed890450bf9c29240` |
| #17 | Final classical nine-cell independent artifact audit and report | `fd04f90fbfd78a7714ad521be7bc1195337e996e` |

PR #13 was closed unmerged at Account 2's recommendation; its K=200 results remain supplementary and below target. PR #6 was closed as superseded after its unique training workflow was retained for manual dispatch. No PR has been merged into `main`.

## Classical unseen matrix detail

Canonical matrix workflow: [48292182515](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515), source revision `48f98111814156afd970c16333fa89bbcba517a1`.

Final aggregate artifact ID `16307568445`, ZIP SHA-256 `fcb3d7067d4582c62c26d51388b27b5e3593c48b5a94c4ad3a820ebe45e3b716`, matrix signature `65c4ad6e2a08e73462ace5954c7f97c3a959a8511cfb8555d8800f2827d7eac0`. Final 80_large cell artifact ID `16309785189`, ZIP SHA-256 `00048785e267afacd7ea7f6ec29888ee8f1b840b5f88ecbba24768f4ab8af0a6`.

The final scorecard records the four learned model families (word TF-IDF, character TF-IDF, Magellan Random Forest, XGBoost) at seeds 42, 123, and 2026 in all nine cells, plus the four exact rules (brand, brand-and-title, model number, title). Test F1 ranges across cell/seed records are descriptive:
- Word TF-IDF: 0.289–0.355.
- Character TF-IDF: 0.311–0.394.
- Magellan Random Forest: 0.370–0.528.
- XGBoost: 0.350–0.555.
- Exact-match rules: 0–0.232.

The cells share three test populations. The three 20% test files share partition SHA `dffda1d118e43609c6f63ba843f44d431b901f79dfc4354e7f255e941a7b8dc8` and ordered pair-ID/label digest `d2a89013281ce13e2d9e461ec3a1b0cd6925c42749eb95ac9c465a6ec5f1c6ee`. The 50% cells share partition SHA `b928d8c5dfe87b6e5a3791387adfa4cb2553bfadaa27340a90521c923825413e` and population digest `4d3ecb4a6e892f49ec6a9cd5094b33e603a2600617112d54ccd8819074baeee2`. The 80% cells share partition SHA `258f9b408e715410f07480bf4ad39788a10d5cee1512e322091de43dafae1297` and population digest `5eb2cf3340d7804d4eb303605952ba855d53246f8279aa1f42a77756e943b86a`.

Therefore comparisons among development sizes within a percentage family are paired. Do not treat cells or seeds as independent test samples; no statistical significance claims are made.

Original WDC archive ZIP bytes were not independently re-downloaded/rehashed during the final cell-artifact audit. Archive hashes are provenance pins cross-checked against the source-integrity evidence and cell manifests, not publisher-authenticated signatures. The manifest `artifact_signature` is a canonical SHA-256 self-digest, not a cryptographic signature.

## Transformer historical evidence and disposition

The WDC Products Transformer is pinned to DistilBERT commit `12040accade4e8a0f71eabdb258fecc2e7e948be`; RoBERTa comparison runs pin `e2da8e2f811d1448a5b465c236feacd80ffbac7b`. Reuse logic verifies exact architecture/training configuration, revision metadata, training summary, checkpoint/model state and tokenizer/backbone hashes. Legacy null revision metadata is accepted only through the narrow verified-resolved-revision exception. Calibration and match/review/reject policy selection use validation only and are frozen before test is opened.

The historical report bytes have SHA-256 `9836ecfb008576cf758250ccbcf257e64828de0658c7cff79f7995af224f5be5`, while the original detached manifest recorded `4f7fdff934f099ce0841789df4b717bacb000b741ba58d91433a8ddf72f4dc7a`. The original report/manifest have been retained unchanged. `artifacts/wdc_products_pairwise_historical_hash_reconciliation.json` records the evidence as `historical_unreconciled_excluded_from_reproducibility_verified_acceptance`. No retraining, recalibration, retuning, test reopening, or test rescoring was used to disguise this discrepancy.

The historical empirical result remains negative: 213 of 500 positives retrieved at K=50; no automatic match; selective pairwise precision, recall and F1 all zero; 1,861 review and 2,639 reject decisions; 1,000 singleton clusters for 500 true entities. B-cubed F1 0.6667 does not compensate for zero pairwise clustering F1. No product-resolution success is claimed.

## Price-intelligence boundaries

Raw `Offer` records retain observed price and currency for provenance and aggregation. Predictive features do not. Aggregation is by resolved entity and currency; no FX exchange or conversion is applied. There are no fabricated counts of sellers, inferred historical prices, or current/live price assertions. Duplicate offer IDs with conflicting identity, amount, currency or seller snapshots fail closed. The price-bearing pipeline rejects unconstrained connected-components clustering; conservative constrained union-find or complete linkage is required.

## Exact integration-tip CI

[Run 48550938912](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48550938912) ran on exact integration HEAD `fd04f90...`:
- Python 3.11 quality job: checkout, lockfile and dependency installation, Ruff lint, formatting, strict mypy, 332 passed / 1 skipped.
- Python 3.12 quality job: same, 332 passed / 1 skipped.
- FAISS exact job: optional FAISS installed; exact retrieval parity against NumPy fallback passed.

The suite's optional FAISS-dependent test is skipped in the lightweight environment, but the separate dedicated FAISS job installs FAISS and passes the parity check.

## Remaining final acceptance gates

1. Run `.github/workflows/wdc-focused-data-acceptance.yml` on exact final integration HEAD `fd04f90...` and archive its report/summary. It must validate the official 80pair archive, ZIP CRC/hash, row and label counts, all three partition hashes, unseen membership, cross-split offer/pair disjointness and identity-only schema.
2. Perform the README's documented clean-checkout install and official-data acquisition/profile smoke on the same final tip. CI already proves clean checkout, locked environment installation and offline tests, but not that full data acquisition/reproduction path.
3. Confirm all referenced report/audit paths resolve and no obsolete interim audit or outdated matrix status remains presented as current.
4. After PR #14 exact-head CI and review, merge only into `integration/end-to-end-v1`; rerun exact-head integration CI and record the final resulting SHA.
5. Keep PR #2 draft until focused data acceptance and clean-checkout reproduction gates are complete. Do not merge to `main` without explicit authorization.

**Current recommendation remains NOT READY for a product-quality or production release claim.** The code integration and offline suite are green, the eligible classical empirical artifacts are verified, but the focused final-tip data gate and reproduction smoke remain open. The 18 blocked cells and negative WDC Block/Transformer outcomes remain part of the accepted evidence, not hidden release exceptions.


---

## Final closeout update — 10 December 2026

This section supersedes earlier pending-gate statements in the historical snapshots above.

### Final focused source acceptance

<badge>PASS</badge>

The focused official-data workflow [48552458099](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48552458099) passed on source revision `f157167e51415ceaf42b385be18dc49496b13d3c`.

- The official 80pair archive was downloaded: **21,985,075 bytes**, SHA-256 `b2044939cee5ea6f12148a2f3551508de3cb77660dfc91767c44daaf9d8a9c4a`; the ZIP CRC and download manifest checks passed.
- The train, validation and test partitions were loaded and validated with **2,500 / 2,500 / 4,500 rows**.
- Class counts were train 2,000/500, validation 2,000/500, test 4,000/500 (negative/positive).
- All three source partition hashes matched their pinned expected values.
- Split integrity passed with **zero cross-split offer-ID, pair-ID and unordered-pair overlap**.
- Unseen membership passed: **500 unseen test entities and zero overlap with development entities**.
- Canonical Offer fields and the identity-only OfferFeatures allow-list passed; **19,000 offer endpoint occurrences** were checked.
- No model training and no test scoring occurred.

The report-only evidence artifact is ID `16407349908`, name `wdc-focused-acceptance-7`, ZIP SHA-256 `add1e5a16c957b1ee7824ad7d974616875c4ce301fb5a5fe9d9d1d8692cb0218`. The audit summary records `publisher_authenticated_checksum=false`: the downloaded file matched the pinned SHA/size and passed CRC, but that checksum is not publisher-authenticated.

The acceptance is on the same implementation tree as the final integration code; subsequent changes on the integration branch have been the release-document refresh and workflow run-label only. The exact latest branch SHA and any repeated closeout workflow run are tracked by PR #2.

### Exact-head software and clean-checkout acceptance

<badge>PASS</badge>

The latest CI [48552458268](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48552458268) passed on source revision `f157167e51415ceaf42b385be18dc49496b13d3c`:
- Python 3.11: clean checkout, lockfile verification, pinned runtime installation, Ruff lint/format, strict mypy, **332 passed, 1 skipped**.
- Python 3.12: same, **332 passed, 1 skipped**.
- Separate FAISS/NumPy exact retrieval parity: **1 passed**.

The single skip per quality job is the optional FAISS-dependent lightweight test when the optional package is not installed in that job; the separate dedicated FAISS job installed FAISS and passed. One warning is emitted by the regression test that deliberately creates duplicate ZIP member names.

The focused acceptance workflow is itself a clean GitHub Actions checkout and reproduces the documented locked runtime install, official data download and source-profile validation commands. Its saved command list and report are in artifact `16407349908`. It is a data-integrity/reproduction smoke, not a model training or scoring run.

### Final release-gate status

| Gate | Result |
|---|---|
| PR #17 final audit/report, exact six-path review and exact-head CI | **PASS; merged** at `fd04f90fbfd78a7714ad521be7bc1195337e996e` |
| PR #14 final three-document refresh, exact three-path review and exact-head CI | **PASS; merged** at `fcee5a860274e49ed1d8e697c3dd8f59defe7f18` |
| Focused official 80pair/small/unseen data acceptance | **PASS** in run 48552458099 |
| Exact-head Python 3.11/3.12 software CI and FAISS parity | **PASS** in run 48552458268 |
| Clean-checkout locked install and official data acquisition/profile smoke | **PASS** in the focused workflow and CI |
| Classical nine approved unseen cell artifact audit | **PASS, 9/9**; see final audit paths |
| Full official 27-cell matrix | **NOT COMPLETE by design**; 18 cells remain blocked for source overlap |
| WDC Block 99.5% validation target | **FAIL / target not met**; K=50 was 96.95%, K=200 99.24% |
| Transformer successful product resolution | **FAIL / negative empirical outcome**; zero automatic matches and zero pairwise F1 |
| Historical Transformer report-to-manifest digest contract | **FAIL / excluded**; original mismatch preserved without test reopening |

The implementation, data-integrity, evidence-audit, documentation and CI gates are complete. Two empirical performance findings remain failures and are deliberately not “fixed” by changing metrics, scope, thresholds, or held-out evidence: WDC Block is below its 99.5% validation target, and the historical WDC Products Transformer did not resolve products successfully. They must remain visible to reviewers.

**Final status:** ready for technical review as a fully documented, reproducible research release candidate with explicit negative results and limitations. **Not a production-ready or performance-approved product matcher.** PR #2 remains draft against `main` while the WDC Block target miss remains an unmet empirical target. Main remains at `0eb1532f21bf63e092b3b8befd8193f3527fe5e1`; no merge to main has been made.
