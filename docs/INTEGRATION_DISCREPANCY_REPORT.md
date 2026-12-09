# Integration discrepancy report

**Snapshot:** 9 December 2026. Findings are prioritised by scientific validity, cross-branch regression risk and empirical evidence completeness.

## P0 — WDC Products source partition overlap — resolved as an explicit block

**Finding:** The official source investigation profiled all 27 pairwise configurations. Nine unseen configurations passed offer-ID, pair-ID and unordered-pair disjointness. Nine seen and nine half-seen configurations failed due to offer/pair reuse already present in the original WDC archive members. No loader, member-selection or local pair-ID projection defect was identified.

**Evidence:** PR #7 full source investigation [run ID 48144220917](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48144220917); PR #7 exact-head CI [run ID 48151317498](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48151317498).

**Disposition:** Nine unseen cells are the only approved WDC Products cells for empirical scoring. Seen and half-seen remain available for source-integrity profiling only and are blocked from model scoring. Preserve all source records and failed evidence; do not filter, drop, rewrite, regenerate or reassign rows.

## P1 — PR #12 shared schema must be applied without reverting downstream domain code

**Finding:** PR #12 now enforces `OfferFeatures(brand, title, description)` exactly, provides only the `identity` feature profile, and makes unseen the safe default. The pairwise experiment CLI and classical runner restrict empirical scoring to unseen. The latest PR #12 code head `0da4aef5b33a1790a44a64125efecf935e864333` passed exact-head CI run [48284339508](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48284339508) on Python 3.11/3.12, including Ruff lint/format, mypy and 156 tests per runtime.

**Downstream verification:** PR #8's current retrieval `offer_text()` uses only brand/title/description and its `identity_features()` projects no identifiers or price. PR #10's newer `select_benchmark_configs()` already defaults to unseen and refuses seen/half-seen empirical selection. These newer domain modules must be retained when the branches rebase on PR #12; do not replace them with PR #12's earlier snapshots.

**Required integration action:** Rebase PR #8, #9 and #10 in the documented sequence. Preserve the current retrieval, resumable classical runner, feature manifests, checkpoint and provenance code. Require exact-head CI and the corresponding empirical workflows after each rebase.

## P1 — PR #7 data foundation must not be overwritten by PR #12's older snapshots — reconciled

**Finding:** PR #12's pre-reconciliation download, loader, validator and profiler snapshots were older than PR #7's enhanced archive manifest, CRC and partition hashing, strict identifier validation, full three-split reporting and 27-cell source investigation.

**Resolution:** PR #12 now contains a two-parent reconciliation commit `ed290d307d095cb551168fe4d64e7a081d9b0d71` with PR #7 head `b18b299d0521baa6dfc359f34ebcc07fbae9ebe1` as its second parent. PR #7's enhanced data-foundation files/tests and original investigation evidence are preserved. The strict identity-only schema and the focused real-data acceptance contract were layered over that foundation.

**Focused validation:** WDC focused acceptance run [48283357320](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48283357320) passed on PR #12 head `89a6e3dc518c23ca7079ea253721599b33905826`; it acquired the official 80pair archive, validated the small/unseen train/validation/test splits and archive manifest/CRC, verified disjointness and asserted the public three-field OfferFeatures contract.

## P1 — Transformer empirical report recovery remains blocked

**Finding:** PR #9's latest observed head is `022aa4a27ca5301672a8d2e898807262c5d23352`. Its latest CI run [48283788823](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48283788823) failed Ruff formatting in three files, including `scripts/recover_transformer_comparison_report.py` and `tests/test_comparison_report.py`. The earlier DistilBERT/RoBERTa comparison run [48153903437](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48153903437) failed at report metadata generation when code called `torch.__version()`.

**Recovery attempt:** The current artifact recovery workflow [48283789212](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48283789212) successfully downloaded the stored comparison artifact and prepared the official 80pair archive, but the report recovery script rejected it because the current comparison-configuration SHA-256 did not match the hash in the stored run summary. This is a provenance/configuration mismatch, not permission to substitute the current config or infer a report.

**Disposition:** No comparison report or backbone winner is verified. Account 4 must reconcile the exact configuration provenance, repair formatting and rerun exact-head CI/recovery. Do not alter stored run metadata or claim empirical results without a matching config/artifact.

## P1 — Classical empirical benchmark evidence remains incomplete

**Finding:** PR #10's latest observed head is `4fd2f9680e6b92f824440f6825e528e373e5c365`. Its latest CI run [48283974927](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48283974927) fails Ruff import sorting (`I001`) in `scripts/inspect_classical_artifact.py` and `src/product_resolution/classical/shards.py`.

**Artifact audit:** Run [48283890962](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48283890962) completed its inspection but reported **0/9 fully verifiable unseen cells**. Three of nine result JSONs were internally complete, but expected per-seed models, prediction files and plots were absent; the producer matrix manifest still showed `running`. The audit's successful workflow status means the inspection completed, not that the benchmark passed.

**Disposition:** No current-head classical empirical metrics are verified. Account 3 must correct the two import-order defects, rerun exact-head CI, and ensure all nine unseen cells have the required source/run signatures, seed evidence, predictions and report outputs before claiming benchmark completion. Preserve the unseen-only selector and resumable runner.

## P2 — WDC Block derived query-disjoint caveat remains

**Finding:** PR #8 WDC Block retrieval run [48159109622](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48159109622) passed on the current PR #8 head. The reported word + character TF-IDF result was 96.95% validation and 96.58% derived held-out pair completeness at K=50. The 99.5% validation target remains unmet. Thirteen overlapping left-query IDs from source validation/test were separated into derived query populations.

**Disposition:** Continue to label the evaluated held-out population as derived query-disjoint, not untouched original test. Do not claim the target was reached.

## P2 — README and evidence-status drift — corrected

**Finding:** The earlier integration README showed unsafe seen evaluation examples and non-existent generic train/validation filenames; the previous evidence-status page also lagged the actual PR heads and recent workflows.

**Resolution:** README examples now reference the verified official 80pair/small/unseen source members (`wdcproducts80cc20rnd000un_train_small.json.gz`, `wdcproducts80cc20rnd000un_valid_small.json.gz`, and `wdcproducts80cc20rnd100un_gs.json.gz`) and use `--evaluation unseen`. `docs/PROJECT_EVIDENCE_STATUS.md` now distinguishes actual PR heads, exact-head CI, failed workflows, incomplete empirical artifacts and derived query-disjoint evidence.

## P2 — Older PR supersession — three closed, one retained

- PR #1 was closed as superseded by PR #8 after verifying its evolved retrieval/resolution paths and current PR #8 CI.
- PR #3 was closed as superseded by PR #10 after verifying its evolved classical paths and current PR #10 implementation. This does not imply classical empirical benchmark completion.
- PR #5 was closed as superseded by PR #8 after verifying its evolved WDC Block implementation and passing WDC Block workflow. The derived-population caveat and unmet target remain.
- PR #6 remains open. Its standalone `.github/workflows/train-transformer.yml` is unique relative to PR #9's current CI/comparison workflows. Close only after that training workflow is explicitly migrated or retired.

## Integration sequence

1. PR #7 data foundation into `integration/end-to-end-v1`.
2. PR #12 strict three-field contract and unseen-only safeguards on top of PR #7's data foundation.
3. PR #8 retrieval rebase, preserving identity-only retrieval helpers and current domain modules.
4. PR #9 Transformer rebase, then resolve report config provenance, formatting and exact-head CI.
5. PR #10 classical rebase, then resolve Ruff imports and verify all nine unseen benchmark artifacts completely.
6. PR #2 final consolidated verification; Account 1 retains final merge ownership.

No direct merge to `main`, new model training or empirical scoring of blocked WDC Products cells was performed by this integration/documentation work.