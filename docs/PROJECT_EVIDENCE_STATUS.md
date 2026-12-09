# Project evidence and integration status

**Evidence snapshot:** 9 December 2026. This page is a point-in-time evidence ledger. A green offline CI run proves only the checks and code revision named here; it is not an empirical benchmark result. Every PR and workflow status below is tied to an exact head or run ID.

## Integration target

- Shared integration branch: `integration/end-to-end-v1`, reviewed head `e9d243e15a922ba1fae25c403f17dbf093811482`.
- PR #2 targets `main`, remains open and draft, and is not merged. Integration-head CI run ID [48120424089](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48120424089) passed on Python 3.11 and 3.12.
- `main` has not been modified by this integration work. Account 1 retains final integration ownership.

## Account 1 — WDC Products data foundation

- PR #7: [Harden WDC data integrity and add reproducible quality reporting](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/7). Branch `integration/account1-data-quality`; head `b18b299d0521baa6dfc359f34ebcc07fbae9ebe1`; open, ready for review, unmerged.
- Exact-head CI run ID [48151317498](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48151317498) passed Python 3.11.18 and 3.12.16, Ruff lint, Ruff formatting, mypy and 153 tests per runtime.
- Focused official-data acceptance run ID [48150769037](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48150769037) passed for `80pair / small / unseen` on the then-current Account 1 revision `1bfae02c786363b5953c935f5250eb70eacefa9a`. This run predates the stricter three-field schema now carried by PR #12; the later strict-schema acceptance is recorded below.
- Full source investigation run ID [48144220917](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48144220917) downloaded and inspected the official 20pair, 50pair and 80pair archives and profiled all 27 pairwise configurations. Nine unseen configurations passed offer-ID, pair-ID and unordered-pair disjointness; all nine seen and all nine half-seen configurations failed. Zero cells were incomplete.
- The failures originate in the original source archive members, not the loader, pair-ID projection or local preprocessing. The investigation recorded no archive/member-selection, source-to-loader ID, pair-ID construction or partition-hash defects. Original source records were not deleted, filtered, regenerated, rewritten or reassigned.
- Only the nine unseen configurations are approved for empirical model scoring. The remaining 18 configurations stay blocked. The full 27-cell matrix is retained for source-integrity profiling only.
- The official archive manifest validates source URL, downloaded size, local SHA-256 and ZIP CRC. These are local provenance checks, not a publisher-authenticated signature/checksum; no signed upstream checksum was found.

## Account 2 — retrieval, entity resolution and WDC Block

- PR #8: [Harden retrieval, entity resolution and observed-price intelligence](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/8). Branch `account2/retrieval-resolution-hardening-v2`; head `7952a257ad2dc90e5f69c1e7f651afb3c15a4b1`; open, ready for review, unmerged.
- Exact-head CI run ID [48159121275](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48159121275) passed. WDC Block retrieval workflow run ID [48159109622](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48159109622) passed.
- The current retrieval helper builds model text from `brand`, `title` and `description`; its `identity_features()` removes identifiers and price fields. The public `OfferFeatures` schema on this pre-PR12 head is still the older shape and must be reconciled to the strict three-field contract when PR #8 rebases. Preserve the current retrieval implementation during that rebase.
- WDC Block result: word + character TF-IDF reported 96.95% validation and 96.58% derived held-out pair completeness at K=50. The 99.5% validation target was not met. The source validation/test files shared 13 left-query IDs, which were assigned into distinct deterministic derived query populations; the derived held-out population is not the untouched official query-test population. Do not present it as such.
- A WDC Products pairwise attempt in seen mode, run ID [48153629561](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48153629561), failed at the split validator because the original train/test source partitions reused offer IDs. It is an integrity rejection, not a model performance result.

## Account 4 — Transformer implementation

- PR #9: [Strengthen Transformer training, checkpoints and end-to-end evaluation](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/9). Branch `integration/account-4-transformer-workflow`; latest observed head `022aa4a27ca5301672a8d2e898807262c5d23352`; open, draft, unmerged.
- Earlier exact-head CI run ID [48155557700](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48155557700) passed on older head `98f0d1c1799b4a6b2924182a7a075fc7ae433fbb`. The current head is not green: CI run ID [48283788823](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48283788823) failed Ruff formatting in three files, including `tests/test_comparison_report.py` and report-rendering code. Formatting must be repaired and exact-head CI rerun.
- The earlier DistilBERT/RoBERTa comparison run ID [48153903437](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48153903437) failed report metadata generation at `torch.__version()`; it did not produce a verified comparison report or winner.
- A later artifact-recovery attempt run ID [48283789212](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48283789212) successfully downloaded the large comparison artifact, but report recovery stopped because the current comparison configuration SHA-256 did not match the configuration hash stored in the run summary. The report is still unverified; do not infer a backbone winner.

## Account 3 — classical baselines

- PR #10: [Strengthen classical baselines and resumable benchmark evaluation](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/10). Branch `evaluation/classical-baselines-audit`; latest observed head `4fd2f9680e6b92f824440f6825e528e373e5c365`; open, draft, unmerged.
- Earlier exact-head CI run ID [48273413140](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48273413140) passed on older head `3a9103d9546ac21bf2b220951bd595cdc71cf632`. The current head is not green: CI run ID [48283974927](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48283974927) failed Ruff import sorting (`I001`) in `scripts/inspect_classical_artifact.py` and `src/product_resolution/classical/shards.py`.
- The current runner already defaults to `unseen` and rejects empirical evaluation modes other than `unseen`; preserve this selection guard and its resumability/provenance implementation during rebase.
- Latest artifact inspection run ID [48283890962](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48283890962) completed successfully as an audit, but found 0/9 fully verifiable cells. Three result JSONs were internally complete, but required per-seed model/prediction/plot outputs were missing; the source run manifest still said `running`. This is evidence incompleteness, not a completed benchmark. A prior unseen benchmark attempt [48157330079](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48157330079) was cancelled on an earlier code head. No current-head classical metrics are verified.

## Shared contract, data foundation merge and documentation — PR #12

- PR #12: [Enforce identity-only matching and reconcile benchmark evidence](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/12). Branch `maintenance/identity-and-docs-audit`; code head `0da4aef5b33a1790a44a64125efecf935e864333` passed exact-head CI run ID [48284339508](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48284339508) on Python 3.11.18 and 3.12.16; both jobs passed Ruff lint, Ruff formatting, mypy (47 source files) and all 156 tests. PR remains open, draft and unmerged; base `integration/end-to-end-v1`.
- PR #12 now includes a two-parent reconciliation commit `ed290d307d095cb551168fe4d64e7a081d9b0d71` whose parents are the PR #12 formatted revision `228867e7683a72cb75c59086bb2631fb9c10e32f` and PR #7 data-foundation head `b18b299d0521baa6dfc359f34ebcc07fbae9ebe1`. This carries PR #7's enhanced download manifest, CRC/archive validation, strict loader, partition hashing, full data-quality reports, 27-cell investigation and tests into the maintenance branch rather than replacing them with PR #12's older snapshots.
- The public `OfferFeatures` contract is exactly `brand`, `title` and `description`. The only supported feature profile is `identity`; no price/currency attributes or price-bearing feature profile exist. IDs, labels, source metadata and split metadata remain outside predictive inputs. The `Offer` source record still retains price/currency and provenance for auditing and post-resolution observed-price aggregation.
- `BenchmarkConfig` and profile/experiment CLI defaults use `unseen`; pairwise empirical selection rejects seen and half-seen. The profiler/matrix workflow can still inspect seen/half-seen source partitions to document integrity failures, but this is not permission to score them.
- Focused strict-schema official-data acceptance run ID [48283357320](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48283357320) passed on PR #12 head `89a6e3dc518c23ca7079ea253721599b33905826`: it acquired the real 80pair archive, validated all three small/unseen splits, rechecked archive manifest/ZIP CRC, source hashes and zero offer/pair overlaps, and asserted that `OfferFeatures` exposes only the three identity fields. It checked 19,000 offer-endpoint occurrences and did not train or score a model. Artifact ID `16272859502` records the report.
- The PR #12 formatter and lint issues are resolved without relaxing lint rules or changing the configured 100-character limit. The serializer now uses an explicit list-building loop so Ruff format does not collapse it into an E501 violation. The final passing run above is on the exact code head named in this section; later changes to this ledger are documentation-only.
- Documentation additions: `docs/INTEGRATION_DISCREPANCY_REPORT.md` and `docs/INTEGRATION_SEQUENCE.md`; `README.md` examples now use the exact unseen archive member names; `docs/DATA_CONTRACT.md` documents the nine-approved/18-blocked decision. The README is not evidence of completed empirical experiments.

## Older pull requests and branch hygiene

- PR #1 closed as superseded by PR #8, unmerged. Closure comment records the replacement branch and CI evidence.
- PR #3 closed as superseded by PR #10, unmerged. The closure does not imply its empirical benchmark is complete.
- PR #5 closed as superseded by PR #8, unmerged. The WDC Block derived-query caveat and unmet 99.5% target remain.
- PR #6 remains open and draft. Its `.github/workflows/train-transformer.yml` workflow is still unique relative to PR #9's current CI and comparison workflows. Do not close it until that train-only workflow is explicitly migrated or retired.

## Empirical evidence limitations and permitted statements

- WDC Products: nine unseen cells are eligible; 18 seen/half-seen cells are blocked due to original source overlap. There is no validated 27-cell model-performance matrix.
- WDC Block: the reported held-out numbers use a derived query-disjoint query population; the 99.5% validation target was not achieved.
- Classical: the latest inspected artifact is 0/9 fully verifiable; no current-head metrics are established.
- Transformer: latest report-recovery attempt failed its stored-vs-current configuration hash check; no verified comparison report or backbone winner exists.
- Offline tests establish implementation contracts, parser behavior, leakage guards, interfaces and deterministic synthetic behavior. They do not establish official-data empirical performance.
- Do not claim live marketplace prices, real-time FX-comparable prices or seller counts unless separately supported by current data.

## Integration sequence

1. Review and integrate PR #7 data foundation into `integration/end-to-end-v1`.
2. Integrate PR #12 shared three-field schema and unseen-only safeguards, preserving PR #7 data scripts/tests and evidence.
3. Rebase PR #8 on the shared contract, preserve current retrieval code, and rerun exact-head CI plus WDC Block/pairwise checks.
4. Rebase PR #9, repair current formatting and report-recovery configuration provenance, then rerun exact-head CI and the controlled comparison workflow.
5. Rebase PR #10, repair current Ruff imports, preserve the unseen-only selector and resumable runner, then rerun exact-head CI and verify all nine unseen empirical cells with complete artifacts.
6. PR #2 performs final integrated verification. Account 1 retains final merge ownership.

No PR in this sequence is merged directly to `main`; no model retraining or new empirical scoring was performed as part of this documentation and integration-foundation audit.