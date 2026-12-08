# Project evidence and integration status

**Evidence snapshot:** 9 December 2026. This file is a point-in-time status record, not a claim that open pull requests are part of the integration branch. Refresh the workflow and PR statuses before reusing this snapshot.

## Integration branch

- Integration branch: `integration/end-to-end-v1`
- Reviewed base commit: `e9d243e15a922ba1fae25c403f17dbf093811482`
- Integration PR #2: [Integrate data foundation and product resolution pipeline](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/2), draft and unmerged at the time of review.
- Offline CI at that integration head passed Python 3.11 and 3.12, with 124 synthetic/offline tests per runtime. This validates interfaces and code paths, not official benchmark performance.

## Account 1 — WDC Products source integrity

- PR #7: [Harden WDC data integrity and add reproducible quality reporting](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/7)
- Branch head reviewed: `3538db4142fac2c71fcfabb170b5330c766ee375`
- CI run [48144220955](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48144220955): passed Python 3.11/3.12, 153 tests each.
- Matrix/source investigation [48144220917](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48144220917): 27/27 configurations loaded; nine unseen configurations passed; nine seen and nine half-seen configurations failed offer/pair disjointness; zero incomplete.
- Investigation confirmed that the source archive members themselves contain the overlaps. Archive/member integrity, source-to-loader offer IDs and pair-ID construction checks had no mismatches.
- Disposition: use only the nine unseen configurations for empirical scoring. Keep the other 18 blocked unless the source owner provides corrected data or an authoritative explanation.

## Account 2 — WDC Block retrieval

- PR #8: [Harden retrieval, entity resolution and observed-price intelligence](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/8)
- Branch head reviewed: `191677bccc33a38eb87c16d4241ba8beb01045b7`
- CI run [48147369889](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48147369889): passed Python 3.11/3.12, 150 tests and one optional Faiss-dependent skip per quality job; Faiss parity job passed.
- Official WDC Block small workflow [48146543579](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48146543579) succeeded and produced artifact [16207319431](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48146543579/artifacts/16207319431).
- Best reported method: word + character TF-IDF, 96.95% validation and 96.58% derived held-out test pair completeness at K=50. The 99.5% validation target was unmet by every method.
- Thirteen source validation/test left-query IDs were assigned into derived disjoint evaluation populations; reported test metrics are not from an untouched source test population. Full audit: `docs/WDC_BLOCK_EVALUATION_AUDIT.md`.

## Account 3 — classical baselines

- PR #10: [Strengthen classical baselines and resumable benchmark evaluation](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/10)
- Branch head reviewed: `7d381e6656650179cf0b0e1655a25b6cfa930f0c`
- CI run [48144473312](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48144473312): passed static and regression checks on Python 3.11/3.12.
- Empirical unseen workflow [48143529296](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48143529296) and artifact inspector [48144473564](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48144473564) were still in progress at the latest status check. No held-out classical metrics are claimed in this snapshot.
- PR #11 is a separate draft identity-only classical implementation. PR #10 describes itself as the canonical execution branch and notes that selected distinct reporting improvements from #11 may be ported. Avoid duplicate empirical runs.

## Account 4 — Transformer matching

- PR #9: [Strengthen Transformer training, checkpoints and end-to-end evaluation](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/9)
- Branch head reviewed: `15c65219eef274e62bdbdaecc6b681c3aaa93b14`
- CI run [48125229634](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48125229634): passed 131 tests on Python 3.11 and 3.12.
- An earlier training workflow [48116085488](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48116085488) successfully trained and saved checkpoints on an older branch/commit. It is training/validation evidence only. The artifact, checkpoint hashes and dataset provenance must be verified before reuse.
- No controlled held-out unseen test comparison or DistilBERT-versus-RoBERTa conclusion is claimed here.

## Overall disposition

The code architecture and offline test suite are substantially implemented, but the official-data evidence is incomplete and several workstreams remain on separate open PR branches. A green offline CI does not establish benchmark performance. Merge only after reviewing exact-head CI, source/data integrity, empirical artifacts, documentation, and compatibility with the integration contract.

Do not claim:
- A completed 27-cell WDC Products pairwise evaluation.
- Performance on the blocked seen/half-seen partitions.
- A WDC Block 99.5% pair-completeness target achievement.
- Untouched official WDC Block test performance from the derived query-disjoint population.
- Final WDC Products held-out Transformer or classical metrics without inspected artifacts.
- Live marketplace pricing, price movement or cross-currency comparability.
