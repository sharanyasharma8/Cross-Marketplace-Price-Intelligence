# Project evidence and integration status

**Evidence snapshot:** 9 December 2026. This is a point-in-time record. It distinguishes code on the integration branch from work completed on separate open PR branches. Refresh GitHub Actions and PR heads before treating the snapshot as current.

## Integration branch

- Integration branch: `integration/end-to-end-v1`
- Reviewed integration base: `e9d243e15a922ba1fae25c403f17dbf093811482`
- Integration PR #2: [Integrate data foundation and product resolution pipeline](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/2), still draft/unmerged at review time.
- Offline CI at this integration head passed Python 3.11 and 3.12 with 124 synthetic/offline tests per runtime. These tests establish interface and implementation behaviour; they are not official benchmark results.

## Account 1 — WDC Products source integrity

- PR #7: [Harden WDC data integrity and add reproducible quality reporting](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/7)
- Reviewed head: `b18b299d0521baa6dfc359f34ebcc07fbae9ebe1`; PR was ready for review, not draft.
- Latest CI on that head: [48151317498](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48151317498), passed.
- Focused unseen data acceptance: [48150769037](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48150769037), passed on commit `1bfae02c786363b5953c935f5250eb70eacefa9a).
- Full source investigation: [48144220917](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48144220917): all 27 configurations loaded; nine unseen cells passed, nine seen and nine half-seen cells failed offer/pair disjointness, and zero cells were incomplete.
- The original archive JSON members contain the cross-partition offer/pair reuse. Archive/member validation, source-to-loader identity mapping and pair-ID construction checks did not identify a loader-originated mismatch.
- **Disposition:** only the nine unseen configurations may be used for empirical scoring. Keep the 18 seen/half-seen configurations blocked until the publisher provides corrected data or an authoritative explanation. Do not filter or rewrite source rows.

## Account 2 — WDC Block retrieval and resolution

- PR #8: [Harden retrieval, entity resolution and observed-price intelligence](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/8)
- Latest reviewed branch head: `0892d2b9bdd56959829e0727d3807614fd174425`; PR ready for review, not draft.
- Code head containing the corrected identity-only retrieval implementation: `9d8a2bf833ce8ee4c977af50346a7f1a77000d1e).
- CI on the corrected code head: [48153650048](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48153650048) and [48153629575](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48153629575), passed. The documentation-follow-up CI on current PR head `0892d2b9bdd56959829e0727d3807614fd174425` also passed [48155226631](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48155226631), including Faiss exact parity. A duplicate CI run was still active at last check.
- A follow-up documentation-only commit is in the current PR head; its CI run [48155226631](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48155226631) was in progress at the last check.
- Corrected WDC Block small benchmark: [run 48153629785](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48153629785), successful on code head `9d8a2bf833ce8ee4c977af50346a7f1a77000d1e`; evidence artifact [16211494120](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48153629785/artifacts/16211494120).
- The corrected artifact's protocol manifest records exactly brand/title/description as retrieval features and explicitly excludes price/currency, IDs/labels, category/product type, and separate model-number/specification/attribute fields. Result JSON SHA-256: `9d6b426b1ba93eefb1f7f7eb6c0f350bfa55a89b432c0853a94430101ae65337`; report SHA-256: `4f391a64613174642b9950c9b1ec37ec8789af9211e5a33d4f7cfa77121d4a26`; provenance manifest SHA-256: `6eb22c3b050de869d2a81328e8927954847b4678430032d5dcaca59e85a7f852`; artifact ZIP SHA-256: `a2f74b1f72e2f8b0bf71c36d7e0c149e080611f4ed185b837531d52a045fa20a`.
- Best blocker remains word + character TF-IDF: 96.95% validation and 96.58% derived held-out test pair completeness at K=50. The 99.5% validation target remains unmet by every evaluated method. The 13 overlapping left-query IDs are split into derived query-disjoint populations; these are not untouched official validation/test populations. The pair-row overlaps are separately documented.
- The WDC Products pairwise-resolution run [48153629561](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48153629561) was still in its training/calibration/test step at the last check. Do not claim its results until its artifact is inspected.
- Full details: `docs/WDC_BLOCK_EVALUATION_AUDIT.md` and `docs/WDC_BLOCK_BENCHMARK_REPORT.md`.

## Account 3 — classical baselines

- PR #10: [Strengthen classical baselines and resumable benchmark evaluation](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/10)
- Latest reviewed head: `9de0ef6641b13a18a18fe3d8b139f178202b73a9`; PR remains draft.
- CI on the current code head: [48157330277](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48157330277). Ruff, formatting, strict mypy and classical regression tests passed on both Python 3.11 and 3.12.
- Current official nine-configuration unseen empirical workflow: [48157330079](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48157330079). Both Python-version regression gates passed; the actual nine-configuration empirical job is in progress. No held-out classical metrics or manual error interpretations are claimed until its artifact is inspected.
- The runner and CLI now default to the nine integrity-approved unseen cells and reject seen/half-seen scoring. The full 27-cell design remains documented, and the generated run must mark `full_matrix_complete=false`. Avoid launching duplicate experiments on PR #11; PR #10 is the current execution branch.

## Account 4 — Transformer matching

- PR #9: [Strengthen Transformer training, checkpoints and end-to-end evaluation](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/9)
- Reviewed head: `98f0d1c1799b4a6b2924182a7a075fc7ae433fbb`; PR remained draft.
- The latest CI [48155557700](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48155557700) passed Ruff lint, formatting and strict mypy on both Python 3.11 and 3.12; pytest was still running at the last check. The immediately preceding head `d28b4bc5eaead42a31905e74b315fdb525bc7289` had a fully successful CI [48154792629](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48154792629).
- Older controlled comparison runs existed on earlier branch revisions, but no completed, artifact-reviewed DistilBERT-versus-RoBERTa result on the latest reviewed head was confirmed. Do not claim a backbone winner from the older pending runs.
- The prior DistilBERT training artifact remains training/validation evidence only. Verify its checkpoint/provenance before reuse; it is not held-out test evidence.

## Maintenance PR #12 — cross-cutting contract and documentation fixes

- PR #12: [Enforce identity-only matching and reconcile benchmark evidence](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/12)
- Branch: `maintenance/identity-and-docs-audit`
- Reviewed head: `e54377f28daba8196a0485db39ad2dda979c9cf6`; PR remained draft.
- CI on the earlier maintenance code head [48153725036](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48153725036) and [48153715064](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48153715064) passed Python 3.11 and 3.12. CI on current documentation head [48155415302](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48155415302) also passed both versions, including Ruff, strict mypy and the full lightweight test suite.
- Code corrections on this branch: reduce model-facing `OfferFeatures` to the three approved identity fields; remove price/currency from classical structured features and canonical serialization; make unseen the safe WDC Products evaluation default; constrain classical benchmark selection to the nine source-integrity-approved unseen configurations; add leakage-invariance tests; align `make install` with CI dependencies; extend CI branch/PR triggers to the integration and maintenance workstreams.
- Documentation corrections: README, data/integration contracts, experiment protocol, classical and Transformer methodology, calibration, WDC Block evaluation audit/report and this evidence-status document now distinguish planned work, separate-branch work, historical artifacts and current evidence.

## Overall disposition

The integration branch is not yet the final release. Several completed workstreams remain in separate open PRs. A passing offline CI does not establish official benchmark performance. Keep benchmark source constraints intact, inspect each real-data artifact and its provenance before publication, and merge only after the integration dependencies and exact-head checks are reviewed.

Do not claim:
- A complete 27-cell leakage-free WDC Products evaluation.
- Performance on the blocked seen/half-seen WDC Products modes.
- Achievement of the WDC Block 99.5% candidate-completeness target.
- Untouched full official WDC Block test performance from the derived query-disjoint population.
- Final classical or Transformer held-out scores without inspected artifacts.
- Live marketplace pricing, price movement, seller counts unsupported by the source, or cross-currency comparability.
