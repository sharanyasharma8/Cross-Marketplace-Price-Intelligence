# Integration discrepancy report

Snapshot: 9 December 2026. Findings are prioritized by scientific validity, integration correctness and reproducibility. The code integration head is 4da0181d5e324d0a252b85b1fe63b783fa8da8a1; exact-head CI 48299033688 passed. The latest evidence/docs commit is 0c2c9ce2f8bd0a10c032cc7d7e1f4343d48f6f9d; exact-head CI 48299323791 passed.

## P0: WDC Products source partition overlap is an explicit scoring restriction

The official integrity investigation inspected all 27 pairwise configurations. Nine unseen cells passed offer-ID, pair-ID and unordered-pair disjointness. All nine seen and all nine half-seen cells contain source-level cross-partition overlap in the original archive members.

- Source investigation: 48144220917 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48144220917), all 27 inspected, no incomplete cells.
- PR #7 exact-head CI: 48151317498 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48151317498), passed.
- Seen-mode attempt: 48153629561 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48153629561), rejected before training/scoring due to four train/test offer overlaps.

Disposition: the 27-cell grid remains the full integrity design. Only its nine unseen cells are eligible for model scoring. Keep the 18 seen/half-seen cells blocked. Preserve original archive records without deletion, filtering, rewriting or reassignment.

## P1: Classical implementation is merged; empirical matrix remains incomplete

PR #10 was merged into `integration/end-to-end-v1` at `430e625117f688b886eee5c1fe4b308f8b178f3e`. Its source head was `48f98111814156afd970c16333fa89bbcba517a1`; PR exact-head CI 48292182518 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182518) passed on Python 3.11/3.12 with Ruff, strict mypy and lightweight tests green.

The initial merge CI 48298557976 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48298557976) failed because one synthetic fixture was labelled seen. The fixture was corrected to unseen with disjoint test entities, leaving production validation strict. Exact-head integration CI 48299033688 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48299033688) then passed on Python 3.11/3.12, including Ruff, mypy, tests and FAISS parity.

The existing unseen empirical workflow 48292182515 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515) belongs to the pre-merge PR #10 code head. It passed static/regression jobs and launched the nine unseen cell jobs. Three were active and six queued at last inspection; no verified complete aggregate or empirical scorecard exists.

The merged runner documents all 27 configurations but its empirical selector accepts exactly the nine approved unseen configurations. The 18 seen/half-seen variants remain blocked.

Action: finish exact-head CI for the merge commit and inspect the existing nine-cell workflow when it completes. Verify every artifact hash and full-matrix manifest before publishing a scorecard. Do not start an unnecessary duplicate experiment or infer missing metrics.

## P1: Transformer unseen result is reproducible but poor

Two completed official 80pair/small/unseen runs, 48292826420 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292826420) and 48292996003 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292996003), agree: test selective pairwise precision/recall/F1=0, automatic matches=0, review=1,861, rejects=2,639, predicted clusters=1,000 for 500 true entities, B-cubed F1=0.6667 and pairwise F1=0. This is a severe over-segmentation result, not a successful resolution result.

The reused checkpoint manifest carries a historical seen label but matches the approved train/validation hashes and records test_loaded_during_training=false; checkpoint selection used validation PR-AUC. Keep this historical label caveat in any report. Each workflow evaluated one unseen cell; neither completes the nine-cell matrix.

## P2: README and canonical pairwise manifest mismatch

The previous README pointed to configs/pairwise_manifest.json, but the actual tracked path is config/pairwise_manifest.json. The manifest also omitted the explicit evaluation: unseen value now required by run_pairwise_experiment.py, and did not pin source partition hashes.

Disposition in this refresh: the README now uses the actual tracked path and the canonical manifest pins evaluation: unseen, official train/validation/unseen test members and their source SHA-256 values. README examples use --evaluation unseen only; no seen-mode scoring example or seen-test manifest is approved.

## P2: WDC Block metrics are from a derived query-disjoint population

The source validation/test files shared 13 left-query IDs. The run separated those into derived query-disjoint populations. At K=50, word plus character TF-IDF reached 96.95% validation and 96.58% derived held-out pair completeness, below the configured 99.5% validation target. These are candidate-generation metrics on derived populations, not an untouched official test score, pairwise classification metrics or final clustering metrics.

## P2: Transformer comparison report failure and recovery must both remain visible

The original comparison workflow 48152872502 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48152872502) produced existing artifacts but failed report generation. Report-only recovery 48285035760 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48285035760) regenerated and inspected the report. It did not run training, fit calibration, select thresholds or rescore test data.

## P2: Offline tests and empirical benchmarks are different evidence classes

Passing Ruff, mypy, unit tests, fixture tests or FAISS parity validates implementation and regression behaviour. It does not establish empirical quality on the official WDC population. Conversely, a completed workflow can report poor empirical metrics. Reports must state code head, source hashes, checkpoint provenance, evaluation split and artifact digest.

## P3: Older pull-request disposition

PRs #1, #3, #5 and #6 are now closed unmerged as superseded. All changed paths from PRs #1, #3 and #5 are represented in the current integration tree. PR #6's model/config/script/test paths are represented by PR #9; its only unique workflow was migrated to integration as manual-dispatch-only in commit e759addeeb7a698c3764d2fe6932dd191b11f235. Exact-head CI 48296981536 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48296981536) passed before PR #6 was closed.

## Integration order

PR #7 (merged) → PR #12 (merged) → PR #8 (merged) → PR #9 (merged) → PR #10 (merged at 430e625; verify CI and empirical evidence) → PR #2 (final consolidated verification). Do not merge directly to main.
