# Integration sequence and dependency report

**Shared branch:** integration/end-to-end-v1.  
**Code integration head:** 4da0181d5e324d0a252b85b1fe63b783fa8da8a1. PR #10 merged at 430e625117f688b886eee5c1fe4b308f8b178f3e, followed by a synthetic unseen-fixture correction. Exact-head CI [48299033688](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48299033688) passed on Python 3.11/3.12. Latest docs/evidence branch head: 0c2c9ce2f8bd0a10c032cc7d7e1f4343d48f6f9d; exact-head CI [48299323791](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48299323791) also passed.  
**Final integration PR:** #2, open/draft, targeting main. The current main head is 0eb1532f21bf63e092b3b8befd8193f3527fe5e1. No direct merge to main.

## Completed foundations and domain integrations

### 1. PR #7: official WDC data foundation

Merged. Head b18b299d0521baa6dfc359f34ebcc07fbae9ebe1, merge commit ceb7a7d77f1dfbb65f66c96134e284808549712a. Exact-head CI [48151317498](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48151317498) passed. Source investigation [48144220917](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48144220917) inspected all 27 configurations, establishing nine eligible unseen cells and 18 blocked seen/half-seen cells. Preserve original archive records and all provenance.

### 2. PR #12: shared contracts and leakage safeguards

Merged. Head 90faef3824159009c169e69fb15949f7bfc39313, merge commit 3cd0351fc98627040ee987e0033c9d2d8badd761. Exact-head CI [48286025321](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48286025321) passed on Python 3.11/3.12 with Ruff, mypy and 156 tests per runtime. Focused unseen-data acceptance [48283357320](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48283357320) passed.

The predictive offer contract is exactly OfferFeatures(brand, title, description). No price/currency, IDs, labels, metadata or source fields are predictive features. Pairwise evaluation is unseen-only by default and rejects seen/half-seen.

### 3. PR #8: retrieval, resolution and price intelligence

Merged. Head d2b79007d6bc393f021e1c709054eaf9db7c3686, merge commit babf4e6f47e0f9b1f2120b8b73c356445f520425. Exact-head CI [48294162442](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48294162442) passed on Python 3.11/3.12, including FAISS parity.

The completed official 80pair/small/unseen runs [48292826420](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292826420) and [48292996003](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292996003) reported zero test selective pairwise P/R/F1, zero automatic matches, 1,861 review pairs, 2,639 rejects and zero pairwise clustering F1. The two runs are repetitions of one cell, not nine-cell completion. Preserve the checkpoint historical seen label caveat and the evidence that test was not loaded during training. No result should be described as a successful resolution benchmark.

### 4. PR #9: Transformer integration and comparison

Merged. Head b5b7fccc0dcc359b383474ec18cafd8adda94563, merge commit 626c936d837cea4ef05d191d9cbce31b4f8baeea. Exact-head CI [48294623051](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48294623051) passed on Python 3.11/3.12.

The original comparison [48152872502](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48152872502) failed report generation after producing artifacts. Report-only recovery [48285035760](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48285035760) succeeded without training, calibration fitting, threshold selection or test rescoring.

## Integrated sequence and remaining release verification

### 5. PR #10: classical baseline integration — merged

Merged into `integration/end-to-end-v1` at `430e625117f688b886eee5c1fe4b308f8b178f3e`. Source head `48f98111814156afd970c16333fa89bbcba517a1`; merge commit has prior integration head `290af9e04a5eae69ab058ab345d9003de9e6a17d` as first parent and PR #10 head as second parent.

- Exact-head PR #10 CI [48292182518](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182518) passed on Python 3.11/3.12, including Ruff, strict mypy and lightweight regression tests.
- Initial integration CI [48298557976](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48298557976) failed on a synthetic test fixture incorrectly labelled seen. The fixture was corrected to unseen with disjoint test entities; no production validation rule was changed. Current exact-head CI [48299033688](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48299033688) passed on Python 3.11/3.12.
- The merged files provide the validated 27-cell design, unseen-only nine-cell scoring selector, approved archive/partition provenance validation, resumable execution, signed cell manifests, hash-verified artifact aggregation, per-cell workflow, artifact review tooling, metrics/report generation and expanded tests.
- Only the nine unseen configurations can be scored. The 18 seen/half-seen cells remain blocked.
- Existing empirical run [48292182515](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515), code head `48f9811...`, passed static/regression checks. Three unseen cells were in progress and six queued; no full aggregate or empirical scorecard is yet verified. It is not a new run created by this integration merge.

### 6. PR #2: final consolidated verification

PR #2 remains open/draft, with integration/end-to-end-v1 targeting main. The current integration tip passes exact-head CI. Before release:
1. Complete exact-head CI for merge commit 430e625117f688b886eee5c1fe4b308f8b178f3e and resolve any regression without weakening safeguards.
2. Complete and verify the existing nine-cell unseen classical empirical workflow; require all artifact hashes and the complete aggregate manifest.
3. Inspect the in-progress WDC Products evaluation [48295418480](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48295418480) on predecessor head 626c936....
4. Run focused unseen-data acceptance on the final integration tip.
5. Confirm archive/split provenance, identity-only features, rejection of seen/half-seen scoring, the WDC Block derived-population caveat, Transformer report recovery and the poor completed one-cell Transformer result.
6. Refresh PR #2 from measured artifacts and close only when all release checks are complete.

Keep PR #2 draft until the classical integration and final evidence checks are complete. Do not merge it to main prematurely.

## Older PR disposition and branch hygiene

- PR #1: closed unmerged. All changed paths are present in the current integration tree through newer retrieval/resolution and price-intelligence code.
- PR #3: closed unmerged. All changed paths are present in the current tree through the newer classical implementation. Empirical classical completion is separate and remains open.
- PR #5: closed unmerged. All changed paths are present in the current tree through the WDC Block implementation and report.
- PR #6: all model/config/script/test paths are present through PR #9. Its only unique path, .github/workflows/train-transformer.yml, was migrated to integration as manual-dispatch-only in commit e759addeeb7a698c3764d2fe6932dd191b11f235. Exact-head CI [48296981536](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48296981536) passed; PR #6 is now closed unmerged as superseded. This workflow does not run automatically on integration pushes.

## Evidence rules

- Offline tests establish code and fixture behaviour, not official benchmark performance.
- The WDC Products 27-cell matrix is a source-integrity investigation, not a 27-cell performance benchmark.
- Only nine unseen WDC Products configurations are eligible for scoring.
- WDC Block results are on a derived query-disjoint population, not the untouched original query-test population.
- Transformer report recovery is not training or test scoring.
- A green empirical workflow can still record poor metrics; report the metrics and caveats, not only the workflow conclusion.
