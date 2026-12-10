# Cross-Marketplace Price Intelligence

A reproducible research repository for product candidate retrieval, pairwise entity matching, product clustering, and currency-safe summaries of observed marketplace offer prices.

The project evaluates whether marketplace offers can be matched to product entities using only identity text. It separates candidate generation, pairwise scoring, cluster construction, and observed-price analysis. **WDC Block and WDC Products are different tasks and their results must not be compared as if they were the same benchmark.**

This is a research implementation, not a production-ready matcher or a live marketplace price service.

## Problem and architecture

Product listings for the same item can differ in brand completeness, abbreviations, title formatting, model numbers, specifications, quantities, and descriptions. A matching system therefore needs to retrieve plausible candidates, score identity similarity, make conservative match/review/reject decisions, and avoid transitive cluster errors.

The pipeline is organised into these stages:

1. **Source acquisition and integrity:** download the official WDC archives, record retrieval metadata and local hashes, validate ZIP integrity, inspect partition membership, and retain source rows unchanged.
2. **Canonical identity representation:** normalise identity text and expose only brand, title, and description to predictive feature builders.
3. **Candidate generation:** lexical, rule-based, and dense retrieval are available for their respective tasks. WDC Block measures candidate generation only.
4. **Pairwise scoring:** classical TF-IDF and structured-feature baselines, plus Transformer bi-encoder and cross-encoder components, score candidate pairs.
5. **Validation-only policy:** use validation data for model/candidate selection, early stopping, calibration, and match/review/reject thresholds. Freeze models and policies before test scoring.
6. **Constrained entity resolution:** only accepted automatic-match edges enter clustering. Price-bearing resolution uses conservative constrained clustering and rejects inconsistent duplicate offer snapshots.
7. **Observed-price intelligence:** aggregate observed offers by resolved entity and currency. The system does not convert currencies or infer unobserved prices.

## Benchmark scope and data integrity

### WDC Products pairwise matching

The source-integrity investigation examined the complete 27-configuration design: 20%, 50%, and 80% corner-case proportions crossed with small, medium, and large development sizes and seen, half-seen, and unseen evaluation modes.

- **Nine unseen configurations are eligible.** Their source partitions pass offer-ID, pair-ID, unordered-pair and unseen-entity separation checks.
- **Eighteen configurations remain blocked.** All nine seen and all nine half-seen configurations contain original cross-partition offer/pair overlap.
- No source rows are filtered, reassigned, regenerated, or rewritten to make blocked cells pass.

The completed classical unseen matrix evaluates all nine eligible cells using seeds 42, 123, and 2026. Each cell has 4,500 held-out pairs, with 500 positive and 4,000 negative examples. The final aggregate reports 9/9 selected unseen configurations, no missing or invalid selected cells, and `full_matrix_complete=false` for the 27-cell design.

**Test populations are paired, not independent.** All three 20% cells share one ordered test pair-ID/label population; all three 50% cells share a second; all three 80% cells share a third. Three seeds provide descriptive variability only and do not support significance testing. Do not pool the nine cells as independent samples.

The full per-cell and per-seed classical scorecard, deterministic exact-rule results, artifact IDs, ZIP hashes, and limitations are in [docs/CLASSICAL_UNSEEN_RESULTS.md](docs/CLASSICAL_UNSEEN_RESULTS.md). The machine-readable and Markdown audit records are in `reports/validation/classical_unseen_final_artifact_audit.json` and `reports/validation/classical_unseen_final_artifact_audit.md`.

### WDC Block candidate generation

WDC Block evaluates retrieval/candidate generation, not pairwise product resolution or final clusters. Thirteen left-query IDs overlapped between the original validation and test files, so the measured held-out comparison uses a derived query-disjoint population and is not an untouched official test result.

At K=50, word plus character TF-IDF achieved 96.95% validation pair completeness and 96.58% derived held-out pair completeness. The configured 99.5% validation target was not reached. Supplementary K=200 lexical/hybrid research reached 130/131 validation pairs (99.24%), also below target; its 495/497 derived-test result uses the same derived query-disjoint population, not a new independent official holdout. See `docs/WDC_BLOCK_EVALUATION_AUDIT.md`.

## Measured outcomes and negative findings

### Classical unseen baselines

Across the 27 learned-model/seed runs per model in the nine eligible cells, descriptive test F1 ranges were:

| Model | Test F1 range across cells and seeds |
|---|---:|
| Word TF-IDF | 0.289 to 0.355 |
| Character TF-IDF | 0.311 to 0.394 |
| Magellan Random Forest | 0.370 to 0.528 |
| XGBoost | 0.350 to 0.555 |

These are descriptive results on three shared held-out populations, not independent replications, and are not a champion-selection rule. Exact-match rule F1 ranged from 0 to 0.232. The detailed scorecard records validation and test metrics per seed and all four deterministic rules.

### WDC Products Transformer

The current implementation pins the DistilBERT backbone to immutable revision `12040accade4e8a0f71eabdb258fecc2e7e948be`. Reusable checkpoints are checked against saved configuration, resolved revision, training summary, model-state files, backbone and tokenizer hashes. Calibration and decision thresholds are validation-only and are persisted before the test loader is opened. Transformer comparison runs also pin their RoBERTa revision.

The historical WDC Products evaluation is a **negative result**, not successful product resolution: retrieval found 213 of 500 positive pairs at K=50 (42.6% candidate recall); there were zero automatic matches and zero selective pairwise precision, recall, and F1. Clustering returned 1,000 singleton clusters for 500 true entities. B-cubed F1 was 0.6667, but pairwise clustering F1 was zero.

The historical report's SHA-256 does not match the digest recorded in its original manifest. The original report and manifest are preserved unchanged, and `artifacts/wdc_products_pairwise_historical_hash_reconciliation.json` records the historical evidence as excluded from reproducibility-verified acceptance. The report has not been rewritten and the held-out test has not been reopened for reconciliation.

### Observed-price intelligence

Price summaries use observed offer prices only and remain separated by currency. There is no FX conversion, fabricated seller count, inferred historical price, or claim of live marketplace coverage. The source data provides observed listing snapshots, not a continuously updated marketplace feed. Conflicting duplicate offer snapshots and unconstrained cluster merges are rejected before price aggregation.

## Scientific and engineering safeguards

- Predictive inputs are brand, title, and description only. Offer IDs, entity IDs, labels, prices, currencies, hard-negative flags, and source/split metadata remain outside the predictive representation.
- Train data fits vocabularies and model parameters. Validation selects models, hyperparameters, early stopping, calibration, and thresholds. Test is used only after the model and decision policy are frozen.
- Only the nine source-integrity-passed unseen configurations are eligible. The other 18 remain blocked.
- The archive extraction cache uses atomic marker creation and exact file/directory inventory and content-hash checks. Unsafe paths, symlinks, duplicate names, case/Unicode collisions, file/directory conflicts, and altered cache contents fail closed.
- Price-bearing clustering uses constrained union-find or complete linkage. Plain connected-components clustering is not accepted for price aggregation.
- Green unit tests and offline CI verify software behaviour; they do not establish empirical product-matching quality.

## Install and run

Python 3.11 and 3.12 are the CI-verified versions. Python 3.13 is not currently CI-verified.

Install the locked development, monitoring, classical, and Transformer runtimes:

```bash
uv sync --locked --extra dev --extra monitoring
uv pip install --python .venv/bin/python -r requirements-runtime.lock
uv pip install --python .venv/bin/python --no-deps \
  --index-url https://download.pytorch.org/whl/cpu "torch==2.6.0+cpu"
uv pip install --python .venv/bin/python --index-url https://pypi.org/simple \
  -r requirements-transformer.lock
```

Run the standard offline quality suite:

```bash
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy
uv run --no-sync pytest
```

FAISS is optional. When installed, verify exact retrieval parity against the NumPy fallback:

```bash
uv pip install --python .venv/bin/python "faiss-cpu>=1.8,<2"
uv run --no-sync pytest tests/test_retrieval.py -k faiss -q
```

### Acquire and validate WDC Products data

Raw archives and extracted data are stored outside version control.

```bash
uv run --no-sync python scripts/download_wdc.py --dataset 80pair
uv run --no-sync python scripts/validate_wdc.py --task pairwise \
  --corner-case-percent 80 --development-size small --evaluation unseen
uv run --no-sync python scripts/profile_wdc.py \
  --data-dir data/raw/wdc-products/extracted --task pairwise \
  --corner-case-percent 80 --development-size small --evaluation unseen \
  --output-dir reports/data-quality/wdc-80pair-small-unseen
```

The focused source acceptance workflow is `.github/workflows/wdc-focused-data-acceptance.yml`. It downloads the official 80pair archive, checks the pinned source hash and ZIP CRC, validates split provenance and unseen membership, and asserts the canonical Offer and identity-only feature contracts. It is a data-integrity check, not a model-scoring run.

### Run the benchmark workflows

- Classical unseen matrix: `.github/workflows/classical-unseen-benchmark.yml`. The completed canonical run is [48292182515](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515). Do not rerun completed empirical cells merely to obtain another green run.
- WDC Block candidate generation: `.github/workflows/wdc-block-benchmark.yml`.
- WDC Products resolution: `.github/workflows/wdc-products-pairwise-resolution.yml`.
- Transformer model comparison: `.github/workflows/transformer-model-comparison.yml`.

The commands and report locations for each workstream are described in the detailed evidence documents below. Running the full benchmark workflows may download official data and execute expensive models; the checked-in acceptance artifacts are the reproducibility record for the completed experiments.

## Evidence and repository map

| Topic | Implementation or evidence |
|---|---|
| Source integrity and split eligibility | `src/product_resolution/download.py`, `src/product_resolution/validation.py`, `config/pairwise_manifest.json`, `docs/PROJECT_EVIDENCE_STATUS.md` |
| WDC Block candidate generation | `docs/WDC_BLOCK_EVALUATION_AUDIT.md`, `reports/metrics/` |
| Classical unseen baselines | `docs/CLASSICAL_UNSEEN_RESULTS.md`, `reports/validation/classical_unseen_final_artifact_audit.*` |
| Transformer model, checkpoint, calibration and resolution | `docs/TRANSFORMER_MODELS.md`, `artifacts/wdc_products_pairwise_historical_hash_reconciliation.json` |
| Retrieval, clustering and observed prices | `src/product_resolution/retrieval/`, `src/product_resolution/pipeline.py`, `src/product_resolution/price_intelligence/` |
| Release sequencing and integration evidence | `docs/INTEGRATION_SEQUENCE.md`, `docs/PROJECT_EVIDENCE_STATUS.md` |

## Current release status

PR #17 (final nine-cell classical audit) and PR #14 (project-level release documentation) have been reviewed and merged into `integration/end-to-end-v1`. The live integration SHA is tracked by [PR #2](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/pull/2), which remains open and draft against `main`. Main remains at `0eb1532f21bf63e092b3b8befd8193f3527fe5e1`; no merge to main has been performed.

The final focused WDC source acceptance [run 48552458099](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48552458099) passed on source revision `f157167e51415ceaf42b385be18dc49496b13d3c`. It downloaded the official 80pair archive (21,985,075 bytes; SHA-256 `b2044939cee5ea6f12148a2f3551508de3cb77660dfc91767c44daaf9d8a9c4a`), validated its ZIP CRC and manifest, checked the train/validation/test partitions (2,500/2,500/4,500 rows), confirmed zero cross-split offer/pair overlap, zero overlap for the 500 unseen test entities, and verified the identity-only feature/schema contract across 19,000 offer endpoint occurrences. It performed no model training or test scoring. Evidence artifact `16407349908` (`wdc-focused-acceptance-7`) has ZIP SHA-256 `add1e5a16c957b1ee7824ad7d974616875c4ce301fb5a5fe9d9d1d8692cb0218`.

Exact-head CI [run 48552458268](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48552458268) passed on the same source revision: Python 3.11 and 3.12 each passed Ruff lint/format, strict mypy and the lightweight suite (332 passed, 1 optional FAISS-dependent skip); the separate FAISS/NumPy exact parity test passed (1 passed). The CI checked out a clean repository, verified the lockfile, installed pinned runtimes, and ran the checks.

The eligible nine-cell classical unseen matrix has complete verified artifacts. The 18 seen/half-seen configurations remain integrity-blocked, so the 27-cell matrix is not complete. WDC Block did not meet its 99.5% validation target. The historical Transformer result is negative (42.6% retrieval candidate recall at K=50, zero automatic matches, zero selective pairwise F1 and zero pairwise clustering F1); its historical report/manifest digest mismatch remains explicitly excluded from reproducibility-verified acceptance. Price summaries are observed offer prices only and separated by currency. This is a reproducible research candidate for review, not a production-ready matcher or live marketplace price service.
