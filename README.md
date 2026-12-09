# Cross-Marketplace Price Intelligence

A reproducible research repository for product candidate retrieval, pairwise entity matching, product clustering, and currency-safe summaries of observed marketplace offer prices.

The research question is whether product offers from different marketplace listings can be retrieved and resolved into product entities using only identity text, and what the resulting evidence says about coverage, matching quality, clustering errors, and observed price variation. This repository is an offline benchmark and research implementation, not a live price-monitoring service or a production-approved matching system.

## Two benchmarks, two different tasks

The repository deliberately keeps WDC Products and WDC Block results separate.

| Benchmark | Research task | Input and principal evaluation |
|---|---|---|
| **WDC Products** | Pairwise product matching and downstream entity resolution | Official labelled offer pairs; classify match/non-match, then evaluate clusters against product entities. |
| **WDC Block** | Candidate generation / product-to-catalogue retrieval | Table A query offers and Table B catalogue offers; retrieve relevant catalogue candidates and measure pair completeness, query recall, MRR, labelled-candidate precision/coverage, reduction and runtime. |

WDC Block retrieval does not establish pairwise classifier quality or successful clustering. WDC Products pairwise scores do not establish retrieval coverage. The tasks, populations, metrics and source-split caveats must not be conflated.

## Research pipeline

1. **Acquire and preserve the sources.** Download the official archives, verify ZIP integrity, record archive and partition SHA-256 values, and retain source/split provenance. Source rows are not rewritten to make an invalid split pass.
2. **Canonicalise identity text.** Normalize the allowed brand, title and description strings.
3. **Generate candidates.** The integrated code provides lexical TF-IDF, BM25, deterministic rule blocking and dense retrieval interfaces. The completed integrated WDC Block study covers lexical and rule methods; a separate dense/hybrid study is available in open PR #13 and is not yet integrated.
4. **Classify candidate pairs.** Available implementations include fixed exact-match rules, word-only and character-only TF-IDF with Logistic Regression, structured identity-only Random Forest and XGBoost, and a Transformer cross-encoder.
5. **Calibrate and decide.** Temperature scaling and isotonic calibration are supported. Match, manual-review and reject decisions are selected using validation data only.
6. **Resolve entities.** Automatic-match edges can be converted to a graph and clustered with connected components, constrained union-find or complete linkage. Identity contradictions are checked before constrained merges.
7. **Summarise observed prices.** The price layer groups observed offers by resolved entity and explicit currency. It does not infer prices, convert currencies or claim live price availability.

## Predictive feature and evaluation policy

The predictive offer representation is exactly:

- **brand**
- **title**
- **description**

Offer and pair IDs, entity/cluster IDs, labels, split/evaluation flags, hard-negative flags, source metadata, price and currency are not predictive features. They may be retained for source integrity, joins, training targets, diagnostics, evaluation or downstream observed-price aggregation as appropriate. In particular, price and currency are not inputs to the primary matchers.

TF-IDF vocabularies and learned model parameters are fitted on training data. Candidate/model selection, early stopping, calibration and decision thresholds use validation data only. The final test set is opened only after the model and policy are frozen, and is used for final evaluation rather than tuning.

For WDC Products pairwise scoring, only the nine **unseen** configurations are approved: 20%, 50% and 80% corner-case settings crossed with small, medium and large development sizes. The nine **seen** and nine **half-seen** configurations are blocked by cross-partition offer/pair overlap found in the original archive members. Do not score these 18 configurations as leakage-free, or filter/reassign source rows to bypass the audit.

## What is implemented

- Typed shared schemas, canonical source loaders and strict split/identity validation.
- Official WDC Products source acquisition, archive/partition provenance and integrity reporting.
- Lexical and rule-based WDC Block candidate generators, retrieval metrics and a benchmark runner.
- Exact-match, TF-IDF, structured classical and Transformer pairwise scoring implementations.
- Validation-only calibration and selective match/review/reject policy interfaces.
- Graph-based entity resolution, constrained clustering and cluster metrics.
- Observed-price parsing and aggregation within explicit currency groups.
- Classical unseen-only cell execution, resumable state, signed cell manifests, artifact hashing and a complete-matrix aggregation gate.
- CI for Python 3.11 and 3.12 plus optional FAISS-versus-NumPy exact retrieval parity.

Implementation and test completion do not imply strong empirical performance. See the [evidence register](docs/PROJECT_EVIDENCE_STATUS.md) for current runs, negative results, limitations and release gates. Detailed methods are linked below rather than duplicated here.

## Current evidence at a glance

- The latest integration HEAD, **31ae0044990c7ea72ecb0f9b108b4a38357e65dc**, passes exact-head CI for Python 3.11 and 3.12, including lint, format, strict typing, lightweight tests and FAISS exact parity.
- The integrated WDC Block small retrieval benchmark uses a **derived query-disjoint** validation/test population because 13 query IDs overlap in the original validation/test files. Its validation target of 99.5% pair completeness was not met at K=50.
- The latest inspected WDC Products end-to-end run ([48295418480](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48295418480), evaluated at predecessor code HEAD `626c936d837cea4ef05d191d9cbce31b4f8baeea`) retrieved only 213/500 positive pairs at K=50 (42.6% candidate recall), produced zero automatic matches and zero selective pairwise F1, and yielded 1,000 singleton clusters for 500 true entities (pairwise clustering F1=0). The checkpoint and test-split provenance were verified; final-tip acceptance remains outstanding.
- The classical nine-cell unseen benchmark is still running on PR #10's source branch. At the latest audit, two cells had complete uploaded artifacts, three were running and four were queued. No complete, hash-verified nine-cell aggregate is available.
- A separate WDC Block dense/hybrid K=50 study and proposed K=200 extension are in open PR #13. The K=200 workflow and PR CI currently fail; those results and changes are not part of the integration branch.

Offline CI success is not empirical benchmark acceptance. No performance claim should be made without the corresponding inspected, provenance-verified evidence. See [PROJECT_EVIDENCE_STATUS.md](docs/PROJECT_EVIDENCE_STATUS.md).

## Reproduce from a clean checkout

### Environment and quality checks

Python 3.11 and 3.12 are the CI-tested runtimes. **pyproject.toml** permits Python 3.13, but Python 3.13 is not currently CI-verified.

~~~bash
git clone https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence.git
cd Cross-Marketplace-Price-Intelligence
git switch integration/end-to-end-v1
git checkout 31ae0044990c7ea72ecb0f9b108b4a38357e65dc

make install

uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy
uv run --no-sync pytest
~~~

**make install** uses the committed **uv.lock**, **requirements-runtime.lock** and **requirements-transformer.lock**. It installs the development/monitoring extras, the pinned runtime, CPU PyTorch and Transformer dependencies. **make check** runs lint, type checking and tests; use the explicit format-check command above as well.

### Acquire and validate WDC Products

Raw archives and extracted benchmark rows are intentionally excluded from Git. Download the official archives:

~~~bash
uv run --no-sync python scripts/download_wdc.py --dataset 20pair
uv run --no-sync python scripts/download_wdc.py --dataset 50pair
uv run --no-sync python scripts/download_wdc.py --dataset 80pair
~~~

Validate the approved unseen configuration and generate a data profile:

~~~bash
uv run --no-sync python scripts/validate_wdc.py \
  --task pairwise \
  --corner-case-percent 80 \
  --development-size small \
  --evaluation unseen

uv run --no-sync python scripts/profile_wdc.py \
  --data-dir data/raw/wdc-products/extracted \
  --task pairwise \
  --corner-case-percent 80 \
  --development-size small \
  --evaluation unseen \
  --output-dir reports/data-quality/wdc-80pair-small-unseen
~~~

The tracked **config/pairwise_manifest.json** pins the approved train, validation and unseen test paths and SHA-256 values. The validator checks the evaluation mode and source/split integrity; it does not modify the official source rows.

### Run the WDC Block K=50 benchmark

~~~bash
uv run --no-sync python scripts/run_wdc_block_small.py \
  --output reports/metrics/wdc_block_small.json \
  --manifest reports/metrics/wdc_block_small_manifest.json \
  --report reports/metrics/wdc_block_small.md
~~~

The report and **docs/WDC_BLOCK_EVALUATION_AUDIT.md** explain the derived query-disjoint validation/test assignment and its limitations.

### Run the WDC Products Transformer experiment

Use the approved manifest and model config:

~~~bash
uv run --no-sync python scripts/run_pairwise_experiment.py \
  --manifest config/pairwise_manifest.json \
  --model-config configs/models/transformer_wdc_80_small.json \
  --corner-case-percent 80 \
  --development-size small \
  --evaluation unseen \
  --calibration temperature \
  --seed 42
~~~

The CLI verifies the official partitions and checkpoint provenance, uses validation for calibration and decision-policy selection, and scores the unseen test only after the model and policy are frozen. The standalone **scripts/train_transformer_models.py** command is train/validation-only; it does not open test.

### Run the classical unseen benchmark

After downloading and validating the official archives:

~~~bash
uv run --no-sync python scripts/run_classical_benchmarks.py \
  --evaluation-modes unseen
~~~

The approved matrix contains exactly nine configurations and seeds 42, 123 and 2026. The workflow shards cells, verifies each cell's source provenance and signed artifact manifest, and publishes the aggregate only when all nine cells are complete and valid. The 18 overlapping seen/half-seen configurations remain excluded.

## Evidence and methodology documents

- [Project evidence status and release checklist](docs/PROJECT_EVIDENCE_STATUS.md)
- [Integration sequence and PR disposition](docs/INTEGRATION_SEQUENCE.md)
- [Shared data contract](docs/DATA_CONTRACT.md) and [experiment protocol](docs/EXPERIMENT_PROTOCOL.md)
- [WDC source partition integrity investigation](docs/WDC_PARTITION_INTEGRITY_INVESTIGATION.md)
- [WDC Block evaluation audit](docs/WDC_BLOCK_EVALUATION_AUDIT.md) and [benchmark report](docs/WDC_BLOCK_BENCHMARK_REPORT.md)
- [Retrieval methodology](docs/RETRIEVAL_METHODOLOGY.md)
- [Classical baseline implementation](docs/CLASSICAL_BASELINES.md) and [unseen-run evidence audit](docs/CLASSICAL_UNSEEN_RESULTS.md)
- [Transformer model comparison](docs/TRANSFORMER_MODEL_COMPARISON.md), [reproducibility record](docs/TRANSFORMER_REPRODUCIBILITY.md) and [unseen pairwise audit](docs/WDC_PRODUCTS_PAIRWISE_UNSEEN_AUDIT.md)
- [Calibration methodology](docs/CALIBRATION_METHODOLOGY.md) and [clustering methodology](docs/CLUSTERING_METHODOLOGY.md)

## Data, provenance and scope boundaries

Raw archives, extracted source rows, generated embeddings, indexes, checkpoints, predictions and large run outputs belong under ignored **data/**, **artifacts/** and **reports/** paths and are not committed. Commit source code, tests, small configuration files and reviewable evidence/provenance documents. Retain archive and partition hashes, model/tokenizer revisions, checkpoint hashes, seeds, calibration/threshold settings, code revision and output checksums for each accepted run.

Observed-price summaries describe historical source observations only. They are grouped by explicit currency; no FX conversion, inferred price or live-price claim is made.

The current integration is a research repository. It is **not approved for production deployment or automatic real-world product resolution**. Final release review remains blocked until the empirical acceptance gates in the evidence register are satisfied.
