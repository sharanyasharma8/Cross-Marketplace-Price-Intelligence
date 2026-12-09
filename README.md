# Cross-Marketplace Price Intelligence

A reproducible product entity-resolution and observed marketplace offer-price research project using the WDC Products and WDC Block benchmarks.

The project separates candidate generation, pairwise product matching, entity clustering and post-resolution observed-price analysis. WDC Block and WDC Products results are reported separately because the benchmarks measure different tasks.

## Project pipeline

1. Acquire and validate official benchmark archives and partitions.
2. Canonicalise product identity text.
3. Generate candidates using lexical, rule-based or dense retrieval.
4. Score candidate pairs with an identity-only Transformer cross-encoder or classical baseline.
5. Calibrate probabilities and select match, review and reject thresholds on validation data.
6. Build product clusters from accepted match edges and evaluate against benchmark entities.
7. Aggregate observed offer prices by resolved entity and currency.

## Important evaluation constraints

### WDC Products

The official source-integrity investigation inspected all 27 pairwise configurations: three corner-case percentages (20/50/80), three development sizes (small/medium/large) and three evaluation modes (seen/half-seen/unseen). Nine unseen configurations passed offer-ID, pair-ID and unordered-pair disjointness. All nine seen and all nine half-seen configurations were blocked because the original source archive members contain cross-partition overlap.

Only the nine unseen configurations are approved for empirical scoring. Do not score or report the 18 blocked configurations as leakage-free. Do not filter, reassign, regenerate or rewrite official rows to make them pass.

### WDC Block

The completed WDC Block small run used a derived query-disjoint evaluation population because 13 left-query IDs were shared by the original source validation and test files. Word plus character TF-IDF achieved 96.95% validation and 96.58% derived held-out pair completeness at K=50. The configured 99.5% validation target was not reached by any evaluated method. The held-out result is not a score on the untouched original official test partition. See docs/WDC_BLOCK_EVALUATION_AUDIT.md.

## Setup

Python 3.11 and 3.12 are exercised by CI. The package metadata permits Python 3.13, but 3.13 is not CI-verified.

Install the complete development, classical and Transformer environment using the same source-separated installation approach as CI:

~~~bash
make install
~~~

Alternatively:

~~~bash
uv sync --locked --extra dev --extra monitoring
uv pip install --python .venv/bin/python -r requirements-runtime.lock
uv pip install --python .venv/bin/python --no-deps \
  --index-url https://download.pytorch.org/whl/cpu "torch==2.6.0+cpu"
uv pip install --python .venv/bin/python --index-url https://pypi.org/simple \
  -r requirements-transformer.lock
~~~

Run quality checks:

~~~bash
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy
uv run --no-sync pytest
~~~

Faiss and psutil are optional. NumPy exact dense retrieval remains available without Faiss. The optional Faiss backend is verified separately against NumPy where the dependency is installed.

## Data acquisition

Download and extract WDC Products pairwise archives:

~~~bash
uv run --no-sync python scripts/download_wdc.py --dataset 20pair
uv run --no-sync python scripts/download_wdc.py --dataset 50pair
uv run --no-sync python scripts/download_wdc.py --dataset 80pair
~~~

Raw archives and extracted data remain outside version control. The downloader records source URL, retrieval time, byte size and local SHA-256, and validates archive integrity.

Validate the approved 80pair/small/unseen partitions and generate the measured quality report:

~~~bash
uv run --no-sync python scripts/validate_wdc.py --task pairwise --corner-case-percent 80 --development-size small --evaluation unseen
uv run --no-sync python scripts/profile_wdc.py --data-dir data/raw/wdc-products/extracted --task pairwise --corner-case-percent 80 --development-size small --evaluation unseen --output-dir reports/data-quality/wdc-80pair-small-unseen
~~~

The report records archive and partition hashes, archive/CRC provenance, row counts, missingness, label distribution, duplicate/conflict diagnostics and split-integrity results. It does not rewrite or filter official source rows.

The canonical data types live in src/product_resolution/schema.py:

- Offer retains offer identifiers, brand/title/description, observed price/currency, product entity ID and source fields.
- PairwiseExample and MulticlassExample keep labels and split metadata outside the predictive representation.
- OfferFeatures contains exactly brand, title and description.

Raw price/currency fields are retained for provenance and observed-price aggregation. They are not part of predictive features.

## WDC Block small retrieval benchmark

Run the lexical blocker benchmark against the official small archive:

~~~bash
uv run --no-sync python scripts/run_wdc_block_small.py \
  --output reports/metrics/wdc_block_small.json \
  --manifest reports/metrics/wdc_block_small_manifest.json \
  --report reports/metrics/wdc_block_small.md
~~~

The runner evaluates word/character TF-IDF, BM25, BM25 with character trigrams and rule blocking. K is selected on validation only. Test retrieval is performed after K is frozen. The report contains Recall@K, pair completeness, mean query recall, MRR, labelled-candidate precision and coverage, reduction ratio, runtime, memory and provenance.

A separate dense/hybrid research track reuses only the verified Transformer bi-encoder and reports its K=50 baseline and validation-controlled K=200 extension in `docs/WDC_BLOCK_DENSE_HYBRID_PROTOCOL.md`. Those results use a deterministic derived query-disjoint population, not the untouched official test split. The 99.5% validation pair-completeness target is not claimed as met unless the run artifact records it.

Do not interpret precision over explicitly labelled candidates as catalogue-wide precision. Unlabelled candidates are unknown, not negatives. The dense/hybrid K=200 work is a supplementary candidate-generation study using a verified bi-encoder; it is reported separately from the original lexical K=50 baseline because it extends the protocol on the same derived population rather than creating a new independent holdout.

## WDC Products Transformer training and evaluation

Use the tracked config/pairwise_manifest.json. It pins the official WDC 80pair/small train and validation partitions and the unseen rnd100un test partition, with source SHA-256 values. The manifest explicitly sets evaluation to unseen, as required by the CLI. After downloading the 80pair archive, run:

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

The CLI checks the manifest evaluation mode, official unseen test member, benchmark/model configuration, partition hashes and train/validation split integrity. It loads train and validation first, trains and selects checkpoints using validation data, reloads the saved scorer, and only then opens test. Calibration and match/review/reject thresholds are selected on validation. The test partition is used for final reporting only.

The standalone training command writes checkpoints and training history using train and validation only; it does not open test:

~~~bash
uv run --no-sync python scripts/train_transformer_models.py \
  --config configs/models/transformer_wdc_80_small.json
~~~

The Actions workflow Transformer WDC training experiment (manual) is retained for deliberate manual dispatch only. It is not triggered by ordinary pushes or documentation updates.

The completed 80pair/small/unseen evaluation recorded zero test selective pairwise precision, recall and F1, zero automatic matches, 1,861 manual-review pairs and 2,639 rejects. Clustering produced 1,000 clusters for 500 true entities, with pairwise F1 of zero. This is a documented poor result, not a successful resolution benchmark or evidence that the other eight unseen configurations have been evaluated. See docs/PROJECT_EVIDENCE_STATUS.md.

## Classical baselines

The primary classical feature contract is identity-only. The current approved scoring selector is limited to the nine unseen configurations:

~~~bash
uv run --no-sync python scripts/run_classical_benchmarks.py \
  --evaluation-modes unseen
~~~

The resumable nine-cell workflow is in progress. No complete classical empirical scorecard is verified yet. See docs/CLASSICAL_BASELINES.md and docs/PROJECT_EVIDENCE_STATUS.md.

## Current integration and evidence status

PRs #7 (data foundation), #12 (shared contracts), #8 (retrieval/resolution) and #9 (Transformer integration) are merged into integration/end-to-end-v1. PR #6 is closed as superseded; its unique Transformer training workflow is retained for manual dispatch only. PR #10 (classical integration) is merged into integration/end-to-end-v1. Its exact-head CI is green; the existing nine-cell unseen empirical workflow remains in progress and no complete scorecard is verified. PR #2 remains open and draft against main.

The integration CI validates offline interfaces, formatting, types and regression tests. These checks do not establish official benchmark performance. The WDC Products 27-cell investigation is a data-integrity assessment, not a 27-cell performance benchmark. The WDC Block metrics use a derived query-disjoint population. Transformer report recovery is a report-generation repair, not a new model experiment.

The live PR heads, workflow runs, artifact hashes, evidence limitations and remaining blockers are maintained in docs/PROJECT_EVIDENCE_STATUS.md.

## Provenance and outputs

Generated reports belong under reports/; model checkpoints and run artifacts belong under artifacts/. Raw archives, extracted rows, embeddings, indexes and large prediction dumps remain outside version control.

For each real run, retain configuration, source/archive and partition SHA-256 values, random seeds, model/tokenizer revision, checkpoint hashes, calibration settings, threshold costs, runtime and output checksums. Observed prices must be labelled as historical source observations and grouped by currency; no FX conversion or live-price claim is made.
