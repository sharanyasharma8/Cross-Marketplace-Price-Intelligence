# Cross-Marketplace Price Intelligence

A reproducible product entity-resolution and observed marketplace offer-price research project using the WDC Products and WDC Block benchmarks.

The project separates candidate generation, pairwise product matching, entity clustering and post-resolution observed-price analysis. Evidence from WDC Block and WDC Products is reported separately because the benchmarks measure different tasks.

## Project pipeline

1. Acquire and validate official benchmark archives and partitions.
2. Canonicalise product identity text.
3. Generate candidates using lexical, rule-based or dense retrieval.
4. Score candidate pairs with an identity-only Transformer cross-encoder or classical baseline.
5. Calibrate probabilities and select match/review/reject thresholds on validation data.
6. Build product clusters from accepted match edges and evaluate against benchmark entities.
7. Aggregate observed offer prices by resolved entity and currency.

## Important evaluation constraints

### WDC Products

The completed official-data integrity investigation loaded all 27 pairwise configurations. Nine unseen configurations passed offer/pair disjointness checks. All nine seen and all nine half-seen configurations failed because the original source archive members contain cross-partition offer/pair reuse. The issue was traced to the source data, not the loader or pair-ID construction.

Only the nine unseen configurations are currently approved for empirical scoring. Do not score or report the 18 blocked configurations as leakage-free. Do not filter, reassign, regenerate or rewrite official rows to force them to pass.

### WDC Block

A real WDC Block small run completed on the official archive. Word + character TF-IDF achieved 96.95% validation and 96.58% held-out pair completeness at K=50. The configured 99.5% validation target was not reached by any evaluated method. The source validation and test files share 13 left-query IDs; the run deterministically assigned those overlapping IDs to disjoint derived query populations. Its held-out metrics must therefore be described as results on a derived query-disjoint population, not as an untouched original official test split. The methodology and complete figures are in `docs/WDC_BLOCK_EVALUATION_AUDIT.md`.

## Setup

Python 3.11 and 3.12 are exercised by CI. The package metadata permits Python 3.13, but 3.13 is not CI-verified.

Install the complete development, classical and Transformer environment using the same source-separated installation approach as CI:

```bash
make install
```

Alternatively:

```bash
uv sync --locked --extra dev --extra monitoring
uv pip install --python .venv/bin/python -r requirements-runtime.lock
uv pip install --python .venv/bin/python --no-deps \
  --index-url https://download.pytorch.org/whl/cpu "torch==2.6.0+cpu"
uv pip install --python .venv/bin/python --index-url https://pypi.org/simple \
  -r requirements-transformer.lock
```

Run quality checks:

```bash
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy
uv run --no-sync pytest
```

Faiss and psutil are optional. NumPy exact dense retrieval remains available without Faiss. The optional Faiss backend is verified separately against NumPy where the dependency is installed.

## Data acquisition

Download and extract WDC Products pairwise archives:

```bash
uv run --no-sync python scripts/download_wdc.py --dataset 20pair
uv run --no-sync python scripts/download_wdc.py --dataset 50pair
uv run --no-sync python scripts/download_wdc.py --dataset 80pair
```

Raw archives and extracted data remain outside version control. The downloader records source URL, retrieval time, byte size and local SHA-256, and validates archive integrity.


After downloading a task archive, validate all three official partitions and generate the measured quality report:

~~~bash
uv run --no-sync python scripts/validate_wdc.py --task pairwise --corner-case-percent 80 --development-size small --evaluation unseen
uv run --no-sync python scripts/profile_wdc.py --data-dir data/raw/wdc-products/extracted --task pairwise --corner-case-percent 80 --development-size small --evaluation unseen --output-dir reports/data-quality/wdc-80pair-small-unseen
~~~

The report records archive and partition hashes, archive/CRC provenance, row counts, missingness, label distribution, duplicate/conflict diagnostics and split-integrity results. It does not rewrite or filter official source rows.

The canonical data types live in `src/product_resolution/schema.py`:

- `Offer` retains offer identifiers, brand/title/description, observed price/currency, product entity ID and source fields.
- `PairwiseExample` and `MulticlassExample` keep labels and split metadata outside the predictive representation.
- `OfferFeatures` contains exactly brand, title and description.

Raw price/currency fields exist for provenance and observed-price aggregation; they are not allowed in predictive features.

## WDC Block small retrieval benchmark

Run the lexical blocker benchmark against the official small archive:

```bash
uv run --no-sync python scripts/run_wdc_block_small.py \
  --output reports/metrics/wdc_block_small.json \
  --manifest reports/metrics/wdc_block_small_manifest.json \
  --report reports/metrics/wdc_block_small.md
```

The runner evaluates word/character TF-IDF, BM25, BM25 with character trigrams and rule blocking. K is selected on validation only. Test retrieval is performed after K is frozen. The report contains Recall@K, pair completeness, mean query recall, MRR, labelled-candidate precision and coverage, reduction ratio, runtime, memory and provenance.

The completed run and its limitations are documented in `docs/WDC_BLOCK_EVALUATION_AUDIT.md`. Do not interpret precision over explicitly labelled candidates as catalogue-wide precision; unlabelled candidates are unknown, not negatives. Dense retrieval is not part of the empirical WDC Block leaderboard because this run did not use a controlled trained encoder.

## WDC Products Transformer training/evaluation

Use the official 80pair/small/unseen configuration. Resolve the actual train, validation and unseen test files from the extracted archive (the official member names encode corner-case, development-size and unseen tags). Do not invent or rename source partitions.

Create a JSON manifest with the resolved file paths:

```json
{
  "train": "PATH_TO_OFFICIAL_80PAIR_SMALL_TRAIN_FILE",
  "validation": "PATH_TO_OFFICIAL_80PAIR_SMALL_VALIDATION_FILE",
  "test": "PATH_TO_OFFICIAL_80PAIR_SMALL_UNSEEN_TEST_FILE"
}
```

Run the integrated workflow:

```bash
uv run --no-sync python scripts/run_pairwise_experiment.py \
  --manifest configs/pairwise_manifest.json \
  --model-config configs/models/transformer_wdc_80_small.json \
  --corner-case-percent 80 \
  --development-size small \
  --evaluation unseen \
  --calibration temperature \
  --seed 2026
```

The CLI verifies that the manifest/configuration agree, loads train and validation first, trains and selects checkpoints using validation data, reloads the saved scorer, and only then opens test. Calibration and match/reject thresholds are selected on validation. The test partition is used for final reporting only.

The standalone training command writes checkpoints and training history without opening test:

```bash
uv run --no-sync python scripts/train_transformer_models.py \
  --config configs/models/transformer_wdc_80_small.json
```

## Classical baselines

The primary classical feature contract is also identity-only. The current approved scoring command evaluates the nine unseen configurations only:

```bash
uv run --no-sync python scripts/run_classical_benchmarks.py \
  --evaluation-modes unseen
```

The runner writes its evidence under `reports/results/classical_unseen/` and explicitly marks the result as a nine-cell subset, not a completed 27-cell matrix. See `docs/CLASSICAL_BASELINES.md`.

## Evidence status and limitations

The current repository has a working integrated architecture and offline CI, but not all completed workstreams have been merged into the integration branch. Account 1's data-integrity investigation and Account 2's WDC Block empirical result are in separate open PR branches; the Account 3 classical empirical run and Account 4 Transformer held-out evaluation still require final artifact inspection. Do not infer that these are part of this branch's code merely because their results are documented.

The latest verified PR/workflow evidence and branch status are maintained in `docs/PROJECT_EVIDENCE_STATUS.md`. Update that file when newer results are inspected.

Automated tests use synthetic/offline fixtures. They validate interfaces and safety boundaries; they do not establish benchmark performance. Never report fixture metrics as official results.

## Provenance and outputs

Generated reports belong under `reports/`; model checkpoints and run artifacts belong under `artifacts/`. Raw archives, extracted rows, embeddings, indexes and large prediction dumps remain outside version control.

For each real run, retain configuration, source/archive and partition SHA-256 values, random seeds, model/tokenizer revision, checkpoint hashes, calibration settings, threshold costs, runtime and output checksums. Observed prices must be labelled as historical source observations and grouped by currency; no FX conversion or live-price claim is made.
