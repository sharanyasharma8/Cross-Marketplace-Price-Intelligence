# Cross-Marketplace Price Intelligence

A reproducible product entity-resolution and historical offer-price research project built around the official WDC Products and WDC Block benchmarks.

## Project pipeline

The system connects these components:

1. Acquire and validate benchmark partitions.
2. Canonicalize product text and build the identity-only feature representation.
3. Generate candidates with lexical, rule-based or dense retrieval.
4. Score candidate pairs with a Transformer cross-encoder or classical pairwise baseline.
5. Calibrate match probabilities on validation data.
6. Route scores to automatic match, manual review or reject.
7. Build product clusters and evaluate clustering quality.
8. Aggregate observed offer prices by resolved entity and currency.

WDC Products is the pairwise/multiclass product-identity benchmark for training and resolution evaluation. WDC Block is a separate cross-table candidate-generation benchmark for blocking coverage, candidate depth and comparison reduction. Their results answer different questions and must not be combined into one score.

## Setup

Python 3.11 and 3.12 are exercised in CI. Python 3.13 is supported by the package metadata.

The repository's base environment and required development tools are installed from the checked-in `uv.lock`:

```bash
uv sync --locked --extra dev --extra monitoring
```

For the full classical and Transformer implementation, install the pinned CPU runtime dependencies using the same source separation exercised in CI:

```bash
uv pip install --python .venv/bin/python -r requirements-runtime.lock
uv pip install --python .venv/bin/python --no-deps \
  --index-url https://download.pytorch.org/whl/cpu "torch==2.6.0+cpu"
uv pip install --python .venv/bin/python --index-url https://pypi.org/simple \
  -r requirements-transformer.lock
```

Then run the project checks without resynchronizing away those explicitly installed runtime packages:

```bash
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy
uv run --no-sync pytest
```

Faiss and psutil are optional. NumPy exact dense retrieval and standard-library memory reporting remain available without them. The Transformer model checkpoint defaults to `distilbert-base-uncased`; its immutable revision can be set in the model configuration.

## Data acquisition and validation

Download an official WDC Products configuration:

```bash
uv run --no-sync python scripts/download_wdc.py --dataset 80pair
uv run --no-sync python scripts/download_wdc.py --dataset 80multi
```

The downloader records the source URL, retrieval timestamp, byte size and local SHA-256. It validates ZIP integrity, rejects unsafe, duplicate, or reserved extraction members and preserves the official split assignments. Raw archives and extracted rows remain outside version control.

After downloading one task archive, validate all three partitions and generate the measured quality report:

~~~bash
uv run --no-sync python scripts/validate_wdc.py --task pairwise --corner-case-percent 80 --development-size small --evaluation unseen
uv run --no-sync python scripts/profile_wdc.py --data-dir data/raw/wdc-products/extracted --task pairwise --corner-case-percent 80 --development-size small --evaluation unseen --output-dir reports/data-quality/wdc-80pair-small-unseen
~~~

The all-splits report records the archive and partition SHA-256 values, archive/CRC provenance, per-split and aggregate row counts, missingness counts/rates, label distribution, duplicate/conflict diagnostics, and the result of split-integrity checks. The command writes its report even when a post-load integrity check fails, then exits non-zero. It does not fabricate values when source archives are unavailable.

The typed contract lives in `src/product_resolution/schema.py`:

- `Offer` stores `offer_id`, identity attributes, price, `price_currency` and `product_entity_id`.
- `PairwiseExample` and `MulticlassExample` retain labels and split metadata separately.
- `OfferFeatures` is the predictive feature type.
- `offer_to_features(offer, profile="identity")` includes brand, title and description only.

Legacy mappings with `id`, `cluster_id` or `priceCurrency` are resolved to the canonical offer fields. Identifiers, product clusters, pair IDs, labels, hard-negative flags, unseen flags, source fields and split metadata are metadata, not predictive features.

## WDC Block small retrieval benchmark

Run against the official small archive:

```bash
uv run --no-sync python scripts/run_wdc_block_small.py \
  --output reports/metrics/wdc_block_small.json
```

Or provide a previously downloaded archive:

```bash
uv run --no-sync python scripts/run_wdc_block_small.py \
  --archive data/raw/wdc_block/wdcproducts80cc20rnd050un_block_s_train_s.zip \
  --output reports/metrics/wdc_block_small.json
```

The runner evaluates TF-IDF, BM25, BM25 with character trigrams and rule blocking. Candidate depth is selected using validation pair completeness, then evaluated once on the test population. Results include Recall@K, mean query recall, MRR, candidate precision, pair completeness, reduction ratio, candidate counts, index time and memory measurements when available. The runner writes JSON results, a Markdown report and a provenance manifest.

Dense retrieval uses the separate Transformer bi-encoder interface. It is only an empirical benchmark result when a trained encoder and the relevant catalogue/query data have actually been run.

## WDC Products Transformer training and pairwise evaluation

The checked-in `config/pairwise_manifest.json` pins the approved `80pair / small / unseen` configuration. First download and extract the official archive:

```bash
uv run --no-sync python scripts/download_wdc.py --dataset 80pair
```

The checked-in manifest is:

```json
{
  "train": "data/raw/wdc-products/extracted/80pair/wdcproducts80cc20rnd000un_train_small.json.gz",
  "validation": "data/raw/wdc-products/extracted/80pair/wdcproducts80cc20rnd000un_valid_small.json.gz",
  "test": "data/raw/wdc-products/extracted/80pair/wdcproducts80cc20rnd100un_gs.json.gz"
}
```

Run the integrated workflow:

```bash
uv run --no-sync python scripts/run_pairwise_experiment.py \
  --manifest config/pairwise_manifest.json \
  --model-config configs/models/transformer_wdc_80_small.json \
  --corner-case-percent 80 \
  --development-size small \
  --evaluation unseen \
  --calibration temperature \
  --seed 2026
```

The CLI loads and validates train and validation first, trains the bi-encoder and cross-encoder, selects checkpoints by validation PR-AUC, and loads the saved pairwise scorer. Only after training/checkpoint selection finishes does it load the official test partition. Calibration and three-way decision thresholds are fitted on validation predictions; the frozen model, calibrator and decision policy are then evaluated on test.

The training API has no test-partition parameter. The scorer interface accepts only pairs of identity-profile `OfferFeatures` and returns raw logits. Identifiers, entity IDs, labels, source metadata, price and currency are not passed to model inference.

The output report includes benchmark provenance, calibration metrics, decision-policy costs and thresholds, automatic-match/review/reject counts, selective pairwise metrics, risk-coverage, clustering metrics and currency-separated observed price summaries.

## Classical pairwise baselines

The classical implementation includes exact-match rules, word and character TF-IDF, Logistic Regression, Random Forest, XGBoost and interpretable pairwise features. The full 27-cell WDC Products design remains available for source-integrity profiling, but the empirical scorer is restricted to the nine unseen configurations approved by the source investigation. Use validation data for model/threshold selection and only the approved unseen test partition for final reporting. The classical models are comparison baselines, not substitutes for the Transformer encoders.

## Experiment outputs and provenance

Generated reports belong under `reports/`; model checkpoints and run artifacts belong under `artifacts/`. Raw dataset files, generated embeddings, indexes, model checkpoints and large prediction dumps remain outside version control.

For each real run, retain the benchmark configuration, split source paths and SHA-256 values, random seed, model/checkpoint identifier, calibration method, threshold costs and selected thresholds, clustering method, runtime and output paths.

Do not report synthetic fixture metrics as official benchmark results. Do not claim a benchmark or training run completed unless the official files were loaded and the run actually finished.

## Verification status and limits

Automated tests use lightweight synthetic fixtures and offline tiny Transformer modules. They verify interfaces, feature leakage boundaries, training/evaluation separation, calibration, clustering and price aggregation; they do not establish official benchmark performance.

Selected official-data evidence now exists, but it must be interpreted by workstream: WDC Products source-integrity profiling approved nine unseen configurations and blocked 18 seen/half-seen configurations; WDC Block metrics use a derived query-disjoint population and remain below the 99.5% validation target; the Transformer comparison report was recovered from existing artifacts after an original report-generation failure; and the classical unseen matrix remains incomplete at 0/9 cells. These results are not one unified benchmark. See [docs/PROJECT_EVIDENCE_STATUS.md](docs/PROJECT_EVIDENCE_STATUS.md) for run IDs, source provenance, limitations and current integration blockers. The CI workflow verifies installation, Ruff, strict mypy and the offline test suite on Python 3.11 and 3.12; offline tests do not establish benchmark performance.

## WDC Products evaluation boundary

The completed official-data source investigation profiled all 27 pairwise configurations: nine unseen configurations passed offer/pair disjointness checks, while all nine seen and all nine half-seen configurations failed because the original archive members contain cross-partition offer/pair reuse. The source rows were not filtered, reassigned, regenerated or rewritten. Only the nine unseen configurations (three corner-case levels by three development sizes) are currently approved for empirical model scoring. The complete 27-cell design remains available for source-integrity profiling, not a 27-cell performance claim.

Use the 80pair / small / unseen configuration for empirical workflows. The checked-in manifest pins the exact official 80pair/small/unseen train, validation and test members. Keep the original archive member names unchanged; do not substitute seen or half-seen test members.

The primary model-facing offer representation contains exactly brand, title and description. Price, currency, offer and pair identifiers, entity IDs, labels, source fields and split metadata remain available only where required for provenance, validation or post-resolution observed-price reporting; they are not predictive inputs.

The latest verified branch heads, experiment outcomes, failed runs and remaining dependencies are tracked in docs/PROJECT_EVIDENCE_STATUS.md. Offline tests establish implementation behaviour, not official benchmark performance.