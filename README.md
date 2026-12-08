# Cross-Marketplace Price Intelligence

A reproducible product entity-resolution and historical offer-price research project built around the official WDC Products and WDC Block benchmarks.

## Project pipeline

The system is organized into separable stages:

1. Acquire and validate the official benchmark partitions.
2. Canonicalize product text and construct the allow-listed identity representation.
3. Generate a compact candidate set with lexical, rule-based or dense retrieval.
4. Score candidate pairs with a trained pair scorer.
5. Calibrate match probabilities using validation data.
6. Route predictions to automatic match, manual review or reject.
7. Build product clusters and measure clustering quality.
8. Aggregate observed offer prices by resolved entity and currency.

WDC Products is the pairwise/multiclass product-identity benchmark used for model training and resolution evaluation. WDC Block is the separate cross-table candidate-generation benchmark used to evaluate blocking coverage, candidate depth and comparison reduction. Their results must not be merged into one score.

## Setup

Python 3.11 and 3.12 are exercised in CI. Python 3.13 is supported by the package metadata.

~~~bash
uv lock
uv sync --locked --extra dev
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy
uv run --locked pytest
~~~

Optional extras:

~~~bash
uv sync --locked --extra dev --extra models
uv sync --locked --extra dev --extra faiss
uv sync --locked --extra dev --extra monitoring
~~~

The models extra provides the optional PyTorch/Transformers runtime for the Transformer workstream. Faiss and psutil remain optional; NumPy exact dense retrieval and standard-library memory reporting are available without them.

## Data acquisition and validation

Download an official WDC Products configuration:

~~~bash
uv run --locked python scripts/download_wdc.py --dataset 80pair
uv run --locked python scripts/download_wdc.py --dataset 80multi
~~~

The downloader records the source URL, retrieval timestamp, byte size and local SHA-256. It validates ZIP integrity, rejects unsafe extraction paths and never rewrites the official split assignments. Raw archives and extracted rows remain outside version control.

The typed contract lives in src/product_resolution/schema.py:

- Offer stores offer_id, identity attributes, price, price_currency and product_entity_id.
- PairwiseExample and MulticlassExample retain labels and split metadata separately.
- OfferFeatures is the only model feature type.
- offer_to_features(offer, profile="identity") includes brand, title and description only.

product_entity_id, source cluster_id, pair IDs, labels, hard-negative flags, unseen flags, source fields and split metadata are evaluation/training metadata, not predictive features.

## WDC Block small retrieval benchmark

After obtaining the official small archive:

~~~bash
uv run --locked python scripts/run_wdc_block_small.py \
  --output reports/metrics/wdc_block_small.json
~~~

Or provide a local archive:

~~~bash
uv run --locked python scripts/run_wdc_block_small.py \
  --archive data/raw/wdc_block/wdcproducts80cc20rnd050un_block_s_train_s.zip \
  --output reports/metrics/wdc_block_small.json
~~~

The runner evaluates TF-IDF, BM25, BM25 with character trigrams and rule blocking. Candidate depth is selected on validation data using the configured pair-completeness target, then evaluated on the test population. Dense retrieval is exposed through the encoder interface and should only be reported once a trained encoder is available.

## WDC Products pairwise resolution experiment

The integration runner loads the official typed partitions, validates them, passes only identity-feature pairs and labels into a scorer factory, calibrates logits on validation, selects the three-way decision thresholds on validation, then evaluates the test partition and its product clusters.

Create a JSON manifest with the paths for one benchmark configuration:

~~~json
{
  "train": "data/raw/wdc-products/extracted/80pair/train.json.gz",
  "validation": "data/raw/wdc-products/extracted/80pair/validation.json.gz",
  "test": "data/raw/wdc-products/extracted/80pair/test_seen.json.gz"
}
~~~

Run with a scorer factory supplied by the model package:

~~~bash
uv run --locked python scripts/run_pairwise_experiment.py \
  --manifest config/pairwise_manifest.json \
  --scorer-factory product_resolution.models.adapter:build_scorer \
  --corner-case-percent 80 \
  --development-size small \
  --evaluation seen \
  --calibration temperature \
  --seed 2026
~~~

The scorer factory contract is:

~~~python
build_scorer(training_feature_pairs, *, artifact_dir, seed) -> scorer
scorer.score_pairs(feature_pairs) -> sequence[float]
~~~

Each training item is (left_features, right_features, label). Each scoring item is (left_features, right_features). Both feature objects are OfferFeatures produced with the identity profile; identifiers, product clusters, labels, source metadata, price and currency are not passed to the scorer. The factory is responsible for fitting/saving the model and returning a compatible scorer. The model implementation is supplied by the separate model workstream.

Calibration and decision thresholds are fit on validation data only. The final test partition is scored once, after those choices are frozen. The report includes calibration, selective pairwise and clustering metrics, error examples and currency-separated historical prices.

## Experiment outputs and provenance

Generated reports belong under reports/; model checkpoints and run artifacts belong under artifacts/. Both are ignored by Git except for their .gitkeep placeholders. Save source-file SHA-256 values, benchmark configuration, random seeds, model configuration and threshold assumptions alongside every real run.

Raw dataset files, generated embeddings, indexes, model checkpoints and large prediction dumps remain outside version control.

Do not report synthetic fixture metrics as official benchmark results. Do not claim a benchmark was executed unless the official files were loaded and the run completed.

## Current execution limitations

The integration interfaces for retrieval, calibration, clustering, price aggregation and pairwise experiment orchestration are present. A reviewable models/transformer-matching branch and evaluation/wdc-block-small branch are still required before a complete trained-Transformer and real WDC Block evaluation can be claimed. The WDC Block runner has synthetic tests, but its real archive schema and performance remain unverified until the official archive is downloaded and run.
