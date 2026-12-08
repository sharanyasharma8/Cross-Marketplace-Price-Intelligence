# Cross-Marketplace Price Intelligence

A reproducible product entity-resolution research project using the official WDC Products benchmark.

## Scope

The data foundation provides benchmark acquisition, typed loading, partition validation, conservative text preprocessing, serialization, and measured profiling. Raw data, generated reports, and checkpoints are not stored in Git.

## Setup

Python 3.11–3.13 and [uv](https://docs.astral.sh/uv/) are supported.

```bash
uv sync --locked --no-dev
uv pip install --python .venv/bin/python -r requirements-dev.lock
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy
uv run --no-sync pytest
```

## Acquire the benchmark

```bash
uv run --no-sync python scripts/download_wdc.py --dataset 80pair
uv run --no-sync python scripts/download_wdc.py --dataset all
```

The downloader supports all six official archives: 20/50/80 pairwise and 20/50/80 multiclass.
Files are stored below `data/raw/wdc-products/`, which is ignored by Git. The manifest records
source URL, UTC retrieval time, byte size, SHA-256 digest, and local ZIP CRC validation. The WDC
page does not publish upstream checksums, so the digest is local provenance, not an upstream-signed
checksum. Interrupted transfers resume when HTTP range requests are supported; a completed corrupt
transfer is discarded and retried from the beginning. Extraction markers include hashes of the
extracted files, so missing or modified files are restored instead of silently reusing them.

Official source: [WDC Products benchmark](https://webdatacommons.org/largescaleproductcorpus/wdc-products/index.html).

## Shared data contract

Import the frozen dataclasses from `product_resolution.schema`. Source `id` maps to `offer_id`,
`cluster_id` maps to `product_entity_id`, and `priceCurrency` maps to `price_currency`.
Labels and evaluation metadata remain separate from the predictive `OfferFeatures` type.
`offer_to_features(offer, profile="identity")` returns only brand, title, and description.
Price and currency are only included when the `official` profile is explicitly selected.
See [the contract](docs/DATA_CONTRACT.md) for field names and function signatures.

## Load a partition

```python
from pathlib import Path
from product_resolution.loader import load_pairwise
from product_resolution.schema import BenchmarkConfig
from product_resolution.validation import raise_for_errors, validate_pairwise

config = BenchmarkConfig("pairwise", 80, "small", "seen")
train = load_pairwise(Path("train.json.gz"), config, "train")
raise_for_errors(validate_pairwise(train))
```

Loaders accept JSON Lines, gzip JSON Lines, and JSON arrays, preserve source fields and row order,
and do not alter official partitions. `load_benchmark_split(data_dir, config, split)` resolves
extracted partition files and fails when the match is missing or ambiguous.

## Validate all official partitions

```bash
uv run --no-sync python scripts/validate_wdc.py --task pairwise \
  --corner-case-percent 80 --development-size small --evaluation unseen
```

The validator loads the selected train, validation, and gold-standard test partitions,
then checks offer and pair separation, repeated attributes, pairwise labels against entity IDs,
multiclass labels against entity IDs, and evaluation configuration integrity. Seen/unseen
membership is checked against both training and validation offers, without changing official splits.

## Profile a partition

```bash
uv run --no-sync python scripts/profile_wdc.py --input path/to/train.json.gz \
  --task pairwise --corner-case-percent 80 --development-size small \
  --evaluation seen --split train --output-dir reports/wdc-80pair-train
```

The profiling command validates loaded records and writes measured JSON and Markdown outputs.

## Data handling

- Official train, validation, and test files are read without regenerating partitions.
- IDs, entity clusters, labels, pair IDs, hard-negative flags, unseen flags, and provenance are
  metadata, not predictive inputs.
- `configs/datasets.json` records official source fields and supported configurations.
- Fixed-seed and logging helpers are provided in `product_resolution.reproducibility`.
- Tests use lightweight synthetic fixtures; they do not download data or train models.
