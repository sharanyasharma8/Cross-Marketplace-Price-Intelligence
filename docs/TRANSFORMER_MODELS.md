# Transformer model layer

This package provides the Transformer encoders and scorer used by the integrated retrieval and resolution pipeline.

## Model interfaces

- `TransformerBiEncoder.encode_offers(offers) -> np.ndarray` returns one finite, L2-normalized float32 vector per offer in input order. The model is also callable, so it can be passed directly as the dense-index encoder.
- `TransformerPairwiseScorer.score_pairs(pairs) -> list[float]` accepts pairs of `OfferFeatures` and returns one finite raw binary matching logit per pair in input order. This is the scorer interface expected by the reranker.

Both models use the same Hugging Face Transformer backbone family and masked mean pooling. The bi-encoder uses a learned projection head and independent shared-weight passes over the two offers. The pairwise scorer tokenizes the two identity texts as a sequence pair and applies a binary classification head.

## Leakage boundary

The bi-encoder converts each typed offer using `offer_to_features(offer, profile="identity")`. The cross-encoder receives `OfferFeatures` directly. Only brand, title and description are rendered into model text.

The model input formatter does not read offer IDs, entity IDs, pair IDs, labels, hard-negative flags, unseen flags, split metadata, price, currency or arbitrary source fields. Empty identity attributes produce a fixed safe placeholder.

Pair labels are used only as training targets. The trainer accepts official train and validation pair lists; its API has no test parameter. The integrated CLI opens the test partition only after model training and checkpoint selection are complete.

## Install

The base development environment is installed from the checked-in `uv.lock`:

```bash
uv sync --locked --extra dev --extra monitoring
```

The project pins the classical runtime in `requirements-runtime.lock`, the CPU PyTorch wheel separately, and the remaining Transformer packages in `requirements-transformer.lock`:

```bash
uv pip install --python .venv/bin/python -r requirements-runtime.lock
uv pip install --python .venv/bin/python --no-deps \
  --index-url https://download.pytorch.org/whl/cpu "torch==2.6.0+cpu"
uv pip install --python .venv/bin/python --index-url https://pypi.org/simple \
  -r requirements-transformer.lock
```

This separates the official CPU PyTorch wheel source from ordinary PyPI dependencies. Do not use an unsafe multi-index resolver strategy for the full requirements set.

The default checkpoint is `distilbert-base-uncased`. The checkpoint name and optional immutable Hub revision can be changed in the model configuration. The resolved Hub commit is recorded in checkpoint metadata when provided by the model hub.

## Train and evaluate

Acquire the official WDC Products 80-pair archive:

```bash
uv run --no-sync python scripts/download_wdc.py --dataset 80pair
```

Create the train/validation/test path manifest and run the integrated pairwise CLI:

```bash
uv run --no-sync python scripts/run_pairwise_experiment.py \
  --manifest config/pairwise_manifest.json \
  --model-config configs/models/transformer_wdc_80_small.json \
  --corner-case-percent 80 \
  --development-size small \
  --evaluation seen \
  --calibration temperature \
  --seed 2026
```

The CLI loads train and validation, trains the bi-encoder and pairwise scorer, and selects checkpoints using validation PR-AUC. It then loads the saved pairwise model and opens the test split only after model fitting has finished. Calibration and match/reject thresholds are selected on validation data; test is used for final reporting.

The standalone training command is also available when only checkpoints and training history are required:

```bash
uv run --no-sync python scripts/train_transformer_models.py \
  --config configs/models/transformer_wdc_80_small.json
```

## Checkpoints and evidence

Artifacts are written below the ignored `artifacts/transformer/wdc_80_small/` directory:

- `bi_encoder/`: weights, tokenizer, backbone config, model config, training config, provenance and training history.
- `pairwise_scorer/`: equivalent pairwise checkpoint artifacts.
- `training_run_summary.json`: checkpoint identifiers, best epochs, runtime, validation metrics, train/validation provenance and explicit `test_split_loaded: false`.

Use `TransformerBiEncoder.load_pretrained(path)` and `TransformerPairwiseScorer.load_pretrained(path)` for inference. They reconstruct the backbone from saved local configuration and weights and load the tokenizer from the checkpoint directory.

Raw WDC archives, extracted data, model checkpoints and large prediction dumps are not committed.

## Retrieval integration

```python
from product_resolution.models import (
    TransformerBiEncoder,
    TransformerPairwiseScorer,
)
from product_resolution.retrieval.embedding_index import build_embedding_index
from product_resolution.retrieval.reranker import rerank_candidates

encoder = TransformerBiEncoder.load_pretrained(
    "artifacts/transformer/wdc_80_small/bi_encoder"
)
scorer = TransformerPairwiseScorer.load_pretrained(
    "artifacts/transformer/wdc_80_small/pairwise_scorer"
)
dense_index = build_embedding_index(catalogue, encoder)
ranked = rerank_candidates(query_offer, candidates, scorer)
```
