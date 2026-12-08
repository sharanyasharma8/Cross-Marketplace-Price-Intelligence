# Transformer model layer

This package provides the Transformer encoders and scorer used by the integrated retrieval and resolution pipeline.

## Model interfaces

- `TransformerBiEncoder.encode_offers(offers) -> np.ndarray` returns one finite, L2-normalized float32 vector per offer in input order. It can be passed directly as the dense-index encoder.
- `TransformerPairwiseScorer.score_pairs(pairs) -> list[float]` accepts pairs of `OfferFeatures` and returns one finite raw binary matching logit per pair in input order.

Both models use the configured Hugging Face Transformer backbone and masked mean pooling. The bi-encoder uses a learned projection head and shared-weight offer encodings. The pairwise scorer tokenizes the two identity texts as a sequence pair and applies a binary classification head.

## Leakage boundary

Both encoders operate only on the identity fields in `OfferFeatures`: brand, title and description. The type itself has no fields for prices, currency, identifiers, entity IDs, labels, pair IDs, hard-negative flags, unseen flags, split metadata or arbitrary source fields.

Pair labels are used only as training targets. The trainer accepts train and validation examples; it has no test-partition parameter. The integrated CLI opens the held-out test partition only after training and checkpoint selection are complete.

## Install

The base development environment is installed from the checked-in `uv.lock`:

```bash
uv sync --locked --extra dev --extra monitoring
```

Install the pinned classical runtime, CPU PyTorch wheel and remaining Transformer dependencies separately:

```bash
uv pip install --python .venv/bin/python -r requirements-runtime.lock
uv pip install --python .venv/bin/python --no-deps \
  --index-url https://download.pytorch.org/whl/cpu "torch==2.6.0+cpu"
uv pip install --python .venv/bin/python --index-url https://pypi.org/simple \
  -r requirements-transformer.lock
```

The separate PyTorch CPU index avoids unsafe cross-index resolution for the complete requirements set.

## Train and evaluate

The current WDC Products source-integrity gate approves only unseen-mode configurations for empirical scoring. The model config defaults to 80pair/small/unseen.

Acquire the official pairwise archive:

```bash
uv run --no-sync python scripts/download_wdc.py --dataset 80pair
```

Resolve the exact official train, validation and unseen test member paths, then write them to a JSON manifest:

```json
{
  "train": "PATH_TO_OFFICIAL_TRAIN_PARTITION",
  "validation": "PATH_TO_OFFICIAL_VALIDATION_PARTITION",
  "test": "PATH_TO_OFFICIAL_UNSEEN_TEST_PARTITION"
}
```

Run the integrated pairwise workflow:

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

The CLI loads and validates train and validation, trains the bi-encoder and pairwise scorer, selects checkpoints on validation, reloads the scorer and only then opens the unseen test partition. Calibration and match/reject thresholds are selected using validation predictions.

The standalone training command only loads train and validation:

```bash
uv run --no-sync python scripts/train_transformer_models.py \
  --config configs/models/transformer_wdc_80_small.json
```

## Checkpoints and evidence

Artifacts are written below `artifacts/transformer/wdc_80_small/`:

- `bi_encoder/`: weights, tokenizer, backbone config, model config, training config, provenance and training history.
- `pairwise_scorer/`: corresponding pairwise checkpoint artifacts.
- `training_run_summary.json`: checkpoint identifiers, best epochs, runtime, validation metrics, train/validation provenance and `test_split_loaded: false`.

Use `TransformerBiEncoder.load_pretrained(path)` and `TransformerPairwiseScorer.load_pretrained(path)` for inference. Fresh-process reload and checkpoint-hash checks are covered by offline tests.

A prior workflow completed Transformer training on an earlier branch, but it is training/validation evidence only. A completed training workflow does not establish held-out test performance. Its checkpoint must be hash-verified and checked for compatibility before reuse. No final WDC Products test metric or DistilBERT-versus-RoBERTa conclusion is currently claimed in this branch.

## Retrieval integration

```python
from product_resolution.models import (
    TransformerBiEncoder,
    TransformerPairwiseScorer,
)
from product_resolution.retrieval.embedding_index import build_embedding_index
from product_resolution.retrieval.reranker import rerank_candidates

encoder = TransformerBiEncoder.load_pretrained("artifacts/transformer/wdc_80_small/bi_encoder")
scorer = TransformerPairwiseScorer.load_pretrained(
    "artifacts/transformer/wdc_80_small/pairwise_scorer"
)
dense_index = build_embedding_index(catalogue, encoder)
ranked = rerank_candidates(query_offer, candidates, scorer)
```

The bi-encoder and cross-encoder should be evaluated as distinct roles. Do not add a second backbone or stacked architecture without controlled validation evidence that justifies the additional model cost.
