# Transformer model layer

This package provides the two external model interfaces expected by the retrieval/resolution workstream. It is based only on the WDC typed contract and does not change the shared schema or retrieval implementation.

## Model interfaces

- `TransformerBiEncoder.encode_offers(offers) -> np.ndarray` returns one finite, L2-normalized float32 vector per offer in input order. The model is also callable, so it can be passed directly as the dense index encoder.
- `TransformerPairwiseScorer.score_pairs(pairs) -> list[float]` returns one finite raw binary matching logit per pair in input order. The scorer exposes the exact method expected by the external reranker.

Both models use the same Hugging Face Transformer backbone family and masked mean pooling. The bi-encoder uses a learned projection head and independent shared-weight passes over the two offers. The pairwise scorer tokenizes the two offer texts as a sequence pair and applies a binary classification head.

## Leakage boundary

Every offer is converted with `offer_to_features(offer, profile="identity")`. Only brand, title, and description are rendered into text. The model input formatter does not read offer IDs, entity IDs, pair IDs, labels, hard-negative flags, unseen flags, split metadata, price, currency, or arbitrary source fields. Empty identity attributes produce a fixed safe placeholder.

Pair labels are consumed only as training targets. The trainer receives only train and validation pair lists; its API has no test parameter, and the CLI loads only the official train and validation partitions.

## Install

The CPU model runtime is pinned in `requirements-transformer.lock`:

- PyTorch `2.6.0+cpu`
- Transformers `4.48.3`
- Tokenizers `0.21.0`
- Hugging Face Hub `0.28.1`
- Safetensors `0.5.2`
- NumPy `2.2.2`

Install the model runtime and the foundation development tools:

```bash
uv sync --locked --no-dev
uv pip install --index-strategy unsafe-best-match --python .venv/bin/python -r requirements-transformer.lock
uv pip install --python .venv/bin/python -r requirements-dev.lock
```

The model checkpoint defaults to `distilbert-base-uncased`. The checkpoint name and optional immutable Hub revision can be changed in the run configuration or from the command line. The exact resolved Hub commit is recorded in checkpoint metadata when the Hub provides it.

## Train the official WDC 80% / small configuration

Download and extract the official 80-pair archive:

```bash
python scripts/download_wdc.py --dataset 80pair
```

Train both models:

```bash
python scripts/train_transformer_models.py \
  --config configs/models/transformer_wdc_80_small.json
```

The default run uses max sequence length 128, batch size 16, learning rate 2e-5, two epochs, patience 1, and seed 42. These values are configurable in JSON and with CLI overrides. The device is selected automatically (CUDA when available, otherwise CPU).

Training uses binary cross entropy with logits. The bi-encoder loss is applied to cosine similarity divided by the configured temperature; the cross-encoder predicts raw logits directly. Positive-class weighting is enabled only when train-split class imbalance is material and is capped by configuration. The selection metric is validation PR-AUC. Best weights are restored from the best validation epoch, with early stopping controlled by validation non-improvement. No test partition is loaded or used.

## Checkpoints and evidence

Artifacts are written below the ignored `artifacts/transformer/wdc_80_small/` directory:

- `bi_encoder/`: full state, tokenizer, backbone config, model config, training config, provenance, and training history.
- `pairwise_scorer/`: equivalent pairwise checkpoint artifacts.
- `training_run_summary.json`: checkpoint identifier/path, best epoch, runtime, validation metrics, train/validation provenance, and explicit `test_split_loaded: false`.

Use `TransformerBiEncoder.load_pretrained(path)` and `TransformerPairwiseScorer.load_pretrained(path)` for inference. They reconstruct the backbone from the saved local config and weights and load the tokenizer from the checkpoint directory; training code and the original Hub download are not needed after the checkpoint is saved.

Raw WDC archives, extracted data, and trained weights are never committed. The dedicated GitHub Actions training workflow stores run outputs as a short-lived Actions artifact when the official archive and model checkpoint can be reached.

## Retrieval integration

The models intentionally do not import or modify the separate retrieval branch:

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

The retrieval import paths above are provided by the separate `systems/retrieval-resolution` branch. This model branch is deliberately based on `foundation/wdc-data-pipeline`, as requested, and preserves that separation.
