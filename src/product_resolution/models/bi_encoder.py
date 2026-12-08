"""Transformer bi-encoder for normalized product identity embeddings."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor, nn

from product_resolution.models.base import TransformerModule
from product_resolution.models.common import (
    TransformerModelConfig,
    load_huggingface_components,
    offer_identity_text,
)
from product_resolution.schema import Offer


class TransformerBiEncoder(TransformerModule):
    """Shared-weight product encoder returning L2-normalized dense vectors.

    The model is callable with a sequence of offers for the dense retrieval interface.
    """

    def __init__(
        self,
        backbone: nn.Module,
        tokenizer: Any,
        config: TransformerModelConfig | None = None,
    ) -> None:
        model_config = config or TransformerModelConfig()
        super().__init__(backbone, tokenizer, model_config)
        transformer_config = getattr(backbone, "config", None)
        hidden_size = getattr(transformer_config, "hidden_size", None)
        if hidden_size is None:
            hidden_size = getattr(transformer_config, "dim", None)
        if hidden_size is None:
            raise ValueError("The supplied backbone must expose config.hidden_size or config.dim")
        self.projection = nn.Linear(int(hidden_size), model_config.embedding_dim)

    @classmethod
    def from_huggingface(
        cls,
        config: TransformerModelConfig | None = None,
    ) -> TransformerBiEncoder:
        model_config = config or TransformerModelConfig()
        backbone, tokenizer = load_huggingface_components(
            model_config.model_checkpoint,
            model_config.revision,
        )
        return cls(backbone, tokenizer, model_config)

    def encode_texts_tensor(self, texts: list[str]) -> Tensor:
        if not texts:
            return torch.empty((0, self.model_config.embedding_dim), device=self.device)
        tokens = self._tokenize(texts)
        outputs = self.backbone(**tokens)
        hidden = self.last_hidden_state(outputs)
        pooled = self.masked_mean_pool(hidden, tokens["attention_mask"])
        projected = self.projection(pooled)
        return F.normalize(projected, p=2, dim=1)

    def encode_offer_tensors(self, offers: Sequence[Offer]) -> Tensor:
        return self.encode_texts_tensor([offer_identity_text(offer) for offer in offers])

    def encode_offers(self, offers: Sequence[Offer]) -> NDArray[np.float32]:
        """Encode offers in input order, batching large catalogues efficiently."""
        rows = list(offers)
        if not rows:
            empty = np.empty((0, self.model_config.embedding_dim), dtype=np.float32)
            return cast(NDArray[np.float32], empty)
        was_training = self.training
        self.eval()
        batches: list[NDArray[np.float32]] = []
        try:
            with torch.no_grad():
                for start in range(0, len(rows), self.model_config.batch_size):
                    embeddings = self.encode_offer_tensors(
                        rows[start : start + self.model_config.batch_size]
                    )
                    batch_array = embeddings.detach().cpu().numpy().astype(np.float32, copy=False)
                    batches.append(cast(NDArray[np.float32], batch_array))
        finally:
            self.train(was_training)
        result = cast(NDArray[np.float32], np.concatenate(batches, axis=0))
        if result.shape != (len(rows), self.model_config.embedding_dim):
            raise RuntimeError("Bi-encoder returned an unexpected embedding shape")
        if not np.isfinite(result).all():
            raise ValueError("Bi-encoder produced non-finite embeddings")
        norms = np.linalg.norm(result, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-4):
            raise ValueError("Bi-encoder embeddings are not L2-normalized")
        return result

    def forward(self, offers: Sequence[Offer]) -> NDArray[np.float32]:
        """Callable adapter used by the dense retrieval index."""
        return self.encode_offers(offers)

    @classmethod
    def load_pretrained(
        cls,
        checkpoint_dir: str | Path,
        backbone: nn.Module | None = None,
        tokenizer: Any | None = None,
    ) -> TransformerBiEncoder:
        path = Path(checkpoint_dir)
        config = cls._read_model_config(path)
        loaded_backbone, loaded_tokenizer = cls._load_saved_components(path, backbone, tokenizer)
        model = cls(loaded_backbone, loaded_tokenizer, config)
        model._load_state(path)
        model.eval()
        return model
