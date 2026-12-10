"""Transformer cross-encoder for raw binary product-match logits."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import Tensor, nn

from product_resolution.models.base import TransformerModule
from product_resolution.models.common import (
    TransformerModelConfig,
    load_huggingface_components,
    pair_identity_text,
)
from product_resolution.schema import OfferFeatures

OfferPair = tuple[OfferFeatures, OfferFeatures]


class TransformerPairwiseScorer(TransformerModule):
    """Cross-encoder scorer compatible with the pairwise reranking interface."""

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
        self.classifier = nn.Linear(int(hidden_size), 1)

    @classmethod
    def from_huggingface(
        cls,
        config: TransformerModelConfig | None = None,
    ) -> TransformerPairwiseScorer:
        model_config = config or TransformerModelConfig()
        backbone, tokenizer = load_huggingface_components(
            model_config.model_checkpoint,
            model_config.revision,
        )
        return cls(backbone, tokenizer, model_config)

    def score_pair_tensors(self, pairs: Sequence[OfferPair]) -> Tensor:
        if not pairs:
            return torch.empty((0,), device=self.device)
        left_texts: list[str] = []
        right_texts: list[str] = []
        for left, right in pairs:
            left_text, right_text = pair_identity_text(left, right)
            left_texts.append(left_text)
            right_texts.append(right_text)
        tokens = self._tokenize(left_texts, right_texts)
        outputs = self.backbone(**tokens)
        hidden = self.last_hidden_state(outputs)
        pooled = self.masked_mean_pool(hidden, tokens["attention_mask"])
        return cast(Tensor, self.classifier(pooled).squeeze(-1))

    def score_pairs(self, pairs: Sequence[OfferPair]) -> list[float]:
        """Return finite raw binary matching logits, preserving pair order."""
        rows = list(pairs)
        if not rows:
            return []
        was_training = self.training
        self.eval()
        scores: list[float] = []
        try:
            with torch.inference_mode():
                for start in range(0, len(rows), self.model_config.batch_size):
                    logits = self.score_pair_tensors(
                        rows[start : start + self.model_config.batch_size]
                    )
                    scores.extend(logits.detach().cpu().tolist())
        finally:
            self.train(was_training)
        if len(scores) != len(rows):
            raise RuntimeError("Pairwise scorer returned an unexpected number of logits")
        values = np.asarray(scores, dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Pairwise scorer produced non-finite logits")
        return [float(value) for value in values]

    @classmethod
    def load_pretrained(
        cls,
        checkpoint_dir: str | Path,
        backbone: nn.Module | None = None,
        tokenizer: Any | None = None,
    ) -> TransformerPairwiseScorer:
        path = Path(checkpoint_dir)
        config = cls._read_model_config(path)
        loaded_backbone, loaded_tokenizer = cls._load_saved_components(path, backbone, tokenizer)
        model = cls(loaded_backbone, loaded_tokenizer, config)
        model._load_state(path)
        model.eval()
        return model
