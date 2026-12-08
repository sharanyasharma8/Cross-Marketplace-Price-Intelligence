"""Common Hugging Face module utilities and local checkpoint serialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor, nn


class TransformerModule(nn.Module):
    """Base class for models sharing a Hugging Face backbone and tokenizer."""

    def __init__(self, backbone: nn.Module, tokenizer: Any, config: Any) -> None:
        super().__init__()
        self.backbone = backbone
        self.tokenizer = tokenizer
        self.model_config = config

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @staticmethod
    def masked_mean_pool(hidden: Tensor, attention_mask: Tensor) -> Tensor:
        mask = attention_mask.unsqueeze(-1).to(dtype=hidden.dtype)
        summed = (hidden * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp_min(1.0)
        return summed / counts

    @staticmethod
    def last_hidden_state(outputs: Any) -> Tensor:
        if hasattr(outputs, "last_hidden_state"):
            return cast(Tensor, outputs.last_hidden_state)
        return cast(Tensor, outputs[0])

    def _tokenize(
        self,
        texts: list[str],
        second_texts: list[str] | None = None,
    ) -> dict[str, Tensor]:
        if second_texts is None:
            encoded = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=self.model_config.max_length,
                return_tensors="pt",
            )
        else:
            encoded = self.tokenizer(
                texts,
                second_texts,
                padding=True,
                truncation=True,
                max_length=self.model_config.max_length,
                return_tensors="pt",
            )
        return {key: value.to(self.device) for key, value in encoded.items()}

    def save_pretrained(self, output_dir: str | Path) -> Path:
        """Save model weights, tokenizer files, backbone config and model config."""
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        tokenizer_dir = output / "tokenizer"
        tokenizer_dir.mkdir(parents=True, exist_ok=True)
        save_tokenizer = getattr(self.tokenizer, "save_pretrained", None)
        if callable(save_tokenizer):
            save_tokenizer(tokenizer_dir)

        backbone_config_dir = output / "backbone_config"
        backbone_config_dir.mkdir(parents=True, exist_ok=True)
        backbone_config = getattr(self.backbone, "config", None)
        save_config = getattr(backbone_config, "save_pretrained", None)
        if callable(save_config):
            save_config(backbone_config_dir)
        elif backbone_config is not None:
            values = vars(backbone_config) if hasattr(backbone_config, "__dict__") else {}
            (backbone_config_dir / "config.json").write_text(
                json.dumps(values, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

        cpu_state = {name: value.detach().cpu() for name, value in self.state_dict().items()}
        torch.save(cpu_state, output / "model_state.pt")
        (output / "transformer_config.json").write_text(
            json.dumps(self.model_config.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return output

    @staticmethod
    def _load_saved_components(
        checkpoint_dir: Path,
        backbone: nn.Module | None,
        tokenizer: Any | None,
    ) -> tuple[nn.Module, Any]:
        if backbone is None or tokenizer is None:
            try:
                from transformers import AutoConfig, AutoModel, AutoTokenizer  # type: ignore[import-untyped]
            except ImportError as exc:
                raise RuntimeError(
                    "Loading a saved Transformer requires transformers; "
                    "install requirements-transformer.lock"
                ) from exc
            if tokenizer is None:
                tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir / "tokenizer")
            if backbone is None:
                config_path = checkpoint_dir / "backbone_config"
                if not (config_path / "config.json").exists():
                    raise FileNotFoundError(f"Missing saved backbone configuration: {config_path}")
                backbone_config = AutoConfig.from_pretrained(config_path)
                backbone = AutoModel.from_config(backbone_config)
        return backbone, tokenizer

    @staticmethod
    def _read_model_config(checkpoint_dir: Path) -> Any:
        from product_resolution.models.common import TransformerModelConfig

        config_path = checkpoint_dir / "transformer_config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Missing model configuration: {config_path}")
        return TransformerModelConfig.from_dict(json.loads(config_path.read_text(encoding="utf-8")))

    def _load_state(self, checkpoint_dir: Path) -> None:
        state_path = checkpoint_dir / "model_state.pt"
        if not state_path.exists():
            raise FileNotFoundError(f"Missing model weights: {state_path}")
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        self.load_state_dict(state, strict=True)
