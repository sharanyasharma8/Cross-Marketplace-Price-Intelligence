"""Common Transformer utilities and integrity-checked local checkpoint handling."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any, cast

import torch
from torch import Tensor, nn


class TransformerModule(nn.Module):
    """Base class for models sharing a Transformer backbone and tokenizer."""

    CHECKPOINT_FORMAT_VERSION = 1

    def __init__(self, backbone: nn.Module, tokenizer: Any, config: Any) -> None:
        super().__init__()
        self.backbone = backbone
        self.tokenizer = tokenizer
        self.model_config = config

    @property
    def device(self) -> torch.device:
        """Return the device of the first model parameter, with a CPU fallback."""
        parameter = next(self.parameters(), None)
        return parameter.device if parameter is not None else torch.device("cpu")

    @staticmethod
    def masked_mean_pool(hidden: Tensor, attention_mask: Tensor) -> Tensor:
        """Average non-padding token states only; an all-masked row maps to zero."""
        if hidden.ndim != 3 or attention_mask.ndim != 2:
            raise ValueError("hidden states and attention masks must have ranks 3 and 2.")
        if hidden.shape[:2] != attention_mask.shape:
            raise ValueError(
                "attention-mask dimensions must match the hidden-state batch/sequence."
            )
        mask = attention_mask.to(device=hidden.device, dtype=hidden.dtype).unsqueeze(-1)
        summed = (hidden * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp_min(1.0)
        return summed / counts

    @staticmethod
    def last_hidden_state(outputs: Any) -> Tensor:
        if hasattr(outputs, "last_hidden_state"):
            return cast(Tensor, outputs.last_hidden_state)
        try:
            return cast(Tensor, outputs[0])
        except (IndexError, KeyError, TypeError) as exc:
            raise ValueError("Transformer backbone output has no last hidden state.") from exc

    def _tokenize(
        self,
        texts: list[str],
        second_texts: list[str] | None = None,
    ) -> dict[str, Tensor]:
        if not texts:
            raise ValueError("Tokenization requires at least one text.")
        if second_texts is not None and len(second_texts) != len(texts):
            raise ValueError("Paired text batches must have equal lengths.")
        if any(not isinstance(text, str) for text in texts):
            raise TypeError("All model inputs must be strings.")
        if second_texts is not None and any(not isinstance(text, str) for text in second_texts):
            raise TypeError("All paired model inputs must be strings.")

        token_args = {
            "padding": True,
            "truncation": True,
            "max_length": self.model_config.max_length,
            "return_tensors": "pt",
        }
        if second_texts is None:
            encoded = self.tokenizer(texts, **token_args)
        else:
            encoded = self.tokenizer(texts, second_texts, **token_args)
        if "attention_mask" not in encoded:
            raise ValueError("The tokenizer must return an attention_mask.")

        tensors: dict[str, Tensor] = {}
        for key, value in encoded.items():
            if not isinstance(value, Tensor):
                raise TypeError(f"Tokenizer output {key!r} is not a torch.Tensor.")
            if value.shape[0] != len(texts):
                raise ValueError(f"Tokenizer output {key!r} has an unexpected batch dimension.")
            tensors[str(key)] = value.to(self.device)
        return tensors

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def save_pretrained(self, output_dir: str | Path) -> Path:
        """Save weights, local tokenizer, architecture config and a SHA-256 manifest."""
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)

        tokenizer_dir = output / "tokenizer"
        tokenizer_dir.mkdir(parents=True, exist_ok=True)
        save_tokenizer = getattr(self.tokenizer, "save_pretrained", None)
        if not callable(save_tokenizer):
            raise TypeError("The tokenizer must implement save_pretrained(directory).")
        save_tokenizer(tokenizer_dir)
        if not any(path.is_file() for path in tokenizer_dir.rglob("*")):
            raise RuntimeError("Tokenizer save_pretrained completed without writing any files.")

        backbone_config_dir = output / "backbone_config"
        backbone_config_dir.mkdir(parents=True, exist_ok=True)
        backbone_config = getattr(self.backbone, "config", None)
        save_config = getattr(backbone_config, "save_pretrained", None)
        if callable(save_config):
            save_config(backbone_config_dir)
        else:
            values = vars(backbone_config) if hasattr(backbone_config, "__dict__") else {}
            (backbone_config_dir / "config.json").write_text(
                json.dumps(values, indent=2, sort_keys=True, default=str) + "\n",
                encoding="utf-8",
            )
        config_file = backbone_config_dir / "config.json"
        if not config_file.is_file():
            raise RuntimeError("The backbone did not save a readable config.json.")

        weights_path = output / "model_state.pt"
        cpu_state = {name: value.detach().cpu() for name, value in self.state_dict().items()}
        torch.save(cpu_state, weights_path)

        model_config_path = output / "transformer_config.json"
        model_config_path.write_text(
            json.dumps(self.model_config.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        self.write_checkpoint_manifest(output)
        return output

    def write_checkpoint_manifest(self, checkpoint_dir: str | Path) -> Path:
        """Refresh the SHA-256 manifest after training/provenance sidecars are written."""
        output = Path(checkpoint_dir)
        if not output.is_dir():
            raise FileNotFoundError(f"Checkpoint directory does not exist: {output}")
        files = {
            path.relative_to(output).as_posix(): self._sha256(path)
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "checkpoint_manifest.json"
        }
        manifest = {
            "format_version": self.CHECKPOINT_FORMAT_VERSION,
            "model_class": type(self).__name__,
            "backbone_class": type(self.backbone).__name__,
            "files": files,
        }
        manifest_path = output / "checkpoint_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return manifest_path

    @staticmethod
    def _load_saved_components(
        checkpoint_dir: Path,
        backbone: nn.Module | None,
        tokenizer: Any | None,
    ) -> tuple[nn.Module, Any]:
        tokenizer_dir = checkpoint_dir / "tokenizer"
        config_dir = checkpoint_dir / "backbone_config"
        if tokenizer is None and not tokenizer_dir.is_dir():
            raise FileNotFoundError(f"Missing saved tokenizer directory: {tokenizer_dir}")
        if backbone is None and not (config_dir / "config.json").is_file():
            raise FileNotFoundError(f"Missing saved backbone configuration: {config_dir}")

        if backbone is None or tokenizer is None:
            try:
                from transformers import AutoConfig, AutoModel, AutoTokenizer  # type: ignore[import-untyped]
            except ImportError as exc:
                raise RuntimeError(
                    "Loading a Transformer checkpoint requires the pinned Transformers runtime."
                ) from exc
            if tokenizer is None:
                try:
                    tokenizer = AutoTokenizer.from_pretrained(
                        tokenizer_dir,
                        local_files_only=True,
                    )
                except (OSError, ValueError) as exc:
                    raise ValueError(
                        f"Could not reload the local tokenizer at {tokenizer_dir}"
                    ) from exc
            if backbone is None:
                try:
                    backbone_config = AutoConfig.from_pretrained(
                        config_dir,
                        local_files_only=True,
                    )
                    backbone = AutoModel.from_config(backbone_config)
                except (OSError, ValueError, KeyError) as exc:
                    raise ValueError(
                        f"Could not reconstruct the saved backbone from {config_dir}"
                    ) from exc
        return backbone, tokenizer

    @staticmethod
    def _read_model_config(checkpoint_dir: Path) -> Any:
        from product_resolution.models.common import TransformerModelConfig

        config_path = checkpoint_dir / "transformer_config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"Missing model configuration: {config_path}")
        try:
            value = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read model configuration: {config_path}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"Model configuration must be a JSON object: {config_path}")
        try:
            return TransformerModelConfig.from_dict(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid model configuration in {config_path}: {exc}") from exc

    def _load_state(self, checkpoint_dir: Path) -> None:
        manifest_path = checkpoint_dir / "checkpoint_manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"Could not read checkpoint manifest: {manifest_path}") from exc
            if manifest.get("format_version") != self.CHECKPOINT_FORMAT_VERSION:
                raise ValueError(
                    f"Unsupported checkpoint format version in {manifest_path}: "
                    f"{manifest.get('format_version')!r}"
                )
            if manifest.get("model_class") != type(self).__name__:
                raise ValueError(
                    f"Checkpoint contains {manifest.get('model_class')!r}, "
                    f"not {type(self).__name__!r}."
                )
            files = manifest.get("files")
            if not isinstance(files, dict):
                raise ValueError(f"Checkpoint manifest has no file-hash mapping: {manifest_path}")
            for relative_name, expected_hash in files.items():
                relative = PurePosixPath(str(relative_name))
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"Unsafe checkpoint manifest path: {relative_name!r}")
                file_path = checkpoint_dir.joinpath(*relative.parts)
                if not file_path.is_file():
                    raise FileNotFoundError(
                        f"Checkpoint manifest references missing file: {file_path}"
                    )
                actual_hash = self._sha256(file_path)
                if actual_hash != expected_hash:
                    raise ValueError(f"Checkpoint file hash mismatch: {file_path}")

        state_path = checkpoint_dir / "model_state.pt"
        if not state_path.is_file():
            raise FileNotFoundError(f"Missing model weights: {state_path}")
        try:
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            if not isinstance(state, dict):
                raise ValueError("Checkpoint weights must contain a state-dictionary mapping.")
            self.load_state_dict(state, strict=True)
        except (RuntimeError, KeyError, TypeError) as exc:
            raise ValueError(
                f"Checkpoint weights are incompatible with {type(self).__name__}: {state_path}"
            ) from exc
