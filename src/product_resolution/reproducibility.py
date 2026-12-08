"""Small shared utilities for deterministic runs and logging."""

from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from typing import Any


def set_seed(seed: int = 42) -> None:
    """Seed Python's random module and set the hash-seed environment value."""

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def setup_logging(level: str = "INFO") -> None:
    """Configure consistent console logging for scripts."""

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def load_json_config(path: Path) -> dict[str, Any]:
    """Load a JSON object from a configuration file."""

    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Configuration must be a JSON object: {path}")
    return value
