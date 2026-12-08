.PHONY: install test lint format typecheck check download profile

install:
	uv sync --locked --no-dev
	uv pip install --python .venv/bin/python -r requirements-runtime.lock
	uv pip install --python .venv/bin/python -r requirements-dev.lock

test:
	uv run --no-sync pytest

lint:
	uv run --no-sync ruff check .

format:
	uv run --no-sync ruff format .

typecheck:
	uv run --no-sync mypy

check: lint typecheck test

download:
	uv run --no-sync python scripts/download_wdc.py --dataset "$${DATASET:-all}"

profile:
	uv run --no-sync python scripts/profile_wdc.py $(ARGS)
