.PHONY: install test lint format typecheck check download profile

install:
	uv sync --locked --extra dev --extra monitoring
	uv pip install --python .venv/bin/python -r requirements-runtime.lock
	uv pip install --python .venv/bin/python --no-deps --index-url https://download.pytorch.org/whl/cpu "torch==2.6.0+cpu"
	uv pip install --python .venv/bin/python --index-url https://pypi.org/simple -r requirements-transformer.lock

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
