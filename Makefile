.DEFAULT_GOAL := help
.PHONY: help install corpus format lint type test test-integration cov check clean

help:  ## Show this help
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-18s %s\n", $$1, $$2}'

install:  ## Install dependencies, the optional extras and the git hooks
	uv sync --all-extras
	uv run pre-commit install

corpus:  ## Download the pinned FastAPI docs into data/corpus/fastapi
	uv run ragjury corpus fetch configs/corpus/fastapi.yaml

format:  ## Format code and fix lint issues
	uv run ruff format .
	uv run ruff check --fix .

lint:  ## Check formatting and lint rules
	uv run ruff format --check .
	uv run ruff check .

type:  ## Type-check with mypy (strict)
	uv run mypy

test:  ## Run unit tests
	uv run pytest

test-integration:  ## Run integration tests (needs Ollama)
	uv run pytest -m integration

cov:  ## Run unit tests with coverage
	uv run pytest --cov --cov-report=term-missing

check: lint type test  ## Everything CI runs

clean:  ## Remove caches and build output
	rm -rf .pytest_cache .mypy_cache .ruff_cache .hypothesis .coverage htmlcov build dist
