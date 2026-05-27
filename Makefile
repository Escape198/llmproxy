SHELL := /bin/bash
PY := python3
VENV := .venv
BIN := $(VENV)/bin

.DEFAULT_GOAL := help

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-18s\033[0m %s\n", $$1, $$2}'

venv: ## Create a local virtualenv with dev extras
	$(PY) -m venv $(VENV)
	$(BIN)/pip install -U pip
	$(BIN)/pip install -e ".[dev]"

install: ## Install runtime deps into current Python
	pip install -e ".[dev]"

run: ## Run the gateway locally (requires redis on localhost:6379)
	LLMGW_CONFIG=config/gateway.yaml LLMGW_REDIS_URL=redis://localhost:6379/0 \
	LLMGW_API_KEYS=demo-key-1,demo-key-2 \
	$(PY) -m llmgateway

up: ## docker compose up the full stack
	docker compose up --build -d

down: ## Tear down the stack
	docker compose down -v

logs: ## Tail gateway logs
	docker compose logs -f gateway

test: ## Run the full test suite (offline, fakeredis)
	pytest -q

test-unit: ## Run unit tests only
	pytest -q tests/unit

test-integration: ## Run integration tests only
	pytest -q tests/integration

test-chaos: ## Run chaos/load tests (long)
	pytest -q -m chaos tests/chaos

lint: ## Lint with ruff
	ruff check src tests

format: ## Format with ruff
	ruff format src tests
	ruff check --fix src tests

typecheck: ## mypy strict
	mypy src

check: lint typecheck test ## Full local CI gate

load: ## Run the load generator against http://localhost:8080
	python -m llmgateway.cli.load run --url http://localhost:8080 --rps 20 --duration 60

smoke: ## Send a single chat request to the running gateway
	bash scripts/smoke.sh

clean: ## Remove caches and build artefacts
	rm -rf $(VENV) .pytest_cache .mypy_cache .ruff_cache build dist *.egg-info coverage.xml htmlcov

.PHONY: help venv install run up down logs test test-unit test-integration test-chaos lint format typecheck check load smoke clean
