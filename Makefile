.DEFAULT_GOAL := help
SHELL := /bin/bash

PYTHON  ?= python3
VENV    ?= .venv
BIN     := $(VENV)/bin
N       ?= 150000
SLOW    ?= 0

ifeq ($(SLOW),1)
PYTEST_ARGS :=
else
PYTEST_ARGS := -m "not slow"
endif

.PHONY: help venv install train evaluate audit score serve dashboard test test-all lint format \
        typecheck check clean clean-artifacts docker docker-run all

help:  ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

venv:  ## Create the virtual environment
	$(PYTHON) -m venv $(VENV)

install: venv  ## Editable install with every extra
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -e ".[all]"

# ------------------------------------------------------------------ pipeline --

train:  ## Run the full pipeline (override size with N=20000)
	$(BIN)/creditscore train --n $(N)

evaluate:  ## Show the saved artefact's metrics and provenance
	$(BIN)/creditscore evaluate

audit:  ## Re-run the fairness audit; non-zero exit on a breach
	$(BIN)/creditscore audit-fairness

score:  ## Score a simulated applicant end to end
	$(BIN)/creditscore score --demo

serve:  ## Start the scoring API
	$(BIN)/creditscore serve

dashboard:  ## Start the Streamlit console
	$(BIN)/creditscore dashboard

# --------------------------------------------------------------------- checks --

test:  ## Fast tests (SLOW=1 to include model training)
	$(BIN)/pytest $(PYTEST_ARGS)

test-all:  ## Every test, with coverage
	$(BIN)/pytest --cov=creditscore --cov-report=term-missing --cov-report=xml

lint:  ## Lint
	$(BIN)/ruff check src tests
	$(BIN)/ruff format --check src tests

format:  ## Auto-fix and format
	$(BIN)/ruff check --fix src tests
	$(BIN)/ruff format src tests

typecheck:  ## Static types
	$(BIN)/mypy src/creditscore

check: lint typecheck test  ## Lint, types and fast tests

all: check train  ## Everything

# --------------------------------------------------------------------- docker --

docker:  ## Build the image
	docker build -t creditscore:latest .

docker-run:  ## Train, then serve API and dashboard
	docker compose up --build

# ---------------------------------------------------------------------- clean --

clean:  ## Remove caches
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage coverage.xml

clean-artifacts:  ## Remove models, reports, figures and cached data
	rm -rf artifacts/models/* artifacts/reports/* artifacts/figures/*
	rm -f data/processed/*.parquet data/processed/*.fingerprint
