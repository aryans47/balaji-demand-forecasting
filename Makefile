PYTHON ?= python3.11
VENV := .venv
PY := $(VENV)/bin/python

.PHONY: setup data load pipeline test lint audit clean

setup:            ## create virtual environment and install everything
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e .

data:             ## generate the synthetic dataset (fixed seed)
	$(PY) -m balaji_forecast.data.generate

load:             ## validate feeds, write staging files, load DuckDB
	$(PY) -m balaji_forecast.data.load

pipeline: data load   ## grows each sprint: features, models, replenishment, export

test:             ## run all tests
	$(PY) -m pytest

lint:             ## code style and common bugs
	$(VENV)/bin/ruff check src tests

audit:            ## known vulnerabilities in dependencies
	$(VENV)/bin/pip-audit -r requirements.txt

clean:            ## remove generated data (keeps code and artifacts)
	rm -rf data exports
