PYTHON ?= python3
VENV := .venv
PY := $(VENV)/bin/python

.PHONY: setup install data load features backtest pipeline test lint audit clean

setup:            ## create virtual environment and install everything
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e .

install:          ## install/refresh packages into the existing .venv
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e .

data:             ## generate the synthetic dataset (fixed seed)
	$(PY) -m balaji_forecast.data.generate

load:             ## validate feeds, write staging files, load DuckDB
	$(PY) -m balaji_forecast.data.load

features:         ## clean demand (BR-03), build the territory panel and model features
	$(PY) -m balaji_forecast.pipeline features

backtest:         ## rolling-origin backtest of the models
	$(PY) -m balaji_forecast.pipeline backtest

pipeline: data load features backtest   ## the full weekly run (grows each sprint)

test:             ## run all tests
	$(PY) -m pytest

lint:             ## code style and common bugs
	$(VENV)/bin/ruff check src tests

audit:            ## known vulnerabilities in dependencies
	$(VENV)/bin/pip-audit -r requirements.txt

clean:            ## remove generated data (keeps code and artifacts)
	rm -rf data exports
