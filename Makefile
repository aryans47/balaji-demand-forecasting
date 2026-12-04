PYTHON ?= python3
VENV := .venv
PY := $(VENV)/bin/python

.PHONY: setup install data load features backtest forecast replenish powerbi pipeline api app test lint audit clean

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

backtest:         ## tune and backtest all models, choose champions, build intervals (~5-10 min)
	$(PY) -m balaji_forecast.pipeline backtest

forecast:         ## train champions on all history and forecast the next 4 weeks
	$(PY) -m balaji_forecast.pipeline forecast

replenish:        ## distributor order recommendations, alerts and the policy simulation
	$(PY) -m balaji_forecast.pipeline replenish

powerbi:          ## Excel workbook for the Power BI service (exports/balaji_powerbi.xlsx)
	$(PY) -m balaji_forecast.pipeline powerbi

pipeline: data load features backtest forecast replenish powerbi   ## the full weekly run

api:              ## run the FastAPI service locally -> http://localhost:8000/docs
	$(VENV)/bin/uvicorn api.main:app --reload --port 8000

app:              ## run the Streamlit app locally -> http://localhost:8501
	$(VENV)/bin/streamlit run app/streamlit_app.py

test:             ## run all tests
	$(PY) -m pytest

lint:             ## code style and common bugs
	$(VENV)/bin/ruff check src tests api app

audit:            ## known vulnerabilities in dependencies
	$(VENV)/bin/pip-audit -r requirements.txt

clean:            ## remove generated data (keeps code and artifacts)
	rm -rf data exports
