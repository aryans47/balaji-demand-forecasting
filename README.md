# Balaji Wafers – Demand Forecasting and Replenishment

Weekly SKU × territory demand forecasting for an FMCG snack company, turned into
distributor order recommendations and stock-out alerts. Served through a FastAPI
service and Streamlit app on Render, with management reporting in Power BI.

> **Disclaimer:** all data in this project is **synthetic**. It is generated to
> resemble an Indian packaged-snack business and is **not** Balaji Wafers' actual
> sales, products, distributors or results.

## Status

| Sprint | Scope | Status |
| --- | --- | --- |
| 1 | Repository, synthetic data generator, validation (DV-01–DV-08), DuckDB warehouse | Done |
| 2 | Demand cleaning, features, baselines, EDA | Next |
| 3 | Exponential smoothing, LightGBM, backtesting, champion selection | Planned |
| 4 | Replenishment rules, alerts, SHAP explanations, Power BI export | Planned |
| 5 | FastAPI, Streamlit, Docker, Render deployment | Planned |

## Quick start (macOS)

```bash
# one-time: LightGBM needs OpenMP on macOS
brew install libomp

git clone https://github.com/<your-username>/balaji-demand-forecasting.git
cd balaji-demand-forecasting
make setup        # creates .venv and installs packages (python3.11)
make data         # generates data/raw (about 278k weekly rows)
make load         # validates feeds and loads data/warehouse.duckdb
make test         # runs the test suite
```

If `python3.11` is not on your PATH, run `make setup PYTHON=/path/to/python3.11`.

## The synthetic dataset

| Item | Value |
| --- | --- |
| History | 205 weeks, 2 Jan 2023 – 30 Nov 2026 (weeks start Monday) |
| Geography | 4 states, 12 territories, 36 distributors |
| Products | 40 SKUs in 5 categories (wafers, namkeen, western snacks, noodles, confectionery) |
| Weekly rows | About 278,000 distributor × SKU × week rows |
| Stock-out weeks | 3.4% overall; 11.7% in promotion weeks |

Demand is built from known components (regional taste, trend, seasonality,
festivals, promotions, noise). Distributors follow a simple "as-is" ordering rule,
so stock-outs happen naturally and cap recorded sales. The true demand is saved
separately in `data/eval/true_demand.csv` and is **never used for training**;
it is only used to check that demand cleaning and models recover the truth.

A few data problems are planted on purpose (negative units, unknown SKU,
duplicates, a missing distributor file, outliers) so the validation rules can be
demonstrated. After `make load`, see `data/staging/rejects.csv` and
`data/staging/dq_report.json`.

## Project structure

```text
config/settings.yaml        business rules and parameters (BR-xx, DV-xx)
src/balaji_forecast/
  config.py                 loads settings
  data/master.py            territories, products, distributors
  data/calendar.py          festival dates and effects, seasonality
  data/generate.py          synthetic data generator (FR-01)
  data/validate.py          validation rules DV-01 to DV-08 (FR-02)
  data/load.py              staging files + DuckDB warehouse
tests/                      pytest suite
.github/workflows/ci.yml    lint + tests on every push
```

## Project documents

- Phase 1 – Project charter and requirements
- Phase 2 – Business analysis and process definition
- Phase 3 – Solution and technical design

(Links to the shared documents can be added here.)
