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
| 2 | Demand cleaning, features, baselines, rolling backtest, EDA notebook | Done |
| 3 | Exponential smoothing, LightGBM, ensemble, champion selection, prediction intervals, 4-week forecast | Done |
| 4 | Replenishment rules, alerts, SHAP explanations, Power BI export | Next |
| 5 | FastAPI, Streamlit, Docker, Render deployment | Planned |

## Quick start (macOS)

```bash
# one-time: LightGBM needs OpenMP on macOS
brew install libomp

git clone https://github.com/<your-username>/balaji-demand-forecasting.git
cd balaji-demand-forecasting
make setup        # creates .venv and installs packages (Python 3.11 or 3.12)
make pipeline     # data -> load -> clean + features -> backtest -> forecast (~10 min)
make test         # runs the test suite
```

Stages can also be run one by one: `make data`, `make load`, `make features`, `make backtest`,
`make forecast`. If LightGBM cannot load on macOS (missing OpenMP), the pipeline falls back to
scikit-learn's `HistGradientBoostingRegressor` and records the backend in `artifacts/model_registry.json`.
The EDA notebook is `notebooks/01_eda.ipynb` (run the pipeline first).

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

## Results so far

**Demand cleaning (rule BR-03).** In stock-out weeks the true demand is known only to be *at
least* the units sold. Cleaned demand is the expected demand given that it exceeded the units sold
(a truncated-normal estimate around the distributor's recent level, adjusted by how other
distributors of the same SKU and territory performed that week).

| Stock-out weeks (9,516) | Gap to true demand | WAPE vs true demand |
| --- | --- | --- |
| Recorded sales | −9.3% | 9.3% |
| Cleaned demand | −2.4% | 6.8% |

74% of the demand lost to stock-outs is recovered.

**Baselines (rolling backtest, territory × SKU × week).** 12 origins every 4 weeks from
29 Dec 2025; the last 4 origins (Aug–Nov 2026) are the untouched test.

| Model | Test WAPE | Test bias |
| --- | --- | --- |
| M0 Seasonal naive with trend | 20.4% | −1.3% |
| M1 Moving average, 4 weeks | 14.6% | −1.5% |

Seasonal naive loses because festival dates move between years (Diwali: 20 Oct 2025, 8 Nov 2026).

**Models (Sprint 3).** Same backtest. Parameters and the champion per category were chosen on the
8 tuning origins only; the table reports the 4 untouched test origins (Aug–Nov 2026).

| Model | Test WAPE | Test bias |
| --- | --- | --- |
| M3 Gradient boosting, global, one model per horizon | 10.0% | +0.2% |
| **Champion (best model per category)** | **10.2%** | **−0.2%** |
| M4 Ensemble (M2 + M3) | 11.5% | −5.2% |
| M1 Moving average, 4 weeks (best baseline) | 14.6% | −1.5% |
| M2 Exponential smoothing, damped trend | 15.4% | −10.6% |
| M0 Seasonal naive with trend | 20.4% | −1.3% |

The champion cuts forecast error by about 30% against the best baseline with almost no bias. The
80% prediction intervals cover 77% of test actuals. Exponential smoothing does well on the tuning
period but under-forecasts the festival-heavy test period: it cannot see festivals or promotions,
which the gradient-boosting model learns from its features.
(Figures from a run using the scikit-learn backend; a LightGBM run gives similar results.)

**Forecast output.** `make forecast` trains the champions on all history and writes
`artifacts/forecast.parquet`: 4 weeks × 468 territory × SKU series with an 80% interval, model
name and version. `artifacts/model_registry.json` records parameters, champions, intervals,
test metrics, the training cut-off and a data snapshot ID.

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
  features/clean_demand.py  stock-out demand cleaning, territory panel (FR-03)
  features/build_features.py  lags, rolling stats, festivals, promotions per horizon
  models/metrics.py         WAPE, bias, MAE (BR-21, BR-22)
  models/baselines.py       M0 seasonal naive, M1 moving average
  models/backtest.py        rolling-origin backtest (FR-05, FR-06)
  models/ets.py             M2 damped-trend exponential smoothing (vectorised)
  models/gbm.py             M3 global gradient boosting per horizon (LightGBM)
  models/select.py          ensemble, champion rule (BR-10), prediction intervals
  pipeline.py               `features`, `backtest` and `forecast` stages
notebooks/01_eda.ipynb      exploratory data analysis
artifacts/                  cleaning report, backtest metrics, model registry, forecast
tests/                      pytest suite
.github/workflows/ci.yml    lint + tests on every push
```

## Project documents

- Phase 1 – Project charter and requirements
- Phase 2 – Business analysis and process definition
- Phase 3 – Solution and technical design

(Links to the shared documents can be added here.)
