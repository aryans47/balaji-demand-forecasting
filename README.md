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
| 4 | Distributor orders, stock-out alerts, policy simulation, forecast drivers (SHAP), Power BI workbook | Done |
| 5 | FastAPI service, Streamlit app, Render deployment | Done |
| 6 | Power BI report, test report, monitoring, documentation | Next |

## Live demo

- **Web app:** https://balaji-forecast-app.onrender.com
- **API docs:** https://balaji-forecast-api.onrender.com/docs

Free Render services sleep after 15 minutes without traffic; the first visit takes about a minute
to wake them up.

## Quick start (macOS)

```bash
# one-time: LightGBM needs OpenMP on macOS
brew install libomp

git clone https://github.com/<your-username>/balaji-demand-forecasting.git
cd balaji-demand-forecasting
make setup        # creates .venv and installs packages (Python 3.11 or 3.12)
make pipeline     # data -> load -> features -> backtest -> forecast -> replenish -> powerbi (~10 min)
make test         # runs the test suite
```

Run the services locally with `make api` (http://localhost:8000/docs) and `make app`
(http://localhost:8501).

Stages can also be run one by one: `make data`, `make load`, `make features`, `make backtest`,
`make forecast`, `make replenish`, `make powerbi`. If LightGBM cannot load on macOS (missing OpenMP), the pipeline falls back to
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
| M3 LightGBM, global, one model per horizon | 9.8% | −0.5% |
| **Champion (best model per category)** | **9.9%** | **−0.9%** |
| M4 Ensemble (M2 + M3) | 11.5% | −5.6% |
| M1 Moving average, 4 weeks (best baseline) | 14.6% | −1.5% |
| M2 Exponential smoothing, damped trend | 15.4% | −10.6% |
| M0 Seasonal naive with trend | 20.4% | −1.3% |

The champion cuts forecast error by about 32% against the best baseline with almost no bias. The
80% prediction intervals cover 78.6% of test actuals. Exponential smoothing does well on the tuning
period but under-forecasts the festival-heavy test period: it cannot see festivals or promotions,
which the gradient-boosting model learns from its features.
(LightGBM 4.5 run.)

**Forecast output.** `make forecast` trains the champions on all history and writes
`artifacts/forecast.parquet`: 4 weeks × 468 territory × SKU series with an 80% interval, model
name and version. `artifacts/model_registry.json` records parameters, champions, intervals,
test metrics, the training cut-off and a data snapshot ID.

**Replenishment (Sprint 4).** Each territory forecast is split to distributors by recent share,
then turned into an order: order up to forecast demand over lead time + review period + safety
stock, minus stock on hand and in transit, rounded to full cases and capped by shelf life. Each
distributor × SKU gets an alert: *Will stock out*, *At risk*, *Excess* or *OK*
(`artifacts/replenishment.parquet`).

**Policy simulation.** Both ordering rules were replayed week by week against the simulated
true demand for all 1,404 distributor × SKU pairs. The safety-stock setting was chosen on the
tuning period (fewest stock-outs with no more than +10% inventory) and then tested on the
untouched Aug–Nov 2026 period:

| Test period, Aug–Nov 2026 | Stock-out weeks | Lost sales | Inventory |
| --- | --- | --- | --- |
| As-is rule (order 1.5 × last 2 weeks' sales) | 3.26% | 0.37% | 0.53 weeks |
| Forecast-driven rule | 1.46% | 0.17% | 0.49 weeks |
| Change | **−55%** | **−54%** | **−8%** |

This meets the Phase 1 target (at least 30% fewer stock-out weeks, inventory no more than 10%
higher). Lesson: the textbook 95% service-level formula *increased* stock-outs, because forecast
errors measured on cleaned demand understate real spikes. The setting had to be calibrated by
simulation. (Figures from a scikit-learn-backend run; rerun gives your exact numbers in
`artifacts/policy_simulation.json`.)

**Forecast drivers.** With LightGBM, every forecast stores its top three drivers from TreeSHAP
values (e.g. "Diwali +34%, Promotion +12%, Recent sales trend −5%") in
`artifacts/forecast.parquet`. Forecasts that change by more than 30%, have short history, have a
wide interval or fall in a festival window are flagged for planner review.

**Serving (Sprint 5).** The FastAPI service and the Streamlit app read the same committed
`artifacts/` files through one shared module (`balaji_forecast.serving`), so they always agree and
nothing is trained or written on the server. Both are deployed on Render's free tier from
`render.yaml`.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | /v1/health | Run ID, model backend, training cut-off |
| GET | /v1/meta | SKUs, territories, distributors |
| GET | /v1/history | Recorded sales and cleaned demand |
| GET | /v1/forecast | Weeks +1 to +4 with 80% interval, drivers, review flags |
| GET | /v1/replenishment | Order recommendation per distributor (and SKU) |
| GET | /v1/alerts | Stock-out and excess alerts, most urgent first |
| GET | /v1/accuracy | Backtest WAPE and bias by model, horizon, category, state |
| POST | /v1/replenishment/simulate | What-if order for a given stock position |
| POST | /v1/admin/reload | Reload artifacts (needs `X-API-Key`) |

Errors share one JSON shape with a `request_id`, and every request is logged as one JSON line.

**Power BI.** `make powerbi` writes `exports/balaji_powerbi.xlsx` (9 star-schema sheets). See
`docs/powerbi_guide.md` for relationships, DAX measures and the five report pages.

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
  replenishment/policy.py   orders, safety stock, reorder point, alerts (BR-07, BR-11 to BR-17)
  replenishment/simulate.py as-is vs forecast-driven policy simulation
  explain/drivers.py        forecast drivers from LightGBM TreeSHAP values (FR-11)
  export/powerbi.py         star-schema Excel workbook for Power BI (FR-10)
  pipeline.py               features, backtest, forecast, replenish and powerbi stages
  serving/artifacts.py      shared read layer for the API and the app
api/main.py                 FastAPI service
app/streamlit_app.py        Streamlit web app
render.yaml                 Render deployment (two free web services)
Dockerfile                  serving image for running elsewhere
notebooks/01_eda.ipynb      exploratory data analysis
docs/powerbi_guide.md       Power BI model, DAX measures and report pages
artifacts/                  cleaning report, backtest metrics, model registry, forecast,
                            replenishment, policy simulation, serving files
tests/                      pytest suite
.github/workflows/ci.yml    lint + tests on every push
```

## Project documents

- Phase 1 – Project charter and requirements
- Phase 2 – Business analysis and process definition
- Phase 3 – Solution and technical design

(Links to the shared documents can be added here.)
