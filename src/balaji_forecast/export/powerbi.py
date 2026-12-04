"""Power BI export (requirement FR-10): one Excel workbook, one sheet per star-schema table.

The Power BI web service accepts a single uploaded file and cannot do heavy
transformation, so every table is finished here and Power BI only adds
relationships and DAX measures.

Star schema (relationships to create in Power BI, all single-direction, many-to-one):
  fact_sales[week_start]                -> dim_date[week_start]
  fact_sales[territory_id]              -> dim_territory[territory_id]
  fact_sales[sku_id]                    -> dim_product[sku_id]
  fact_distributor_weekly[distributor_id] -> dim_distributor[distributor_id]
  fact_forecast / fact_backtest         -> dim_date, dim_territory, dim_product (same keys)
  fact_replenishment[distributor_id]    -> dim_distributor; [sku_id] -> dim_product
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from balaji_forecast.config import Settings
from balaji_forecast.io import read_staging

DATE_COLS = ["week_start", "target_week", "forecast_origin", "origin", "stock_week",
             "launch_date", "discontinue_date", "onboard_date", "festival_date"]


def _dates_to_excel(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in DATE_COLS:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c]).dt.date
    for c in df.columns:
        if isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].astype(str)
    return df


def build_tables(settings: Settings) -> dict[str, pd.DataFrame]:
    t = read_staging(settings)
    feat = settings.path("features")
    art = settings.path("artifacts")
    panel = pd.read_parquet(feat / "panel.parquet").dropna(subset=["demand"])
    dist = t["dim_distributor"][["distributor_id", "territory_id"]]

    sales = t["fact_sales_weekly"].merge(dist, on="distributor_id")
    money = (sales.groupby(["week_start", "territory_id", "sku_id"], as_index=False)
             [["gross_sales_inr", "net_sales_inr"]].sum())
    fact_sales = (panel.rename(columns={"demand": "demand_clean", "censored_share": "stockout_share"})
                  [["week_start", "territory_id", "sku_id", "units_sold", "demand_clean", "stockout_share",
                    "n_distributors", "promotion_flag", "discount_pct"]]
                  .merge(money, on=["week_start", "territory_id", "sku_id"], how="left"))

    fact_dist = (sales.groupby(["week_start", "distributor_id"], as_index=False)
                 .agg(units_sold=("units_sold", "sum"), net_sales_inr=("net_sales_inr", "sum"),
                      active_skus=("sku_id", "nunique"), stockout_sku_weeks=("stockout_flag", "sum")))

    backtest = pd.read_parquet(feat.parent / "backtest" / "backtest.parquet")
    keep = backtest["model"].isin(["Champion", "M1_moving_average_4"])
    fact_backtest = backtest.loc[keep, ["model", "split", "origin", "horizon", "week_start", "territory_id",
                                        "sku_id", "actual", "forecast"]].copy()
    fact_backtest["abs_error"] = (fact_backtest["actual"] - fact_backtest["forecast"]).abs()
    fact_backtest["error"] = fact_backtest["forecast"] - fact_backtest["actual"]

    tables = {
        "dim_date": t["dim_date"],
        "dim_product": t["dim_product"],
        "dim_territory": t["dim_territory"],
        "dim_distributor": t["dim_distributor"],
        "fact_sales": fact_sales,
        "fact_distributor_weekly": fact_dist,
        "fact_backtest": fact_backtest,
    }
    for name, file in [("fact_forecast", "forecast.parquet"), ("fact_replenishment", "replenishment.parquet")]:
        if (art / file).exists():
            tables[name] = pd.read_parquet(art / file)
    if "fact_forecast" in tables:
        tables["fact_forecast"] = tables["fact_forecast"].drop(columns=["top_drivers"], errors="ignore")
    return {k: _dates_to_excel(v) for k, v in tables.items()}


def export_workbook(settings: Settings) -> Path:
    out_dir = settings.path("exports")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "balaji_powerbi.xlsx"
    tables = build_tables(settings)
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in tables.items():
            df.to_excel(xw, sheet_name=name, index=False)
    for name, df in tables.items():
        print(f"  {name:<26} {len(df):>8,} rows")
    return path
